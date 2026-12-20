"""Tracks: a centerline path plus terrain heights laid along it.

A track is plain data (a dict in config.py), so curriculum stages can be swapped
without code changes. Every track shares one MuJoCo model: the ground is a single
fixed-size heightfield whose heights are rewritten when the track changes. The
humanoid, observation size, and action size are therefore identical on every track.

Track coordinates: `s` is distance along the centerline (0 at the start, `length`
at the finish) and `lateral` is signed distance from it (positive = left).

Example stage:
    dict(name='curvy_steps', length=20,
         path=[dict(straight=3), dict(turn=45, radius=20), dict(turn=-45, radius=20)],
         terrain=[dict(type='steps', start=8, count=3, rise=0.05, run=0.5)])
"""
import numpy as np

RUNUP = 5.0             # Straight centerline before the start and past the finish (m).
SAMPLE_SPACING = 0.02   # Centerline resolution (m).
WALL_THICKNESS = 0.2    # Side walls, when a track asks for them (m).
SEARCH_WINDOW = 50      # Centerline samples (1 m) checked around the last match first.
STAGE_KEYS = {'name', 'length', 'width', 'path', 'terrain', 'walls'}
FEATURES = {
    # type: (required parameters, optional parameters with defaults)
    'steps': ({'start', 'count', 'rise', 'run'}, dict(top=1.0, down=True)),
    'down_steps': ({'start', 'count', 'rise', 'run'}, {}),
    'hurdle': ({'at', 'height'}, dict(depth=0.1)),
    'block': ({'start', 'length', 'height'}, dict(width=None)),
    'ramp': ({'start', 'length', 'rise'}, dict(top=None, down=False)),
    'down_ramp': ({'start', 'length', 'rise'}, {}),
}


class Grid:
    """The fixed heightfield layout shared by every track in a run."""

    def __init__(self, center, half_size, cell):
        self.cx, self.cy = map(float, center)
        self.hx, self.hy = map(float, half_size)
        if min(self.hx, self.hy, cell) <= 0:
            raise ValueError('terrain_half_size and terrain_cell must be positive')
        self.ncol = int(round(2 * self.hx / cell)) + 1
        self.nrow = int(round(2 * self.hy / cell)) + 1
        self.dx = 2 * self.hx / (self.ncol - 1)
        self.dy = 2 * self.hy / (self.nrow - 1)

    @classmethod
    def from_config(cls, env):
        return cls(env['terrain_center'], env['terrain_half_size'], env['terrain_cell'])

    def fractional_index(self, xy):
        xy = np.asarray(xy, dtype=float)
        return ((xy[..., 1] - self.cy + self.hy) / self.dy,   # row follows y
                (xy[..., 0] - self.cx + self.hx) / self.dx)   # column follows x

    def sample(self, heights, xy):
        """Bilinear ground height at world xy; 0 (the flat floor) outside the grid."""
        row, col = self.fractional_index(xy)
        inside = (row >= 0) & (row <= self.nrow - 1) & (col >= 0) & (col <= self.ncol - 1)
        r0 = np.clip(np.floor(row).astype(int), 0, self.nrow - 2)
        c0 = np.clip(np.floor(col).astype(int), 0, self.ncol - 2)
        fr, fc = np.clip(row - r0, 0, 1), np.clip(col - c0, 0, 1)
        h = (heights[r0, c0] * (1 - fr) * (1 - fc) + heights[r0, c0 + 1] * (1 - fr) * fc
             + heights[r0 + 1, c0] * fr * (1 - fc) + heights[r0 + 1, c0 + 1] * fr * fc)
        return np.where(inside, h, 0.0)


class Track:
    def __init__(self, spec, default_length, default_width):
        unknown = set(spec) - STAGE_KEYS
        if unknown:
            raise ValueError(f'Unknown track keys {sorted(unknown)}; allowed: {sorted(STAGE_KEYS)}')
        self.spec = spec
        self.name = str(spec.get('name', 'track'))
        self.length = float(spec.get('length', default_length))
        self.width = float(spec.get('width', default_width))
        self.walls = float(spec.get('walls', 0.0))
        if self.length <= 0 or self.width <= 0 or self.walls < 0:
            raise ValueError(f'Track {self.name}: length and width must be positive, walls nonnegative')
        self.features = [_check_feature(self.name, f) for f in spec.get('terrain', [])]
        for f in self.features:
            if not -RUNUP <= f.get('start', f.get('at')) < self.length:
                raise ValueError(f'Track {self.name}: {f["type"]} must begin before the finish ({self.length} m)')
        self.points, self.s = self._centerline(spec.get('path', []))
        segments = np.diff(self.points, axis=0)
        self.directions = segments / np.linalg.norm(segments, axis=1, keepdims=True)
        self._hint = None  # Index of the last centerline match, to speed up locate().

    def _centerline(self, path):
        """Sample the path; it starts at the origin facing +x."""
        segments = [(RUNUP, 0.0)]  # (length, signed curvature)
        for segment in path:
            if set(segment) == {'straight'}:
                segments.append((float(segment['straight']), 0.0))
            elif set(segment) == {'turn', 'radius'}:
                radius, degrees = float(segment['radius']), float(segment['turn'])
                if radius <= self.width / 2 + WALL_THICKNESS:
                    raise ValueError(f'Track {self.name}: turn radius must exceed half the track width')
                segments.append((abs(np.deg2rad(degrees)) * radius, np.sign(degrees) / radius))
            else:
                raise ValueError(f'Track {self.name}: path segments are dict(straight=m) '
                                 f'or dict(turn=degrees, radius=m), got {segment}')
            if segments[-1][0] <= 0:
                raise ValueError(f'Track {self.name}: path segments need positive length')
        remaining = self.length + RUNUP - sum(length for length, _ in segments[1:])
        segments.append((max(remaining, 0.0) + RUNUP, 0.0))
        points, heading = [np.array([-RUNUP, 0.0])], 0.0
        for length, curvature in segments:
            n = max(1, int(np.ceil(length / SAMPLE_SPACING)))
            step, turn = length / n, length / n * curvature
            for _ in range(n):
                # Chord of an arc points along the heading halfway through the turn.
                chord = 2 * np.sin(turn / 2) / turn * step if turn else step
                middle = heading + turn / 2
                points.append(points[-1] + chord * np.array([np.cos(middle), np.sin(middle)]))
                heading += turn
        points = np.array(points)
        s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))) - RUNUP
        return points, s

    def locate(self, xy):
        """Project world xy onto the centerline -> (s, lateral, unit tangent)."""
        xy = np.asarray(xy, dtype=float)[:2]
        nearest = None
        if self._hint is not None:
            # The body moves centimeters between calls: search near the last match first.
            low, high = max(self._hint - SEARCH_WINDOW, 0), min(self._hint + SEARCH_WINDOW, len(self.points))
            offsets = self.points[low:high] - xy
            local = int(np.argmin(np.einsum('ij,ij->i', offsets, offsets)))
            if 0 < local < high - low - 1 or low + local in (0, len(self.points) - 1):
                nearest = low + local
        if nearest is None:
            offsets = self.points - xy
            nearest = int(np.argmin(np.einsum('ij,ij->i', offsets, offsets)))
        self._hint = nearest
        best = None
        for j in (nearest - 1, nearest):
            if not 0 <= j < len(self.points) - 1:
                continue
            start, segment = self.points[j], self.points[j + 1] - self.points[j]
            t = float((xy - start) @ segment / (segment @ segment))
            # Extrapolate beyond either end so progress keeps counting.
            t = t if (j == 0 and t < 0) or (j == len(self.points) - 2 and t > 1) else min(max(t, 0.0), 1.0)
            miss = xy - (start + t * segment)
            if best is None or miss @ miss < best[0]:
                best = (miss @ miss, j, t, miss)
        _, j, t, miss = best
        tangent = self.directions[j]
        s = self.s[j] + t * (self.s[j + 1] - self.s[j])
        return float(s), float(miss @ normal_of(tangent)), tangent

    def pose_at(self, s):
        """Centerline point(s) and unit tangent(s) at distance(s) s."""
        s = np.asarray(s, dtype=float)
        j = np.clip(np.searchsorted(self.s, s, side='right') - 1, 0, len(self.s) - 2)
        t = (s - self.s[j]) / (self.s[j + 1] - self.s[j])
        return self.points[j] + t[..., None] * (self.points[j + 1] - self.points[j]), self.directions[j]

    def height(self, s, lateral):
        """Terrain height at track coordinates, combining features by maximum."""
        s, lateral = np.broadcast_arrays(np.asarray(s, float), np.asarray(lateral, float))
        on_track = np.abs(lateral) <= self.width / 2
        h = np.zeros(s.shape)
        for f in self.features:
            footprint = on_track
            if f['type'] == 'block' and f['width'] is not None:
                footprint = on_track & (np.abs(lateral) <= f['width'] / 2)
            h = np.maximum(h, np.where(footprint, _feature_height(f, s), 0.0))
        if self.walls:
            wall = (np.abs(lateral) > self.width / 2) & (np.abs(lateral) <= self.width / 2 + WALL_THICKNESS)
            h = np.where(wall, np.maximum(h, self.walls), h)
        return h

    def heightfield(self, grid):
        """Rasterize this track onto the shared grid (rows = y, columns = x)."""
        heights = np.zeros((grid.nrow, grid.ncol))
        if not self.features and not self.walls:
            return heights
        spacing = min(grid.dx, grid.dy) / 2
        s = np.arange(-RUNUP, self.length + RUNUP + spacing, spacing)
        reach = self.width / 2 + (WALL_THICKNESS if self.walls else 0.0)
        lateral = np.arange(-reach, reach + spacing, spacing)
        S, L = np.meshgrid(s, lateral, indexing='ij')
        h = self.height(S, L)
        raised = h > 0
        centers, tangents = self.pose_at(S[raised])
        xy = centers + L[raised][:, None] * normal_of(tangents)
        row, col = (np.rint(i).astype(int) for i in grid.fractional_index(xy))
        inside = (row >= 0) & (row < grid.nrow) & (col >= 0) & (col < grid.ncol)
        if not inside.all():
            raise ValueError(f'Track {self.name}: terrain extends outside the heightfield; '
                             'enlarge ENV_TERRAIN_HALF_SIZE or move ENV_TERRAIN_CENTER')
        np.maximum.at(heights, (row, col), h[raised])
        return heights


def normal_of(tangent):
    """Left-pointing unit normal(s) of unit tangent(s)."""
    tangent = np.asarray(tangent)
    return np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)


def _check_feature(track, feature):
    kind = feature.get('type')
    if kind not in FEATURES:
        raise ValueError(f'Track {track}: terrain type must be one of {sorted(FEATURES)}, got {kind!r}')
    required, optional = FEATURES[kind]
    given = set(feature) - {'type'}
    if not required <= given or not given <= required | set(optional):
        raise ValueError(f'Track {track}: {kind} needs {sorted(required)}'
                         f' and may set {sorted(optional)}; got {sorted(given)}')
    f = dict(optional, **feature)
    if kind == 'block' and f['width'] is not None:
        if not np.isfinite(f['width']) or f['width'] <= 0:
            raise ValueError('block.width must be positive and finite')
    for key in ('count', 'rise', 'run', 'height', 'length', 'depth'):
        if key in f and f[key] <= 0:
            raise ValueError(f'Track {track}: {kind}.{key} must be positive')
    if kind == 'down_steps':
        if not isinstance(f['count'], int) or isinstance(f['count'], bool):
            raise ValueError('down_steps.count must be a positive integer')
    if kind in ('down_steps', 'down_ramp') and f['start'] <= 0:
        raise ValueError(f'{kind}.start must be positive to provide a starting platform')
    return f


def _feature_height(f, s):
    kind = f['type']
    if kind == 'hurdle':
        return np.where(np.abs(s - f['at']) < f['depth'] / 2, f['height'], 0.0)
    if kind == 'block':
        return np.where((s >= f['start']) & (s < f['start'] + f['length']), f['height'], 0.0)
    u = s - f['start']
    if kind == 'down_ramp':
        # Start on a raised platform, then descend linearly to ground level.
        return np.clip(1 - u / f['length'], 0, 1) * f['rise']
    if kind == 'down_steps':
        # Platform extends behind the start; first drop occurs at start.
        drops = np.maximum(np.floor(u / f['run']) + 1, 0)
        return np.maximum(f['count'] - drops, 0) * f['rise']
    if kind == 'steps':
        rise, run, count = f['rise'], f['run'], int(f['count'])
        up = count * run
        h = np.where(u < up, (np.floor(u / run) + 1) * rise, count * rise)
        if f['down']:
            after = u - up - f['top']
            h = np.where(after >= 0, np.maximum(count * rise - (np.floor(after / run) + 1) * rise, 0.0), h)
        return np.where(u >= 0, h, 0.0)
    # Ramp: rise over `length`, optional flat `top`, optional descent of the same length.
    h = np.clip(u / f['length'], 0, 1) * f['rise']
    if f['down']:
        top = 1.0 if f['top'] is None else f['top']
        h = np.where(u > f['length'] + top, np.clip(1 - (u - f['length'] - top) / f['length'], 0, 1) * f['rise'], h)
    return np.where(u >= 0, h, 0.0)
