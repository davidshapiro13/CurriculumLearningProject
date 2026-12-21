"""Save curriculum-stage images without training or stepping the simulation.

From the repository root:
    python -m CurriculumLearningProject.preview_curriculum

Each stage gets a whole-track view and a closer view of terrain (or the start
for flat stages). Also creates overview.png containing all stage images.
"""
import argparse
from datetime import datetime
from pathlib import Path
import re

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .environment import RunningEnv
from .settings import DEFAULT_CONFIG, load_config


WIDTH, HEIGHT = 960, 640


def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def camera_for(points, width, elevation=-50):
    """Fit a sphere around the track corridor within the camera field of view."""
    low, high = points.min(axis=0), points.max(axis=0)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, .4]
    radius = .5 * np.linalg.norm(high - low) + width / 2 + 1.5
    camera.distance = max(5.0, radius / np.sin(np.deg2rad(22.5)) * 1.1)
    camera.azimuth = 115
    camera.elevation = elevation
    return camera


def render_view(env, renderer, camera, title):
    renderer.update_scene(env.data, camera=camera)
    env.draw_track_markers(renderer.scene)
    image = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 36), fill='#152238')
    draw.text((12, 8), title, fill='white', font=font(18))
    return image


def stage_image(env, index, seed, detail_elevation=None):
    env.reset(seed=seed, options={'stage': index})
    # Use plain surfaces for previews instead of the stock checker material.
    env.model.geom_matid[env.floor] = -1
    env.model.geom_rgba[env.floor] = [.82, .85, .88, 1]
    env.model.geom_matid[env.terrain] = -1
    env.model.geom_rgba[env.terrain] = [.48, .57, .65, 1]
    # Create the renderer AFTER reset: the selected stage rewrites the heightfield.
    env.model.vis.global_.offwidth = WIDTH
    env.model.vis.global_.offheight = HEIGHT
    env.model.vis.global_.fovy = 45
    env.model.vis.map.fogstart = 100
    env.model.vis.map.fogend = 200
    samples = np.linspace(env.start_progress, env.start_progress + env.track.length, 200)
    points, _ = env.track.pose_at(samples)
    overview_camera = camera_for(points, env.track.width)

    features = env.track.features
    if features:
        feature = features[0]
        start = float(feature.get('start', feature.get('at', 0)))
        if feature['type'] in ('steps', 'down_steps'):
            end = start + float(feature['count']) * float(feature['run'])
        else:
            end = start + float(feature.get('length', feature.get('depth', 1)))
        near, _ = env.track.pose_at(np.linspace(max(0, start-1), min(env.track.length, end+1), 80))
        detail_camera = camera_for(near, env.track.width, elevation=-25)
        detail_title = 'Terrain detail: ' + feature['type']
    else:
        near, _ = env.track.pose_at(np.linspace(env.start_progress, env.start_progress + min(4, env.track.length), 40))
        detail_camera = camera_for(near, env.track.width, elevation=-30)
        detail_title = 'Start and humanoid scale'

    if detail_elevation is not None:
        detail_camera.elevation = detail_elevation

    # Ensure distant overview geometry is not clipped by stock camera settings.
    env.model.vis.map.zfar = max(float(env.model.vis.map.zfar),
                                4 * overview_camera.distance / env.model.stat.extent)
    renderer = mujoco.Renderer(env.model, width=WIDTH, height=HEIGHT)
    try:
        left = render_view(env, renderer, overview_camera, 'Whole track')
        right = render_view(env, renderer, detail_camera, detail_title)
    finally:
        renderer.close()
    canvas = Image.new('RGB', (2*WIDTH, HEIGHT+100), '#f2f5f8')
    canvas.paste(left, (0, 100))
    canvas.paste(right, (WIDTH, 100))
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 12), f'Stage {index}: {env.track.name}', fill='#152238', font=font(28))
    terrain = ', '.join(f['type'] for f in features) or 'flat'
    draw.text((18, 49), f'Length {env.track.length:g} m | Width {env.track.width:g} m | Terrain: {terrain} | Wall height {env.track.walls:g} m',
              fill='#152238', font=font(18))
    draw.text((18, 75), 'Blue markers: route   Red line: finish   Markers are visual guides, not physical barriers.',
              fill='#334155', font=font(16))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, help='New destination folder; defaults to timestamped previews/')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    config = load_config(args.config)
    output = args.output or Path(__file__).parent / 'previews' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True, exist_ok=False)
    env = RunningEnv(config)
    thumbnails = []
    try:
        for index in range(len(config['curriculum']['stages'])):
            picture = stage_image(env, index, args.seed)
            safe_name = re.sub(r'[^A-Za-z0-9_-]+', '_', env.track.name).strip('_') or 'track'
            path = output / f'stage_{index:02d}_{safe_name}.png'
            picture.save(path)
            thumbnails.append(picture.resize((960, 370), Image.Resampling.LANCZOS))
            print(f'Saved {path}', flush=True)
    finally:
        env.close()
    sheet = Image.new('RGB', (960, 370*len(thumbnails)), 'white')
    for index, picture in enumerate(thumbnails):
        sheet.paste(picture, (0, index*370))
    sheet.save(output / 'overview.png')
    print(f'All stages: {output / "overview.png"}')


if __name__ == '__main__':
    main()
