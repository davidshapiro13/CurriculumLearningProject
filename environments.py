"""Team track definitions. Each set is a list of curriculum stages, easiest first.
Fill the two TODO entries with stage dictionaries like those in DAVID_STAGES.
"""

DEFAULT_STAGES = [
    dict(name='straight', width=3.0, walls=1., length=10),
    dict(name='low_steps_up',   width=3.0, walls=1.5, length=5.0, terrain=[dict(type='steps', start=1, count=4, rise=0.03, run=0.6, down=False)]),
    dict(name='up_stairs',      width=3.0, walls=1.5, length=5.0, terrain=[dict(type='steps', start=1, count=4, rise=0.08, run=0.5, down=False)]),
    dict(name='s_curve',        width=3.0, walls=1.5, length=10.0, path=[dict(straight=3), dict(turn=30, radius=7.5), dict(turn=-30, radius=7.5)]),
    dict(name='low_steps_down', width=3.0, walls=1.5, length=5.0, terrain=[dict(type='down_steps', start=1, count=4, rise=0.03, run=0.6)]),
    dict(name='down_stairs',    width=3.0, walls=1.5, length=5.0, terrain=[dict(type='down_steps', start=1, count=4, rise=0.08, run=0.5)]),
    dict(name='full_stairs',    width=3.0, walls=1.5, length=10.0, terrain=[dict(type='steps', start=1, count=4, rise=0.08, run=0.5)]),
    dict(name='s_curve_and_steps', width=3.0, walls=1.5, length=10.0, path=[dict(straight=3), dict(turn=30, radius=7.5), dict(turn=-30, radius=7.5)],
         terrain=[dict(type='steps', start=1, count=4, rise=0.08, run=0.5)]),
]

STRAIGHT = [
    dict(name='straight', width=3.0, walls=1., length=10),
]

DAVID_STAGES = [
    dict(name='straight',          width=3.0, walls=1.5, length=10),
    dict(name='shallow_up_ramp',   width=3.0, walls=1.5, length=5.0, terrain=[dict(type='ramp', start=1, length=2, rise=0.16)]),
    dict(name='steep_up_ramp',     width=3.0, walls=1.5, length=5.0, terrain=[dict(type='ramp', start=1, length=2, rise=0.32)]),
    dict(name='obstacle',          width=3.0, walls=1.5, length=10.0, terrain=[dict(type='block', start=4, length=0.3, height=0.5, width=1.0)]),
    dict(name='s_curve',           width=3.0, walls=1.5, length=10.0, path=[dict(straight=3), dict(turn=30, radius=7.5), dict(turn=-30, radius=7.5)]),
    dict(name='shallow_down_ramp', width=3.0, walls=1.5, length=10.0, terrain=[dict(type='down_ramp', start=1, length=2, rise=0.16)]),
    dict(name='steep_down_ramp',   width=3.0, walls=1.5, length=10.0, terrain=[dict(type='down_ramp', start=1, length=2, rise=0.32)]),
    dict(name='s_curve_ramp_block',width=3.0, walls=1.5, length=10.0, path=[dict(straight=3), dict(turn=30, radius=7.5), dict(turn=-30, radius=7.5)],
        terrain=[dict(type='ramp', start=1, length=2.0, rise=0.32, top=4.0, down=True)]),
    dict(name='s_curve_ramp_block',width=3.0, walls=1.5, length=10.0, path=[dict(straight=3), dict(turn=30, radius=7.5), dict(turn=-30, radius=7.5)],
         terrain=[dict(type='ramp', start=1, length=2.0, rise=0.32, top=1.0, down=True),
                  dict(type='block',start=4, length=0.3, height=0.5, width=1.0)])
]

NICK_STAGES = [
    dict(name='straight',           width=3.0, walls=1.5, length=10),
    dict(name='up_ramp',            width=3.0, walls=1.5, length=5.0, terrain=[dict(type='ramp', start=1, length=2, rise=0.32)]),
    dict(name='up_stairs',          width=3.0, walls=1.5, length=5.0, terrain=[dict(type='steps', start=1, count=4, rise=0.08, run=0.5, down=False)]),
    dict(name='obstacle',           width=3.0, walls=1.5, length=10.0, terrain=[dict(type='block', start=4, length=0.3, height=0.5, width=1.0)]),
    dict(name='s_curve',            width=3.0, walls=1.5, length=10.0, path=[dict(straight=3), dict(turn=90, radius=7.5), dict(straight=1), dict(turn=-90, radius=7.5)]),
    dict(name='down_ramp',          width=3.0, walls=1.5, length=5.0, terrain=[dict(type='down_ramp', start=1, length=2, rise=0.32)]),
    dict(name='down_stairs',        width=3.0, walls=1.5, length=5.0, terrain=[dict(type='down_steps', start=1, count=4, rise=0.08, run=0.5)]),
    dict(name='s_curve_stair_block',width=3.0, walls=1.5, length=10.0, path=[dict(straight=3), dict(turn=30, radius=7.5), dict(turn=-30, radius=7.5)],
         terrain=[dict(type='steps', start=1, count=4, rise=0.08, run=0.5),
                  dict(type='block', start=3, length=0.3, height=0.5, width=1.0)])
]

CORNER_STAGES = [
    dict(name='straight',           width=3.0, walls=1.5, length=10),
    dict(name='gentle_left',        width=3.0, walls=1.5, path=[dict(straight=3), dict(turn=30, radius=2)]),
    dict(name='gentle_right',       width=3.0, walls=1.5, path=[dict(straight=3), dict(turn=-30, radius=2)]),
    dict(name='obstacle',           width=3.0, walls=1.5, length=10.0, terrain=[dict(type='block', start=4, length=0.3, height=0.5, width=1.0)]),
    dict(name='sharp_left',         width=3.0, walls=1.5, path=[dict(straight=3), dict(turn=90, radius=2)]),
    dict(name='sharp_right',        width=3.0, walls=1.5, path=[dict(straight=3), dict(turn=-90, radius=2)]),
    dict(name='s_curve_stair_block',width=3.0, walls=1.5, length=10.0, path=[dict(straight=3), dict(turn=90, radius=2), dict(straight=1), dict(turn=-90, radius=2)],
        terrain=[dict(type='block', start=3, length=0.3, height=0.5, width=1.0)])
]

ENVIRONMENT_SETS = {
    'default' : DEFAULT_STAGES,
    'straight' : STRAIGHT,
    'david': DAVID_STAGES,
    'nick': NICK_STAGES,
    'corner': CORNER_STAGES,
    'teammate_2': None,  # TODO: replace None with this teammate's stage list.
}
