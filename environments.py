"""Team track definitions. Each set is a list of curriculum stages, easiest first.
Fill the two TODO entries with stage dictionaries like those in DAVID_STAGES.
"""

DAVID_STAGES = [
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

ENVIRONMENT_SETS = {
    'david': DAVID_STAGES,
    'teammate_1': None,  # TODO: replace None with this teammate's stage list.
    'teammate_2': None,  # TODO: replace None with this teammate's stage list.
}
