"""Contract tests for grid coordinates, stage selection and transition timing."""
import copy
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]/'src/inspire_sweep_baseline/scripts'
sys.path.insert(0,str(SCRIPTS.parent/"inspire_sweep_baseline/mdp/common"))
from grid_sequence_plan import DEFAULT_TRANSITION, SwitchClock, cell_xy, goal_xy, load_plan, training_grid_bounds


@pytest.fixture
def scenario():
    return json.loads((SCRIPTS/'configs/grid_sequence.json').read_text())


def load(tmp_path, scenario, **options):
    path=tmp_path/'scenario.json'
    path.write_text(json.dumps(scenario))
    return load_plan(path,**options)


def test_axes_and_dynamic_direction(tmp_path,scenario):
    plan=load(tmp_path,scenario)
    assert cell_xy(plan['grid'],[0,0])==pytest.approx([-.062,-.3392])
    assert cell_xy(plan['grid'],[1,4])==pytest.approx([.062,.3392])
    assert goal_xy({'direction_vector':[0,1],'distance_m':.09},[.07,.02])==pytest.approx([.07,.11])


def test_arbitrary_target_order_repeated_target_and_five_stages(tmp_path,scenario):
    scenario['stages']=[{'target':'back','goal_cell':[0,2]},
                        {'target':'front','goal_xy':[.08,-.1]},
                        {'target':'back','direction':'right','distance_m':.1},
                        {'target':'middle','direction':[0,1],'distance_m':.1},
                        {'target':'front','direction':'right','distance_m':.1}]
    plan=load(tmp_path,scenario)
    assert plan['objects'][0]['id']=='back'
    assert [s['slot'] for s in plan['stages']]==[0,1,0,2,1]
    assert plan['stages'][2]['preview_start_xy']==pytest.approx([-.062,0.])
    short=load(tmp_path,scenario,count=2,timeout=4.)
    assert len(short['stages'])==2 and short['transition']['timeout_s']==4.


@pytest.mark.parametrize('change',[
    lambda s:s['stages'].extend(copy.deepcopy(s['stages'])),
    lambda s:s['objects'][0].update(cell=[3,0]),
    lambda s:s['stages'][0].update(target='missing'),
    lambda s:s['stages'][0].update(direction=[0,0]),
    lambda s:s['stages'][0].update(goal_xy=[0.,0.]),
    lambda s:s['stages'][1].update(distance_m=float('nan')),
    lambda s:s['transition'].update(timeout_s=0),
    lambda s:s['objects'][1].update(id='front'),
    lambda s:s['objects'][0].update(scale=[1.,.9]),
])
def test_rejects_ambiguous_or_invalid_scenarios(tmp_path,scenario,change):
    change(scenario)
    with pytest.raises(ValueError):load(tmp_path,scenario)


def test_goal_entry_latches_and_radius_boundary_is_strict():
    clock=SwitchClock(.02,DEFAULT_TRANSITION)
    assert clock.update(.03,.1,.5) is None and clock.entry_step is None
    clock.update(.029,.1,.5)
    for _ in range(49):assert clock.update(.1,.1,.5) is None
    assert clock.update(.1,.1,.5)=='goal_entry_delay'


def test_rest_resets_and_timeout_is_configurable():
    clock=SwitchClock(.02,dict(DEFAULT_TRANSITION,stationary_s=.06,timeout_s=.2))
    for _ in range(2):assert clock.update(.04,.02,.25) is None
    assert clock.update(.04,.021,.25) is None and clock.still_steps==0
    for _ in range(2):assert clock.update(.04,.02,.25) is None
    assert clock.update(.04,.02,.25)=='stationary'
    clock=SwitchClock(.02,dict(DEFAULT_TRANSITION,timeout_s=.1))
    for _ in range(4):assert clock.update(.1,.1,.5) is None
    assert clock.update(.1,.1,.5)=='timeout'


def test_stationary_requires_continuous_strict_five_cm_and_rest():
    clock=SwitchClock(.02,DEFAULT_TRANSITION)
    for _ in range(151):assert clock.update(.10,0.,0.) is None
    assert clock.still_steps==0
    assert clock.update(.05,0.,0.) is None and clock.still_steps==0
    for _ in range(149):assert clock.update(.04999,0.,0.) is None
    assert clock.update(.05001,0.,0.) is None and clock.still_steps==0
    for _ in range(149):assert clock.update(.04999,.02,.25) is None
    assert clock.update(.04999,.02,.25)=='stationary'


def test_default_grid_fits_v5_cooked_cylinder_workspace(tmp_path,scenario):
    plan=load(tmp_path,scenario)
    bounds=[[[-.036,-.036,0.],[.036,.036,.09]] for _ in plan['objects']]
    result=training_grid_bounds(plan,bounds)
    assert result['lower']==pytest.approx([-.124,-.424])
    assert result['upper']==pytest.approx([.124,.424])
    assert [plan['grid']['x_min'],plan['grid']['y_min']]==pytest.approx(result['lower'])
    assert [plan['grid']['x_max'],plan['grid']['y_max']]==pytest.approx(result['upper'])
    assert (plan['grid']['x_max']-plan['grid']['x_min'])/plan['grid']['rows']==pytest.approx(.124)
    assert (plan['grid']['y_max']-plan['grid']['y_min'])/plan['grid']['columns']==pytest.approx(.1696)


def test_rejects_grid_inside_shelf_but_outside_training_workspace(tmp_path,scenario):
    plan=load(tmp_path,scenario)
    plan['grid'].update(x_min=-.18,x_max=.18)
    bounds=[[[-.036,-.036,0.],[.036,.036,.09]] for _ in plan['objects']]
    with pytest.raises(ValueError,match='training root workspace'):
        training_grid_bounds(plan,bounds)


def test_default_matches_requested_five_by_two_layout(tmp_path,scenario):
    plan=load(tmp_path,scenario)
    assert len(plan['objects'])==5
    assert [(o['id'],o['cell']) for o in plan['objects']]==[
        ('front',[1,3]),('middle',[1,2]),('back',[0,1]),('back_left',[0,0]),('back_right',[0,4])]
    expected=[([.062,.1696],[.062,.3146]),([.062,0.],[.062,-.145]),([-.062,-.1696],[-.062,-.0246])]
    for stage,(start,end) in zip(plan['stages'],expected):
        assert stage['preview_start_xy']==pytest.approx(start)
        assert stage['preview_goal_xy']==pytest.approx(end)
        import math
        assert .05<=math.dist(start,end)<=.15
    assert plan['warnings']==[]
