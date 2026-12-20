"""Playback-only controls must preserve task physics while avoiding scene replay."""
import ast
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def recorder(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('_two_view_recorder', scripts / 'record_two_views.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config():
    return NS(scene=NS(object_collection=NS(rigid_objects={
        'mass_cylinder': NS(spawn=NS(kind_override='cylinder', scale_range=(.9, 1.5))),
        'obstacle_0': NS(spawn=NS(kind_override='mug'))})),
        reset_recovery_enabled=True, prefetch_reset_scenes=True,
        rewards={'weight': 100}, events={'clearance': .02})


def test_omitted_seed_gets_new_seed_and_explicit_seed_is_preserved(recorder, monkeypatch):
    seeds = iter((137, 271))
    monkeypatch.setattr(recorder.secrets, 'randbelow', lambda limit: next(seeds))
    args = recorder.build_parser().parse_args(['--checkpoint', 'model.pt'])
    assert args.seed is None
    assert [recorder.resolve_seed(args.seed) for _ in range(2)] == [137, 271]
    assert recorder.resolve_seed(42) == 42
    assert recorder.resolve_seed(0) == 0


def test_fresh_recording_disables_replay_only_on_playback_config(recorder):
    original = config()
    cfg = copy.deepcopy(original)
    changes = recorder.configure_recording(cfg, 'native')
    assert changes == {'reset_recovery_enabled': False, 'prefetch_reset_scenes': False}
    assert not cfg.reset_recovery_enabled and not cfg.prefetch_reset_scenes
    assert original == config()
    assert cfg.scene == original.scene
    assert cfg.rewards == original.rewards and cfg.events == original.events


@pytest.mark.parametrize('kind', ['cylinder', 'cube', 'mug', 'bottle', '003_cracker_box',
                                 '004_sugar_box', '005_tomato_soup_can', '002_master_chef_can', 'random'])
def test_target_selection_preserves_scale_obstacles_and_native_cache_opt_in(recorder, kind):
    cfg = config()
    changes = recorder.configure_recording(cfg, kind, reuse_reset_cache=True)
    target = cfg.scene.object_collection.rigid_objects['mass_cylinder'].spawn
    assert target.kind_override == (None if kind == 'random' else kind)
    assert changes == {'target_kind_override': target.kind_override}
    assert target.scale_range == (.9, 1.5)
    assert cfg.scene.object_collection.rigid_objects['obstacle_0'].spawn.kind_override == 'mug'
    assert cfg.reset_recovery_enabled and cfg.prefetch_reset_scenes


def test_unsupported_spawner_fails_instead_of_silently_ignoring_target(recorder):
    with pytest.raises(ValueError, match='requires a Revision/Prof-Final'):
        recorder.configure_recording(NS(scene=NS()), 'mug')
    assert recorder.configure_recording(NS(scene=NS()), 'native') == {}


@pytest.mark.parametrize('kind', ['tumbler_easy', 'tumbler_medium', 'oval_bottle_easy', 'oval_bottle_medium'])
def test_v4_recording(recorder, kind):
    cfg = config()
    target = cfg.scene.object_collection.rigid_objects['mass_cylinder'].spawn
    target.func = NS(__name__='spawn_v1_objects')
    with pytest.raises(ValueError, match='Final-Final-v4'):
        recorder.configure_recording(cfg, kind)
    target.func = NS(__name__='spawn_v4_objects')
    recorder.configure_recording(cfg, kind)
    assert target.kind_override == kind


def test_v5_recording_uses_only_the_twelve_allowed_shapes(recorder):
    cfg = config()
    spawn = cfg.scene.object_collection.rigid_objects['mass_cylinder'].spawn
    spawn.func = NS(__name__='spawn_v5_objects')
    for name in recorder.V4_OBJECT_KINDS:
        if name in ('tumbler', 'oval_bottle'):
            with pytest.raises(ValueError, match='Hard'):
                recorder.configure_recording(cfg, name)
        else:
            recorder.configure_recording(cfg, name)
            assert spawn.kind_override == name


@pytest.mark.parametrize('kind', ['tumbler', 'oval_bottle'])
def test_extra_shapes_require_object_variant(recorder, kind):
    cfg = config()
    args = recorder.build_parser().parse_args(['--checkpoint', 'model.pt', '--target-kind', kind])
    with pytest.raises(ValueError, match='Final-Final-v1-Object'):
        recorder.configure_recording(cfg, args.target_kind)
    target = cfg.scene.object_collection.rigid_objects['mass_cylinder'].spawn
    assert target.kind_override == 'cylinder'
    target.func = NS(__name__='spawn_v1_objects')
    recorder.configure_recording(cfg, args.target_kind)
    assert target.kind_override == kind
    assert cfg.scene.object_collection.rigid_objects['obstacle_0'].spawn.kind_override == 'mug'


def test_camera_pair_preserves_existing_intrinsics_and_poses(recorder):
    scripts = Path(recorder.__file__).parent
    def dictionaries(path):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.walk(tree)
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in ('views', 'focal_lengths')}
    before = dictionaries(scripts / 'record_three_views.py')
    after = dictionaries(scripts / 'record_two_views.py')
    for field in ('views', 'focal_lengths'):
        before[field].pop('rear_eye_level')
        assert after[field] == before[field]
    assert set(after['views']) == {'high_angle', 'inside_top_down'}


def test_shape_names_match_the_actual_spawner(recorder):
    path = Path(recorder.__file__).parents[1] / 'inspire_sweep_baseline/assets/revision_spawners.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    roster = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'REVISION_OBJECT_KINDS' for t in n.targets))
    assert recorder.TARGET_KINDS == roster
    extra = next(ast.literal_eval(n.value.right) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'V1_OBJECT_KINDS' for t in n.targets))
    assert recorder.V1_OBJECT_KINDS == roster + extra
