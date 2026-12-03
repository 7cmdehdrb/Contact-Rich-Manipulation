"""Batch native reset planning without advancing or writing live physics state."""
import time
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul


_POSTURE = ('_initial_pose_selected_quat_base', '_initial_pose_hand_targets',
            '_initial_pose_hand_drive', '_initial_pose_rpy', '_hand_spawn_outside')


def _snapshot_posture(env, ids):
    values = {k: getattr(env, k)[ids].clone() for k in _POSTURE}
    values['reservation'] = {k: v[ids].clone() for k, v in env._hand_spawn_reservation.items()}
    return values


def _write_posture(env, ids, values):
    for k in _POSTURE:
        getattr(env, k)[ids] = values[k]
    for k, value in values['reservation'].items():
        env._hand_spawn_reservation[k][ids] = value


class SceneQueue:
    """One native, unconsumed future scene per environment, with its hand pose."""

    def __init__(self, env):
        self.valid = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.values = None
        self.posture = None
        self.metrics = {}
        self.signature = None
        self.counts = dict(planned=0, hits=0, misses=0, batches=0)

    def store(self, env, ids, values):
        posture = _snapshot_posture(env, ids)
        if self.values is None:
            self.values = tuple(v.new_empty(env.num_envs, *v.shape[1:]) for v in values)
            self.posture = {k: v.new_empty(env.num_envs, *v.shape[1:])
                            for k, v in posture.items() if k != 'reservation'}
            self.posture['reservation'] = {k: v.new_empty(env.num_envs, *v.shape[1:])
                                           for k, v in posture['reservation'].items()}
        for destination, value in zip(self.values, values):
            destination[ids] = value
        for k in _POSTURE:
            self.posture[k][ids] = posture[k]
        for k, value in posture['reservation'].items():
            self.posture['reservation'][k][ids] = value
        for k, value in env._initial_pose_metrics.items():
            if k not in self.metrics:
                self.metrics[k] = torch.zeros(env.num_envs, device=env.device)
            self.metrics[k][ids] = value
        self.valid[ids] = True


def _signature(env):
    return (env._revision_bounds_t._version, repr(env.cfg.events.object_spawn.params))


@torch.no_grad()
def prime_scene_queue(env):
    """Called at rollout boundaries; native geometry/IK checks remain intact."""
    if not getattr(env.cfg, 'prefetch_reset_scenes', False) or not hasattr(env, '_hand_spawn_reservation'):
        return
    if not env.cfg.events.object_spawn.params['ik_params'].get('coupled_hand_spawn', False):
        return
    queue = getattr(env, '_reset_scene_queue', None)
    if queue is None:
        queue = env._reset_scene_queue = SceneQueue(env)
    signature = _signature(env)
    if queue.signature != signature:
        queue.valid.zero_()
        queue.signature = signature
    ids = (~queue.valid).nonzero().flatten()
    if not len(ids):
        return
    start = time.perf_counter()
    saved_posture = _snapshot_posture(env, ids)
    metrics = env._initial_pose_metrics
    layout = env._fast_layout
    diagnostics = {k: v.clone() if torch.is_tensor(v) else v
                   for k, v in vars(layout).items() if k.startswith('last_')}
    try:
        # Same inputs as fast_reset_scene: default shelf/base/EEF, not live pose.
        robot, shelf = env.scene['robot'], env.scene['shelf']
        shelf_state = shelf.data.default_root_state[ids].clone()
        root = robot.data.default_root_state[ids].clone()
        shelf_state[:, :3] += env.scene.env_origins[ids]
        root[:, :3] += env.scene.env_origins[ids]
        shelf_pos, shelf_quat = shelf_state[:, :3], shelf_state[:, 3:7]
        base_pos = root[:, :3]+quat_apply(root[:, 3:7], env._fast_base_offset[0][ids])
        base_quat = quat_mul(root[:, 3:7], env._fast_base_offset[1][ids])
        default_pos, default_quat = (v[ids] for v in env._fast_default_eef)
        local = quat_apply_inverse(shelf_quat, base_pos+quat_apply(base_quat, default_pos)-shelf_pos)
        p = env.cfg.events.object_spawn.params
        local[:, 2] += p['ik_params']['height_offset']
        commands = {k: p[k] for k in ('spawn_radius', 'edge_clearance', 'excluded_x_half_angle',
                                      'min_goal_distance', 'max_goal_distance')}
        from .prof_revision_initial_pose import _sample_hand_aware_scene
        values = _sample_hand_aware_scene(env, ids, local, base_pos, base_quat,
            shelf_pos, shelf_quat, default_quat, p['ik_params'], commands)
        queue.store(env, ids, values)
        queue.counts['planned'] += len(ids)
        queue.counts['batches'] += 1
    except RuntimeError as error:
        # Optional precomputation may decline a bounded geometric search. The
        # actual reset still has its native certified-scene recovery path.
        if 'Hand-aware obstacle packing budget exhausted' not in str(error):
            raise
        queue.valid[ids] = False
        env._scene_queue_stats = {'Prefetch/planning_failures': 1,
                                  'Prefetch/planning_wall_s': time.perf_counter()-start}
        return
    finally:
        # Only queues/RNG/certification caches may change during planning.
        _write_posture(env, ids, saved_posture)
        env._initial_pose_metrics = metrics
        for k, v in diagnostics.items():
            setattr(layout, k, v)
    env._scene_queue_stats = {'Prefetch/scenes_planned': len(ids),
                              'Prefetch/planning_wall_s': time.perf_counter()-start}


def take_prefetched_scene(env, ids, native, *inputs):
    queue = getattr(env, '_reset_scene_queue', None)
    if queue is None or queue.values is None:
        values = native(env, ids, *inputs)
        env._initial_pose_metrics['Reset/scene_prefetch_hit_fraction'] = 0.
        return values
    if queue.signature != _signature(env):
        queue.valid.zero_()
    ready = queue.valid[ids]
    if not bool(ready.any()):
        queue.counts['misses'] += len(ids)
        values = native(env, ids, *inputs)
        env._initial_pose_metrics['Reset/scene_prefetch_hit_fraction'] = 0.
        return values
    result = tuple(v[ids].clone() for v in queue.values)
    missing = (~ready).nonzero().flatten()
    if len(missing):
        args = tuple(v[missing] if torch.is_tensor(v) else v for v in inputs)
        fresh = native(env, ids[missing], *args)
        for destination, value in zip(result, fresh):
            destination[missing] = value
    else:
        for name in ('last_fallback_count', 'last_refined_attempts', 'last_retries'):
            setattr(env._fast_layout, name, 0)
    selected = ids[ready]
    queue.counts['hits'] += len(selected)
    queue.counts['misses'] += len(missing)
    posture = {k: queue.posture[k][selected] for k in _POSTURE}
    posture['reservation'] = {k: v[selected] for k, v in queue.posture['reservation'].items()}
    _write_posture(env, selected, posture)
    if not len(missing):
        env._initial_pose_metrics = {k: v[selected].mean() for k, v in queue.metrics.items()}
    env._initial_pose_metrics['Reset/scene_prefetch_hit_fraction'] = ready.float().mean()
    queue.valid[ids] = False
    return result
