"""Child-only frontal observer for all seventeen physical fixed-pool bodies."""
import torch
import warp as wp

from .prof_revision_obb_gpu import _HARD_OBSERVER_CODE


# 17 quads contribute 68 vertices and at most C(68,2) edge intersections.
# Keep the existing Hard observer and its 11-source contract unchanged.
_GOAL_SPAWN_OBSERVER_CODE = (_HARD_OBSERVER_CODE
    .replace('[11][4][2]', '[17][4][2]').replace('box[11][7]', 'box[17][7]')
    .replace('source[11]', 'source[17]').replace('n >= 11', 'n >= 17')
    .replace('[990]', '[2346]').replace('[989]', '[2345]')
    .replace('fmin(', 'wp::min(').replace('fmax(', 'wp::max('))

# Keep legacy observers byte-for-byte unchanged. Only After-Final opts into
# retaining the largest observed 3D OBBs, rather than the widest projections.
_GOAL_SPAWN_VOLUME_OBSERVER_CODE = (_GOAL_SPAWN_OBSERVER_CODE
    .replace('int index=obstacle_count;',
             'double volume=result[3]*result[4]*result[5]; int index=obstacle_count;')
    .replace('if(width<=widths[index])', 'if(volume<=widths[index])')
    .replace('widths[index]=width;', 'widths[index]=volume;'))


@wp.func_native(_GOAL_SPAWN_OBSERVER_CODE)
def _observe_goal_spawn_scene(task: int, boxes: wp.array3d(dtype=float), active: wp.array2d(dtype=bool),
                             min_width: float, min_ratio: float, target: wp.array2d(dtype=float),
                             obstacles: wp.array3d(dtype=float), valid: wp.array2d(dtype=bool),
                             sources: wp.array2d(dtype=wp.int64), status: wp.array(dtype=int)):
    ...


@wp.func_native(_GOAL_SPAWN_VOLUME_OBSERVER_CODE)
def _observe_goal_spawn_volume_scene(task: int, boxes: wp.array3d(dtype=float), active: wp.array2d(dtype=bool),
                                    min_width: float, min_ratio: float, target: wp.array2d(dtype=float),
                                    obstacles: wp.array3d(dtype=float), valid: wp.array2d(dtype=bool),
                                    sources: wp.array2d(dtype=wp.int64), status: wp.array(dtype=int)):
    ...


@wp.kernel(enable_backward=False, module='unique')
def _observe_goal_spawn(boxes: wp.array3d(dtype=float), active: wp.array2d(dtype=bool),
                        min_width: float, min_ratio: float, target: wp.array2d(dtype=float),
                        obstacles: wp.array3d(dtype=float), valid: wp.array2d(dtype=bool),
                        sources: wp.array2d(dtype=wp.int64), status: wp.array(dtype=int)):
    _observe_goal_spawn_scene(wp.tid(), boxes, active, min_width, min_ratio,
                             target, obstacles, valid, sources, status)


_observe_goal_spawn.module.options['fuse_fp'] = False


@wp.kernel(enable_backward=False, module='unique')
def _observe_goal_spawn_volume(boxes: wp.array3d(dtype=float), active: wp.array2d(dtype=bool),
                               min_width: float, min_ratio: float, target: wp.array2d(dtype=float),
                               obstacles: wp.array3d(dtype=float), valid: wp.array2d(dtype=bool),
                               sources: wp.array2d(dtype=wp.int64), status: wp.array(dtype=int)):
    _observe_goal_spawn_volume_scene(wp.tid(), boxes, active, min_width, min_ratio,
                                    target, obstacles, valid, sources, status)


_observe_goal_spawn_volume.module.options['fuse_fp'] = False


def observe_goal_spawn_batch(boxes, active, minimum_width=.02, minimum_ratio=.20, *, overflow_by_volume=False):
    """The parent's sixteen-fragment policy with a seventeen-source roster.

    By default overflow retains the widest sixteen fragments, preserving the
    parent policy. After-Final opts into volume priority. Physical bodies are
    never retired; status codes and output shapes match the parent observer.
    """
    if boxes.shape[1:] != (17, 7) or active.shape != boxes.shape[:2]:
        raise ValueError('Expected boxes[B,17,7] and active[B,17]')
    wp.init()
    n, device = len(boxes), boxes.device
    target = boxes.new_zeros(n, 7)
    obstacles = boxes.new_zeros(n, 16, 7)
    valid = torch.zeros((n, 16), device=device, dtype=torch.bool)
    sources = torch.full((n, 16), -1, device=device, dtype=torch.long)
    status = torch.zeros(n, device=device, dtype=torch.int32)
    args = [wp.from_torch(boxes.contiguous()), wp.from_torch(active.contiguous()), minimum_width, minimum_ratio,
            wp.from_torch(target), wp.from_torch(obstacles), wp.from_torch(valid),
            wp.from_torch(sources), wp.from_torch(status)]
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if boxes.is_cuda else None
    kernel = _observe_goal_spawn_volume if overflow_by_volume else _observe_goal_spawn
    wp.launch(kernel, dim=n, inputs=args, device=str(device), stream=stream)
    return target, obstacles, valid, sources, status


def observe_goal_spawn_volume_batch(boxes, active, minimum_width=.02, minimum_ratio=.20):
    """Keep the sixteen largest visible-fragment OBB volumes on overflow.

    Target selection/visibility, physical bodies and status codes are preserved.
    Equal-volume candidates do not replace an existing tie. Status 2 records truncation
    and is accepted by the hard snapshot, without retrying or aborting reset.
    """
    return observe_goal_spawn_batch(boxes, active, minimum_width, minimum_ratio,
                                   overflow_by_volume=True)
