"""Child-only frontal observer for all seventeen physical fixed-pool bodies."""
import threading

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


# Variant K (cost study): the per-thread local arrays (polygon, box, cuts,
# owners, lows, highs: 67,708 B per row) live in preallocated device buffers
# reused across calls. The arithmetic is unchanged; only the storage moves.
# CUDA reserves local memory for every resident thread of the GPU, so large
# local arrays cost VRAM independent of the batch size. Both observers (width
# and After-Final volume priority) get the same replacement.
_SCRATCH_DECLARATIONS = (
    ('double polygon[17][4][2], box[17][7];',
     'double (*polygon)[4][2] = (double (*)[4][2])&wp::index(scratch_polygon, row, 0);\n'
     'double (*box)[7] = (double (*)[7])&wp::index(scratch_box, row, 0);'),
    ('double cuts[2346];', 'double *cuts = &wp::index(scratch_cuts, row, 0);'),
    ('int owners[2345],np=0; double lows[2345],highs[2345];',
     'int *owners = &wp::index(scratch_owners, row, 0); int np=0;\n'
     'double *lows = &wp::index(scratch_lows, row, 0), *highs = &wp::index(scratch_highs, row, 0);'),
)


def _with_scratch(code):
    for old, new in _SCRATCH_DECLARATIONS:
        if code.count(old) != 1:
            raise RuntimeError(f'Observer declaration not found once: {old}')
        code = code.replace(old, new)
    return code


_GOAL_SPAWN_OBSERVER_SCRATCH_CODE = _with_scratch(_GOAL_SPAWN_OBSERVER_CODE)
_GOAL_SPAWN_VOLUME_OBSERVER_SCRATCH_CODE = _with_scratch(_GOAL_SPAWN_VOLUME_OBSERVER_CODE)
_SCRATCH_WIDTHS = (('polygon', 17*4*2, wp.float64), ('box', 17*7, wp.float64), ('cuts', 2346, wp.float64),
                   ('owners', 2345, wp.int32), ('lows', 2345, wp.float64), ('highs', 2345, wp.float64))


@wp.func_native(_GOAL_SPAWN_OBSERVER_SCRATCH_CODE)
def _observe_goal_spawn_scene(task: int, boxes: wp.array3d(dtype=float), active: wp.array2d(dtype=bool),
                             min_width: float, min_ratio: float, target: wp.array2d(dtype=float),
                             obstacles: wp.array3d(dtype=float), valid: wp.array2d(dtype=bool),
                             sources: wp.array2d(dtype=wp.int64), status: wp.array(dtype=int),
                             scratch_polygon: wp.array2d(dtype=wp.float64), scratch_box: wp.array2d(dtype=wp.float64),
                             scratch_cuts: wp.array2d(dtype=wp.float64), scratch_owners: wp.array2d(dtype=wp.int32),
                             scratch_lows: wp.array2d(dtype=wp.float64), scratch_highs: wp.array2d(dtype=wp.float64)):
    ...


@wp.func_native(_GOAL_SPAWN_VOLUME_OBSERVER_SCRATCH_CODE)
def _observe_goal_spawn_volume_scene(task: int, boxes: wp.array3d(dtype=float), active: wp.array2d(dtype=bool),
                                    min_width: float, min_ratio: float, target: wp.array2d(dtype=float),
                                    obstacles: wp.array3d(dtype=float), valid: wp.array2d(dtype=bool),
                                    sources: wp.array2d(dtype=wp.int64), status: wp.array(dtype=int),
                                    scratch_polygon: wp.array2d(dtype=wp.float64),
                                    scratch_box: wp.array2d(dtype=wp.float64),
                                    scratch_cuts: wp.array2d(dtype=wp.float64),
                                    scratch_owners: wp.array2d(dtype=wp.int32),
                                    scratch_lows: wp.array2d(dtype=wp.float64),
                                    scratch_highs: wp.array2d(dtype=wp.float64)):
    ...


@wp.kernel(enable_backward=False, module='unique')
def _observe_goal_spawn(boxes: wp.array3d(dtype=float), active: wp.array2d(dtype=bool),
                        min_width: float, min_ratio: float, target: wp.array2d(dtype=float),
                        obstacles: wp.array3d(dtype=float), valid: wp.array2d(dtype=bool),
                        sources: wp.array2d(dtype=wp.int64), status: wp.array(dtype=int),
                        scratch_polygon: wp.array2d(dtype=wp.float64), scratch_box: wp.array2d(dtype=wp.float64),
                        scratch_cuts: wp.array2d(dtype=wp.float64), scratch_owners: wp.array2d(dtype=wp.int32),
                        scratch_lows: wp.array2d(dtype=wp.float64), scratch_highs: wp.array2d(dtype=wp.float64)):
    _observe_goal_spawn_scene(wp.tid(), boxes, active, min_width, min_ratio,
                             target, obstacles, valid, sources, status,
                             scratch_polygon, scratch_box, scratch_cuts, scratch_owners, scratch_lows, scratch_highs)


_observe_goal_spawn.module.options['fuse_fp'] = False
_scratch = {}
# Held from taking the buffers to recording their release event, so a call
# from another host thread cannot take them in between (host side only).
_scratch_lock = threading.Lock()


class _Scratch:
    """One device's grow-only scratch rows and the GPU event of their last use."""
    __slots__ = ('rows', 'arrays', 'event')

    def __init__(self, rows, arrays):
        self.rows, self.arrays, self.event = rows, arrays, None


def _scratch_buffers(n, device, stream):
    """Scratch rows for a launch of n rows on the torch CUDA stream ``stream``.

    One buffer set per device is shared by every caller in the process. A
    launch may reuse it only after the previous launch has finished on the GPU,
    so the caller's stream waits (GPU side, no host synchronization) on the
    event recorded after the previous launch, whichever stream that was. On the
    same stream the wait adds no ordering beyond the stream's own.
    ``_scratch_release`` records that event and must follow each launch.
    """
    key = str(device)
    held = _scratch.get(key)
    if held is None or held.rows < n:
        rows = max(n, held.rows if held is not None else 0)
        arrays = [wp.empty((rows, width), dtype=dtype, device=key) for _, width, dtype in _SCRATCH_WIDTHS]
        # Allocation may be stream-ordered on Warp's stream; finish it before
        # the launch on the caller's (torch) stream. This device-wide
        # synchronization also lets every earlier launch that used the old
        # buffers finish before they are released below.
        wp.synchronize_device(key)
        held = _scratch[key] = _Scratch(rows, arrays)
    elif held.event is not None:
        stream.wait_event(held.event)
    return held


def _scratch_release(held, stream):
    """Mark the end of a launch on ``stream`` that used ``held``."""
    if held.event is None:
        held.event = torch.cuda.Event()
    held.event.record(stream)


def scratch_bytes():
    """Bytes held by the scratch buffers per device (cost study bookkeeping)."""
    return {key: sum(a.capacity for a in held.arrays) for key, held in _scratch.items()}


@wp.kernel(enable_backward=False, module='unique')
def _observe_goal_spawn_volume(boxes: wp.array3d(dtype=float), active: wp.array2d(dtype=bool),
                               min_width: float, min_ratio: float, target: wp.array2d(dtype=float),
                               obstacles: wp.array3d(dtype=float), valid: wp.array2d(dtype=bool),
                               sources: wp.array2d(dtype=wp.int64), status: wp.array(dtype=int),
                               scratch_polygon: wp.array2d(dtype=wp.float64),
                               scratch_box: wp.array2d(dtype=wp.float64),
                               scratch_cuts: wp.array2d(dtype=wp.float64),
                               scratch_owners: wp.array2d(dtype=wp.int32),
                               scratch_lows: wp.array2d(dtype=wp.float64),
                               scratch_highs: wp.array2d(dtype=wp.float64)):
    _observe_goal_spawn_volume_scene(wp.tid(), boxes, active, min_width, min_ratio,
                                    target, obstacles, valid, sources, status,
                                    scratch_polygon, scratch_box, scratch_cuts, scratch_owners, scratch_lows,
                                    scratch_highs)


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
    if n == 0:
        return target, obstacles, valid, sources, status
    args = [wp.from_torch(boxes.contiguous()), wp.from_torch(active.contiguous()), minimum_width, minimum_ratio,
            wp.from_torch(target), wp.from_torch(obstacles), wp.from_torch(valid),
            wp.from_torch(sources), wp.from_torch(status)]
    kernel = _observe_goal_spawn_volume if overflow_by_volume else _observe_goal_spawn
    if not boxes.is_cuda:
        scratch = [wp.empty((n, width), dtype=dtype, device='cpu') for _, width, dtype in _SCRATCH_WIDTHS]
        wp.launch(kernel, dim=n, inputs=args + scratch, device=str(device))
        return target, obstacles, valid, sources, status
    torch_stream = torch.cuda.current_stream(device)
    stream = wp.stream_from_torch(torch_stream)
    with _scratch_lock:
        held = _scratch_buffers(n, device, torch_stream)
        wp.launch(kernel, dim=n, inputs=args + held.arrays, device=str(device), stream=stream)
        _scratch_release(held, torch_stream)
    return target, obstacles, valid, sources, status


def observe_goal_spawn_volume_batch(boxes, active, minimum_width=.02, minimum_ratio=.20):
    """Keep the sixteen largest visible-fragment OBB volumes on overflow.

    Target selection/visibility, physical bodies and status codes are preserved.
    Equal-volume candidates do not replace an existing tie. Status 2 records truncation
    and is accepted by the hard snapshot, without retrying or aborting reset.
    """
    return observe_goal_spawn_batch(boxes, active, minimum_width, minimum_ratio,
                                   overflow_by_volume=True)


def observe_retryable_volume_batch(boxes, active, minimum_width=.02, minimum_ratio=.20):
    """Route capacity failures through the same per-row retry as occlusion."""
    target, obstacles, valid, sources, status = observe_goal_spawn_volume_batch(
        boxes, active, minimum_width, minimum_ratio)
    # 2 is valid volume truncation. Never publish a partial source buffer (3).
    return target, obstacles, valid, sources, torch.where(status == 3, 1, status)
