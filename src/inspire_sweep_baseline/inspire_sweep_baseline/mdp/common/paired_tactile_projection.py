"""Same paired pad/hull classification, without large point-by-facet tensors."""
import torch
import warp as wp
from isaaclab.utils.math import quat_apply_inverse


@wp.kernel(enable_backward=False)
def _classify(local: wp.array2d(dtype=wp.vec3), eligible: wp.array2d(dtype=wp.bool),
              scores: wp.array2d(dtype=float), channels: wp.array(dtype=wp.int64), hull: wp.array2d(dtype=wp.vec4),
              selected: wp.array(dtype=wp.int64), valid: wp.array(dtype=wp.bool),
              uncertain: wp.array(dtype=wp.bool)):
    i = wp.tid()
    best = float(wp.inf)
    channel = int(0)
    found = bool(False)
    near = bool(False)
    for region in range(channels.shape[0]):
        k = channels[region]
        point = local[i, region]
        inside = eligible[i, region]
        if inside:
            upper, lower = float(wp.inf), -float(wp.inf)
            vertical = -float(wp.inf)
            for j in range(hull.shape[1]):
                h = hull[region, j]
                c = point[0]*h[0]+point[1]*h[1]+h[3]
                if h[2] > 1.e-8:
                    upper = wp.min(upper, -c/h[2])
                elif h[2] < -1.e-8:
                    lower = wp.max(lower, -c/h[2])
                else:
                    vertical = wp.max(vertical, c)
                    inside = inside and c <= 0.0005
            front, back = wp.abs(point[2]-upper), wp.abs(point[2]-lower)
            surface = wp.min(front, back)
            # A marginal constraint cannot change a rejected region when
            # another necessary constraint rejects it by a safe margin.
            possible = vertical <= 0.0006 and upper >= lower-0.0001 and surface <= 0.0016
            if possible:
                near = near or wp.abs(vertical-0.0005) <= 0.0001
                near = near or wp.abs(upper-lower) <= 0.0001
                near = near or wp.abs(surface-0.0015) <= 0.0001
                near = near or wp.abs(front-back) <= 0.0001
            if inside and upper >= lower and wp.min(front, back) <= 0.0015:
                score = scores[i, region]
                if score < best:
                    best = score
                    channel = int(k)
                    if back < front:
                        channel += 17
                    found = True
    selected[i] = wp.int64(channel)
    valid[i] = found
    uncertain[i] = near


_classify.module.options['fuse_fp'] = False


class ChunkGraph:
    """Replay the reference Torch operations at their original 256-point shape."""

    def __init__(self, regions, num_envs):
        device = regions.channels.device
        self.tf32 = torch.backends.cuda.matmul.allow_tf32
        self.output = torch.zeros(num_envs, 34, device=device)
        self.inputs = (torch.zeros(256, 3, device=device), torch.zeros(256, 3, device=device),
            torch.zeros(256, 3, device=device), torch.zeros(256, dtype=torch.long, device=device),
            torch.zeros(num_envs, 17, 3, device=device), torch.zeros(num_envs, 17, 4, device=device))
        self.inputs[-1][..., 0] = 1.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        self.graph = torch.cuda.CUDAGraph()
        # The mapper's accelerated member is still None during construction.
        # Capture precisely its reference operations, including index_add.
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                regions._accumulate_chunk(self.output, *self.inputs)
            stream.synchronize()
            with torch.cuda.graph(self.graph, stream=stream):
                regions._accumulate_chunk(self.output, *self.inputs)
        torch.cuda.current_stream(device).wait_stream(stream)

    def matches(self, output, inputs):
        return (torch.backends.cuda.matmul.allow_tf32 == self.tf32
            and output.shape == self.output.shape and output.dtype == self.output.dtype
            and all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(inputs, self.inputs)))

    def accumulate(self, output, inputs):
        # Preserve the existing accumulator, so addition order is unchanged.
        self.output.copy_(output)
        for target, value in zip(self.inputs, inputs):
            target.copy_(value)
        self.graph.replay()
        output.copy_(self.output)


class PairedProjection:
    def __init__(self, regions, num_envs=None):
        wp.init()
        self.device = str(regions.channels.device)
        # Compile during scene initialization, never on the first live contact
        # inside a collection interval (including a fresh user cache).
        wp.load_module(module=_classify.module, device=self.device)
        self.regions = regions
        self.static = [wp.from_torch(regions.channels), wp.from_torch(regions.hull, dtype=wp.vec4)]
        self.chunk_graph = ChunkGraph(regions, num_envs) if (
            self.device.startswith('cuda') and num_envs is not None and num_envs >= 256) else None

    def accumulate(self, output, points, forces, normals, ids, positions, rotations):
        if not len(points):
            return
        inputs = (points, forces, normals, ids, positions, rotations)
        if self.chunk_graph is not None and len(points) == 256 and self.chunk_graph.matches(output, inputs):
            self.chunk_graph.accumulate(output, inputs)
            return True
        # Keep the exact Torch batch shapes for TF32 footprint and quaternion
        # decisions. A small subset can select a different GEMM precision path.
        r = self.regions
        q = rotations[ids][:, r.channels]
        local = quat_apply_inverse(q, points[:, None]-positions[ids][:, r.channels])
        normal = quat_apply_inverse(q, normals[:, None].expand_as(local))
        xy = local[..., :2]
        footprint = (torch.einsum('mpi,pei->mpe', xy, r.footprint[..., :2])+r.footprint[..., 2] <= .0005).all(-1)
        eligible = footprint & (normal[..., 2].abs() >= .2)
        scores = ((xy-r.center)/r.radius).square().sum(-1)
        selected = torch.empty(len(points), device=points.device, dtype=torch.long)
        valid = torch.empty(len(points), device=points.device, dtype=torch.bool)
        uncertain = torch.empty_like(valid)
        stream = wp.stream_from_torch(torch.cuda.current_stream(points.device)) if points.is_cuda else None
        wp.launch(_classify, dim=len(points), inputs=[wp.from_torch(local.contiguous(), dtype=wp.vec3),
            wp.from_torch(eligible), wp.from_torch(scores), *self.static,
            wp.from_torch(selected), wp.from_torch(valid), wp.from_torch(uncertain)], device=self.device, stream=stream)
        # Torch/CUBLAS and Warp need not round geometric boundary tests alike.
        # Preserve the original classifier for any numerically sensitive chunk.
        if bool(uncertain.any()):
            return False
        # Preserve PyTorch's magnitude calculation and chunked index-add order.
        output.flatten().index_add_(0, ids*34+selected, torch.where(valid, forces.norm(dim=-1), 0.))
        return True
