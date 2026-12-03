"""Batched reset collision FK, using the same USD frames and wxyz math."""
import torch
import warp as wp


@wp.func
def _multiply(a: wp.vec4, b: wp.vec4):
    return wp.vec4(a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3],
                   a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
                   a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1],
                   a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0])


@wp.func
def _rotate(q: wp.vec4, p: wp.vec3):
    xyz = wp.vec3(q[1], q[2], q[3])
    cross = 2.0*wp.cross(xyz, p)
    return p + q[0]*cross + wp.cross(xyz, cross)


@wp.kernel(enable_backward=False)
def _tree_fk(joints: wp.array2d(dtype=float), base_pos: wp.array(dtype=wp.vec3),
             base_quat: wp.array(dtype=wp.vec4), parents: wp.array(dtype=int),
             p0: wp.array(dtype=wp.vec3), q0: wp.array(dtype=wp.vec4),
             p1: wp.array(dtype=wp.vec3), q1_inverse: wp.array(dtype=wp.vec4),
             axes: wp.array(dtype=int), columns: wp.array(dtype=int),
             positions: wp.array2d(dtype=wp.vec3), rotations: wp.array2d(dtype=wp.vec4)):
    row = wp.tid()
    positions[row, 0] = base_pos[row]
    rotations[row, 0] = base_quat[row]
    for i in range(parents.shape[0]):
        parent = parents[i]
        parent_q = rotations[row, parent]
        p = positions[row, parent] + _rotate(parent_q, p0[i])
        q = _multiply(parent_q, q0[i])
        if axes[i] >= 0:
            half = joints[row, columns[i]]/2.0
            motion = wp.vec4(wp.cos(half), 0., 0., 0.)
            motion[axes[i]+1] = wp.sin(half)
            q = _multiply(q, motion)
        q = _multiply(q, q1_inverse[i])
        p = p - _rotate(q, p1[i])
        positions[row, i+1] = p
        rotations[row, i+1] = q


@wp.kernel(enable_backward=False)
def _project_boxes(positions: wp.array2d(dtype=wp.vec3), rotations: wp.array2d(dtype=wp.vec4),
                   links: wp.array(dtype=wp.int64), centers: wp.array(dtype=wp.vec3),
                   half: wp.array(dtype=wp.vec3), low: wp.array2d(dtype=wp.vec3),
                   high: wp.array2d(dtype=wp.vec3)):
    row, box = wp.tid()
    link = links[box]
    q = rotations[row, link]
    center = positions[row, link] + _rotate(q, centers[box])
    extent = wp.vec3(0.)
    for axis in range(3):
        direction = wp.vec3(0.)
        direction[axis] = half[box][axis]
        rotated = _rotate(q, direction)
        extent += wp.vec3(wp.abs(rotated[0]), wp.abs(rotated[1]), wp.abs(rotated[2]))
    low[row, box] = center-extent
    high[row, box] = center+extent


_tree_fk.module.options['fuse_fp'] = False
_project_boxes.module.options['fuse_fp'] = False


class CollisionFK:
    """Immutable USD tree buffers; variable-size batches require no rebuild."""

    def __init__(self, frames, device):
        wp.init()
        self.device = str(device)
        self.parents = torch.tensor([f[0] for f in frames], dtype=torch.int32, device=device)
        self.p0, self.q0, self.p1, self.q1_inverse = [
            torch.stack([f[k] for f in frames]).contiguous() for k in range(1, 5)]
        self.q1_inverse = self.q1_inverse.clone()
        self.q1_inverse[:, 1:] *= -1
        self.axes = torch.tensor([-1 if f[5] is None else f[5] for f in frames],
                                 dtype=torch.int32, device=device)
        self.columns = torch.tensor([-1 if f[6] is None else f[6] for f in frames],
                                    dtype=torch.int32, device=device)
        self.arguments = [wp.from_torch(self.parents), wp.from_torch(self.p0, dtype=wp.vec3),
            wp.from_torch(self.q0, dtype=wp.vec4), wp.from_torch(self.p1, dtype=wp.vec3),
            wp.from_torch(self.q1_inverse, dtype=wp.vec4), wp.from_torch(self.axes),
            wp.from_torch(self.columns)]

    def forward(self, joints, base_pos, base_quat):
        n = len(joints)
        positions = joints.new_empty(n, len(self.parents)+1, 3)
        rotations = joints.new_empty(n, len(self.parents)+1, 4)
        stream = wp.stream_from_torch(torch.cuda.current_stream(joints.device)) if joints.is_cuda else None
        if n:
            wp.launch(_tree_fk, dim=n, inputs=[wp.from_torch(joints.contiguous()),
                wp.from_torch(base_pos.contiguous(), dtype=wp.vec3),
                wp.from_torch(base_quat.contiguous(), dtype=wp.vec4), *self.arguments,
                wp.from_torch(positions, dtype=wp.vec3), wp.from_torch(rotations, dtype=wp.vec4)],
                device=self.device, stream=stream)
        return positions, rotations

    def boxes(self, joints, base_pos, base_quat, links, centers, half):
        positions, rotations = self.forward(joints, base_pos, base_quat)
        low = joints.new_empty(len(joints), len(links), 3)
        high = torch.empty_like(low)
        stream = wp.stream_from_torch(torch.cuda.current_stream(joints.device)) if joints.is_cuda else None
        if len(joints):
            wp.launch(_project_boxes, dim=(len(joints), len(links)), inputs=[
                wp.from_torch(positions, dtype=wp.vec3), wp.from_torch(rotations, dtype=wp.vec4),
                wp.from_torch(links), wp.from_torch(centers, dtype=wp.vec3),
                wp.from_torch(half, dtype=wp.vec3), wp.from_torch(low, dtype=wp.vec3),
                wp.from_torch(high, dtype=wp.vec3)], device=self.device, stream=stream)
        return low, high
