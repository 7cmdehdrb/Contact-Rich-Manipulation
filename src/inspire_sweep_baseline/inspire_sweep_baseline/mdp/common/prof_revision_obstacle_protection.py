"""Child-only all-contact loads and one-shot visible-OBB displacement costs."""
import math
import torch
import warp as wp
from isaaclab.utils.math import quat_apply, quat_apply_inverse


@wp.kernel(enable_backward=False)
def _load_points(force: wp.array(dtype=float), normals: wp.array(dtype=wp.vec3),
                 count: wp.array2d(dtype=wp.int64), start: wp.array2d(dtype=wp.int64),
                 friction: wp.array(dtype=wp.vec3), fcount: wp.array2d(dtype=wp.int64),
                 fstart: wp.array2d(dtype=wp.int64), all_normal: wp.array(dtype=wp.vec3),
                 loads: wp.array2d(dtype=float), static_load: wp.array2d(dtype=float),
                 valid: wp.array2d(dtype=wp.bool), slot: int):
    row = wp.tid()
    normal_sum, magnitude = wp.vec3(0.), float(0.)
    ok = bool(True)
    for pair in range(count.shape[1]):
        c, s = int(count[row, pair]), int(start[row, pair])
        good = c >= 0 and (c == 0 or (s >= 0 and s+c <= force.shape[0]))
        ok = ok and good
        if good:
            for j in range(int(s), int(s+c)):
                f = force[j]*normals[j]
                normal_sum += f
                magnitude += wp.length(f)
        fc, fs = int(fcount[row, pair]), int(fstart[row, pair])
        friction_good = fc >= 0 and (fc == 0 or (fs >= 0 and fs+fc <= friction.shape[0]))
        ok = ok and friction_good
        if friction_good:
            for j in range(fs, fs+fc):
                magnitude += wp.length(friction[j])
    residual = wp.length(all_normal[row]-normal_sum)
    magnitude += residual
    ok = ok and wp.isfinite(magnitude)
    static_load[row, slot] = residual
    loads[row, slot] = magnitude if ok else float(0.)
    valid[row, slot] = ok


def displacement_potential(distance, free=.01, scale=.01):
    return ((distance-free).clamp_min(0.)/scale).square()


def displacement_potential_increment(maximum, previous, free=.01, scale=.01, max_cost=None,
                                     linear_after_m=None):
    if max_cost is None:
        # Preserve v1's original accounting exactly.
        return (displacement_potential(maximum, free, scale)
                - displacement_potential(previous, free, scale)).sum(-1)
    # Bound before squaring to avoid overflow and inf-inf. An invalid tracked
    # position exhausts the budget once rather than producing a nonfinite reward.
    limit = free + scale*math.sqrt(max_cost)
    def total(distance):
        bounded = torch.nan_to_num(distance, nan=limit, posinf=limit, neginf=limit).clamp(0., limit)
        squared = displacement_potential(bounded, free, scale).sum(-1).clamp_max(max_cost)
        if linear_after_m is None:
            return squared
        # Pull-v4: continue along the tangent of the aggregate squared distance.
        # Transform both endpoints before differencing so substeps telescope.
        k = linear_after_m / scale
        return torch.where(squared <= k*k, squared, 2*k*squared.sqrt() - k*k)
    return (total(maximum)-total(previous)).clamp(0., max_cost)


class ObstacleProtection:
    def __init__(self, env):
        self.env = env
        n, device = env.num_envs, env.device
        self.local = torch.zeros(n, 16, 3, device=device)
        self.initial = torch.zeros_like(self.local)
        self.live = torch.zeros_like(self.local)
        self.sources = torch.zeros(n, 16, dtype=torch.long, device=device)
        self.valid = torch.zeros(n, 16, dtype=torch.bool, device=device)
        self.maximum = torch.zeros(n, 16, device=device)
        self.previous = torch.zeros_like(self.maximum)
        self.displacement_increment = torch.zeros(n, device=device)
        self.contact_rate = torch.zeros(n, device=device)
        self.loads = torch.zeros(n, 16, device=device)
        self.excess = torch.zeros_like(self.loads)
        self.static_normal = torch.zeros_like(self.loads)
        self.sensor_valid = torch.ones(n, device=device, dtype=torch.bool)
        self.point_valid = torch.ones(n, 16, device=device, dtype=torch.bool)
        objects = env.scene['object_collection']
        mass = objects.reshape_view_to_data(objects.root_physx_view.get_masses()).squeeze(-1)
        self.rest = mass[:, 1:].to(device)*sum(v*v for v in env.cfg.sim.gravity)**.5
        self.views = [env.scene[f'obstacle_load_{i}'].contact_physx_view for i in range(16)]
        self.samples = 0
        self._warp_outputs = None

    def reset(self, ids):
        env = self.env
        data = env.scene['object_collection'].data
        source = env._obb_sources[ids].clamp_min(0)
        self.sources[ids] = source
        self.valid[ids] = (env._obb_valid[ids] & (env._obb_sources[ids] > 0)
                           & env._active_object_mask[ids].gather(1, source))
        pos = data.object_link_pos_w[ids].gather(1, source[..., None].expand(-1, -1, 3))
        quat = data.object_link_quat_w[ids].gather(1, source[..., None].expand(-1, -1, 4))
        self.initial[ids] = env._obb_obstacle_pos_w[ids]
        self.local[ids] = quat_apply_inverse(quat, self.initial[ids]-pos)
        self.live[ids] = self.initial[ids]
        self.maximum[ids] = self.previous[ids] = 0.
        self.displacement_increment[ids] = self.contact_rate[ids] = 0.
        self.loads[ids] = self.excess[ids] = 0.
        self.sensor_valid[ids] = True

    def begin(self):
        self.samples = 0
        self.contact_rate.zero_()
        self.sensor_valid.fill_(True)
        self.previous.copy_(self.maximum)

    def capture(self):
        env, data = self.env, self.env.scene['object_collection'].data
        src = self.sources
        pos = data.object_link_pos_w.gather(1, src[..., None].expand(-1, -1, 3))
        quat = data.object_link_quat_w.gather(1, src[..., None].expand(-1, -1, 4))
        self.live.copy_(pos+quat_apply(quat, self.local))
        delta = (self.live-self.initial).norm(dim=-1)
        self.maximum.copy_(torch.where(self.valid, torch.maximum(self.maximum, delta), 0.))
        # Cost study: the persistent outputs keep their storage, so their Warp
        # views are made once; the stream and integer casts are made once per
        # capture instead of per view. Same kernels, inputs and order.
        if self._warp_outputs is None:
            self._warp_outputs = (wp.from_torch(self.loads), wp.from_torch(self.static_normal),
                                  wp.from_torch(self.point_valid))
        loads, static_load, point_valid = self._warp_outputs
        dt, device, count_envs = env.physics_dt, str(env.device), env.num_envs
        stream = wp.stream_from_torch(torch.cuda.current_stream(env.device))
        for i, view in enumerate(self.views):
            scalar, points, normals, _, count, start = view.get_contact_data(dt=dt)
            friction, anchors, fcount, fstart = view.get_friction_data(dt=dt)
            # Friction anchors and normal points are not paired by this API.
            # Sum their magnitudes: a conservative no-cancellation load bound.
            all_normal = view.get_net_contact_forces(dt=dt).reshape(count_envs, 3)
            count, fcount = count.long(), fcount.long()
            # GPU point filters do not support this shelf's triangle mesh.
            # Its residual normal resultant is included, explicitly lower fidelity.
            wp.launch(_load_points, dim=count_envs, inputs=[
                wp.from_torch(scalar.flatten()), wp.from_torch(normals, dtype=wp.vec3),
                wp.from_torch(count), wp.from_torch(start.long()),
                wp.from_torch(friction, dtype=wp.vec3), wp.from_torch(fcount),
                wp.from_torch(fstart.long()), wp.from_torch(all_normal, dtype=wp.vec3),
                loads, static_load, point_valid, i], device=device, stream=stream)
            self.sensor_valid &= ((count.sum() < len(scalar))
                                   & (fcount.sum() < len(friction)))
        self.sensor_valid &= self.point_valid.all(-1)
        active = env._active_object_mask[:, 1:]
        self.loads.mul_(active)
        self.excess.copy_((self.loads-self.rest-env.cfg.obstacle_free_force_n).clamp_min(0.))
        cost = .5*torch.expm1(2*self.excess.clamp_max(.5*math.log(201.)))
        self.samples += 1
        # Invalid sensor data is conservative rather than silently free.
        rate = torch.where(self.sensor_valid, cost.sum(-1).clamp_max(100.), 100.)
        self.contact_rate.add_((rate-self.contact_rate)/self.samples)
        if not getattr(env.cfg, 'fast_drl_cost', False) or self.samples == env.cfg.decimation:
            # Read only after the last substep (reward, metrics); earlier
            # substeps' values were overwritten before any read.
            self.displacement_increment.copy_(displacement_potential_increment(
                self.maximum, self.previous, env.cfg.obstacle_free_displacement_m,
                env.cfg.obstacle_displacement_scale_m,
                getattr(env.cfg, 'obstacle_displacement_max_cost', None),
                linear_after_m=getattr(env.cfg, 'obstacle_displacement_linear_after_m', None)))

    def metrics(self):
        return {'ObstacleProtection/contact_load_peak_n': self.loads.max(),
                'ObstacleProtection/excess_load_peak_n': self.excess.max(),
                'ObstacleProtection/contact_cap_fraction': (self.contact_rate >= 99.99).float().mean(),
                'ObstacleProtection/invalid_fraction': (~self.sensor_valid).float().mean(),
                'ObstacleProtection/visible_max_displacement_m': self.maximum.max(),
                'ObstacleProtection/displacement_increment_mean': self.displacement_increment.mean()}
