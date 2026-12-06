"""Goal-conditioned shelf spawning with bounded, best-effort OBB packing.

Shelf-local +X points towards the robot (6 o'clock) and its front edge is
X=.20 m. No simulator queries or per-scene Python search are needed here.
"""
import math

import torch

from .bbox_scene_layout import axes, footprint_from_bounds, separated
from .prof_revision_layout import ProfRevisionShortLayout


def hand_domain_mask(hand_xy, start_xy, goal_xy, half_angle=math.pi / 12, margin=0.):
    """Pull permits the whole safe shelf; other directions use the rear half-plane.

    Inputs broadcast, with the final axis XY. Shelf containment, actual hand
    geometry and IK feasibility remain the hand sampler's responsibility.
    """
    movement = goal_xy - start_xy
    length = movement.norm(dim=-1)
    pull = movement[..., 0] >= math.cos(half_angle) * length - 1e-8
    projection = ((hand_xy - start_xy) * movement).sum(-1)
    return (length > 1e-8) & (pull | (projection <= -margin * length + 1e-8))


def aligned_hand_domain_mask(hand_xy, start_xy, goal_xy, max_angle_deg=45., max_lateral_m=.10):
    """V4 rear approach cone/strip; retain the parent's +/-15 degree Pull exemption.

    Broadcast XY inputs as in hand_domain_mask. This adds only approach
    geometry; existing distance, full-hand containment and collision checks stay.
    """
    if (not math.isfinite(max_angle_deg) or not 0 < max_angle_deg <= 90
            or not math.isfinite(max_lateral_m) or max_lateral_m <= 0):
        raise ValueError('Invalid hand approach angle or lateral limit')
    delta = goal_xy-start_xy
    length = delta.norm(dim=-1)
    unit = delta/length.clamp_min(1e-12)[..., None]
    offset = hand_xy-start_xy
    rear = -(offset*unit).sum(-1)
    radius = offset.norm(dim=-1)
    lateral = (offset[..., 0]*unit[..., 1]-offset[..., 1]*unit[..., 0]).abs()
    pull = delta[..., 0] >= math.cos(math.pi/12)*length-1e-8
    aligned = ((rear >= math.cos(math.radians(max_angle_deg))*radius-1e-8)
               & (lateral <= max_lateral_m+1e-8))
    return (length > 1e-8) & (pull | aligned)


def projected_region_clearance(centers, half, yaw, a, b, front=.20, padding=None):
    """SAT clearance between OBBs and E(a,b), extended parallel to +X to front.

    ``centers`` is [B,...,2], ``a,b`` are [B,2]. Padding [B,2] expands the
    polygon by an axis-aligned footprint, e.g. the real upright target. This
    tests the whole obstacle footprint, including cases where its centre and
    corners lie outside a thin forbidden segment. Positive clearance is a
    conservative Euclidean lower bound; zero permits boundary touching.
    """
    extra = centers.ndim - 2
    shape = (len(a),) + (1,) * extra
    # Exterior H->S reaches the front plane before entering the shelf. Clip
    # that outside segment before extending towards +X; interior is unchanged.
    old_a, old_b = a, b
    delta_x = b[:, 0]-a[:, 0]
    t = (front-a[:, 0])/torch.where(delta_x.abs() > 1e-12, delta_x, 1.)
    crossing = a+t[:, None]*(b-a)
    crossing[:, 0] = front
    a = torch.where((old_a[:, 0] > front)[:, None], crossing, old_a)
    b = torch.where((old_b[:, 0] > front)[:, None], crossing, old_b)
    projected_a, projected_b = a.clone(), b.clone()
    projected_a[:, 0] = front
    projected_b[:, 0] = front
    vertices = torch.stack((a, b, projected_b, projected_a), 1)
    edge = b - a
    normal = torch.stack((-edge[:, 1], edge[:, 0]), -1)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    normal = normal.reshape(*shape, 1, 2).expand(*centers.shape[:-1], 1, 2)
    fixed = centers.new_tensor([[1., 0.], [0., 1.]])
    fixed = fixed.expand(*centers.shape[:-1], 2, 2)
    basis = axes(yaw)
    directions = torch.cat((basis, fixed, normal), -2)
    projection = torch.einsum('bvi,b...ai->b...av', vertices, directions)
    low, high = projection.amin(-1), projection.amax(-1)
    if padding is not None:
        expansion = (directions.abs() * padding.reshape(*shape, 1, 2)).sum(-1)
        low, high = low - expansion, high + expansion
    radius = (torch.einsum('b...ai,b...ji->b...aj', directions, basis).abs()
              * half[..., None, :]).sum(-1)
    middle = (centers[..., None, :] * directions).sum(-1)
    gap = torch.maximum(low - middle - radius, middle - radius - high)
    valid_axis = directions.square().sum(-1) > .5
    return torch.where(valid_axis, gap, -torch.inf).amax(-1)


class GoalConditionedSpawnLayout(ProfRevisionShortLayout):
    """Keep the parent's commands/physical pool, replacing only spawn geometry.

    Each requested body gets a fixed candidate budget. A failed large body
    does not stop smaller bodies; no object is shrunk and no clearance is
    relaxed to attain the request. ``complete`` means the bounded search has
    completed, while ``last_actual`` reports how many objects fitted.
    """
    obstacle_capacity = 16

    def __init__(self, bounds, spawn_z, clearance=.01, cell_size=.005, epsilon=1e-6,
                 *, workspace_inset=.02, spawn_extra_inset=0., candidates=64,
                 shelf_half_extents=(.2, .5), boundary_clearance=None):
        super().__init__(bounds, spawn_z, clearance, cell_size, epsilon,
                         workspace_inset=workspace_inset,
                         spawn_extra_inset=spawn_extra_inset)
        if type(candidates) is not int or candidates < 1:
            raise ValueError('Obstacle candidates must be a positive integer')
        self.clearance = clearance
        self.candidates = candidates
        self.shelf_half_extents = tuple(shelf_half_extents)
        self.boundary_clearance = clearance if boundary_clearance is None else boundary_clearance

    def workspace_bounds(self, ids, edge_clearance=.02):
        bounds = self.bounds[ids, 0]
        low = torch.stack((bounds[:, 0, 1], -bounds[:, 1, 0]), -1)
        high = torch.stack((bounds[:, 1, 1], -bounds[:, 0, 0]), -1)
        shelf = bounds.new_tensor(self.shelf_half_extents)
        return (-shelf+edge_clearance+self.workspace_inset-low,
                shelf-edge_clearance-self.workspace_inset-high)

    @torch.no_grad()
    def sample(self, ids, generator, *, plan=None, return_complete=False, **command_params):
        n, device = len(ids), self.bounds.device
        bounds = self.bounds[ids]
        if plan is None:
            target, goal = self.sample_commands(ids, generator, **command_params)
            requested = torch.randint(0, 17, (n,), device=device, generator=generator)
            selected = torch.rand((n, 16), device=device, generator=generator).argsort(-1) + 1
            draws = torch.rand((n, 16, 4), device=device, generator=generator)
        else:
            target, goal, requested, selected, draws = plan
            if tuple(value.shape for value in plan) != ((n, 2), (n, 2), (n,), (n, 16), (n, 16, 4)):
                raise ValueError('Goal-conditioned plan requires sixteen pool slots')
            if bool(((requested < 0) | (requested > 16)).any()):
                raise ValueError('Requested obstacle count must be in [0,16]')
        self.last_retries = self.last_fallback_count = self.last_refined_attempts = 0
        self.last_refined_rows = torch.zeros(n, device=device, dtype=torch.bool)
        self.last_refined_cell_size = self.cell_size

        if bounds.is_cuda and bounds.dtype == torch.float32 and getattr(self, 'fused_packing', True):
            from .prof_final_spawn_layout_gpu import pack_goal_spawn
            candidate = torch.rand((n, 16, self.candidates, 3), device=device,
                                   dtype=bounds.dtype, generator=generator)
            candidate_filter = getattr(self, '_candidate_filter', None)
            if candidate_filter is not None:
                candidate, draws = candidate_filter(ids, target, goal, requested, selected,
                                                    draws, candidate, sorted_slots=False)
            local, yaw, active, actual = pack_goal_spawn(bounds, self.spawn_z, ids,
                target, goal, requested, selected, draws, candidate, self.hand_reservation, self.clearance,
                shelf_half_extents=self.shelf_half_extents, boundary_clearance=self.boundary_clearance)
            self.last_requested, self.last_actual = requested, actual
            self.last_shortfall = actual < requested
            result = local, yaw, active, goal - target, requested
            if return_complete:
                return (*result, torch.ones(n, device=device, dtype=torch.bool))
            return result

        row = torch.arange(n, device=device)
        chosen = bounds[row[:, None], selected]
        sizes = chosen[:, :, 1, :2] - chosen[:, :, 0, :2]
        eligible = torch.arange(16, device=device)[None] < requested[:, None]
        order = torch.where(eligible, sizes.prod(-1), -1.).argsort(dim=-1, descending=True, stable=True)
        selected = selected.gather(1, order)
        chosen = bounds[row[:, None], selected]
        half = (chosen[:, :, 1, :2] - chosen[:, :, 0, :2]) / 2

        candidate = torch.rand((n, 16, self.candidates, 3), device=device,
                               dtype=bounds.dtype, generator=generator)
        candidate[:, :, 0] = draws.gather(1, order[..., None].expand(-1, -1, 4))[..., :3]
        candidate_filter = getattr(self, '_candidate_filter', None)
        if candidate_filter is not None:
            candidate, _ = candidate_filter(ids, target, goal, requested, selected,
                                             draws, candidate, sorted_slots=True)
        candidate_xy = candidate[..., :2] * bounds.new_tensor([.4, 1.]) - bounds.new_tensor([.2, .5])
        candidate_yaw = candidate[..., 2] * (2 * math.pi) - math.pi
        candidate_half = half[:, :, None].expand(-1, -1, self.candidates, -1)
        aabb = torch.matmul(axes(candidate_yaw).abs().transpose(-1, -2),
                            candidate_half[..., None]).squeeze(-1)
        valid = ((candidate_xy.abs() + aabb + self.boundary_clearance)
                 <= bounds.new_tensor(self.shelf_half_extents)).all(-1)

        target_yaw = bounds.new_full((n,), -math.pi / 2)
        target_half, target_offset = footprint_from_bounds(bounds[:, 0], target_yaw)
        # The fixed -pi/2 target yaw turns its footprint into an XY AABB.
        target_extent = target_half.flip(-1)
        start_center, goal_center = target + target_offset, goal + target_offset
        valid &= projected_region_clearance(candidate_xy, candidate_half, candidate_yaw,
                                            start_center, goal_center,
                                            padding=target_extent) >= self.clearance
        reservation = self.hand_reservation
        if reservation is not None:
            valid &= projected_region_clearance(candidate_xy, candidate_half, candidate_yaw,
                                                reservation['eef'], start_center) >= self.clearance
            for low, high, enabled in self._reserved_boxes(reservation, n, device):
                box_center = (low + high) / 2
                box_half = (high - low) / 2
                clear = separated(candidate_xy, candidate_half, candidate_yaw,
                                  box_center[:, None, None], box_half[:, None, None],
                                  candidate_yaw.new_zeros(n, 1, 1), self.clearance)
                valid &= clear | ~enabled[:, None, None]

        centers = bounds.new_zeros(n, 16, 2)
        angles = bounds.new_zeros(n, 16)
        enabled = torch.zeros((n, 16), device=device, dtype=torch.bool)
        for slot in range(16):
            legal = valid[:, slot]
            if slot:
                pair_clear = separated(candidate_xy[:, slot, :, None],
                    candidate_half[:, slot, :, None], candidate_yaw[:, slot, :, None],
                    centers[:, None, :slot], half[:, None, :slot], angles[:, None, :slot],
                    self.clearance)
                legal = legal & (pair_clear | ~enabled[:, None, :slot]).all(-1)
            take = legal.to(torch.int8).argmax(-1)
            enabled[:, slot] = legal.any(-1) & (requested > slot)
            centers[:, slot] = candidate_xy[row, slot, take]
            angles[:, slot] = candidate_yaw[row, slot, take]

        local = bounds.new_zeros(n, 17, 3)
        local[..., 2] = 50. + 2. * torch.arange(17, device=device)
        local[:, 0, :2], local[:, 0, 2] = target, self.spawn_z[ids, 0]
        yaw = bounds.new_zeros(n, 17)
        yaw[:, 0] = -math.pi / 2
        active = torch.zeros((n, 17), device=device, dtype=torch.bool)
        active[:, 0] = True
        _, offsets = footprint_from_bounds(chosen, angles)
        position = torch.cat((centers - offsets, self.spawn_z[ids[:, None], selected, None]), -1)
        local[row[:, None], selected] = torch.where(enabled[..., None], position,
                                                   local[row[:, None], selected])
        yaw[row[:, None], selected] = torch.where(enabled, angles, 0.)
        active[row[:, None], selected] = enabled
        self.last_requested = requested
        self.last_actual = enabled.sum(-1)
        self.last_shortfall = self.last_actual < requested
        result = local, yaw, active, goal - target, requested
        if return_complete:
            return (*result, torch.ones(n, device=device, dtype=torch.bool))
        return result

    @staticmethod
    def _reserved_boxes(reservation, n, device):
        """Only real initial FK volumes supplement the two projected polygons."""
        if 'hand_center' in reservation and 'hand_half' in reservation:
            center, half = reservation['hand_center'], reservation['hand_half']
            yield center - half, center + half, torch.ones(n, device=device, dtype=torch.bool)
        if 'robot_low' in reservation:
            for index in range(reservation['robot_low'].shape[1]):
                yield (reservation['robot_low'][:, index], reservation['robot_high'][:, index],
                       reservation['robot_enabled'][:, index])


def swept_segment_projection_clearance(centers, half, yaw, a, b, width, front=.20):
    """Full-OBB SAT against a width segment's sweep, clipped then extended +X.

    The segment is perpendicular to a->b and translates without rotating.
    Clipping the swept rectangle before extending it also handles exterior H.
    Candidate OBBs keep their real footprints; no point-centre approximation.
    """
    direction = b-a
    length = direction.norm(dim=-1, keepdim=True)
    direction = torch.where(length>1e-12, direction/length.clamp_min(1e-12),
                            direction.new_tensor([1., 0.]))
    normal = torch.stack((-direction[:, 1], direction[:, 0]), -1)
    offset = normal*(width/2)
    vertices = torch.stack((a-offset, b-offset, b+offset, a+offset), 1)
    following = vertices.roll(-1, 1)
    inside = vertices[..., 0] <= front
    crossing = inside != inside.roll(-1, 1)
    dx = following[..., 0]-vertices[..., 0]
    ratio = (front-vertices[..., 0])/torch.where(dx.abs()>1e-12, dx, 1.)
    intersections = vertices+ratio[..., None]*(following-vertices)
    intersections[..., 0] = front
    clipped = torch.cat((vertices, intersections), 1)
    enabled = torch.cat((inside, crossing), 1)
    extended = clipped.clone()
    extended[..., 0] = front
    polygon = torch.cat((clipped, extended), 1)
    enabled = enabled.repeat(1, 2)
    extra = centers.ndim-2
    shape = (len(a),)+(1,)*extra
    basis = axes(yaw)
    fixed = centers.new_tensor([[1., 0.], [0., 1.]])
    sweep_axes = torch.stack((direction, normal), 1).reshape(*shape, 2, 2)
    directions = torch.cat((basis, fixed.expand(*centers.shape[:-1], 2, 2),
                            sweep_axes.expand(*centers.shape[:-1], 2, 2)), -2)
    projection = torch.einsum('bvi,b...ai->b...av', polygon, directions)
    mask = enabled.reshape(*shape, 1, 16)
    low = torch.where(mask, projection, torch.inf).amin(-1)
    high = torch.where(mask, projection, -torch.inf).amax(-1)
    radius = (torch.einsum('b...ai,b...ji->b...aj', directions, basis).abs()
              * half[..., None, :]).sum(-1)
    middle = (centers[..., None, :]*directions).sum(-1)
    gap = torch.maximum(low-middle-radius, middle-radius-high)
    valid_axis = directions.square().sum(-1)>.5
    return torch.where(valid_axis, gap, -torch.inf).amax(-1)


class SegmentSweptSpawnLayout(GoalConditionedSpawnLayout):
    """V2 adds swept-segment constraints to the unchanged V1 packing checks."""

    def __init__(self, *args, hand_segment_width_m=.10, target_segment_width_m=.08,
                 spawn_front_relaxation_m=0., **kwargs):
        super().__init__(*args, **kwargs)
        widths = (hand_segment_width_m, target_segment_width_m)
        if any(not math.isfinite(v) or v<=0 for v in widths):
            raise ValueError('Swept-segment widths must be finite and positive')
        self.hand_segment_width_m, self.target_segment_width_m = widths
        if (not math.isfinite(spawn_front_relaxation_m)
                or not 0 <= spawn_front_relaxation_m <= self.spawn_extra_inset):
            raise ValueError('Front relaxation must be finite and within the extra start inset')
        self.spawn_front_relaxation_m = spawn_front_relaxation_m

    def spawn_bounds(self, ids, edge_clearance=.02):
        """Relax only the initial target's +X edge; keep the goal workspace."""
        lower, upper = super().spawn_bounds(ids, edge_clearance)
        if self.spawn_front_relaxation_m:
            upper = upper.clone()
            upper[:, 0] += self.spawn_front_relaxation_m
        return lower, upper

    @torch.no_grad()
    def _candidate_filter(self, ids, target, goal, requested, selected, draws, candidate, *, sorted_slots):
        bounds = self.bounds[ids]
        chosen = bounds[torch.arange(len(ids), device=ids.device)[:, None], selected]
        if sorted_slots:
            order = None
        else:
            size = chosen[:, :, 1, :2]-chosen[:, :, 0, :2]
            eligible = torch.arange(16, device=ids.device)[None]<requested[:, None]
            order = torch.where(eligible, size.prod(-1), -1.).argsort(dim=-1, descending=True, stable=True)
            chosen = chosen.gather(1, order[..., None, None].expand(-1, -1, 2, 3))
            candidate = candidate.clone()
            candidate[:, :, 0] = draws.gather(1, order[..., None].expand(-1, -1, 4))[..., :3]
        half = (chosen[:, :, 1, :2]-chosen[:, :, 0, :2])/2
        _, offset = footprint_from_bounds(bounds[:, 0], bounds.new_full((len(ids),), -math.pi/2))
        start, end = target+offset, goal+offset
        valid = torch.empty(candidate.shape[:-1], device=ids.device, dtype=torch.bool)
        # Bound intermediate SAT memory without reducing the candidate budget.
        for begin in range(0, len(ids), 64):
            rows = slice(begin, begin+64)
            value = candidate[rows]
            xy = value[..., :2]*value.new_tensor([.4, 1.])-value.new_tensor([.2, .5])
            yaw = value[..., 2]*(2*math.pi)-math.pi
            footprint = half[rows, :, None].expand_as(xy)
            clear = swept_segment_projection_clearance(xy, footprint, yaw, start[rows], end[rows],
                                                       self.target_segment_width_m)>=self.clearance
            if self.hand_reservation is not None:
                clear &= swept_segment_projection_clearance(xy, footprint, yaw,
                    self.hand_reservation['eef'][rows], start[rows],
                    self.hand_segment_width_m)>=self.clearance
            valid[rows] = clear
        filtered = torch.where(valid[..., None], candidate, -100.)
        if sorted_slots:
            return filtered, draws
        filtered_draws = draws.clone()
        filtered_draws[..., :3].scatter_(1, order[..., None].expand(-1, -1, 3), filtered[:, :, 0])
        return filtered, filtered_draws
