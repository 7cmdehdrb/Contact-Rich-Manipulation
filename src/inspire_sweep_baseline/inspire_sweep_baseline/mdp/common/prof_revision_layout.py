"""Hard Revision: uncapped, shape-safe goals and randomized box placement."""
import math
import torch
from .wrench_refactor_layout import CircleResetLayout
import warp as wp
from types import SimpleNamespace


def sample_wide_goals(target, lower, upper, minimum, angle_draw, distance_draw, maximum=None,
                      *, return_valid=False, pull_half_angle_deg=None):
    """Uniform feasible angle and ray distance, without rejecting start points.

    Split the circle at its (at most eight) rectangle intersections. Duplicate
    endpoints give zero-length intervals, including tangencies and corners.
    """
    tau = 2 * math.pi
    edges = torch.cat(((lower-target)/minimum, (upper-target)/minimum), -1)
    x, y = edges[:, (0, 2)], edges[:, (1, 3)]
    ax, ay = x.clamp(-1, 1).acos(), y.clamp(-1, 1).asin()
    angles = torch.cat((ax, tau-ax, ay.remainder(tau), (math.pi-ay).remainder(tau)), -1)
    exists = torch.cat((x.abs() <= 1, x.abs() <= 1, y.abs() <= 1, y.abs() <= 1), -1)
    angles = torch.where(exists, angles, 0.)
    if pull_half_angle_deg is not None:
        half = math.radians(pull_half_angle_deg)
        if not 0 < half < math.pi / 2:
            raise ValueError('Pull half angle must be between 0 and 90 degrees')
        angles = torch.cat((angles, target.new_tensor([half, tau-half]).expand(len(target), 2)), -1)
    cuts = torch.cat((target.new_zeros(len(target), 1), angles,
                      target.new_full((len(target), 1), tau)), -1).sort(-1).values
    mid = (cuts[:, 1:]+cuts[:, :-1])/2
    endpoint = target[:, None]+minimum*torch.stack((mid.cos(), mid.sin()), -1)
    allowed = ((endpoint >= lower[:, None]) & (endpoint <= upper[:, None])).all(-1)
    if pull_half_angle_deg is not None:
        allowed &= (mid <= half) | (mid >= tau-half)
    lengths = (cuts[:, 1:]-cuts[:, :-1])*allowed
    cumulative = lengths.cumsum(-1)
    total = cumulative[:, -1]
    if not return_valid and bool((total <= 0).any()):
        raise ValueError('Wide target domain has no feasible minimum-distance direction')
    rank = angle_draw*total
    index = (cumulative <= rank[:, None]).sum(-1).clamp_max(lengths.shape[1]-1)
    previous = torch.cat((total.new_zeros(len(total), 1), cumulative[:, :-1]), -1)
    theta = cuts.gather(1, index[:, None]).squeeze(-1)+rank-previous.gather(1, index[:, None]).squeeze(-1)
    direction = torch.stack((theta.cos(), theta.sin()), -1)
    boundary = torch.where(direction >= 0, upper, lower)
    ray = torch.where(direction.abs() > 1e-10, (boundary-target)/direction,
                      torch.full_like(direction, float('inf'))).amin(-1)
    if not return_valid and bool((ray < minimum-1e-6).any()):
        raise RuntimeError('Feasible angle produced a ray shorter than the minimum')
    valid = (total > 0) & (ray >= minimum-1e-6)
    if maximum is not None:
        ray = ray.clamp_max(maximum)
    distance = minimum+(ray-minimum)*distance_draw
    goal = target+distance[:, None]*direction
    if return_valid:
        valid &= torch.isfinite(goal).all(-1)
        valid &= ((goal >= lower-1e-6) & (goal <= upper+1e-6)).all(-1)
        return goal, valid
    return goal


class ProfRevisionWideLayout(CircleResetLayout):
    """v0_3_4's six-obstacle packing with broad, footprint-safe start/goal XY."""

    def __init__(self, bounds, spawn_z, clearance=.01, cell_size=.005, epsilon=1e-6, *,
                 workspace_inset=.02, spawn_extra_inset=.06):
        super().__init__(bounds, spawn_z, clearance, cell_size, epsilon)
        if not math.isfinite(workspace_inset) or workspace_inset < 0:
            raise ValueError('workspace_inset must be finite and nonnegative')
        self.workspace_inset = workspace_inset
        if not math.isfinite(spawn_extra_inset) or spawn_extra_inset < 0:
            raise ValueError('spawn_extra_inset must be finite and nonnegative')
        self.spawn_extra_inset = spawn_extra_inset
        # This child's target is the parent's known upright cylinder. Its XY
        # footprint is a disk, not the diagonal circle around its bounding box.
        # Use its true conservative radius while retaining all clearance terms.
        self.radius[:, 0] = ((bounds[:, 0, 1, :2]-bounds[:, 0, 0, :2])/2).amax(-1)
        self.expanded[:, 0] = self.radius[:, 0]+clearance
        self._refined_grids = {}
        self.failure_directory = None
        self.hand_reservation = None

    @staticmethod
    def triangle_distance(points, a, b, c):
        """Distance to the closed triangle, including a segment/point hull."""
        # Accept a common grid [M,2] or individual candidate sets [N,M,2].
        minimum = points.new_full((len(a), points.shape[-2]), float('inf'))
        positive = torch.ones_like(minimum, dtype=torch.bool)
        negative = positive.clone()
        for start, end in ((a, b), (b, c), (c, a)):
            delta, offset = end-start, points-start[:, None]
            t = ((offset*delta[:, None]).sum(-1)/delta.square().sum(-1).clamp_min(1e-20)[:, None]).clamp(0, 1)
            minimum = torch.minimum(minimum, (offset-t[..., None]*delta[:, None]).norm(dim=-1))
            cross = delta[:, 0, None]*offset[..., 1]-delta[:, 1, None]*offset[..., 0]
            positive &= cross >= 0
            negative &= cross <= 0
        area = ((b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])).abs()
        return torch.where((positive | negative) & (area[:, None] > 1e-12), 0., minimum)

    def obstacle_distance(self, points, start, goal, target_radius, rows):
        """Circle clearance outside the hand/start/goal hull and initial arm.

        Three overlapping disks enclose the FK hand's entire projected AABB.
        Translating each disk over the three-point convex hull certifies both
        approach and push and the region between them, not just a thin line.
        The returned value uses the parent's target-radius distance convention.
        """
        if self.hand_reservation is None:
            return self.approach_and_lane_distance(points, start, goal)
        reservation = {key: value[rows] for key, value in self.hand_reservation.items()}
        # The target itself still reserves its existing swept disk.
        red = self.triangle_distance(points, start, goal, start)
        half = reservation['hand_half']
        major = half.argmax(-1)
        sliced = half.clone()
        sliced.scatter_(1, major[:, None], half.gather(1, major[:, None])/3)
        radius = sliced.norm(dim=-1)+.003
        for fraction in (-2/3, 0., 2/3):
            offset = torch.zeros_like(half)
            offset.scatter_(1, major[:, None], fraction*half.gather(1, major[:, None]))
            origin = reservation['hand_center']+offset
            relative = origin-reservation['eef']
            distance = self.triangle_distance(points, origin, start+relative, goal+relative)
            red = torch.minimum(red, distance-radius[:, None]+target_radius[:, None])
        for box in range(reservation['robot_low'].shape[1]):
            low, high = reservation['robot_low'][:, box], reservation['robot_high'][:, box]
            delta = torch.maximum(low[:, None]-points[None], points[None]-high[:, None]).clamp_min(0.)
            distance = delta.norm(dim=-1)-.003+target_radius[:, None]
            red = torch.minimum(red, torch.where(reservation['robot_enabled'][:, box, None], distance, torch.inf))
        return red

    def _refined_grid(self, cell_size):
        """Allocate smaller certification cells only after the fast path fails."""
        if cell_size not in self._refined_grids:
            with torch.inference_mode(False):
                x = (torch.arange(round(.4/cell_size), device=self.bounds.device,
                                  dtype=self.bounds.dtype)+.5)*cell_size-.2
                y = (torch.arange(round(1./cell_size), device=self.bounds.device,
                                  dtype=self.bounds.dtype)+.5)*cell_size-.5
                points = torch.cartesian_prod(x, y)
                boundary = torch.minimum(.2-points[:, 0].abs(), .5-points[:, 1].abs())
            self._refined_grids[cell_size] = points, boundary
        return self._refined_grids[cell_size]

    @staticmethod
    def _select_refined_cells(points, boundary, red, target_radius, radii, requested,
                              draws, cell_margin, cell_size):
        """Use the cooperative kernel when its shared-memory capacity permits.

        Larger candidate sets retain every legal cell using the Torch reference
        arithmetic instead of truncating the search or overflowing the kernel.
        """
        from .stabilize_sweep_layout import _select_test_cells
        if points.dtype == torch.float32 and len(points) <= 16000:
            return _select_test_cells(points, boundary, red, target_radius, radii,
                                      requested, draws, cell_margin, cell_size)
        indices = torch.zeros((1, 6), device=points.device, dtype=torch.long)
        enabled = torch.zeros_like(indices, dtype=torch.bool)
        complete = torch.ones_like(requested, dtype=torch.bool)
        failed = torch.full_like(requested, -1)
        centers = []
        for slot in range(6):
            radius = radii[0, slot]
            valid = ((boundary >= radius+cell_margin) &
                     (red[0] >= target_radius[0]+radius+cell_margin))
            for previous, center in enumerate(centers):
                if bool(enabled[0, previous]):
                    valid &= (points-center).square().sum(-1) >= (radius+radii[0, previous]+cell_margin).square()
            prefix = valid.cumsum(-1)
            total = prefix[-1]
            ok = (total > 0) | (requested[0] <= slot)
            failed = torch.where(complete & ~ok, slot, failed)
            complete &= ok
            rank = (draws[0, slot, 0]*total).long()
            index = torch.searchsorted(prefix, rank, right=True).clamp_max(len(points)-1)
            indices[0, slot] = index
            enabled[0, slot] = complete[0] & (requested[0] > slot)
            centers.append(points[index]+(draws[0, slot, 1:3]-.5)*cell_size)
        return SimpleNamespace(indices=indices, enabled=enabled, complete=complete, failed_slot=failed)

    def select_cells_with_context(self, points, boundary, red, target_radius, radii,
                                  requested, draws, cell_margin, cell_size, *, start, goal, generator, rows=None):
        """Keep commands/IDs/counts; refine only rows exhausting all coarse tries."""
        rows = torch.arange(len(requested), device=points.device) if rows is None else rows
        if self.hand_reservation is not None:
            red = self.obstacle_distance(points, start, goal, target_radius, rows)
        if points.dtype == torch.float32 and len(points) <= 16000:
            result = self._retry_circle_cells(points, boundary, red, target_radius, radii,
                                               requested, draws, cell_margin, cell_size)
        else:
            # Explicit non-default resolutions still receive recovery rather
            # than silently bypassing it because the Warp grid is too large.
            choices = [self._select_refined_cells(points, boundary, red[row:row+1],
                target_radius[row:row+1], radii[row:row+1], requested[row:row+1],
                draws[row:row+1], cell_margin, cell_size) for row in range(len(requested))]
            result = SimpleNamespace(**{name: torch.cat([getattr(c, name) for c in choices])
                for name in ('indices', 'enabled', 'complete', 'failed_slot')})
        missing = (~result.complete).nonzero().flatten()
        if not len(missing):
            return result
        result.centers = points[result.indices]+(draws[..., 1:3]-.5)*cell_size
        self.last_fallback_count += len(missing)
        self.last_refined_rows[rows[missing]] = True
        for row in missing.tolist():
            attempts = []
            for step in (cell_size/2, cell_size/4):
                grid, border = self._refined_grid(step)
                margin = step/math.sqrt(2)+self.epsilon
                distance = self.obstacle_distance(grid, start[row:row+1], goal[row:row+1],
                                                  target_radius[row:row+1], rows[row:row+1])
                # The smallest active radius supplies a superset of every
                # slot's legal cells. Compression preserves their grid order.
                minimum = radii[row, :int(requested[row])].min()
                keep = ((border >= minimum+margin) &
                        (distance[0] >= target_radius[row]+minimum+margin))
                cells, edge, lane = grid[keep], border[keep], distance[:, keep]
                stage = dict(cell_size=step, candidate_cells=len(cells), attempts=0)
                attempts.append(stage)
                if not len(cells):
                    continue
                for attempt in range(getattr(self, 'refinement_budget', 256)):
                    retry_draws = torch.rand((1, 6, 4), device=points.device,
                        dtype=points.dtype, generator=generator)
                    retry = self._select_refined_cells(cells, edge, lane, target_radius[row:row+1],
                        radii[row:row+1], requested[row:row+1], retry_draws, margin, step)
                    stage['attempts'] = attempt+1
                    self.last_refined_attempts += 1
                    if bool(retry.complete[0]):
                        result.centers[row] = cells[retry.indices[0]]+(retry_draws[0, :, 1:3]-.5)*step
                        result.enabled[row] = retry.enabled[0]
                        result.complete[row] = True
                        result.failed_slot[row] = -1
                        self.last_refined_cell_size = min(self.last_refined_cell_size, step)
                        break
                if bool(result.complete[row]):
                    break
            if not bool(result.complete[row]):
                self._refinement_failures.append(dict(start=start[row].detach().cpu(),
                    goal=goal[row].detach().cpu(), radii=radii[row].detach().cpu(),
                    target_radius=target_radius[row].detach().cpu(),
                    requested=int(requested[row]), stages=attempts,
                    last_draws=retry_draws.detach().cpu() if any(s['attempts'] for s in attempts) else None))
        return result

    def record_layout_failure(self, payload):
        """Persist enough inputs to replay an exhausted search without PhysX."""
        from pathlib import Path
        from uuid import uuid4
        directory = Path(self.failure_directory or 'outputs/circle_layout_failures')
        payload = {key: value.detach().cpu() if torch.is_tensor(value) else value
                   for key, value in payload.items()}
        payload.update(rng_before=self._rng_before, cell_size=self.cell_size,
            epsilon=self.epsilon, cell_margin=self.cell_margin,
            command_params=self._command_params, attempts_per_refinement=256,
            refinement_attempts=self._refinement_failures)
        path = directory/f'circle_layout_failure_{uuid4().hex}.pt'
        try:
            directory.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
        except OSError as error:
            return f'Could not save {path}: {error}'
        return str(path.resolve())

    @staticmethod
    def approach_and_lane_distance(points, start, goal):
        """Reserve the full sweep and the initial front approach, with the
        SAME radius/margin as the parent. Avoid filling their convex hull:
        long cross-shelf goals otherwise consume nearly the whole shelf.
        """
        approach = start.clone()
        approach[:, 0] = .2
        def distance(end):
            delta = end-start
            offset = points[None]-start[:, None]
            t = ((offset*delta[:, None]).sum(-1)/delta.square().sum(-1).clamp_min(1e-20)[:, None]).clamp(0., 1.)
            return (offset-t[..., None]*delta[:, None]).norm(dim=-1)
        return torch.minimum(distance(goal), distance(approach))

    def _retry_circle_cells(self, points, boundary, red, target_radius, radii, requested, draws,
                            cell_margin, cell_size):
        from .stabilize_sweep_layout import _select_test_cells
        result = _select_test_cells(points, boundary, red, target_radius, radii, requested,
                                    draws, cell_margin, cell_size)
        for attempt in range(1, 9):
            rows = (~result.complete).nonzero().flatten()
            if not len(rows):
                break
            retry_draws = draws[rows].clone()
            retry_draws[..., 0] = (retry_draws[..., 0]+attempt*.61803398875).remainder(1.)
            retry = _select_test_cells(points, boundary, red[rows], target_radius[rows], radii[rows],
                                       requested[rows], retry_draws, cell_margin, cell_size)
            for name in ('indices', 'enabled', 'complete', 'failed_slot'):
                getattr(result, name)[rows] = getattr(retry, name)
            self.last_retries = max(self.last_retries, attempt)
        return result

    def sample(self, ids, generator, **command_params):
        # configure_test_layout_batch is shared with the parent. Restore this
        # child's reservation rule on its own instance before running packing.
        self.red_distance = self.approach_and_lane_distance
        self.cell_selector = self._retry_circle_cells
        self.last_retries = 0
        self.last_fallback_count = 0
        self.last_refined_rows = torch.zeros(len(ids), device=self.bounds.device, dtype=torch.bool)
        self.last_refined_attempts = 0
        self.last_refined_cell_size = self.cell_size
        self._refinement_failures = []
        self._rng_before = generator.get_state().clone()
        self._command_params = dict(command_params)
        return super().sample(ids, generator, **command_params)

    def workspace_bounds(self, ids, edge_clearance=.02):
        # Root-relative footprint after the unchanged target yaw (-pi/2).
        bounds = self.bounds[ids, 0]
        low = torch.stack((bounds[:, 0, 1], -bounds[:, 1, 0]), -1)
        high = torch.stack((bounds[:, 1, 1], -bounds[:, 0, 0]), -1)
        shelf = bounds.new_tensor([.2, .5])
        return (-shelf+edge_clearance+self.workspace_inset-low,
                shelf-edge_clearance-self.workspace_inset-high)

    def sample_commands(self, ids, generator, spawn_radius=None, edge_clearance=.02,
                        excluded_x_half_angle=0., min_goal_distance=.06, max_goal_distance=None):
        if spawn_radius is not None or max_goal_distance is not None or excluded_x_half_angle != 0:
            raise ValueError('Wide layout requires rectangular starts and uncapped, full feasible directions')
        if (not math.isfinite(edge_clearance) or edge_clearance < .005
                or not math.isfinite(min_goal_distance) or min_goal_distance <= 0):
            raise ValueError('Invalid wide-layout clearance or minimum distance')
        lower, upper = self.workspace_bounds(ids, edge_clearance)
        if bool(((upper <= lower).any(-1) | ((upper-lower)/2).norm(dim=-1).lt(min_goal_distance)).any()):
            raise ValueError('Wide domain must support the minimum distance from every start')
        spawn_lower, spawn_upper = lower+self.spawn_extra_inset, upper-self.spawn_extra_inset
        if bool((spawn_upper <= spawn_lower).any()):
            raise ValueError('Extra spawn inset leaves no target start area')
        draw = torch.rand((len(ids), 4), device=lower.device, dtype=lower.dtype, generator=generator)
        target = spawn_lower+draw[:, :2]*(spawn_upper-spawn_lower)
        goal = sample_wide_goals(target, lower, upper, min_goal_distance, draw[:, 2], draw[:, 3])
        return target, goal

    def spawn_bounds(self, ids, edge_clearance=.02):
        """Leave hand room around initial targets; retain the wider goal domain."""
        lower, upper = self.workspace_bounds(ids, edge_clearance)
        return lower+self.spawn_extra_inset, upper-self.spawn_extra_inset


class ProfRevisionShortLayout(ProfRevisionWideLayout):
    """Short calls on the same safe rectangle; bounded coarse packing only."""

    def sample_commands(self, ids, generator, spawn_radius=None, edge_clearance=.02,
                        excluded_x_half_angle=0., min_goal_distance=.05, max_goal_distance=.10):
        if (spawn_radius is not None or excluded_x_half_angle != 0
                or not 0 < min_goal_distance <= max_goal_distance):
            raise ValueError('Short layout requires rectangular starts and finite ordered distances')
        lower, upper = self.workspace_bounds(ids, edge_clearance)
        start_low, start_high = self.spawn_bounds(ids, edge_clearance)
        if bool((start_high <= start_low).any()):
            raise ValueError('Short layout has no safe spawn domain')
        draw = torch.rand((len(ids), 4), device=lower.device, generator=generator)
        target = start_low+draw[:, :2]*(start_high-start_low)
        goal = sample_wide_goals(target, lower, upper, min_goal_distance,
                                 draw[:, 2], draw[:, 3], max_goal_distance)
        return target, goal

    def select_cells_with_context(self, points, boundary, red, target_radius, radii,
                                  requested, draws, cell_margin, cell_size, *, start, goal,
                                  generator, rows=None):
        if self.hand_reservation is not None:
            red = self.obstacle_distance(points, start, goal, target_radius, rows)
        # Retry hands/commands in batches rather than refining individual rows.
        return self._retry_circle_cells(points, boundary, red, target_radius, radii,
                                        requested, draws, cell_margin, cell_size)


class ProfRevisionHardLayout(CircleResetLayout):
    """Ten-slot box exclusion on a cached 4,000-cell shelf grid.

    Independent cell priorities scatter boxes throughout the legal free area.
    Largest-first insertion and bounded retries retain goal/count, physical
    geometry and exclusion distances. No scene traversal or recooking.
    """
    obstacle_capacity = 10
    sample_batch_size = 512

    def __init__(self, bounds, spawn_z, clearance=.01, cell_size=.01, epsilon=1e-6):
        super().__init__(bounds, spawn_z, clearance, cell_size, epsilon)
        self.clearance = clearance
        self.last_retries = 0

    @torch.no_grad()
    def sample(self, ids, generator, **command_params):
        n, device = len(ids), self.bounds.device
        target, goal = self.sample_commands(ids, generator, **command_params)
        requested = torch.randint(0, 11, (n,), device=device, generator=generator)
        selected = torch.rand((n,16),device=device,generator=generator).argsort(-1)[:,:10]+1
        half = (self.bounds[ids[:,None],selected,1,:2]-self.bounds[ids[:,None],selected,0,:2])/2
        order = torch.where(torch.arange(10,device=device)[None]<requested[:,None],
                            half.prod(-1),-1.).argsort(dim=-1,descending=True,stable=True)
        selected=selected.gather(1,order)
        half=half.gather(1,order[...,None].expand(-1,-1,2))
        draws=torch.rand((n,10,4),device=device,generator=generator)
        # Quarter turns retain eight distinct physical geometries while exact
        # box checks avoid the severe wasted area of circumscribed circles.
        turns=(draws[...,3]*4).long()
        angle=turns*(math.pi/2)
        half=torch.where((turns%2)[...,None].bool(),half.flip(-1),half)
        off=self.offset[ids,0]
        target_off=torch.stack((off[:,1],-off[:,0]),-1)
        target_half=(self.bounds[ids,0,1,:2]-self.bounds[ids,0,0,:2]).flip(-1)/2
        segment=torch.cat((target+target_off,goal+target_off,target_half),-1)
        result=select_box_cells(self.cells,half,segment,requested,draws,
                                self.clearance,self.cell_margin,self.cell_size)
        self.last_retries=0
        for attempt in range(1,9):
            missing=(~result.complete).nonzero().flatten()
            if not len(missing):
                break
            retry_draws=draws[missing].clone()
            retry_draws[...,0]=(retry_draws[...,0]+attempt*.61803398875)%1.
            retry=select_box_cells(self.cells,half[missing],segment[missing],requested[missing],
                                   retry_draws,self.clearance,self.cell_margin,self.cell_size)
            for name in ('indices','enabled','complete','failed_slot'):
                getattr(result,name)[missing]=getattr(retry,name)
            self.last_retries=attempt
        if not bool(result.complete.all()):
            failed=(~result.complete).nonzero().flatten()
            raise RuntimeError(f'Hard box packing exhausted; goals/counts preserved: envs={ids[failed].tolist()}, '
                               f'count={requested[failed].tolist()}, target={target[failed].tolist()}, '
                               f'goal={goal[failed].tolist()}, half={half[failed].tolist()}')
        local=self.bounds.new_zeros((n,17,3))
        local[...,2]=50.+2.*torch.arange(17,device=device)
        local[:,0,:2],local[:,0,2]=target,self.spawn_z[ids,0]
        yaw=self.bounds.new_zeros((n,17))
        yaw[:,0]=-math.pi/2
        active=torch.zeros((n,17),device=device,dtype=torch.bool)
        active[:,0]=True
        centers=self.cells[result.indices]+(draws[...,1:3]-.5)*self.cell_size
        off=self.offset[ids[:,None],selected]
        rotated=torch.stack((angle.cos()*off[...,0]-angle.sin()*off[...,1],
                             angle.sin()*off[...,0]+angle.cos()*off[...,1]),-1)
        poses=torch.cat((centers-rotated,self.spawn_z[ids[:,None],selected,None]),-1)
        rows=torch.arange(n,device=device)[:,None]
        local[rows,selected]=torch.where(result.enabled[...,None],poses,local[rows,selected])
        yaw[rows,selected]=torch.where(result.enabled,angle,0.)
        active[rows,selected]=result.enabled
        return local,yaw,active,goal-target,requested

    def sample_commands(self, ids, generator, spawn_radius=.02, edge_clearance=.02,
                        excluded_x_half_angle=0., min_goal_distance=.05,
                        max_goal_distance=None):
        """Uniform full-circle angle, uniform [5cm, shape-safe ray boundary].

        The target's fixed reset yaw is -pi/2. Off-centre assets therefore need
        asymmetric root-position limits, rather than unrotated half-extents.
        None means no artificial distance cap; the shelf remains the boundary.
        """
        if excluded_x_half_angle != 0.:
            raise ValueError('Hard goals use the full circle')
        if (not math.isfinite(spawn_radius) or spawn_radius < 0.
                or not math.isfinite(edge_clearance) or edge_clearance < .005
                or not math.isfinite(min_goal_distance) or min_goal_distance < .05):
            raise ValueError('Invalid Hard spawn/goal clearance or minimum below 5cm')
        if max_goal_distance is not None and (not math.isfinite(max_goal_distance)
                                              or max_goal_distance < min_goal_distance):
            raise ValueError('Maximum distance must be None or finite and >= minimum')
        bounds = self.bounds[ids, 0]
        lo = torch.stack((bounds[:, 0, 1], -bounds[:, 1, 0]), -1)
        hi = torch.stack((bounds[:, 1, 1], -bounds[:, 0, 0]), -1)
        shelf = bounds.new_tensor([.2, .5])
        lower, upper = -shelf + edge_clearance - lo, shelf - edge_clearance - hi
        if bool(((lower > -spawn_radius-min_goal_distance)
                 | (upper < spawn_radius+min_goal_distance)).any()):
            raise ValueError('Target geometry leaves no full-angle 5cm goal domain')
        draws = torch.rand((len(ids), 4), device=bounds.device, dtype=bounds.dtype, generator=generator)
        angle = draws[:, 0] * (2*math.pi)
        target = spawn_radius * draws[:, 1:2].sqrt() * torch.stack((angle.cos(), angle.sin()), -1)
        theta = draws[:, 2] * (2*math.pi)
        direction = torch.stack((theta.cos(), theta.sin()), -1)
        maximum = torch.where(direction > 0., (upper-target)/direction.clamp_min(1e-12),
                              (lower-target)/direction.clamp_max(-1e-12)).amin(-1)
        if max_goal_distance is not None:
            maximum = maximum.clamp_max(max_goal_distance)
        distance = min_goal_distance + draws[:, 3] * (maximum-min_goal_distance)
        return target, target + direction*distance[:, None]


@wp.func_native(r'''
const int row = task / 128;
#if defined(__CUDA_ARCH__)
const int lane=task%128, lanes=128;
__shared__ float scores[128], cx[10], cy[10];
__shared__ int choices[128], chosen;
__shared__ bool complete;
#else
if(task%128!=0)return;
const int lane=0, lanes=1;
float scores[128], cx[10], cy[10];
int choices[128], chosen;
bool complete;
#endif
const int count=wp::index(requested,row);
if(lane==0){complete=true;
    for(int k=0;k<10;++k){wp::index(indices,row,k)=0;wp::index(output_enabled,row,k)=false;}
    wp::index(output_failed,row)=-1;}
#if defined(__CUDA_ARCH__)
__syncthreads();
#endif
for(int slot=0;slot<count;++slot){
    const float hx=wp::index(half,row,slot,0), hy=wp::index(half,row,slot,1);
    const unsigned int seed=(unsigned int)(wp::index(draws,row,slot,0)*16777216.0f);
    float best=1.0e30f;int best_cell=-1;
    for(int cell=lane;cell<points.shape[0];cell+=lanes){
        const float x=wp::index(points,cell,0),y=wp::index(points,cell,1);
        const float sx=wp::index(segment,row,0),sy=wp::index(segment,row,1);
        const float gx=wp::index(segment,row,2),gy=wp::index(segment,row,3);
        const float ex=hx+wp::index(segment,row,4)+clearance+cell_margin;
        const float ey=hy+wp::index(segment,row,5)+clearance+cell_margin;
        const float extension=.2f-wp::min(sx,gx),nx=sy-gy,ny=gx-sx;
        const float projection=nx*(x-sx)+ny*(y-sy), edge=nx*extension;
        const float reach=wp::abs(nx)*ex+wp::abs(ny)*ey;
        bool outside=x<wp::min(sx,gx)-ex||x>wp::max(sx,gx)+extension+ex
            ||y<wp::min(sy,gy)-ey||y>wp::max(sy,gy)+ey
            ||projection<wp::min(0.0f,edge)-reach||projection>wp::max(0.0f,edge)+reach;
        bool ok=outside&&wp::abs(x)+hx+clearance+cell_margin<=.2f
            &&wp::abs(y)+hy+clearance+cell_margin<=.5f;
        for(int previous=0;previous<slot;++previous){
            const float dx=wp::abs(x-cx[previous]),dy=wp::abs(y-cy[previous]);
            ok=ok&&(dx>=hx+wp::index(half,row,previous,0)+clearance+cell_margin
                 ||dy>=hy+wp::index(half,row,previous,1)+clearance+cell_margin);
        }
        // Hash ranks are independent of XY direction and change per box.
        // The minimum over legal cells samples the area, not an extreme corner.
        unsigned int rank=(unsigned int)cell+0x9e3779b9u*(seed+1u);
        rank=(rank^(rank>>16))*0x7feb352du;
        rank=(rank^(rank>>15))*0x846ca68bu;
        rank=rank^(rank>>16);
        const float score=(float)rank;
        if(ok&&(score<best||(score==best&&cell<best_cell))){best=score;best_cell=cell;}
    }
    scores[lane]=best;choices[lane]=best_cell;
#if defined(__CUDA_ARCH__)
    __syncthreads();
#endif
    if(lane==0){
        chosen=-1;float best=1.0e30f;
        for(int k=0;k<lanes;++k)if(choices[k]>=0&&(scores[k]<best||(scores[k]==best&&choices[k]<chosen))){best=scores[k];chosen=choices[k];}
        if(chosen<0){complete=false;wp::index(output_failed,row)=slot;}
        else{
            cx[slot]=wp::index(points,chosen,0)+(wp::index(draws,row,slot,1)-.5f)*cell_size;
            cy[slot]=wp::index(points,chosen,1)+(wp::index(draws,row,slot,2)-.5f)*cell_size;
            wp::index(indices,row,slot)=chosen;wp::index(output_enabled,row,slot)=true;
        }
    }
#if defined(__CUDA_ARCH__)
    __syncthreads();
#endif
    if(!complete)break;
}
if(lane==0)wp::index(output_complete,row)=complete;
''')
def _select_boxes_native(task: int, points: wp.array2d(dtype=float),
                         half: wp.array3d(dtype=float), segment: wp.array2d(dtype=float),
                         requested: wp.array(dtype=wp.int64), draws: wp.array3d(dtype=float),
                         clearance: float, cell_margin: float, cell_size: float,
                         indices: wp.array2d(dtype=wp.int64), output_enabled: wp.array2d(dtype=bool),
                         output_complete: wp.array(dtype=bool), output_failed: wp.array(dtype=wp.int64)):
    ...


@wp.kernel(enable_backward=False, module='unique')
def _select_boxes(points: wp.array2d(dtype=float), half: wp.array3d(dtype=float),
                  segment: wp.array2d(dtype=float), requested: wp.array(dtype=wp.int64),
                  draws: wp.array3d(dtype=float), clearance: float, cell_margin: float, cell_size: float,
                  indices: wp.array2d(dtype=wp.int64), enabled: wp.array2d(dtype=bool),
                  complete: wp.array(dtype=bool), failed: wp.array(dtype=wp.int64)):
    _select_boxes_native(wp.tid(), points, half, segment, requested, draws, clearance,
                         cell_margin, cell_size, indices, enabled, complete, failed)


def select_box_cells(points, half, segment, requested, draws, clearance, cell_margin, cell_size):
    indices=torch.zeros((len(requested),10),device=points.device,dtype=torch.long)
    enabled=torch.zeros_like(indices,dtype=torch.bool)
    complete=torch.zeros_like(requested,dtype=torch.bool)
    failed=torch.full_like(requested,-1)
    wp.init()
    values=(points.contiguous(),half.contiguous(),segment.contiguous(),requested.contiguous(),draws.contiguous())
    args=[wp.from_torch(v) for v in values]+[clearance,cell_margin,cell_size]
    args += [wp.from_torch(v) for v in (indices,enabled,complete,failed)]
    stream=wp.stream_from_torch(torch.cuda.current_stream(points.device)) if points.is_cuda else None
    wp.launch(_select_boxes,dim=len(requested)*128,inputs=args,device=str(points.device),stream=stream,block_dim=128)
    return SimpleNamespace(indices=indices,enabled=enabled,complete=complete,failed_slot=failed)
