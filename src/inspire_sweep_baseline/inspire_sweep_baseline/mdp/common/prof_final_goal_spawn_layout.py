"""V7 keeps V6 command geometry and fuses the approved circle packing rules."""
import math

import torch
import warp as wp

from .prof_final_revision_spawn import GoalSpawnV6Layout


def is_pull_direction(delta, half_angle_deg):
    """Classify the accepted goal displacement in shelf XY, including both boundary rays."""
    dx, dy = delta[..., 0], delta[..., 1]
    slope = math.tan(math.radians(half_angle_deg))
    return (dx > 0.) & (dy.abs() <= dx*slope + 1.e-7*delta[..., :2].norm(dim=-1))


@wp.func_native(r'''
const int row=task, needed=(int)wp::index(requested,row);
auto segment=[](float px,float py,float ax,float ay,float bx,float by)->float {
    const float dx=bx-ax,dy=by-ay;
    const float t=wp::clamp(((px-ax)*dx+(py-ay)*dy)/wp::max(dx*dx+dy*dy,1.e-20f),0.f,1.f);
    const float x=px-ax-t*dx,y=py-ay-t*dy;
    return wp::sqrt(x*x+y*y);
};
auto triangle=[&](float px,float py,float ax,float ay,float bx,float by,float cx,float cy)->float {
    const float ab=(bx-ax)*(py-ay)-(by-ay)*(px-ax);
    const float bc=(cx-bx)*(py-by)-(cy-by)*(px-bx);
    const float ca=(ax-cx)*(py-cy)-(ay-cy)*(px-cx);
    const float area=wp::abs((bx-ax)*(cy-ay)-(by-ay)*(cx-ax));
    if(area>1.e-12f&&((ab>=0.f&&bc>=0.f&&ca>=0.f)||(ab<=0.f&&bc<=0.f&&ca<=0.f)))return 0.f;
    return wp::min(segment(px,py,ax,ay,bx,by),wp::min(segment(px,py,bx,by,cx,cy),segment(px,py,cx,cy,ax,ay)));
};
const float sx=wp::index(start,row,0),sy=wp::index(start,row,1);
const float gx=wp::index(goal,row,0),gy=wp::index(goal,row,1);
const float sector_radius=wp::index(radii,row,0)+sector_extra;
const bool check_sector=sector_extra>0.f && (sector_mask.shape[0]==0 || wp::index(sector_mask,row));
const float hcx=wp::index(hand_center,row,0),hcy=wp::index(hand_center,row,1);
const float hhx=wp::index(hand_half,row,0),hhy=wp::index(hand_half,row,1);
const bool major_x=hhx>=hhy;
const float disk=wp::sqrt((major_x?hhx/3.f:hhx)*(major_x?hhx/3.f:hhx)
                         +(major_x?hhy:hhy/3.f)*(major_x?hhy:hhy/3.f))+.003f;
const float ex=wp::index(eef,row,0),ey=wp::index(eef,row,1);
float cx[17],cy[17];bool enabled[17];
for(int j=0;j<17;++j){cx[j]=0.f;cy[j]=0.f;enabled[j]=false;
    wp::index(centers,row,j,0)=0.f;wp::index(centers,row,j,1)=0.f;wp::index(active,row,j)=false;}
cx[0]=sx;cy[0]=sy;enabled[0]=true;
wp::index(centers,row,0,0)=sx;wp::index(centers,row,0,1)=sy;wp::index(active,row,0)=true;
bool complete=true;
for(int k=0;k<needed;++k) {
    const int slot=(int)wp::index(selected,row,k);
    const float radius=wp::index(radii,row,slot);
    bool found=false;
    for(int candidate=0;candidate<points.shape[0];++candidate) {
        const float x=wp::index(points,candidate,0),y=wp::index(points,candidate,1);
        if(.2f-wp::abs(x)<radius||.5f-wp::abs(y)<radius)continue;
        if(segment(x,y,sx,sy,gx,gy)-wp::index(expanded,row,0)<forbidden_scale*radius)continue;
        // Mirror X about shelf +Y. Outside the angular span, the closest
        // point lies on the finite radial edge (including both endpoints).
        if(check_sector) {
            const float u=wp::abs(x-sx),v=y-sy,margin=forbidden_scale*radius;
            if(u*sector_cos<=v*sector_sin) {
                const float reach=sector_radius+margin;
                if(u*u+v*v<reach*reach)continue;
            } else {
                const float t=wp::clamp(u*sector_sin+v*sector_cos,0.f,sector_radius);
                const float dx=u-t*sector_sin,dy=v-t*sector_cos;
                if(dx*dx+dy*dy<margin*margin)continue;
            }
        }
        bool valid=true;
        for(int piece=-1;piece<=1;++piece) {
            const float ox=major_x?(float)piece*(2.f/3.f)*hhx:0.f;
            const float oy=major_x?0.f:(float)piece*(2.f/3.f)*hhy;
            const float ax=hcx+ox,ay=hcy+oy,rx=ax-ex,ry=ay-ey;
            if(triangle(x,y,ax,ay,sx+rx,sy+ry,gx+rx,gy+ry)-disk<forbidden_scale*radius){valid=false;break;}
        }
        if(!valid)continue;
        for(int arm=0;arm<robot_low.shape[1];++arm) {
            if(!wp::index(robot_enabled,row,arm))continue;
            const float dx=wp::max(wp::max(wp::index(robot_low,row,arm,0)-x,x-wp::index(robot_high,row,arm,0)),0.f);
            const float dy=wp::max(wp::max(wp::index(robot_low,row,arm,1)-y,y-wp::index(robot_high,row,arm,1)),0.f);
            if(wp::sqrt(dx*dx+dy*dy)-.003f<forbidden_scale*radius){valid=false;break;}
        }
        if(!valid)continue;
        for(int previous=0;previous<=k;++previous) {
            const int j=previous==0?0:(int)wp::index(selected,row,previous-1);
            if(!enabled[j])continue;
            const float dx=x-cx[j],dy=y-cy[j];
            const float required=wp::index(expanded,row,slot)+wp::index(expanded,row,j)+cell_margin;
            if(dx*dx+dy*dy<required*required){valid=false;break;}
        }
        if(!valid)continue;
        cx[slot]=x;cy[slot]=y;enabled[slot]=true;found=true;
        wp::index(centers,row,slot,0)=x;wp::index(centers,row,slot,1)=y;
        wp::index(active,row,slot)=true;break;
    }
    if(!found){complete=false;break;}
}
wp::index(done,row)=complete;
''')
def _pack_row(task: int, points: wp.array2d(dtype=float), start: wp.array2d(dtype=float),
              goal: wp.array2d(dtype=float), radii: wp.array2d(dtype=float), expanded: wp.array2d(dtype=float),
              requested: wp.array(dtype=wp.int64), selected: wp.array2d(dtype=wp.int64),
              eef: wp.array2d(dtype=float), hand_center: wp.array2d(dtype=float), hand_half: wp.array2d(dtype=float),
              robot_low: wp.array3d(dtype=float), robot_high: wp.array3d(dtype=float),
              robot_enabled: wp.array2d(dtype=bool), cell_margin: float, forbidden_scale: float,
              sector_extra: float, sector_sin: float, sector_cos: float, sector_mask: wp.array(dtype=bool),
              centers: wp.array3d(dtype=float), active: wp.array2d(dtype=bool), done: wp.array(dtype=bool)):
    ...


@wp.kernel(enable_backward=False, module='unique')
def _pack(points: wp.array2d(dtype=float), start: wp.array2d(dtype=float), goal: wp.array2d(dtype=float),
          radii: wp.array2d(dtype=float), expanded: wp.array2d(dtype=float),
          requested: wp.array(dtype=wp.int64), selected: wp.array2d(dtype=wp.int64),
          eef: wp.array2d(dtype=float), hand_center: wp.array2d(dtype=float), hand_half: wp.array2d(dtype=float),
          robot_low: wp.array3d(dtype=float), robot_high: wp.array3d(dtype=float),
          robot_enabled: wp.array2d(dtype=bool), cell_margin: float, forbidden_scale: float,
          sector_extra: float, sector_sin: float, sector_cos: float, sector_mask: wp.array(dtype=bool),
          centers: wp.array3d(dtype=float), active: wp.array2d(dtype=bool), done: wp.array(dtype=bool)):
    _pack_row(wp.tid(), points, start, goal, radii, expanded, requested, selected,
              eef, hand_center, hand_half, robot_low, robot_high, robot_enabled,
              cell_margin, forbidden_scale, sector_extra, sector_sin, sector_cos, sector_mask, centers, active, done)


_pack.module.options['fuse_fp'] = False


def pack_circles(points, start, goal, radii, expanded, requested, selected, reservation, cell_margin,
                 forbidden_scale=0.5, right_sector=None, sector_mask=None):
    """One GPU launch; no N×4096 distance matrices or per-scene Python loops."""
    n, device = len(start), start.device
    centers = start.new_empty(n, 17, 2)
    active = torch.empty(n, 17, device=device, dtype=torch.bool)
    done = torch.empty(n, device=device, dtype=torch.bool)
    tensors = (points, start, goal, radii, expanded, requested, selected,
               reservation['eef'], reservation['hand_center'], reservation['hand_half'],
               reservation['robot_low'], reservation['robot_high'], reservation['robot_enabled'])
    wp.init()
    args = [wp.from_torch(value.contiguous()) for value in tensors]
    sector = right_sector or (0., 0., 1.)
    if sector_mask is not None and (sector_mask.shape != (n,) or sector_mask.dtype != torch.bool
                                    or sector_mask.device != device):
        raise ValueError('sector_mask must have one boolean per row on the packing device')
    mask = None if sector_mask is None else wp.from_torch(sector_mask.contiguous())
    args += [cell_margin, forbidden_scale, *sector, mask, wp.from_torch(centers), wp.from_torch(active), wp.from_torch(done)]
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if start.is_cuda else None
    wp.launch(_pack, dim=n, inputs=args, device=str(device), stream=stream)
    return centers, active, done


class GoalSpawnV7Layout(GoalSpawnV6Layout):
    right_sector = None
    right_sector_pull_half_angle_deg = None

    def pack(self, ids, generator, target, goal, requested, selected, obstacle_yaw,
             minimum_width=.02, minimum_ratio=.20):
        # Retain a readable Torch reference when used without a hand reservation.
        if self.hand_reservation is None:
            return super().pack(ids, generator, target, goal, requested, selected,
                                obstacle_yaw, minimum_width, minimum_ratio)
        from .prof_final_spawn_observer import observe_goal_spawn_volume_batch
        n = len(ids)
        offset, _ = self.target_geometry(ids)
        points = self.bounds.new_tensor([-.2, -.5])+torch.rand(
            (4096, 2), device=ids.device, generator=generator)*self.bounds.new_tensor([.4, 1.])
        # Preserve the original nine-argument call for v1 scene recorders.
        options = (self.forbidden_scale,) if hasattr(self, 'forbidden_scale') else ()
        if self.right_sector is not None:
            options = (getattr(self, 'forbidden_scale', .5), self.right_sector)
            if self.right_sector_pull_half_angle_deg is not None:
                # Use root displacements before adding the common OBB offset, as in the reward.
                options += (is_pull_direction(goal-target, self.right_sector_pull_half_angle_deg),)
        centers, active, complete = pack_circles(points, target+offset, goal+offset,
            self.radius[ids], self.expanded[ids], requested, selected,
            self.hand_reservation, self.cell_margin, *options)
        yaw = self.bounds.new_zeros(n, 17)
        yaw[:, 0] = self.target_yaw[ids]
        yaw.scatter_(1, selected, obstacle_yaw)
        bounds = self.bounds[ids]
        mean = bounds.mean(-2)
        c, s = yaw.cos(), yaw.sin()
        shift = torch.stack((c*mean[..., 0]-s*mean[..., 1], s*mean[..., 0]+c*mean[..., 1]), -1)
        local = self.bounds.new_zeros(n, 17, 3)
        local[..., :2] = centers-shift
        local[..., 2] = self.spawn_z[ids]
        center3 = torch.cat((centers, (local[..., 2]+mean[..., 2])[..., None]), -1)
        boxes = torch.cat((center3, bounds[..., 1, :]-bounds[..., 0, :], yaw[..., None]), -1)
        status = observe_goal_spawn_volume_batch(boxes, active, minimum_width, minimum_ratio)[-1]
        if getattr(self, 'allow_partial_packing', False):
            # Kernel stops at the first failure, leaving only valid slots active.
            complete.fill_(True)
        self.last_visibility_rejections = ((status == 1) & complete).sum()
        complete &= (status == 0) | (status == 2)
        return local, yaw, active, complete


def right_sector_distance(offset, target_radius, sector):
    """Distance from relative XY centers to the closed sector facing shelf +Y."""
    extra, sine, cosine = sector
    length = target_radius+extra
    u, v = offset[..., 0].abs(), offset[..., 1]
    projection = torch.minimum((u*sine+v*cosine).clamp_min(0), length)
    edge = torch.hypot(u-projection*sine, v-projection*cosine)
    arc = (torch.hypot(u, v)-length).clamp_min(0)
    return torch.where(u*cosine <= v*sine, arc, edge)


def _left_candidates(layout, centers, active, delta, radius, expanded, hand, generator):
    """Return one preferred point per slot for each of strict and path-exempt placement."""
    device, n = centers.device, len(centers)
    start = centers[:, 0]
    goal = start+delta
    # Shelf +X faces the viewer, so left is -Y. Test the original center first.
    grid = torch.arange(54, device=device)
    x = start[:, None, None, 0]+(grid//6-4)*.01
    y = start[:, None, None, 1]-radius[:, :1, None]-radius[:, 1:, None]-(grid%6+3)*.01
    samples = torch.stack((x.expand_as(y), y), -1)
    points = torch.cat((centers[:, 1:, None], samples), 2).flatten(1, 2)
    slots = torch.arange(1, 17, device=device)
    slot = slots.repeat_interleave(55)
    original = torch.arange(len(slot), device=device)%55 == 0
    r, ex = radius[:, slot], expanded[:, slot]
    dx, dy = (start[:, None]-points).unbind(-1)
    gap = dy-radius[:, :1]-r
    valid = (~original | active[:, slot]) & (dx.abs() <= .040001) & (gap >= .029999) & (gap <= .080001)
    valid &= (points[..., 0].abs()+r <= .2) & (points[..., 1].abs()+r <= .5)
    scale = layout.forbidden_scale
    protected = max(1., scale)*r
    valid &= layout.triangle_distance(points, start, goal, start) >= expanded[:, :1]+protected
    if layout.right_sector is not None:
        # The left-slot exception applies only to the projected hand path.
        valid &= right_sector_distance(points-start[:, None], radius[:, :1], layout.right_sector) >= scale*r
    valid &= (points-start[:, None]).norm(dim=-1) >= expanded[:, :1]+ex+layout.cell_margin

    # Initial hand and arm clearance is mandatory even for the detour case.
    h, half = hand['hand_center'], hand['hand_half']
    valid &= ((points-h[:, None]).abs()-half[:, None]).clamp_min(0).norm(dim=-1) >= r+.003
    arm = torch.maximum(hand['robot_low'][:, None]-points[:, :, None],
                        points[:, :, None]-hand['robot_high'][:, None]).clamp_min(0)
    valid &= ((arm.norm(dim=-1) >= protected[..., None]+.003) | ~hand['robot_enabled'][:, None]).all(-1)
    axis = (half.argmax(-1, keepdim=True) == torch.arange(2, device=device))*half*(2/3)
    disk = (half-axis).norm(dim=-1)+.003
    strict = torch.ones_like(valid)
    for origin in (h-axis, h, h+axis):
        offset = origin-hand['eef']
        strict &= layout.triangle_distance(points, origin, start+offset, goal+offset) >= disk[:, None]+scale*r

    # Reposition one active obstacle, or exchange one slot. Never remove two.
    dist = torch.cdist(points, centers[:, 1:], compute_mode='donot_use_mm_for_euclid_dist')
    overlap = dist < ex[..., None]+expanded[:, None, 1:]+layout.cell_margin
    conflict = (overlap | (slot[:, None] == slots)) & active[:, None, 1:]
    valid &= conflict.sum(-1) <= 1
    farthest = (centers[:, 1:]-start[:, None]).norm(dim=-1).masked_fill(~active[:, 1:], -1).argmax(1)+1
    remove = torch.where(conflict.any(-1), conflict.int().argmax(-1)+1, farthest[:, None])

    pref = torch.rand((n, 2), device=device, generator=generator)
    cost = (gap-(.035+.04*pref[:, :1])).abs()+.65*(dx-(.05*pref[:, 1:]-.025)).abs()
    score = original.float()+.07*active[:, slot].float()-cost
    allowed = torch.stack((valid & strict, valid & ~strict), 1)
    best, index = score[:, None].masked_fill(~allowed, -torch.inf).view(n, 2, 16, 55).max(-1)
    index = (index+55*(slots-1)).flatten(1)
    rows = torch.arange(n, device=device)[:, None]
    return points[rows, index], remove[rows, index], best.flatten(1)


def place_left_obstacle(layout, ids, local, yaw, active, delta, hand, generator, minimum_width, minimum_ratio):
    """Update only accepted rows in place. Check clean frontal visibility before committing."""
    from .prof_final_spawn_observer import observe_goal_spawn_volume_batch
    bounds = layout.bounds[ids]
    mean = bounds.mean(-2)
    c, s = yaw.cos(), yaw.sin()
    shift = torch.stack((c*mean[..., 0]-s*mean[..., 1], s*mean[..., 0]+c*mean[..., 1]), -1)
    centers = local[..., :2]+shift
    points, remove, score = _left_candidates(
        layout, centers, active, delta, layout.radius[ids], layout.expanded[ids], hand, generator)
    n, count = score.shape
    row = torch.arange(n, device=ids.device)
    col = torch.arange(count, device=ids.device)
    slots = col%16+1
    boxes = torch.cat((centers, (local[..., 2]+mean[..., 2])[..., None],
                       bounds[..., 1, :]-bounds[..., 0, :], yaw[..., None]), -1)
    trials = boxes[:, None].expand(-1, count, -1, -1).clone()
    trials[:, col, slots, :2] = points
    masks = active[:, None].expand(-1, count, -1).clone()
    masks.scatter_(2, remove[..., None], False)
    masks[:, col, slots] = True
    _, _, seen, source, status = observe_goal_spawn_volume_batch(
        trials.flatten(0, 1), masks.flatten(0, 1), minimum_width, minimum_ratio)
    visible = (seen.view(n, count, -1) & (source.view(n, count, -1) == slots[:, None])).any(-1)
    visible &= ((status == 0) | (status == 2)).view(n, count)
    # A visible strict solution always outranks a path exception.
    score[:, :16] += 2.
    value, winner = score.masked_fill(~visible, -torch.inf).max(1)
    accepted = value.isfinite()
    slot = slots[winner]
    root = points[row, winner]-shift[row, slot]
    local[row, slot, :2] = torch.where(accepted[:, None], root, local[row, slot, :2])
    active.copy_(torch.where(accepted[:, None], masks[row, winner], active))
    return torch.where(accepted, slot, -1), accepted & (winner >= 16)
