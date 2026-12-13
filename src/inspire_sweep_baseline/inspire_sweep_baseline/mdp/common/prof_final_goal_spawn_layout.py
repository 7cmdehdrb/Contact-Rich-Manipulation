"""V7 keeps V6 command geometry and fuses the approved circle packing rules."""
import torch
import warp as wp

from .prof_final_revision_spawn import GoalSpawnV6Layout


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
              centers: wp.array3d(dtype=float), active: wp.array2d(dtype=bool), done: wp.array(dtype=bool)):
    ...


@wp.kernel(enable_backward=False, module='unique')
def _pack(points: wp.array2d(dtype=float), start: wp.array2d(dtype=float), goal: wp.array2d(dtype=float),
          radii: wp.array2d(dtype=float), expanded: wp.array2d(dtype=float),
          requested: wp.array(dtype=wp.int64), selected: wp.array2d(dtype=wp.int64),
          eef: wp.array2d(dtype=float), hand_center: wp.array2d(dtype=float), hand_half: wp.array2d(dtype=float),
          robot_low: wp.array3d(dtype=float), robot_high: wp.array3d(dtype=float),
          robot_enabled: wp.array2d(dtype=bool), cell_margin: float, forbidden_scale: float,
          centers: wp.array3d(dtype=float), active: wp.array2d(dtype=bool), done: wp.array(dtype=bool)):
    _pack_row(wp.tid(), points, start, goal, radii, expanded, requested, selected,
              eef, hand_center, hand_half, robot_low, robot_high, robot_enabled,
              cell_margin, forbidden_scale, centers, active, done)


_pack.module.options['fuse_fp'] = False


def pack_circles(points, start, goal, radii, expanded, requested, selected, reservation, cell_margin, forbidden_scale=0.5):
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
    args += [cell_margin, forbidden_scale, wp.from_torch(centers), wp.from_torch(active), wp.from_torch(done)]
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if start.is_cuda else None
    wp.launch(_pack, dim=n, inputs=args, device=str(device), stream=stream)
    return centers, active, done


class GoalSpawnV7Layout(GoalSpawnV6Layout):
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
        scale = (self.forbidden_scale,) if hasattr(self, 'forbidden_scale') else ()
        centers, active, complete = pack_circles(points, target+offset, goal+offset,
            self.radius[ids], self.expanded[ids], requested, selected,
            self.hand_reservation, self.cell_margin, *scale)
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
