"""Fused child-only OBB packing; candidate values and budgets match Torch."""
import torch
import warp as wp


@wp.func_native(r'''
const int row=task, env=(int)wp::index(ids,row);
const float gap=clearance, pi=3.14159265358979323846f, tau=6.28318530717958647692f;
auto separated=[&](float ax,float ay,float ahx,float ahy,float ac,float as,
                  float bx,float by,float bhx,float bhy,float bc,float bs)->bool {
    const float c=wp::abs(ac*bc+as*bs),s=wp::abs(as*bc-ac*bs);
    const float dx=ax-bx,dy=ay-by;
    return wp::abs(dx*ac+dy*as)>=ahx+c*bhx+s*bhy+gap
        || wp::abs(-dx*as+dy*ac)>=ahy+s*bhx+c*bhy+gap
        || wp::abs(dx*bc+dy*bs)>=bhx+c*ahx+s*ahy+gap
        || wp::abs(-dx*bs+dy*bc)>=bhy+s*ahx+c*ahy+gap;
};
auto projected_clear=[&](float px,float py,float hx,float hy,float c,float s,
                        float ax,float ay,float bx,float by,float padx,float pady)->bool {
    if(ax>.2f || bx>.2f) {
        const float t=(.2f-ax)/(bx-ax);
        const float y=ay+t*(by-ay);
        if(ax>.2f){ax=.2f;ay=y;}else{bx=.2f;by=y;}
    }
    const float ex=bx-ax,ey=by-ay;
    const float norm=wp::max(wp::sqrt(ex*ex+ey*ey),1.0e-12f);
    const float nx[5]={c,-s,1.0f,0.0f,-ey/norm};
    const float ny[5]={s,c,0.0f,1.0f,ex/norm};
    for(int i=0;i<5;++i) {
        const float x=nx[i],y=ny[i];
        if(x*x+y*y<=.5f)continue;
        const float pa=ax*x+ay*y,pb=bx*x+by*y;
        const float pc=.2f*x+by*y,pd=.2f*x+ay*y;
        const float expand=wp::abs(x)*padx+wp::abs(y)*pady;
        const float low=wp::min(wp::min(pa,pb),wp::min(pc,pd))-expand;
        const float high=wp::max(wp::max(pa,pb),wp::max(pc,pd))+expand;
        const float radius=wp::abs(x*c+y*s)*hx+wp::abs(-x*s+y*c)*hy;
        const float middle=px*x+py*y;
        if(wp::max(low-middle-radius,middle-radius-high)>=gap)return true;
    }
    return false;
};
int order[16]; float area[16],cx[16],cy[16],hx[16],hy[16],cc[16],ss[16];bool enabled[16];
const int needed=(int)wp::index(requested,row);
for(int slot=0;slot<17;++slot) {
    wp::index(local,row,slot,0)=0.0f;wp::index(local,row,slot,1)=0.0f;
    wp::index(local,row,slot,2)=50.0f+2.0f*(float)slot;
    wp::index(yaw,row,slot)=0.0f;wp::index(active,row,slot)=false;
}
wp::index(local,row,0,0)=wp::index(target,row,0);
wp::index(local,row,0,1)=wp::index(target,row,1);
wp::index(local,row,0,2)=wp::index(spawn_z,env,0);
wp::index(yaw,row,0)=-pi/2.0f;wp::index(active,row,0)=true;
for(int slot=0;slot<16;++slot) {
    order[slot]=slot;enabled[slot]=false;
    const int object=(int)wp::index(selected,row,slot);
    area[slot]=slot<needed ? (wp::index(bounds,row,object,1,0)-wp::index(bounds,row,object,0,0))
                            *(wp::index(bounds,row,object,1,1)-wp::index(bounds,row,object,0,1)) : -1.0f;
}
for(int i=1;i<16;++i) {
    const float a=area[i];const int o=order[i];int j=i-1;
    while(j>=0&&area[j]<a){area[j+1]=area[j];order[j+1]=order[j];--j;}
    area[j+1]=a;order[j+1]=o;
}
const float tc=wp::cos(-pi/2.0f),ts=wp::sin(-pi/2.0f);
const float ox=(wp::index(bounds,row,0,1,0)+wp::index(bounds,row,0,0,0))/2.0f;
const float oy=(wp::index(bounds,row,0,1,1)+wp::index(bounds,row,0,0,1))/2.0f;
const float rx=tc*ox-ts*oy,ry=ts*ox+tc*oy;
const float sx=wp::index(target,row,0)+rx,sy=wp::index(target,row,1)+ry;
const float gx=wp::index(goal,row,0)+rx,gy=wp::index(goal,row,1)+ry;
const float thx=(wp::index(bounds,row,0,1,1)-wp::index(bounds,row,0,0,1))/2.0f;
const float thy=(wp::index(bounds,row,0,1,0)-wp::index(bounds,row,0,0,0))/2.0f;
int count=0;
for(int slot=0;slot<needed;++slot) {
    const int original=order[slot],object=(int)wp::index(selected,row,original);
    hx[slot]=(wp::index(bounds,row,object,1,0)-wp::index(bounds,row,object,0,0))/2.0f;
    hy[slot]=(wp::index(bounds,row,object,1,1)-wp::index(bounds,row,object,0,1))/2.0f;
    for(int k=0;k<candidates.shape[2];++k) {
        const float ux=k==0?wp::index(draws,row,original,0):wp::index(candidates,row,slot,k,0);
        const float uy=k==0?wp::index(draws,row,original,1):wp::index(candidates,row,slot,k,1);
        const float ua=k==0?wp::index(draws,row,original,2):wp::index(candidates,row,slot,k,2);
        const float x=ux*.4f-.2f,y=uy*1.0f-.5f,angle=ua*tau-pi;
        const float c=wp::cos(angle),s=wp::sin(angle);
        if(wp::abs(x)+wp::abs(c)*hx[slot]+wp::abs(s)*hy[slot]+boundary_clearance>shelf_half_x
          ||wp::abs(y)+wp::abs(s)*hx[slot]+wp::abs(c)*hy[slot]+boundary_clearance>shelf_half_y)continue;
        if(!projected_clear(x,y,hx[slot],hy[slot],c,s,sx,sy,gx,gy,thx,thy))continue;
        bool valid=true;
        if(has_reservation) {
            valid=projected_clear(x,y,hx[slot],hy[slot],c,s,
                wp::index(eef,row,0),wp::index(eef,row,1),sx,sy,0.0f,0.0f);
            if(valid&&has_hand)valid=separated(x,y,hx[slot],hy[slot],c,s,
                wp::index(hand_center,row,0),wp::index(hand_center,row,1),
                wp::index(hand_half,row,0),wp::index(hand_half,row,1),1.0f,0.0f);
            for(int arm=0;valid&&arm<robot_low.shape[1];++arm) {
                if(!wp::index(robot_enabled,row,arm))continue;
                const float lx=wp::index(robot_low,row,arm,0),ly=wp::index(robot_low,row,arm,1);
                const float ux=wp::index(robot_high,row,arm,0),uy=wp::index(robot_high,row,arm,1);
                valid=separated(x,y,hx[slot],hy[slot],c,s,(lx+ux)/2.0f,(ly+uy)/2.0f,
                    (ux-lx)/2.0f,(uy-ly)/2.0f,1.0f,0.0f);
            }
        }
        for(int previous=0;valid&&previous<slot;++previous)
            if(enabled[previous])valid=separated(x,y,hx[slot],hy[slot],c,s,
                cx[previous],cy[previous],hx[previous],hy[previous],cc[previous],ss[previous]);
        if(!valid)continue;
        cx[slot]=x;cy[slot]=y;cc[slot]=c;ss[slot]=s;enabled[slot]=true;++count;
        const float offset_x=(wp::index(bounds,row,object,1,0)+wp::index(bounds,row,object,0,0))/2.0f;
        const float offset_y=(wp::index(bounds,row,object,1,1)+wp::index(bounds,row,object,0,1))/2.0f;
        wp::index(local,row,object,0)=x-(c*offset_x-s*offset_y);
        wp::index(local,row,object,1)=y-(s*offset_x+c*offset_y);
        wp::index(local,row,object,2)=wp::index(spawn_z,env,object);
        wp::index(yaw,row,object)=angle;wp::index(active,row,object)=true;
        break;
    }
}
wp::index(actual,row)=(wp::int64)count;
''')
def _pack_native(task: int, bounds: wp.array4d(dtype=float), spawn_z: wp.array2d(dtype=float),
                 ids: wp.array(dtype=wp.int64), target: wp.array2d(dtype=float), goal: wp.array2d(dtype=float),
                 requested: wp.array(dtype=wp.int64), selected: wp.array2d(dtype=wp.int64),
                 draws: wp.array3d(dtype=float), candidates: wp.array4d(dtype=float),
                 eef: wp.array2d(dtype=float), hand_center: wp.array2d(dtype=float), hand_half: wp.array2d(dtype=float),
                 robot_low: wp.array3d(dtype=float), robot_high: wp.array3d(dtype=float),
                 robot_enabled: wp.array2d(dtype=bool), has_reservation: int, has_hand: int,
                 clearance: float, shelf_half_x: float, shelf_half_y: float, boundary_clearance: float,
                 local: wp.array3d(dtype=float), yaw: wp.array2d(dtype=float),
                 active: wp.array2d(dtype=bool), actual: wp.array(dtype=wp.int64)):
    ...


@wp.kernel(enable_backward=False, module='unique')
def _pack(bounds: wp.array4d(dtype=float), spawn_z: wp.array2d(dtype=float), ids: wp.array(dtype=wp.int64),
          target: wp.array2d(dtype=float), goal: wp.array2d(dtype=float), requested: wp.array(dtype=wp.int64),
          selected: wp.array2d(dtype=wp.int64), draws: wp.array3d(dtype=float), candidates: wp.array4d(dtype=float),
          eef: wp.array2d(dtype=float), hand_center: wp.array2d(dtype=float), hand_half: wp.array2d(dtype=float),
          robot_low: wp.array3d(dtype=float), robot_high: wp.array3d(dtype=float),
          robot_enabled: wp.array2d(dtype=bool), has_reservation: int, has_hand: int, clearance: float,
          shelf_half_x: float, shelf_half_y: float, boundary_clearance: float,
          local: wp.array3d(dtype=float), yaw: wp.array2d(dtype=float), active: wp.array2d(dtype=bool),
          actual: wp.array(dtype=wp.int64)):
    _pack_native(wp.tid(), bounds, spawn_z, ids, target, goal, requested, selected, draws, candidates,
                 eef, hand_center, hand_half, robot_low, robot_high, robot_enabled,
                 has_reservation, has_hand, clearance, shelf_half_x, shelf_half_y, boundary_clearance,
                 local, yaw, active, actual)


_pack.module.options['fuse_fp'] = False


def pack_goal_spawn(bounds, spawn_z, ids, target, goal, requested, selected, draws, candidates,
                    reservation, clearance, *, shelf_half_extents=(.2, .5), boundary_clearance=None):
    """Launch one row kernel on Torch's stream, including final root poses."""
    n, device = len(ids), bounds.device
    empty = bounds.new_empty(n, 2)
    boxes = bounds.new_empty(n, 0, 2)
    flags = torch.empty(n, 0, device=device, dtype=torch.bool)
    reserve = reservation or {}
    local = bounds.new_empty(n, 17, 3)
    yaw = bounds.new_empty(n, 17)
    active = torch.empty(n, 17, device=device, dtype=torch.bool)
    actual = torch.empty(n, device=device, dtype=torch.long)
    values = (bounds, spawn_z, ids, target, goal, requested, selected, draws, candidates,
              reserve.get('eef', empty), reserve.get('hand_center', empty), reserve.get('hand_half', empty),
              reserve.get('robot_low', boxes), reserve.get('robot_high', boxes),
              reserve.get('robot_enabled', flags))
    wp.init()
    inputs = [wp.from_torch(value.contiguous()) for value in values]
    inputs += [int(reservation is not None), int('hand_center' in reserve and 'hand_half' in reserve), clearance]
    inputs += [*shelf_half_extents, clearance if boundary_clearance is None else boundary_clearance]
    inputs += [wp.from_torch(value) for value in (local, yaw, active, actual)]
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if bounds.is_cuda else None
    wp.launch(_pack, dim=n, inputs=inputs, device=str(device), stream=stream)
    return local, yaw, active, actual
