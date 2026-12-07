"""Isaac-free grid scenario parsing and a reviewable SVG plan."""
import copy
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

KINDS = ('random', 'cylinder', 'cube', 'mug', 'bottle', '003_cracker_box',
         '004_sugar_box', '005_tomato_soup_can', '002_master_chef_can')
# Viewed from above with the robot at the bottom: up is shelf -X, right is +Y.
DIRECTIONS = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1),
              'up-left': (-1, -1), 'up-right': (-1, 1),
              'down-left': (1, -1), 'down-right': (1, 1)}
DEFAULT_TRANSITION = dict(radius_m=.03, goal_delay_s=1., stationary_s=3., stationary_radius_m=.05,
                          linear_limit_m_s=.02, angular_limit_rad_s=.25, timeout_s=10.)

def number(value, name, minimum=None, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name}: finite number required')
    if minimum is not None and (value <= minimum if strict else value < minimum):
        raise ValueError(f'{name}: must be {">" if strict else ">="} {minimum}')
    return value

def pair(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name}: expected two numbers')
    return [number(v, name) for v in value]

def cell_xy(grid, cell):
    row, col = pair(cell, 'cell [row,column]')
    if int(row) != row or int(col) != col or not 0 <= row < grid['rows'] or not 0 <= col < grid['columns']:
        raise ValueError(f'Cell {cell} is outside the grid (zero-based rows/columns)')
    return [grid['x_min']+(row+.5)*(grid['x_max']-grid['x_min'])/grid['rows'],
            grid['y_min']+(col+.5)*(grid['y_max']-grid['y_min'])/grid['columns']]

def goal_xy(stage, current_xy):
    if 'goal_xy' in stage:
        return list(stage['goal_xy'])
    dx, dy = stage['direction_vector']
    return [current_xy[0]+dx*stage['distance_m'], current_xy[1]+dy*stage['distance_m']]


def training_grid_bounds(plan, cooked_bounds, edge_clearance=.02, workspace_inset=.02):
    """Intersection of native V5 root workspaces for every configured body.

    Same rotated XY offsets/extents as RevisionRandomYawSpawnLayout.workspace_bounds.
    cooked_bounds must already include the actual sampled shape and scale.
    """
    lower, upper = [-float('inf')]*2, [float('inf')]*2
    per_object = []
    margin = edge_clearance+workspace_inset
    for obj, bounds in zip(plan['objects'], cooked_bounds):
        angle=math.radians(obj['yaw_deg']);c,s=math.cos(angle),math.sin(angle)
        offset=[(bounds[0][i]+bounds[1][i])/2 for i in range(2)]
        half=[(bounds[1][i]-bounds[0][i])/2 for i in range(2)]
        shift=[c*offset[0]-s*offset[1],s*offset[0]+c*offset[1]]
        extent=[abs(c)*half[0]+abs(s)*half[1],abs(s)*half[0]+abs(c)*half[1]]
        lo=[-shelf+extent[i]+margin-shift[i] for i,shelf in enumerate((.2,.5))]
        hi=[shelf-extent[i]-margin-shift[i] for i,shelf in enumerate((.2,.5))]
        lower=[max(lower[i],lo[i]) for i in range(2)]
        upper=[min(upper[i],hi[i]) for i in range(2)]
        per_object.append(dict(id=obj['id'],lower=lo,upper=hi))
    grid=plan['grid']
    if any(grid[a+'_min'] < lower[i]-1e-6 or grid[a+'_max'] > upper[i]+1e-6 for i,a in enumerate(('x','y'))):
        raise ValueError(f'Grid exceeds V5 training root workspace: allowed X {lower[0]:.4f}..{upper[0]:.4f}, Y {lower[1]:.4f}..{upper[1]:.4f}; shrink grid or object scales')
    return dict(lower=lower,upper=upper,edge_clearance_m=edge_clearance,
                workspace_inset_m=workspace_inset,per_object=per_object)

def load_plan(path, count=None, timeout=None):
    plan = copy.deepcopy(json.loads(Path(path).read_text(encoding='utf-8-sig')))
    grid = plan['grid']
    for key in ('rows', 'columns'):
        value = number(grid[key], key, 0, True)
        if int(value) != value or value > 100: raise ValueError(f'{key}: integer 1..100 required')
    for axis, limit in (('x', .2), ('y', .5)):
        lo, hi = number(grid[axis+'_min'], axis+'_min'), number(grid[axis+'_max'], axis+'_max')
        if not -limit <= lo < hi <= limit: raise ValueError(f'{axis} grid bounds exceed the shelf')
    objects = plan['objects']
    if not 1 <= len(objects) <= 17: raise ValueError('Specify 1..17 objects')
    names = set()
    for obj in objects:
        if not isinstance(obj['id'], str) or not obj['id'] or obj['id'] in names:
            raise ValueError('Object ids must be nonempty unique strings')
        names.add(obj['id'])
        if ('cell' in obj) == ('xy' in obj): raise ValueError('Object needs exactly one of cell or xy')
        obj['xy'] = cell_xy(grid, obj['cell']) if 'cell' in obj else pair(obj['xy'], 'object xy')
        if not grid['x_min'] <= obj['xy'][0] <= grid['x_max'] or not grid['y_min'] <= obj['xy'][1] <= grid['y_max']:
            raise ValueError(f"Object {obj['id']} is outside grid bounds")
        obj.setdefault('kind', 'cylinder')
        if obj['kind'] not in KINDS: raise ValueError(f"Unknown kind {obj['kind']}")
        obj.setdefault('scale', 1.)
        scale = [obj['scale'], obj['scale']] if isinstance(obj['scale'], (float,int)) else pair(obj['scale'], 'scale')
        if number(scale[0], 'scale', 0, True) > number(scale[1], 'scale', 0, True): raise ValueError('Invalid scale range')
        obj['scale'] = scale
        obj['yaw_deg'] = number(obj.get('yaw_deg', -90.), 'yaw_deg')
    stages = plan['stages']
    if not 1 <= len(stages) <= 5: raise ValueError('Specify 1..5 consecutive stages')
    if count is not None:
        if not 1 <= count <= len(stages): raise ValueError('--count must be 1..number of configured stages')
        stages = plan['stages'] = stages[:count]
    trans = dict(DEFAULT_TRANSITION, **plan.get('transition', {}))
    if timeout is not None: trans['timeout_s'] = timeout
    for key, value in trans.items():
        if key not in DEFAULT_TRANSITION: raise ValueError(f'Unknown transition option: {key}')
        number(value, key, 0, key in ('timeout_s', 'radius_m', 'stationary_s', 'stationary_radius_m'))
    plan['transition'] = trans
    # Slot zero is the first target: the native initial IK/reset expects that role.
    first = stages[0]['target']
    if first not in names: raise ValueError(f'Unknown target {first}')
    objects.sort(key=lambda obj: obj['id'] != first)
    slots = {obj['id']: i for i, obj in enumerate(objects)}
    expected = {obj['id']: list(obj['xy']) for obj in objects}
    warnings = []
    for stage in stages:
        if stage['target'] not in slots: raise ValueError(f"Unknown target {stage['target']}")
        stage['slot'] = slots[stage['target']]
        modes = sum(key in stage for key in ('goal_cell', 'goal_xy', 'direction'))
        if modes != 1: raise ValueError('Stage needs exactly one of goal_cell, goal_xy, direction')
        if 'goal_cell' in stage: stage['goal_xy'] = cell_xy(grid, stage['goal_cell'])
        elif 'goal_xy' in stage: stage['goal_xy'] = pair(stage['goal_xy'], 'goal_xy')
        else:
            direction = stage['direction']
            vector = DIRECTIONS[direction] if isinstance(direction, str) and direction in DIRECTIONS else pair(direction, 'direction')
            norm = math.hypot(*vector)
            if norm == 0: raise ValueError('Direction cannot be zero')
            stage['direction_vector'] = [v/norm for v in vector]
            number(stage['distance_m'], 'distance_m', 0, True)
        start = expected[stage['target']]
        goal = goal_xy(stage, start)
        if not grid['x_min'] <= goal[0] <= grid['x_max'] or not grid['y_min'] <= goal[1] <= grid['y_max']:
            raise ValueError(f"Planned goal for {stage['target']} leaves the grid")
        distance = math.dist(start, goal)
        if distance == 0: raise ValueError('Stage has zero planned movement')
        if not .05 <= distance <= .15: warnings.append(f"{stage['target']}: planned {distance:.3f}m outside v5 training 0.05..0.15m")
        stage['preview_start_xy'], stage['preview_goal_xy'] = list(start), goal
        expected[stage['target']] = goal
    plan['warnings'] = warnings
    return plan

def write_preview(plan, path):
    grid = plan['grid']; left, top, width, height = 70, 65, 1000, 400
    def point(xy):
        return (left+(xy[1]-grid['y_min'])/(grid['y_max']-grid['y_min'])*width,
                top+(xy[0]-grid['x_min'])/(grid['x_max']-grid['x_min'])*height)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="550" viewBox="0 0 1140 550">',
           '<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#ed693c"/></marker></defs>',
           '<rect width="1140" height="550" fill="#17232d"/>',
           '<g font-family="sans-serif" font-size="16" fill="#edf4f6"><text x="70" y="30">Grid plan — robot below / row 0 at back / column 0 at left</text>',
           f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="#f2ccb2"/>']
    for row in range(grid['rows']+1):
        y=top+height*row/grid['rows'];svg.append(f'<path d="M{left},{y} h{width}" stroke="#29758c"/>')
    for col in range(grid['columns']+1):
        x=left+width*col/grid['columns'];svg.append(f'<path d="M{x},{top} v{height}" stroke="#29758c"/>')
    for row in range(grid['rows']):
        for col in range(grid['columns']):
            x,y=point(cell_xy(grid,[row,col]));svg.append(f'<text x="{x-20}" y="{y-33}" fill="#6d7475">{row},{col}</text>')
    for obj in plan['objects']:
        x,y=point(obj['xy']);svg.append(f'<circle cx="{x}" cy="{y}" r="18" fill="#17617b"/><text x="{x+22}" y="{y+5}" fill="#17232d">{escape(obj["id"])}</text>')
    for i,stage in enumerate(plan['stages']):
        x,y=point(stage['preview_start_xy']);u,v=point(stage['preview_goal_xy'])
        svg.append(f'<path d="M{x},{y} L{u},{v}" stroke="#ed693c" stroke-width="3" marker-end="url(#a)"/><text x="{(x+u)/2}" y="{(y+v)/2-8}" fill="#ac3515">{i+1}</text>')
    svg.append('<text x="70" y="510">Arrows: planned goals. Direction offsets use the actual object pose at each stage.</text></g></svg>')
    Path(path).write_text('\n'.join(svg),encoding='utf-8')

class SwitchClock:
    def __init__(self, dt, options):
        self.dt, self.options = dt, options
        self.steps = self.still_steps = 0
        self.entry_step = self.reason = None

    def update(self, distance, linear_speed, angular_speed):
        self.steps += 1; p=self.options
        if distance < p['radius_m'] and self.entry_step is None: self.entry_step=self.steps
        near_and_still = (distance < p['stationary_radius_m']
                          and linear_speed <= p['linear_limit_m_s']
                          and angular_speed <= p['angular_limit_rad_s'])
        self.still_steps = self.still_steps+1 if near_and_still else 0
        if self.entry_step is not None and self.entry_elapsed+1e-9 >= p['goal_delay_s']: self.reason='goal_entry_delay'
        elif self.still_steps*self.dt+1e-9 >= p['stationary_s']: self.reason='stationary'
        elif self.steps*self.dt+1e-9 >= p['timeout_s']: self.reason='timeout'
        return self.reason

    @property
    def entry_elapsed(self):
        return 0. if self.entry_step is None else (self.steps-self.entry_step)*self.dt
