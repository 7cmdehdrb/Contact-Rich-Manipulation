"""Bottom-origin shelf objects for Final v1: cube, mug and capped bottle.

The mug has a hollow wall and handle made of convex pieces; the bottle has
separate body, shoulder, neck and cap. Neither uses a box/cylinder collision
proxy for the entire object. Legacy scanned props are reused unchanged.
"""

from collections.abc import Callable
import math
from pxr import Gf, UsdGeom, UsdPhysics
import isaaclab.sim as sim
from isaaclab.utils import configclass
from .contact_sweep_clutter_fusion_holding_osc_object_random_spawners import prop_variants
from .contact_sweep_clutter_fusion_holding_osc_object_random_geometry import flat_collision_mesh
from .realistic_materials import bind_role_materials, material_defaults


# V1-Object sections (height, X diameter, Y diameter) in mm, bottom to top.
PROFILE_RING_SIDES = 96
_TUMBLER = (
    (0, 38, 38), (1.2, 40, 40), (8, 42, 42), (11, 42.75, 42.75),
    (79, 59.75, 59.75), (82, 60.5, 60.5), (105, 66.25, 66.25),
    (108, 67, 67), (110, 68, 68), (114, 68, 68), (119, 67, 67), (120, 65, 65),
)
_OVAL_BOTTLE = (
    (0, 56, 26), (1.8, 60, 28), (5, 62, 29), (12, 64, 30), (38, 70, 34),
    (72, 74, 38), (85, 74, 38), (90, 73, 37.5), (94, 71, 36), (98, 66, 34),
    (101, 56, 30), (103, 44, 25), (104, 32, 22), (105, 32, 22),
    (118, 32, 22), (120, 29, 20),
)


def _widen_foot(profile, diameter, *, oval=False):
    """Remap lower rings continuously up to the first maximum diameter (mm)."""
    initial = profile[0][2]
    maximum = max(row[2] for row in profile)
    top = next(z for z, _, y in profile if y == maximum)
    rings = []
    for z, x, y in profile:
        if z <= top:
            y = diameter + (y - initial) * (maximum - diameter) / (maximum - initial)
            if not oval:
                x = y
        rings.append((z, x, y))
    return tuple(rings)


V4_PROFILES = {
    'tumbler': _TUMBLER, 'oval_bottle': _OVAL_BOTTLE,
    'tumbler_easy': _widen_foot(_TUMBLER, 54),
    'tumbler_medium': _widen_foot(_TUMBLER, 46),
    'oval_bottle_easy': _widen_foot(_OVAL_BOTTLE, 38, oval=True),
    'oval_bottle_medium': _widen_foot(_OVAL_BOTTLE, 32, oval=True),
}


def _elliptical_mesh(sections):
    """Loft closed, outward-facing rings in metres about the local Z axis."""
    n = PROFILE_RING_SIDES
    ring = [(math.cos(math.tau*i/n), math.sin(math.tau*i/n)) for i in range(n)]
    points = [(x*dx/2000, y*dy/2000, z/1000) for z, dx, dy in sections for x, y in ring]
    top = len(points) - n
    faces = [list(reversed(range(n))), list(range(top, top+n))]
    for start in range(0, top, n):
        for i in range(n):
            a, b = start+i, start+(i+1) % n
            faces.extend(((a, b, b+n), (a, b+n, a+n)))
    return points, [len(f) for f in faces], [index for f in faces for index in f]


def shelf_object_meshes(kind, cube_size=(0.08, 0.08, 0.08)):
    """Return closed convex pieces in metres, all supported at z=0."""
    pieces = []

    def box(size, center):
        points, counts, indices = flat_collision_mesh(size, 'box')
        pieces.append(([(x + center[0], y + center[1], z + center[2]) for x, y, z in points], counts, indices))

    def cylinder(radius, height, bottom, top_radius=None):
        points, counts, indices = flat_collision_mesh((2 * radius, 2 * radius, height), 'can')
        ratio = 1.0 if top_radius is None else top_radius / radius
        pieces.append(([(x * (ratio if z else 1), y * (ratio if z else 1), z + bottom)
                        for x, y, z in points], counts, indices))

    if kind in V4_PROFILES:
        rings = V4_PROFILES[kind]
        if kind.startswith('oval_bottle'):
            # Keep the cap separate so the convex body ends at the shoulder.
            pieces.extend((_elliptical_mesh(rings[:13]), _elliptical_mesh(rings[12:])))
        else:
            pieces.append(_elliptical_mesh(rings))
    elif kind == 'cube':
        if len(cube_size) != 3 or not all(math.isfinite(v) and v > 0 for v in cube_size):
            raise ValueError('cube_size must contain three positive finite dimensions')
        box(cube_size, (0, 0, 0))
    elif kind == 'bottle':
        cylinder(.03, .075, 0)
        cylinder(.03, .025, .075, top_radius=.012)
        cylinder(.012, .025, .100)
        cylinder(.014, .01, .125)
    elif kind == 'mug':
        # Center the complete body+handle envelope on the reporting origin.
        center_x, outer, inner, segments = -.012, .035, .029, 16
        points, counts, indices = flat_collision_mesh((2 * outer, 2 * outer, .006), 'can')
        pieces.append(([(x + center_x, y, z) for x, y, z in points], counts, indices))
        _, face_counts, face_indices = flat_collision_mesh((1, 1, 1), 'box')
        for i in range(segments):
            a, b = 2 * math.pi * i / segments, 2 * math.pi * (i + 1) / segments
            ring = [(r * math.cos(t) + center_x, r * math.sin(t))
                    for r, t in ((outer, a), (outer, b), (inner, b), (inner, a))]
            pieces.append(([(x, y, z) for z in (.006, .10) for x, y in ring], face_counts, face_indices))
        box((.03, .012, .012), (.033, 0, .02))
        box((.03, .012, .012), (.033, 0, .073))
        box((.012, .012, .065), (.048, 0, .02))
    else:
        raise ValueError(f'Unknown shelf object: {kind}')
    return pieces


def spawn_shelf_object(prim_path, cfg, translation=None, orientation=None, **kwargs):
    stage = sim.get_current_stage()
    root = sim.create_prim(prim_path, 'Xform', translation=translation, orientation=orientation)
    UsdGeom.Xform.Define(stage, prim_path + '/Geometry')
    for index, (points, counts, indices) in enumerate(shelf_object_meshes(cfg.kind, cfg.cube_size)):
        path = f'{prim_path}/Geometry/Part_{index}'
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*cfg.color)])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        sim.modify_collision_properties(path, cfg.collision_props)
    sim.define_rigid_body_properties(prim_path, cfg.rigid_props)
    sim.define_mass_properties(prim_path, cfg.mass_props)
    if cfg.activate_contact_sensors:
        sim.activate_contact_sensors(prim_path)
    bind_role_materials(stage, (prim_path,), prim_path + '/RealisticObjectMaterial',
                        .315, material_defaults(sim.RigidBodyMaterialCfg()))
    root.SetCustomDataByKey('final_object_kind', cfg.kind)
    return root


@configclass
class FinalShelfObjectCfg(sim.SpawnerCfg):
    func: Callable = spawn_shelf_object
    kind: str = 'mug'
    cube_size: tuple[float, float, float] = (0.08, 0.08, 0.08)
    color: tuple[float, float, float] = (.3, .65, .75)
    mass_props: sim.MassPropertiesCfg = sim.MassPropertiesCfg(mass=1.0)
    rigid_props: sim.RigidBodyPropertiesCfg = sim.RigidBodyPropertiesCfg()
    collision_props: sim.CollisionPropertiesCfg = sim.CollisionPropertiesCfg()
    activate_contact_sensors: bool = True


def final_prop_variants(original, target=False):
    """Target categories cylinder/cube/random have equal creation probability."""
    def procedural(kind):
        return FinalShelfObjectCfg(kind=kind, mass_props=original.mass_props.copy(),
            rigid_props=original.rigid_props.copy(), collision_props=original.collision_props.copy())

    random_props = prop_variants(original) + [procedural('mug'), procedural('bottle')]
    if not target:
        return random_props
    return ([original.copy() for _ in random_props]
            + [procedural('cube') for _ in random_props] + random_props)
