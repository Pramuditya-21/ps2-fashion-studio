import bpy
import bmesh
import math
import mathutils
import numpy as np
import os
import sys

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ["/tmp/ps2-fashion-studio", "male"]
out_dir = argv[0]
gender = argv[1] if len(argv) > 1 else "male"
assets_dir = os.path.join(out_dir, "assets")
os.makedirs(assets_dir, exist_ok=True)

gltf_in = f"/tmp/psx_explore/{gender}/scene.gltf"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=gltf_in)

for o in list(bpy.data.objects):
    if o.name.startswith("Icosphere"):
        bpy.data.objects.remove(o, do_unlink=True)

root_empty = next(o for o in bpy.data.objects if o.parent is None)
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
base_body = next(o for o in bpy.data.objects if o.type == 'MESH')
base_body.name = "BaseBody_Ref"

raw_zs = [v.co.z for v in base_body.data.vertices]
S = (max(raw_zs) - min(raw_zs)) / 1.820
X_MUL = 0.95 if gender == "female" else 1.00
Y_MUL = 0.87 if gender == "female" else 1.00

def V(xm, ym, zm):
    return mathutils.Vector((xm * X_MUL * S, ym * Y_MUL * S, zm * S))

vg_names = {vg.index: vg.name for vg in base_body.vertex_groups}
bone_verts_m = {}
for v in base_body.data.vertices:
    if v.groups:
        top_g = max(v.groups, key=lambda g: g.weight)
        cm = mathutils.Vector((v.co.x / (X_MUL * S), v.co.y / (Y_MUL * S), v.co.z / S))
        bone_verts_m.setdefault(vg_names[top_g.group], []).append(cm)

def bone_center(bname):
    pts = bone_verts_m[bname]
    return sum(pts, mathutils.Vector((0, 0, 0))) / len(pts)

c_uarm_l = bone_center('arm_l_010')
c_farm_l = bone_center('forearm_l_011')
c_hand_l = bone_center('hand_l_012')

def make_slot_material(name, rgba):
    mat = bpy.data.materials.new(name=name)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    n_out = nodes.new("ShaderNodeOutputMaterial")
    n_bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    n_bsdf.inputs["Base Color"].default_value = rgba
    n_bsdf.inputs["Roughness"].default_value = 0.94
    n_bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in n_bsdf.inputs:
        n_bsdf.inputs["Specular IOR Level"].default_value = 0.05
    links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
    return mat

MATS = {
    "Skin":     make_slot_material("Mat_Skin",     (0.76, 0.57, 0.45, 1.0)),
    "Top":      make_slot_material("Mat_Top",      (0.12, 0.13, 0.15, 1.0)),
    "Bottom":   make_slot_material("Mat_Bottom",   (0.40, 0.45, 0.30, 1.0)),
    "Shoes":    make_slot_material("Mat_Shoes",    (0.56, 0.49, 0.37, 1.0)),
    "Headwear": make_slot_material("Mat_Headwear", (0.36, 0.41, 0.31, 1.0)),
    "Shades":   make_slot_material("Mat_Shades",   (0.06, 0.07, 0.09, 1.0)),
    "Bag":      make_slot_material("Mat_Bag",      (0.17, 0.18, 0.20, 1.0)),
}

def make_mesh_part(name, bm, mat_key, smooth=True):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    while me.uv_layers:
        me.uv_layers.remove(me.uv_layers[0])
    me.uv_layers.new(name="UVMap")
    for p in me.polygons:
        p.use_smooth = smooth
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = base_body.parent
    obj.matrix_parent_inverse = base_body.matrix_parent_inverse.copy()
    obj.matrix_basis = base_body.matrix_basis.copy()
    obj.data.materials.append(MATS[mat_key])
    return obj

def set_weights(obj, weight_fn):
    used = set()
    per_v = []
    for v in obj.data.vertices:
        cm = mathutils.Vector((v.co.x / (X_MUL * S), v.co.y / (Y_MUL * S), v.co.z / S))
        wd = weight_fn(cm)
        tot = sum(wd.values()) or 1.0
        nw = {k: val / tot for k, val in wd.items() if val > 1e-4}
        used.update(nw.keys())
        per_v.append(nw)
    for bname in sorted(used):
        obj.vertex_groups.new(name=bname)
    for vi, nw in enumerate(per_v):
        for bname, wv in nw.items():
            obj.vertex_groups[bname].add([vi], float(wv), 'REPLACE')
    am = obj.modifiers.new(name="Armature", type='ARMATURE')
    am.object = arm

# =========================================================
# 1. SKIN MODULES (Smooth PS2 Gouraud Normals!)
# =========================================================
hand_head_bones = {
    'head_022', 'neck_021',
    'hand_l_012', 'thumb_01_l_00', 'thumb_02_l_013', 'thumb_03_l_014',
    'index_01_l_015', 'index_02_l_016', 'index_03_l_017',
    'fingers_01_l_018', 'fingers_02_l_019', 'fingers_03_l_020',
    'hand_r_026', 'thumb_01_r_027', 'thumb_02_r_028', 'thumb_03_r_029',
    'index_01_r_030', 'index_02_r_031', 'index_03_r_032',
    'fingers_01_r_033', 'fingers_02_r_034', 'fingers_03_r_035',
}

def extract_skin_subset(name, keep_fn, map_face=False):
    obj = base_body.copy()
    obj.data = base_body.data.copy()
    obj.name = name
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.clear()
    obj.data.materials.append(MATS["Skin"])

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    d = bm.verts.layers.deform.verify()
    del_f = []
    for f in bm.faces:
        cx = sum(v.co.x for v in f.verts) / (len(f.verts) * X_MUL * S)
        cz = sum(v.co.z for v in f.verts) / (len(f.verts) * S)
        bnames = set()
        for v in f.verts:
            dv = v[d]
            if dv:
                bnames.add(vg_names.get(max(dv.items(), key=lambda kv: kv[1])[0], ""))
        if not keep_fn(cx, cz, bnames):
            del_f.append(f)
    bmesh.ops.delete(bm, geom=del_f, context='FACES')
    bm.to_mesh(obj.data)
    bm.free()
    for p in obj.data.polygons:
        p.use_smooth = True

    while obj.data.uv_layers:
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    uv = obj.data.uv_layers.new(name="UVMap")
    for poly in obj.data.polygons:
        cz = sum(obj.data.vertices[vi].co.z for vi in poly.vertices) / (len(poly.vertices) * S)
        cy = sum(obj.data.vertices[vi].co.y for vi in poly.vertices) / (len(poly.vertices) * Y_MUL * S)
        is_face = map_face and (cz > 1.565) and (poly.normal.y < -0.18) and (cy < 0.04)
        for li in poly.loop_indices:
            vco = obj.data.vertices[obj.data.loops[li].vertex_index].co
            cox, coz = vco.x / (X_MUL * S), vco.z / S
            if is_face:
                tx = np.clip((cox - (-0.095)) / 0.190, 0.0, 1.0)
                tz = np.clip((coz - 1.565) / 0.220, 0.0, 1.0)
                u = 0.20 + tx * 0.60
                v = 0.08 + tz * 0.78
            else:
                u = 0.04 + np.clip((cox + 0.65) * 0.05, 0.0, 0.07)
                v = 0.84 + np.clip((coz - 0.9) * 0.06, 0.0, 0.08)
            uv.data[li].uv = (float(u), float(v))
    return obj

skin_head_hands = extract_skin_subset(
    "Skin_HeadHands",
    lambda cx, cz, bn: (
        (bool(bn & hand_head_bones) and not (bool(bn & {'head_022', 'neck_021'}) and abs(cx) > 0.105))
        or (cz > 1.565 and abs(cx) < 0.105)
    ) and not (0.11 < abs(cx) < 0.48),
    map_face=True
)

skin_forearms = extract_skin_subset(
    "Skin_Forearms",
    lambda cx, cz, bn: (
        abs(cx) >= 0.205 and abs(cx) <= 0.54
        and not (abs(cx) < 0.248 and cz > 1.438)
        and bool(bn & {'arm_l_010', 'arm_r_024', 'forearm_l_011', 'forearm_r_025'})
    ),
    map_face=False
)

# =========================================================
# 2. SEAMLESS SINGLE-MESH MANIFOLD TOP BUILDER WITH 3 SHOULDER VARIANTS!
#    shoulder_style:
#      - 'Squared' : Crisp horizontal acromion shoulder, high-cut armpit, slim-regular PS2 anatomy (Walter White ref)
#      - 'Drop'    : Wide horizontal 90s streetwear drop-shoulder + relaxed sleeve (Silent Hill "Black Dog" ref)
#      - 'Raglan'  : Sloped continuous raglan poncho-shell shoulder (previous Gorpcore slope)
# =========================================================
def smooth_step(edge0, edge1, x):
    t = np.clip((x - edge0) / max(1e-5, (edge1 - edge0)), 0.0, 1.0)
    return float(t * t * (3.0 - 2.0 * t))

def make_seamless_top_weights(include_hood_up=False, shoulder_style="Squared"):
    def wfn(cm):
        ax = abs(cm.x)
        side = 'l' if cm.x >= 0 else 'r'
        b_clav = 'clavicle_l_09' if side == 'l' else 'clavicle_r_023'
        b_arm  = 'arm_l_010' if side == 'l' else 'arm_r_024'
        b_farm = 'forearm_l_011' if side == 'l' else 'forearm_r_025'

        if include_hood_up and cm.z > 1.595 and ax < 0.17:
            th = smooth_step(1.595, 1.69, cm.z)
            return {'head_022': th, 'neck_021': (1.0 - th) * 0.7, 'spine_02_08': (1.0 - th) * 0.3}

        if ax < 0.105:
            if cm.z > 1.50:
                tn = smooth_step(1.50, 1.58, cm.z)
                return {'neck_021': tn * 0.65, 'spine_02_08': 1.0 - tn * 0.65}
            elif cm.z > 1.24:
                return {'spine_02_08': 1.0}
            elif cm.z > 1.02:
                ts = smooth_step(1.02, 1.24, cm.z)
                return {'spine_02_08': ts * 0.5, 'spine_01_07': 1.0 - ts * 0.5}
            else:
                tp = smooth_step(0.87, 1.02, cm.z)
                return {'spine_01_07': tp * 0.65, 'pelvis_02': 1.0 - tp * 0.65}

        if shoulder_style in ("Squared", "Drop"):
            # Keep the horizontal upper acromion ridge anchored to clavicle/spine so shoulder cap stays CRISP & LEVEL when arm drops!
            acromion_x = 0.212 if shoulder_style == "Squared" else 0.238
            pit_z = 1.352 if shoulder_style == "Squared" else 1.326
            if ax <= acromion_x + 0.003 and cm.z > 1.455:
                tc = smooth_step(0.105, acromion_x, ax)
                return {'spine_02_08': 1.0 - tc * 0.82, b_clav: tc * 0.76, b_arm: tc * 0.06}
            if ax < acromion_x - 0.012 and cm.z <= 1.455:
                # Torso side wall stays firmly on spine so chest never caves in when arms move
                if cm.z > 1.22:
                    ta = smooth_step(acromion_x - 0.050, acromion_x - 0.005, ax) * smooth_step(pit_z - 0.04, pit_z + 0.05, cm.z)
                    return {'spine_02_08': 1.0 - ta * 0.45, b_clav: ta * 0.25, b_arm: ta * 0.20}
                tp = smooth_step(0.87, 1.12, cm.z)
                return {'spine_01_07': tp * 0.75, 'pelvis_02': 1.0 - tp * 0.75}
            # Beyond acromion seam -> entire sleeve tube pivots cleanly as a straight cylinder with arm & forearm!
            t_arm = smooth_step(acromion_x + 0.003, acromion_x + 0.024, ax)
            t_elbow = smooth_step(0.335, 0.415, ax)
            w_clav = (1.0 - t_arm) * 0.65
            w_sp   = (1.0 - t_arm) * 0.35
            w_uarm = t_arm * (1.0 - t_elbow)
            w_farm = t_arm * t_elbow
            return {'spine_02_08': w_sp, b_clav: w_clav, b_arm: w_uarm, b_farm: w_farm}

        # Raglan sloped blend
        if ax < 0.305 and cm.z > 1.20:
            t_out = smooth_step(0.105, 0.285, ax)
            w_spine = (1.0 - t_out) * 0.75
            w_clav  = math.sin(t_out * math.pi) * 0.55 + (1.0 - t_out) * 0.25
            w_arm   = (t_out ** 1.35) * 0.95
            if cm.z < 1.31:
                low_f = smooth_step(1.20, 1.31, cm.z)
                w_arm *= low_f
                w_clav *= low_f
                w_spine += (1.0 - low_f)
            return {'spine_02_08': w_spine, b_clav: w_clav, b_arm: w_arm}

        if cm.z <= 1.20 and ax < 0.23:
            tp = smooth_step(0.87, 1.12, cm.z)
            return {'spine_01_07': tp * 0.75, 'pelvis_02': 1.0 - tp * 0.75}

        t_elbow = smooth_step(0.325, 0.415, ax)
        return {b_arm: 1.0 - t_elbow, b_farm: t_elbow}
    return wfn

def apply_top_uv(obj, z_min=0.88, z_max=1.55, x_half=0.22):
    uv = obj.data.uv_layers.active
    for poly in obj.data.polygons:
        cx = sum(obj.data.vertices[vi].co.x for vi in poly.vertices) / (len(poly.vertices) * X_MUL * S)
        cy = sum(obj.data.vertices[vi].co.y for vi in poly.vertices) / (len(poly.vertices) * Y_MUL * S)
        cz = sum(obj.data.vertices[vi].co.z for vi in poly.vertices) / (len(poly.vertices) * S)
        is_front_chest = (abs(cx) < x_half) and (poly.normal.y < -0.15) and (cy < 0.045) and (cz < z_max)
        for li in poly.loop_indices:
            vco = obj.data.vertices[obj.data.loops[li].vertex_index].co
            cox, coy, coz = vco.x / (X_MUL * S), vco.y / (Y_MUL * S), vco.z / S
            if is_front_chest:
                tx = np.clip((cox - (-x_half)) / (2.0 * x_half), 0.0, 1.0)
                tz = np.clip((coz - z_min) / max(1e-4, (z_max - z_min)), 0.0, 1.0)
                u = 0.15 + tx * 0.70
                v = 0.04 + tz * 0.92
            else:
                t1 = np.clip((abs(cox) + coy + 0.3) / 1.0, 0.0, 1.0)
                t2 = np.clip((coz - z_min) / 0.75, 0.0, 1.0)
                u = 0.28 + t1 * 0.14
                v = 0.08 + t2 * 0.44
            uv.data[li].uv = (float(u), float(v))

def build_manifold_top_bm(mode="hardshell", shoulder_style="Squared"):
    """
    mode: 'hardshell' | 'hoodup' | 'tee'
    shoulder_style: 'Squared' | 'Drop' | 'Raglan'
    """
    bm = bmesh.new()

    ring12_dirs = [
        ( 0.00, -1.00), (+0.54, -0.86), (+0.92, -0.44), (+1.00, +0.02),
        (+0.92, +0.48), (+0.54, +0.86), ( 0.00, +1.00), (-0.54, +0.86),
        (-0.92, +0.48), (-1.00, +0.02), (-0.92, -0.44), (-0.54, -0.86),
    ]

    is_tee = (mode == "tee")
    z_hem = 0.875 if is_tee else 0.890

    if shoulder_style == "Squared":
        # Tailored Set-In proportions (Walter White / Classic PS2 Shirt): trimmer chest, high-cut armpit z=1.352!
        torso_levels = [
            (z_hem, +0.026, 0.178 if is_tee else 0.180, 0.132, 0.132),
            (1.045, +0.028, 0.174, 0.134, 0.134),
            (1.205, +0.038, 0.182, 0.144, 0.144),
            (1.352, +0.052, 0.184, 0.146, 0.148),  # High-cut set-in armpit!
        ]
        sh_x, sh_z = 0.212, 1.498     # Crisp horizontal acromion corner!
        ah_x, ah_z = 0.204, 1.432     # Vertical set-in armscye seam!
    elif shoulder_style == "Drop":
        # 90s Streetwear Drop-Shoulder proportions (Silent Hill "Black Dog" Tee): wide horizontal shoulder + relaxed chest!
        torso_levels = [
            (z_hem, +0.026, 0.192, 0.140, 0.140),
            (1.045, +0.030, 0.194, 0.144, 0.144),
            (1.195, +0.040, 0.200, 0.150, 0.150),
            (1.328, +0.050, 0.204, 0.152, 0.154),  # Clean streetwear drop armpit
        ]
        sh_x, sh_z = 0.238, 1.484     # Extended horizontal drop-shoulder seam!
        ah_x, ah_z = 0.226, 1.412
    else:
        # Raglan Sloped (existing wide poncho-raglan slope)
        torso_levels = [
            (z_hem, +0.026, 0.200 if is_tee else 0.194, 0.146, 0.144),
            (1.035, +0.030, 0.206, 0.150, 0.148),
            (1.175, +0.038, 0.212, 0.154, 0.152),
            (1.295, +0.048, 0.214, 0.156, 0.156),
        ]
        sh_x, sh_z = 0.182, 1.472
        ah_x, ah_z = 0.198, 1.405

    t_rings = []
    for z, cy, rx, ryf, ryb in torso_levels:
        rv = []
        for dx, dy in ring12_dirs:
            ry = ryf if dy < 0 else ryb
            rv.append(bm.verts.new(V(dx * rx, cy + dy * ry, z)))
        t_rings.append(rv)

    for ri in range(len(t_rings) - 1):
        r0, r1 = t_rings[ri], t_rings[ri + 1]
        for i in range(12):
            ni = (i + 1) % 12
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))

    hem_inner = []
    for dx, dy in ring12_dirs:
        hem_inner.append(bm.verts.new(V(dx * 0.162, +0.026 + dy * 0.116, z_hem + 0.008)))
    for i in range(12):
        ni = (i + 1) % 12
        bm.faces.new((t_rings[0][ni], t_rings[0][i], hem_inner[i], hem_inner[ni]))

    A = t_rings[-1]

    yoke_z = 1.445 if shoulder_style == "Squared" else (1.435 if shoulder_style == "Drop" else 1.415)
    yoke_x = 0.118 if shoulder_style in ("Squared", "Drop") else 0.112
    yoke_yf = 0.136 if shoulder_style == "Squared" else 0.144
    yoke_yb = 0.142 if shoulder_style == "Squared" else 0.150

    U_fc  = bm.verts.new(V( 0.000,   +0.052 - yoke_yf,        yoke_z))
    U_fl  = bm.verts.new(V(+yoke_x,  +0.052 - yoke_yf * 0.86, yoke_z + 0.008))
    U_fr  = bm.verts.new(V(-yoke_x,  +0.052 - yoke_yf * 0.86, yoke_z + 0.008))

    U_bc  = bm.verts.new(V( 0.000,   +0.058 + yoke_yb,        yoke_z + 0.005))
    U_bl  = bm.verts.new(V(+yoke_x,  +0.058 + yoke_yb * 0.86, yoke_z + 0.012))
    U_br  = bm.verts.new(V(-yoke_x,  +0.058 + yoke_yb * 0.86, yoke_z + 0.012))

    Ah_fl = bm.verts.new(V(+ah_x, +0.055 - 0.066, ah_z))
    Ah_bl = bm.verts.new(V(+ah_x, +0.058 + 0.074, ah_z + 0.003))
    S_l   = bm.verts.new(V(+sh_x, +0.072,         sh_z))

    Ah_fr = bm.verts.new(V(-ah_x, +0.055 - 0.066, ah_z))
    Ah_br = bm.verts.new(V(-ah_x, +0.058 + 0.074, ah_z + 0.003))
    S_r   = bm.verts.new(V(-sh_x, +0.072,         sh_z))

    bm.faces.new((A[0],  A[1],  U_fl,  U_fc))
    bm.faces.new((A[1],  A[2],  Ah_fl, U_fl))
    bm.faces.new((A[11], A[0],  U_fc,  U_fr))
    bm.faces.new((A[10], A[11], U_fr,  Ah_fr))

    bm.faces.new((A[4], A[5], U_bl, Ah_bl))
    bm.faces.new((A[5], A[6], U_bc, U_bl))
    bm.faces.new((A[6], A[7], U_br, U_bc))
    bm.faces.new((A[7], A[8], Ah_br, U_br))

    n_rx  = 0.088 if is_tee else 0.100
    n_ryf = 0.088 if is_tee else 0.104
    n_ryb = 0.094 if is_tee else 0.110
    n_cy  = +0.056
    n_z   = 1.505 if is_tee else 1.514
    N = [
        bm.verts.new(V( 0.000,        n_cy - n_ryf,        n_z - (0.022 if is_tee else 0.0))),
        bm.verts.new(V(+0.72 * n_rx,  n_cy - 0.72 * n_ryf, n_z - (0.008 if is_tee else 0.0))),
        bm.verts.new(V(+1.00 * n_rx,  n_cy + 0.02,         n_z + 0.006)),
        bm.verts.new(V(+0.72 * n_rx,  n_cy + 0.74 * n_ryb, n_z + 0.008)),
        bm.verts.new(V( 0.000,        n_cy + n_ryb,        n_z + 0.010)),
        bm.verts.new(V(-0.72 * n_rx,  n_cy + 0.74 * n_ryb, n_z + 0.008)),
        bm.verts.new(V(-1.00 * n_rx,  n_cy + 0.02,         n_z + 0.006)),
        bm.verts.new(V(-0.72 * n_rx,  n_cy - 0.72 * n_ryf, n_z - (0.008 if is_tee else 0.0))),
    ]

    bm.faces.new((U_fc, U_fl, N[1], N[0]))
    bm.faces.new((U_fr, U_fc, N[0], N[7]))
    bm.faces.new((U_fl, Ah_fl, S_l, N[2], N[1]))
    bm.faces.new((Ah_bl, U_bl, N[3], N[2], S_l))
    bm.faces.new((U_bl, U_bc, N[4], N[3]))
    bm.faces.new((U_bc, U_br, N[5], N[4]))
    bm.faces.new((S_r, Ah_fr, U_fr, N[7], N[6]))
    bm.faces.new((U_br, Ah_br, S_r, N[6], N[5]))

    def extrude_seamless_sleeve(armhole_loop, side_sign):
        p_wr = mathutils.Vector((0.528, c_hand_l.y + 0.004, c_hand_l.z + 0.016))
        if shoulder_style == "Squared":
            # Straight collinear PS2 set-in sleeve tube (Walter White / classic PS2 fit — zero mid-bicep puff!)
            p_sh = mathutils.Vector((0.208, c_uarm_l.y + 0.004, 1.425))
            def sl_pt(xa):
                t = (xa - 0.208) / (0.528 - 0.208)
                p = p_sh.lerp(p_wr, t)
                return mathutils.Vector((xa * side_sign, p.y, p.z))
            if is_tee:
                stations = [
                    (sl_pt(0.276), 0.064, 0.066),
                    (sl_pt(0.336), 0.060, 0.062),
                ]
            else:
                stations = [
                    (sl_pt(0.276), 0.068, 0.070),
                    (sl_pt(0.368), 0.062, 0.064),
                    (sl_pt(0.458), 0.056, 0.058),
                    (sl_pt(0.528), 0.048, 0.049),
                ]
        elif shoulder_style == "Drop":
            # Straight 90s Streetwear "Black Dog" drop-sleeve cylinder!
            p_sh = mathutils.Vector((0.232, c_uarm_l.y + 0.004, 1.406))
            def sl_pt(xa):
                t = (xa - 0.232) / (0.528 - 0.232)
                p = p_sh.lerp(p_wr, t)
                return mathutils.Vector((xa * side_sign, p.y, p.z))
            if is_tee:
                stations = [
                    (sl_pt(0.298), 0.076, 0.078),
                    (sl_pt(0.364), 0.073, 0.075),
                ]
            else:
                stations = [
                    (sl_pt(0.298), 0.080, 0.082),
                    (sl_pt(0.378), 0.074, 0.076),
                    (sl_pt(0.462), 0.066, 0.068),
                    (sl_pt(0.528), 0.052, 0.053),
                ]
        else:
            # Raglan wide shell
            if is_tee:
                stations = [
                    (mathutils.Vector((0.255 * side_sign, c_uarm_l.y + 0.004, c_uarm_l.z + 0.025)), 0.096, 0.100),
                    (mathutils.Vector((0.342 * side_sign, c_uarm_l.y + 0.002, c_uarm_l.z - 0.048)), 0.094, 0.096),
                ]
            else:
                stations = [
                    (mathutils.Vector((0.255 * side_sign, c_uarm_l.y + 0.004, c_uarm_l.z + 0.022)), 0.094, 0.098),
                    (mathutils.Vector((0.355 * side_sign, (c_uarm_l.y + c_farm_l.y)*0.5 + 0.008, (c_uarm_l.z + c_farm_l.z)*0.5 - 0.008)), 0.086, 0.088),
                    (mathutils.Vector((0.455 * side_sign, c_farm_l.y, c_farm_l.z - 0.008)), 0.075, 0.076),
                    (mathutils.Vector((0.528 * side_sign, c_hand_l.y + 0.004, c_hand_l.z + 0.016)), 0.056, 0.056),
                ]

        arm_dir = (stations[-1][0] - mathutils.Vector((0.19 * side_sign, +0.06, 1.41))).normalized()
        world_back = mathutils.Vector((0, 1, 0))
        e_up = world_back.cross(arm_dir * side_sign).normalized()
        if e_up.z < 0:
            e_up = -e_up
        e_back = (arm_dir * side_sign).cross(e_up).normalized()
        if e_back.y < 0:
            e_back = -e_back

        hex_dirs = [
            ( 0.00, +1.00), (-0.87, +0.50), (-0.87, -0.50),
            ( 0.00, -1.00), (+0.87, -0.50), (+0.87, +0.50),
        ]

        prev_ring = armhole_loop
        all_sleeve_verts = []
        for pt, ry, rz in stations:
            rv = []
            for db, du in hex_dirs:
                pos = pt + e_back * (db * ry) + e_up * (du * rz)
                v = bm.verts.new(V(*pos))
                rv.append(v)
                all_sleeve_verts.append(v)
            for i in range(6):
                ni = (i + 1) % 6
                if side_sign > 0:
                    bm.faces.new((prev_ring[i], prev_ring[ni], rv[ni], rv[i]))
                else:
                    bm.faces.new((prev_ring[ni], prev_ring[i], rv[i], rv[ni]))
            prev_ring = rv

        cuff_in = []
        pt_end, ry_end, rz_end = stations[-1]
        for db, du in hex_dirs:
            pos_in = (pt_end - arm_dir * 0.012) + e_back * (db * ry_end * 0.76) + e_up * (du * rz_end * 0.76)
            cuff_in.append(bm.verts.new(V(*pos_in)))
        for i in range(6):
            ni = (i + 1) % 6
            if side_sign > 0:
                bm.faces.new((prev_ring[i], prev_ring[ni], cuff_in[ni], cuff_in[i]))
            else:
                bm.faces.new((prev_ring[ni], prev_ring[i], cuff_in[i], cuff_in[ni]))
        return all_sleeve_verts

    s_verts_l = extrude_seamless_sleeve([S_l, Ah_fl, A[2], A[3], A[4], Ah_bl], +1.0)
    s_verts_r = extrude_seamless_sleeve([S_r, Ah_fr, A[10], A[9], A[8], Ah_br], -1.0)

    hood_relax_verts = []
    if mode == "tee":
        c_top = []
        for nv in N:
            cm = mathutils.Vector((nv.co.x / (X_MUL * S), nv.co.y / (Y_MUL * S), nv.co.z / S))
            nx = cm.x * 0.84
            ny = +0.055 + (cm.y - 0.055) * 0.84
            nz = cm.z + 0.018
            c_top.append(bm.verts.new(V(nx, ny, nz)))
        for i in range(8):
            ni = (i + 1) % 8
            bm.faces.new((N[i], N[ni], c_top[ni], c_top[i]))

    elif mode == "hardshell":
        # Structured funnel storm collar stopping cleanly right below the chin (mouth & jaw 100% visible!)
        c_mid, c_top, c_in = [], [], []
        col_dirs = [
            ( 0.00, -1.00), (+0.72, -0.72), (+1.00, +0.02), (+0.74, +0.74),
            ( 0.00, +1.00), (-0.74, +0.74), (-1.00, +0.02), (-0.72, -0.72),
        ]
        for dx, dy in col_dirs:
            back_roll = 0.032 if dy > 0.4 else 0.0
            c_mid.append(bm.verts.new(V(dx * (0.106 + back_roll * 0.25), +0.052 + dy * (0.106 if dy < 0 else 0.116 + back_roll), 1.546)))
            c_top.append(bm.verts.new(V(dx * 0.102, +0.050 + dy * (0.102 if dy < 0 else 0.112 + back_roll * 0.35), 1.578 + (0.006 if dy > 0.3 else 0.0))))
            c_in.append(bm.verts.new(V(dx * 0.084, +0.052 + dy * (0.086 if dy < 0 else 0.094), 1.564)))
        for i in range(8):
            ni = (i + 1) % 8
            bm.faces.new((N[i], N[ni], c_mid[ni], c_mid[i]))
            bm.faces.new((c_mid[i], c_mid[ni], c_top[ni], c_top[i]))
            bm.faces.new((c_top[i], c_top[ni], c_in[ni], c_in[i]))
        hood_relax_verts.extend(c_mid)

    elif mode == "hoodup":
        col_dirs = [
            ( 0.00, -1.00), (+0.72, -0.72), (+1.00, +0.02), (+0.74, +0.74),
            ( 0.00, +1.00), (-0.74, +0.74), (-1.00, +0.02), (-0.72, -0.72),
        ]
        C = []
        for dx, dy in col_dirs:
            C.append(bm.verts.new(V(dx * 0.108, +0.055 + dy * (0.108 if dy < 0 else 0.132), 1.592)))
        for i in range(8):
            ni = (i + 1) % 8
            bm.faces.new((N[i], N[ni], C[ni], C[i]))

        arc7_dirs = [
            (+0.76, -0.68), (+1.00, -0.05), (+0.78, +0.68), ( 0.00, +1.00),
            (-0.78, +0.68), (-1.00, -0.05), (-0.76, -0.68),
        ]
        prev_arc = [C[1], C[2], C[3], C[4], C[5], C[6], C[7]]
        hood_arcs = [
            (1.665, +0.058, 0.128, 0.118, 0.156),
            (1.745, +0.056, 0.132, 0.126, 0.162),
            (1.812, +0.050, 0.118, 0.145, 0.148),
        ]
        built_arcs = []
        for z, cy, rx, ryf, ryb in hood_arcs:
            cur_arc = []
            for dx, dy in arc7_dirs:
                cur_arc.append(bm.verts.new(V(dx * rx, cy + dy * (ryf if dy < 0 else ryb), z)))
            for k in range(6):
                bm.faces.new((prev_arc[k], prev_arc[k+1], cur_arc[k+1], cur_arc[k]))
            prev_arc = cur_arc
            built_arcs.append(cur_arc)
            hood_relax_verts.extend(cur_arc)

        top_arc = built_arcs[-1]
        B_peak = bm.verts.new(V(0.000, -0.124, 1.802))
        crown_ring_1 = [B_peak] + top_arc

        crown_ring_2 = []
        for dx, dy in col_dirs:
            crown_ring_2.append(bm.verts.new(V(dx * 0.072, +0.044 + dy * (0.095 if dy < 0 else 0.098), 1.858)))
        for i in range(8):
            ni = (i + 1) % 8
            bm.faces.new((crown_ring_1[i], crown_ring_1[ni], crown_ring_2[ni], crown_ring_2[i]))

        crown_tip = bm.verts.new(V(0.000, +0.046, 1.874))
        for i in range(8):
            ni = (i + 1) % 8
            bm.faces.new((crown_ring_2[i], crown_ring_2[ni], crown_tip))
        hood_relax_verts.extend(crown_ring_2 + [crown_tip])

    if shoulder_style == "Raglan":
        # Smooth Raglan slope
        relax_set = list({
            U_fc, U_fl, U_fr, U_bc, U_bl, U_br,
            Ah_fl, Ah_bl, S_l, Ah_fr, Ah_br, S_r,
            A[1], A[2], A[3], A[4], A[5], A[7], A[8], A[9], A[10], A[11],
            *s_verts_l[:6], *s_verts_r[:6], *hood_relax_verts
        })
        bmesh.ops.smooth_vert(bm, verts=relax_set, factor=0.36, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    else:
        # PIN S_l & S_r on Squared & Drop-Boxy so the horizontal acromion shoulder line stays 100% crisp & structured!
        relax_set = list({
            U_fc, U_fl, U_fr, U_bc, U_bl, U_br,
            Ah_fl, Ah_bl, Ah_fr, Ah_br, *hood_relax_verts
        })
        if relax_set:
            bmesh.ops.smooth_vert(bm, verts=relax_set, factor=0.18, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    return bm

# Build ALL 3 Shoulder Variants x 3 Top Types = 9 seamless Top modules!
for sh_style in ("Squared", "Drop", "Raglan"):
    suffix = "" if sh_style == "Raglan" else f"_{sh_style}"
    # Wait: keep clear explicit names Top_<Type>_<Shoulder> AND keep Top_<Type> alias? Even cleaner:
    # Name all 9 explicitly: Top_Hardshell_Squared, Top_Hardshell_Drop, Top_Hardshell_Raglan, etc.!
    for mode_key, base_name, z_lo, z_hi, has_hood in [
        ("hardshell", "Top_Hardshell",   0.890, 1.56, False),
        ("hoodup",    "Top_HoodUpShell", 0.890, 1.56, True),
        ("tee",       "Top_BoxyTee",     0.875, 1.51, False),
    ]:
        full_name = f"{base_name}_{sh_style}"
        obj_t = make_mesh_part(full_name, build_manifold_top_bm(mode_key, sh_style), "Top", smooth=True)
        apply_top_uv(obj_t, z_lo, z_hi, 0.22)
        set_weights(obj_t, make_seamless_top_weights(include_hood_up=has_hood, shoulder_style=sh_style))

# =========================================================
# 3. SEAMLESS SINGLE-MESH BIFURCATED TROUSERS BUILDER!
#    Left & Right legs merge smoothly across a curved 3-point Crotch Saddle (x=0)
#    into ONE continuous 12-vertex Hip & Tapered Waistband Ring!
#    ZERO separate pelvis box! ZERO saw-teeth poking through jacket!
# =========================================================
def seamless_pants_weights(cm):
    ax = abs(cm.x)
    b_thigh = 'thigh_l_03' if cm.x >= 0 else 'thigh_r_036'
    b_calf  = 'calf_l_04' if cm.x >= 0 else 'calf_r_037'
    # Smooth hip & crotch saddle blend across pelvis + left/right thigh!
    if cm.z > 0.72:
        t_pelvis = smooth_step(0.72, 0.89, cm.z)
        # Near center seam (ax < 0.05), blend Left & Right thigh slightly so crotch never pinches when walking!
        if ax < 0.055:
            lt = 0.5 + (cm.x / 0.11)
            w_th = 1.0 - t_pelvis
            return {'pelvis_02': t_pelvis, 'thigh_l_03': w_th * lt, 'thigh_r_036': w_th * (1.0 - lt)}
        return {'pelvis_02': t_pelvis, b_thigh: 1.0 - t_pelvis}
    t_knee = smooth_step(0.41, 0.56, cm.z)
    return {b_thigh: t_knee, b_calf: 1.0 - t_knee}

def apply_bottom_uv(obj, x_half=0.31, z_min=0.065, z_max=0.95):
    uv = obj.data.uv_layers.active
    for poly in obj.data.polygons:
        for li in poly.loop_indices:
            vco = obj.data.vertices[obj.data.loops[li].vertex_index].co
            cox, coz = vco.x / (X_MUL * S), vco.z / S
            tx = np.clip((cox - (-x_half)) / (2.0 * x_half), 0.0, 1.0)
            tz = np.clip((coz - z_min) / max(1e-4, (z_max - z_min)), 0.0, 1.0)
            uv.data[li].uv = (float(0.03 + tx * 0.94), float(0.03 + tz * 0.94))

def build_manifold_pants_bm(leg_profile, add_extruded_cargo=False, hip_dims=(0.184, 0.128, 0.136)):
    """
    8-vertex leg rings:
      0: Front         ( 0.00, -1.00)
      1: Front-Outer   (+0.71, -0.71)
      2: Outer         (+1.00,  0.00)
      3: Back-Outer    (+0.71, +0.71)
      4: Back          ( 0.00, +1.00)
      5: Back-Inner    (-0.71, +0.71)
      6: Inner         (-1.00,  0.00)
      7: Front-Inner   (-0.71, -0.71)
    At ri=0 (crotch split z=0.765), L[7]==R[7]==C_front, L[6]==R[6]==C_mid, L[5]==R[5]==C_back!
    Above ri=0, the unified 12-vertex loop [C_front, L[0..4], C_back, R[4..0]] extrudes cleanly
    into Hip Ring (z=0.855) and Tapered Waistband (z=0.945, tucked inside jacket hem!).
    """
    bm = bmesh.new()

    leg8_dirs = [
        ( 0.00, -1.00), (+0.71, -0.71), (+1.00,  0.00), (+0.71, +0.71),
        ( 0.00, +1.00), (-0.71, +0.71), (-1.00,  0.00), (-0.71, -0.71),
    ]

    # Shared 3-vertex curved Crotch Saddle on x=0!
    z0, cx0, cy0, rx0, ryf0, ryb0 = leg_profile[0]
    C_front = bm.verts.new(V(0.000, cy0 - ryf0 * 0.92, z0 + 0.018))
    C_mid   = bm.verts.new(V(0.000, cy0 + 0.005,       z0 - 0.018))  # Smooth rounded crotch saddle!
    C_back  = bm.verts.new(V(0.000, cy0 + ryb0 * 0.94, z0 + 0.018))

    def make_leg_rings(side_sign):
        rings = []
        # Ring 0 at crotch split shares C_back (idx 5), C_mid (idx 6), C_front (idx 7)!
        r_top = []
        for idx in range(5):
            dx, dy = leg8_dirs[idx]
            ry = ryf0 if dy < 0 else ryb0
            r_top.append(bm.verts.new(V((cx0 + dx * rx0) * side_sign, cy0 + dy * ry, z0)))
        r_top.extend([C_back, C_mid, C_front])
        rings.append(r_top)

        # Lower leg rings ri=1..end
        for ri, (z, cx_abs, cy, rx, ryf, ryb) in enumerate(leg_profile[1:], start=1):
            rv = []
            for si, (dx, dy) in enumerate(leg8_dirs):
                ry = ryf if dy < 0 else ryb
                # Gentle inner-thigh clearance taper near upper thigh
                inward_scale = 0.88 if (ri == 1 and dx < -0.3) else 1.0
                rv.append(bm.verts.new(V((cx_abs + dx * rx * inward_scale) * side_sign, cy + dy * ry, z)))
            rings.append(rv)

        cargo_faces = []
        for ri in range(len(rings) - 1):
            r0, r1 = rings[ri], rings[ri + 1]
            for si in range(8):
                nsi = (si + 1) % 8
                if side_sign > 0:
                    f = bm.faces.new((r0[si], r0[nsi], r1[nsi], r1[si]))
                else:
                    f = bm.faces.new((r0[nsi], r0[si], r1[si], r1[nsi]))
                # Outer thigh quads at ri=1 (z=0.66..0.52), si in {1, 2} -> extrude seamless 3D cargo pocket!
                if add_extruded_cargo and ri == 1 and si in {1, 2}:
                    cargo_faces.append(f)

        # Clean inward ankle cuff lip
        cuff = rings[-1]
        z_end, cx_end, cy_end, _, _, _ = leg_profile[-1]
        c_end = bm.verts.new(V(cx_end * side_sign, cy_end, z_end + 0.008))
        for si in range(8):
            nsi = (si + 1) % 8
            if side_sign > 0:
                bm.faces.new((cuff[si], cuff[nsi], c_end))
            else:
                bm.faces.new((cuff[nsi], cuff[si], c_end))

        return rings, cargo_faces

    l_rings, l_cargo = make_leg_rings(+1.0)
    r_rings, r_cargo = make_leg_rings(-1.0)

    # Unified 12-vertex Hip Perimeter Loop around BOTH legs (ordered CCW from above):
    # [C_front, L0[0], L0[1], L0[2], L0[3], L0[4], C_back, R0[4], R0[3], R0[2], R0[1], R0[0]]
    L0, R0 = l_rings[0], r_rings[0]
    hip_loop_0 = [C_front, L0[0], L0[1], L0[2], L0[3], L0[4], C_back, R0[4], R0[3], R0[2], R0[1], R0[0]]

    # Corresponding 12 unit directions around pelvis so Hip & Waistband extrude smoothly with zero twist!
    pelvis12_dirs = [
        ( 0.00, -1.00),  # C_front
        (+0.46, -0.90),  # L0[0]
        (+0.84, -0.56),  # L0[1]
        (+1.00,  0.00),  # L0[2]
        (+0.84, +0.56),  # L0[3]
        (+0.46, +0.90),  # L0[4]
        ( 0.00, +1.00),  # C_back
        (-0.46, +0.90),  # R0[4]
        (-0.84, +0.56),  # R0[3]
        (-1.00,  0.00),  # R0[2]
        (-0.84, -0.56),  # R0[1]
        (-0.46, -0.90),  # R0[0]
    ]

    # Extrude upward to Hip Ring (z=0.855) and Tapered Waistband Ring (z=0.945 — safely inside shirt/jacket!)
    prev_p = hip_loop_0
    upper_p_verts = []
    hip_rx, hip_ryf, hip_ryb = hip_dims
    for z_p, cy_p, rx_p, ryf_p, ryb_p in [
        (0.855, +0.026, hip_rx, hip_ryf, hip_ryb),
        (0.945, +0.028, min(0.156, hip_rx * 0.90), min(0.112, hip_ryf * 0.92), min(0.116, hip_ryb * 0.92)),
    ]:
        cur_p = []
        for dx, dy in pelvis12_dirs:
            ry = ryf_p if dy < 0 else ryb_p
            v = bm.verts.new(V(dx * rx_p, cy_p + dy * ry, z_p))
            cur_p.append(v)
            upper_p_verts.append(v)
        for i in range(12):
            ni = (i + 1) % 12
            bm.faces.new((cur_p[i], cur_p[ni], prev_p[ni], prev_p[i]))
        prev_p = cur_p

    # Cap top of waistband cleanly inside torso
    w_cap = bm.verts.new(V(0.0, +0.028, 0.948))
    for i in range(12):
        ni = (i + 1) % 12
        bm.faces.new((prev_p[ni], prev_p[i], w_cap))

    # Relax crotch saddle + hip transition so trousers flow like tailored fabric!
    saddle_relax = list({*hip_loop_0, C_mid, *l_rings[1], *r_rings[1], *upper_p_verts[:12]})
    bmesh.ops.smooth_vert(bm, verts=saddle_relax, factor=0.35, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    # Seamless extruded 3D Cargo Pockets directly from outer thigh faces (no floating cubes!)
    if add_extruded_cargo and (l_cargo or r_cargo):
        for side_sign, cfaces in ((+1.0, l_cargo), (-1.0, r_cargo)):
            res = bmesh.ops.extrude_face_region(bm, geom=cfaces)
            ex_verts = [e for e in res["geom"] if isinstance(e, bmesh.types.BMVert)]
            for v in ex_verts:
                v.co.x += 0.024 * side_sign * X_MUL * S
                v.co.z -= 0.006 * S

    return bm

# --- BOTTOM 1: Bottom_StraightPants (Classic PS2 Straight-Leg — Silent Hill / Dickies 874 Cut!) ---
bm_b_str = build_manifold_pants_bm([
    (0.770, 0.092, +0.024, 0.086, 0.098, 0.104),  # Clean hip/crotch split
    (0.635, 0.120, +0.018, 0.088, 0.094, 0.096),  # Straight upper thigh
    (0.465, 0.144, +0.010, 0.084, 0.088, 0.088),  # Straight knee (ZERO ballooning!)
    (0.275, 0.166, +0.016, 0.082, 0.086, 0.086),  # Straight mid-calf
    (0.125, 0.182, +0.018, 0.082, 0.088, 0.086),  # Clean ankle stack
    (0.072, 0.188, +0.014, 0.082, 0.088, 0.084),  # Straight hem over shoe
], add_extruded_cargo=False, hip_dims=(0.170, 0.108, 0.116))
bot_straight = make_mesh_part("Bottom_StraightPants", bm_b_str, "Bottom", smooth=True)
apply_bottom_uv(bot_straight, 0.27, 0.072, 0.945)
set_weights(bot_straight, seamless_pants_weights)

# --- BOTTOM 2: Bottom_SlimTech (Tailored Slim-Tapered Technical / Chino Cut!) ---
bm_b_slim = build_manifold_pants_bm([
    (0.770, 0.092, +0.024, 0.082, 0.092, 0.098),
    (0.635, 0.120, +0.018, 0.080, 0.084, 0.086),  # Trimmer thigh
    (0.465, 0.144, +0.010, 0.070, 0.074, 0.074),  # Tailored knee
    (0.275, 0.166, +0.016, 0.065, 0.069, 0.069),  # Slim calf
    (0.125, 0.182, +0.018, 0.062, 0.066, 0.066),  # Tapered ankle
    (0.080, 0.188, +0.014, 0.060, 0.064, 0.064),  # Neat cuff over shoe collar
], add_extruded_cargo=False, hip_dims=(0.164, 0.102, 0.110))
bot_slim = make_mesh_part("Bottom_SlimTech", bm_b_slim, "Bottom", smooth=True)
apply_bottom_uv(bot_slim, 0.26, 0.080, 0.945)
set_weights(bot_slim, seamless_pants_weights)

# --- BOTTOM 3: Bottom_ParachutePants (Seamless Balloon Parachute Nylon) ---
bm_b1 = build_manifold_pants_bm([
    (0.770, 0.092, +0.024, 0.100, 0.122, 0.128),  # Crotch bifurcation ring
    (0.640, 0.124, +0.018, 0.132, 0.136, 0.136),  # Upper thigh
    (0.470, 0.148, +0.008, 0.146, 0.148, 0.140),  # Articulated balloon knee!
    (0.275, 0.168, +0.018, 0.138, 0.140, 0.136),  # Lower leg drape
    (0.120, 0.182, +0.020, 0.122, 0.128, 0.122),  # Ankle break
    (0.068, 0.188, +0.014, 0.100, 0.110, 0.102),  # Tapered drawcord cuff
], add_extruded_cargo=False, hip_dims=(0.184, 0.128, 0.136))
bot_parachute = make_mesh_part("Bottom_ParachutePants", bm_b1, "Bottom", smooth=True)
apply_bottom_uv(bot_parachute, 0.31, 0.068, 0.945)
set_weights(bot_parachute, seamless_pants_weights)

# --- BOTTOM 4: Bottom_HikingCargo (Seamless Straight-Relaxed Cargo + Extruded 3D Pockets) ---
bm_b2 = build_manifold_pants_bm([
    (0.770, 0.092, +0.024, 0.092, 0.110, 0.116),
    (0.630, 0.122, +0.018, 0.108, 0.112, 0.112),  # Cargo pocket region
    (0.465, 0.146, +0.008, 0.104, 0.106, 0.104),
    (0.275, 0.166, +0.018, 0.096, 0.100, 0.098),
    (0.130, 0.180, +0.018, 0.090, 0.094, 0.092),
    (0.084, 0.186, +0.014, 0.084, 0.090, 0.086),
], add_extruded_cargo=True, hip_dims=(0.178, 0.118, 0.126))
bot_cargo = make_mesh_part("Bottom_HikingCargo", bm_b2, "Bottom", smooth=True)
apply_bottom_uv(bot_cargo, 0.29, 0.084, 0.945)
set_weights(bot_cargo, seamless_pants_weights)

# =========================================================
# 4. FOOTWEAR CUTTINGANS (Smooth upper + crisp outsole!)
# =========================================================
def shoes_weights(cm):
    b_foot = 'foot_l_05' if cm.x >= 0 else 'foot_r_038'
    b_toe  = 'toe_l_06' if cm.x >= 0 else 'toe_r_039'
    return {b_toe: 0.7, b_foot: 0.3} if cm.y < -0.085 else {b_foot: 1.0}

def build_footwear(name, collar_h=0.092, sole_h=0.032, width_scale=1.0):
    bm = bmesh.new()
    for s in (+1.0, -1.0):
        cx = 0.195 * s
        fp = [
            ( 0.000, -0.182), ( 0.058, -0.140), ( 0.066, -0.020), ( 0.058, +0.095),
            ( 0.000, +0.138), (-0.058, +0.095), (-0.066, -0.020), (-0.058, -0.140),
        ]
        r_bot, r_mid, r_top = [], [], []
        for dx, py in fp:
            r_bot.append(bm.verts.new(V(cx + dx * 1.04 * width_scale, py * 1.02, 0.000)))
            r_mid.append(bm.verts.new(V(cx + dx * 1.08 * width_scale, py * 1.04, sole_h)))
            is_toe = py < -0.06
            tz = sole_h + 0.022 if py < -0.14 else (sole_h + 0.038 if is_toe else collar_h)
            ty = py * (0.86 if is_toe else 0.90) + (0.012 if is_toe else 0.0)
            r_top.append(bm.verts.new(V(cx + dx * 0.84 * width_scale, ty, tz)))
        n = len(fp)
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((r_bot[i], r_bot[ni], r_mid[ni], r_mid[i]))
            bm.faces.new((r_mid[i], r_mid[ni], r_top[ni], r_top[i]))
        cb = bm.verts.new(V(cx, -0.01, 0.000))
        ct = bm.verts.new(V(cx, +0.02, collar_h - 0.006))
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((r_bot[ni], r_bot[i], cb))
            bm.faces.new((r_top[i], r_top[ni], ct))
    obj = make_mesh_part(name, bm, "Shoes", smooth=True)
    uv = obj.data.uv_layers.active
    for poly in obj.data.polygons:
        for li in poly.loop_indices:
            vco = obj.data.vertices[obj.data.loops[li].vertex_index].co
            coy, coz = vco.y / (Y_MUL * S), vco.z / S
            u = 0.04 + np.clip((0.142 - coy) / 0.328, 0.0, 1.0) * 0.92
            v = 0.06 + np.clip(coz / (collar_h + 0.005), 0.0, 1.0) * 0.86
            uv.data[li].uv = (float(u), float(v))
    set_weights(obj, shoes_weights)
    return obj

shoes_trail = build_footwear("Shoes_TrailRunner", collar_h=0.092, sole_h=0.032, width_scale=1.00)
shoes_boot  = build_footwear("Shoes_HikingBoot",  collar_h=0.145, sole_h=0.042, width_scale=1.08)

# --- SHOES 3: Shoes_NB990 (Sculpted Chunky NB 990v5 Dad-Runner with Dual-Zone UV!) ---
def build_nb990():
    bm = bmesh.new()
    for s in (+1.0, -1.0):
        cx = 0.195 * s
        # 12-point anatomical chunky runner footprint
        fp = [
            ( 0.000, -0.192), ( 0.044, -0.172), ( 0.068, -0.112), ( 0.072, -0.025),
            ( 0.066, +0.062), ( 0.050, +0.122), ( 0.000, +0.146), (-0.050, +0.122),
            (-0.066, +0.062), (-0.072, -0.025), (-0.068, -0.112), (-0.044, -0.172),
        ]
        r_out, r_mid, r_vamp, r_col, r_in = [], [], [], [], []
        for dx, py in fp:
            # Slight toe-spring rocker at very front (-0.192)
            z0 = 0.008 if py < -0.165 else 0.000
            r_out.append(bm.verts.new(V(cx + dx * 1.03, py * 1.00, z0)))
            # Chunky flared ENCAP midsole
            mid_z = 0.028 if py < -0.13 else (0.038 if py > 0.05 else 0.034)
            r_mid.append(bm.verts.new(V(cx + dx * 1.09, py * 1.03, mid_z)))
            # Upper suede/mesh vamp
            if py < -0.13:
                vz = 0.048
                vy = py * 0.92
            elif py < -0.04:
                vz = 0.066
                vy = py * 0.92
            elif py < 0.04:
                vz = 0.088
                vy = py * 0.90
            else:
                vz = 0.094
                vy = py * 0.90
            r_vamp.append(bm.verts.new(V(cx + dx * 0.92, vy, vz)))
            # Padded collar & tongue crest
            if py < -0.08:
                cz_c = 0.056
                cy_c = py * 0.72
                cx_c = dx * 0.62
            elif py < 0.01:
                cz_c = 0.104  # Raised NB tongue!
                cy_c = py * 0.78
                cx_c = dx * 0.68
            else:
                cz_c = 0.100  # Padded heel collar
                cy_c = py * 0.80
                cx_c = dx * 0.76
            r_col.append(bm.verts.new(V(cx + cx_c, cy_c, cz_c)))
            r_in.append(bm.verts.new(V(cx + cx_c * 0.75, cy_c * 0.82, max(0.052, cz_c - 0.020))))

        n = len(fp)
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((r_out[i], r_out[ni], r_mid[ni], r_mid[i]))
            bm.faces.new((r_mid[i], r_mid[ni], r_vamp[ni], r_vamp[i]))
            bm.faces.new((r_vamp[i], r_vamp[ni], r_col[ni], r_col[i]))
            bm.faces.new((r_col[i], r_col[ni], r_in[ni], r_in[i]))
        cb = bm.verts.new(V(cx, -0.02, 0.000))
        ct = bm.verts.new(V(cx, +0.02, 0.072))
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((r_out[ni], r_out[i], cb))
            bm.faces.new((r_in[i], r_in[ni], ct))

    obj = make_mesh_part("Shoes_NB990", bm, "Shoes", smooth=True)
    uv = obj.data.uv_layers.active
    for poly in obj.data.polygons:
        is_top_vamp = poly.normal.z > 0.45
        for li in poly.loop_indices:
            vco = obj.data.vertices[obj.data.loops[li].vertex_index].co
            cox, coy, coz = vco.x / (X_MUL * S), vco.y / (Y_MUL * S), vco.z / S
            if is_top_vamp:
                # Top half of shoes_nb990_grey.png (v_bl 0.52..0.98) = Laces & Mesh Vamp!
                local_x = cox - (0.195 if cox >= 0 else -0.195)
                u = 0.08 + np.clip((local_x + 0.075) / 0.150, 0.0, 1.0) * 0.84
                v = 0.53 + np.clip((coy + 0.190) / 0.330, 0.0, 1.0) * 0.44
            else:
                # Bottom half of shoes_nb990_grey.png (v_bl 0.02..0.48) = Side Profile + N Logo + Midsole!
                u = 0.02 + np.clip((coy + 0.195) / 0.345, 0.0, 1.0) * 0.96
                v = 0.02 + np.clip(coz / 0.108, 0.0, 1.0) * 0.45
            uv.data[li].uv = (float(u), float(v))
    set_weights(obj, shoes_weights)
    return obj

shoes_nb990 = build_nb990()

# =========================================================
# 5. ACCESSORIES (Beanie, Cap, Messy Hair, Shades, Backpack, Sling Bag)
# =========================================================
# --- ACC 1: Acc_Beanie ---
bm_be = bmesh.new()
b_rings = []
for z, cy, rx, ryf, ryb in [
    (1.704, +0.056, 0.112, 0.122, 0.142),
    (1.748, +0.058, 0.114, 0.120, 0.140),
    (1.798, +0.060, 0.096, 0.104, 0.118),
    (1.834, +0.060, 0.050, 0.056, 0.062),
]:
    rv = []
    for i in range(12):
        ang = (2.0 * math.pi * i) / 12
        sa, ca = math.sin(ang), math.cos(ang)
        z_adj = z + (0.012 if ca > 0.25 else (-0.026 if ca < -0.20 else 0.0))
        rv.append(bm_be.verts.new(V(sa * rx, cy - ca * (ryf if ca >= 0 else ryb), z_adj)))
    b_rings.append(rv)
for ri in range(len(b_rings) - 1):
    for i in range(12):
        ni = (i + 1) % 12
        bm_be.faces.new((b_rings[ri][i], b_rings[ri][ni], b_rings[ri+1][ni], b_rings[ri+1][i]))
bcrown = bm_be.verts.new(V(0.0, +0.060, 1.844))
for i in range(12):
    ni = (i + 1) % 12
    bm_be.faces.new((b_rings[-1][i], b_rings[-1][ni], bcrown))
acc_beanie = make_mesh_part("Acc_Beanie", bm_be, "Headwear", smooth=True)
uv_be = acc_beanie.data.uv_layers.active
for poly in acc_beanie.data.polygons:
    for li in poly.loop_indices:
        vco = acc_beanie.data.vertices[acc_beanie.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_be.data[li].uv = (float(0.05 + np.clip((cox + 0.115)/0.23, 0, 1)*0.90), float(0.05 + np.clip((coz - 1.68)/0.17, 0, 1)*0.90))
set_weights(acc_beanie, lambda cm: {'head_022': 1.0})

# --- ACC 2: Acc_Cap ---
bm_cp = bmesh.new()
c_rings = []
for z, cy, rx, ryf, ryb in [
    (1.724, +0.056, 0.106, 0.116, 0.132),
    (1.775, +0.058, 0.102, 0.110, 0.125),
    (1.822, +0.060, 0.066, 0.070, 0.078),
]:
    rv = []
    for i in range(10):
        ang = (2.0 * math.pi * i) / 10
        sa, ca = math.sin(ang), math.cos(ang)
        rv.append(bm_cp.verts.new(V(sa * rx, cy - ca * (ryf if ca >= 0 else ryb), z)))
    c_rings.append(rv)
for ri in range(len(c_rings) - 1):
    for i in range(10):
        ni = (i + 1) % 10
        bm_cp.faces.new((c_rings[ri][i], c_rings[ri][ni], c_rings[ri+1][ni], c_rings[ri+1][i]))
ccr = bm_cp.verts.new(V(0.0, +0.060, 1.834))
for i in range(10):
    ni = (i + 1) % 10
    bm_cp.faces.new((c_rings[-1][i], c_rings[-1][ni], ccr))
brim_x = [-0.086, -0.050, 0.0, 0.050, 0.086]
b_in, b_out = [], []
for bx in brim_x:
    b_in.append(bm_cp.verts.new(V(bx, -0.056 + abs(bx)*0.28, 1.728)))
    b_out.append(bm_cp.verts.new(V(bx * 0.88, -0.155 + (bx*bx)*4.5, 1.716 - abs(bx)*0.08)))
for i in range(len(brim_x) - 1):
    bm_cp.faces.new((b_in[i], b_in[i+1], b_out[i+1], b_out[i]))
bmesh.ops.solidify(bm_cp, geom=bm_cp.faces[-4:], thickness=0.006 * S)
acc_cap = make_mesh_part("Acc_Cap", bm_cp, "Headwear", smooth=True)
uv_cp = acc_cap.data.uv_layers.active
for poly in acc_cap.data.polygons:
    for li in poly.loop_indices:
        vco = acc_cap.data.vertices[acc_cap.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_cp.data[li].uv = (float(0.06 + np.clip((cox + 0.11)/0.22, 0, 1)*0.88), float(0.06 + np.clip((coz - 1.71)/0.14, 0, 1)*0.88))
set_weights(acc_cap, lambda cm: {'head_022': 1.0})

# --- ACC 2B: Acc_MessyHair (Sleek Tapered Curtain / Comma Wavy Hair — Praja Turnaround!) ---
bm_hr = bmesh.new()
# Tight, tailored cranial hair silhouette hugging temples (rx ~ 0.098..0.104, zero afro puff!)
hr_levels = [
    (1.648, +0.074, 0.090, 0.024, 0.128),  # Tapered back nape hairline
    (1.692, +0.066, 0.096, 0.058, 0.136),  # Sleek above-ear sideburn level
    (1.744, +0.058, 0.103, 0.098, 0.138),  # Forehead temple volume
    (1.796, +0.056, 0.102, 0.106, 0.132),  # Natural wavy crown
    (1.836, +0.056, 0.068, 0.076, 0.084),  # Top crown dome
]
h_r = []
for ri, (z, cy, rx, ryf, ryb) in enumerate(hr_levels):
    rv = []
    for i in range(16):
        ang = (2.0 * math.pi * i) / 16
        sa, ca = math.sin(ang), math.cos(ang)  # ca=+1 is front (-Y), ca=-1 is back (+Y)
        r_f = ryf if ca >= 0 else ryb
        wave = 0.004 * math.sin(ang * 4.0 + ri * 0.9) + 0.003 * math.cos(ang * 6.0)
        if ri == 0 and ca > -0.15:
            z_adj = 0.112 * max(0.0, ca + 0.15)
        elif ri == 1 and ca > 0.15:
            z_adj = 0.068 * max(0.0, ca - 0.15)
        elif ri == 2 and ca > 0.55:
            # Clean off-center curtain part opening showing forehead & eyebrows!
            part_open = math.exp(-((sa + 0.15) * 4.2) ** 2)
            z_adj = 0.026 * part_open + 0.010 * max(0.0, ca - 0.55)
        else:
            z_adj = 0.0
        rv.append(bm_hr.verts.new(V(sa * (rx + wave), cy - ca * (r_f + wave), z + z_adj)))
    h_r.append(rv)

for ri in range(len(h_r) - 1):
    for i in range(16):
        ni = (i + 1) % 16
        bm_hr.faces.new((h_r[ri][i], h_r[ri][ni], h_r[ri+1][ni], h_r[ri+1][i]))
hcr = bm_hr.verts.new(V(0.0, +0.056, 1.852))
for i in range(16):
    ni = (i + 1) % 16
    bm_hr.faces.new((h_r[-1][i], h_r[-1][ni], hcr))

def add_hair_lock(pts_xyz_w):
    rings = []
    for x, y, z, w, th in pts_xyz_w:
        r = [
            bm_hr.verts.new(V(x - w, y,      z + th)),
            bm_hr.verts.new(V(x + w, y,      z + th)),
            bm_hr.verts.new(V(x + w, y + th, z - th)),
            bm_hr.verts.new(V(x - w, y + th, z - th)),
        ]
        rings.append(r)
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k+1]
        for j in range(4):
            nj = (j + 1) % 4
            bm_hr.faces.new((r0[j], r0[nj], r1[nj], r1[j]))
    tip = rings[-1]
    bm_hr.faces.new((tip[0], tip[1], tip[2], tip[3]))

# Sleek swept comma bang (+X side) hugging forehead naturally above eyebrow
add_hair_lock([
    (-0.010, -0.048, 1.808, 0.022, 0.011),
    (+0.034, -0.062, 1.784, 0.026, 0.011),
    (+0.072, -0.042, 1.752, 0.020, 0.009),
    (+0.092, -0.004, 1.720, 0.012, 0.006),
])
# Sleek swept curtain bang (-X side)
add_hair_lock([
    (-0.016, -0.048, 1.806, 0.020, 0.011),
    (-0.052, -0.058, 1.780, 0.024, 0.011),
    (-0.082, -0.036, 1.748, 0.018, 0.009),
    (-0.094, -0.002, 1.718, 0.011, 0.006),
])
# Tapered sideburn locks framing the ears
for s in (+1.0, -1.0):
    add_hair_lock([
        (0.092 * s, +0.008, 1.734, 0.012, 0.008),
        (0.090 * s, +0.016, 1.702, 0.010, 0.007),
        (0.086 * s, +0.022, 1.672, 0.006, 0.005),
    ])

acc_hair = make_mesh_part("Acc_MessyHair", bm_hr, "Headwear", smooth=True)
uv_hr = acc_hair.data.uv_layers.active
for poly in acc_hair.data.polygons:
    for li in poly.loop_indices:
        vco = acc_hair.data.vertices[acc_hair.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_hr.data[li].uv = (float(0.05 + np.clip((cox + 0.13)/0.26, 0, 1)*0.90), float(0.05 + np.clip((coz - 1.63)/0.24, 0, 1)*0.90))
set_weights(acc_hair, lambda cm: {'head_022': 1.0})

# --- ACC 3: Acc_OvalShades ---
bm_os = bmesh.new()
gx_pts = [-0.088, -0.060, -0.020, 0.0, 0.020, 0.060, 0.088]
gt, gb = [], []
for gx in gx_pts:
    gy = -0.066 + (gx * gx) * 5.8
    is_b = abs(gx) < 0.012
    hz = 0.008 if is_b else (0.020 if abs(gx) < 0.068 else 0.013)
    gt.append(bm_os.verts.new(V(gx, gy, 1.690 + hz)))
    gb.append(bm_os.verts.new(V(gx, gy + 0.004, 1.690 - hz)))
for i in range(len(gx_pts) - 1):
    bm_os.faces.new((gb[i], gb[i+1], gt[i+1], gt[i]))
for s in (-1.0, 1.0):
    bm_os.faces.new((
        bm_os.verts.new(V(0.086*s, -0.022, 1.698)), bm_os.verts.new(V(0.086*s, -0.022, 1.684)),
        bm_os.verts.new(V(0.095*s, +0.058, 1.686)), bm_os.verts.new(V(0.095*s, +0.058, 1.697))
    ))
bmesh.ops.solidify(bm_os, geom=bm_os.faces[:], thickness=0.008 * S)
acc_oval = make_mesh_part("Acc_OvalShades", bm_os, "Shades", smooth=True)
uv_os = acc_oval.data.uv_layers.active
for poly in acc_oval.data.polygons:
    for li in poly.loop_indices:
        vco = acc_oval.data.vertices[acc_oval.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_os.data[li].uv = (float(np.clip((cox + 0.095)/0.19, 0.02, 0.98)), float(np.clip((coz - 1.665)/0.05, 0.02, 0.98)))
set_weights(acc_oval, lambda cm: {'head_022': 1.0})

# --- ACC 4: Acc_VisorShades ---
bm_vs = bmesh.new()
vx_pts = [-0.096, -0.064, -0.025, 0.0, 0.025, 0.064, 0.096]
vt, vb = [], []
for vx in vx_pts:
    vy = -0.072 + (vx * vx) * 5.2
    hz_top = 0.026 if abs(vx) < 0.075 else 0.018
    hz_bot = 0.012 if abs(vx) < 0.018 else (0.028 if abs(vx) < 0.070 else 0.016)
    vt.append(bm_vs.verts.new(V(vx, vy, 1.694 + hz_top)))
    vb.append(bm_vs.verts.new(V(vx, vy + 0.005, 1.694 - hz_bot)))
for i in range(len(vx_pts) - 1):
    bm_vs.faces.new((vb[i], vb[i+1], vt[i+1], vt[i]))
for s in (-1.0, 1.0):
    bm_vs.faces.new((
        bm_vs.verts.new(V(0.094*s, -0.024, 1.706)), bm_vs.verts.new(V(0.094*s, -0.024, 1.688)),
        bm_vs.verts.new(V(0.098*s, +0.060, 1.690)), bm_vs.verts.new(V(0.098*s, +0.060, 1.704))
    ))
bmesh.ops.solidify(bm_vs, geom=bm_vs.faces[:], thickness=0.007 * S)
acc_visor = make_mesh_part("Acc_VisorShades", bm_vs, "Shades", smooth=True)
uv_vs = acc_visor.data.uv_layers.active
for poly in acc_visor.data.polygons:
    for li in poly.loop_indices:
        vco = acc_visor.data.vertices[acc_visor.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_vs.data[li].uv = (float(np.clip((cox + 0.10)/0.20, 0.02, 0.98)), float(np.clip((coz - 1.662)/0.062, 0.02, 0.98)))
set_weights(acc_visor, lambda cm: {'head_022': 1.0})

# --- ACC 5: Acc_Backpack ---
bm_bp = bmesh.new()
bmesh.ops.create_cube(bm_bp, size=1.0)
for v in bm_bp.verts[-8:]:
    v.co = V(
        v.co.x * 0.31 * (0.86 if v.co.z > 0 else 1.0),
        +0.275 + v.co.y * 0.195 * (0.85 if v.co.z > 0 else 1.0),
        1.255 + v.co.z * 0.49
    )
bmesh.ops.create_cube(bm_bp, size=1.0)
for v in bm_bp.verts[-8:]:
    v.co = V(v.co.x * 0.27, +0.265 + v.co.y * 0.175, 1.525 + v.co.z * 0.085)

for s in (+1.0, -1.0):
    strap_pts = [
        (0.125*s, +0.208, 1.505),
        (0.140*s, +0.020, 1.528),
        (0.152*s, -0.148, 1.380),
        (0.152*s, -0.152, 1.180),
        (0.208*s, +0.020, 1.045),
        (0.155*s, +0.208, 1.035),
    ]
    w_s = 0.025
    for i in range(len(strap_pts) - 1):
        p0 = mathutils.Vector(strap_pts[i])
        p1 = mathutils.Vector(strap_pts[i+1])
        bm_bp.faces.new((
            bm_bp.verts.new(V(p0.x - w_s, p0.y, p0.z)), bm_bp.verts.new(V(p0.x + w_s, p0.y, p0.z)),
            bm_bp.verts.new(V(p1.x + w_s, p1.y, p1.z)), bm_bp.verts.new(V(p1.x - w_s, p1.y, p1.z))
        ))

bmesh.ops.create_cube(bm_bp, size=1.0)
for v in bm_bp.verts[-8:]:
    v.co = V(v.co.x * 0.30, -0.155 + v.co.y * 0.016, 1.345 + v.co.z * 0.024)
bmesh.ops.create_cube(bm_bp, size=1.0)
for v in bm_bp.verts[-8:]:
    v.co = V(v.co.x * 0.43, +0.025 + v.co.y * 0.325, 0.965 + v.co.z * 0.052)

bmesh.ops.solidify(bm_bp, geom=bm_bp.faces[:], thickness=0.007 * S)
acc_backpack = make_mesh_part("Acc_Backpack", bm_bp, "Bag", smooth=False)
uv_bp = acc_backpack.data.uv_layers.active
for poly in acc_backpack.data.polygons:
    for li in poly.loop_indices:
        vco = acc_backpack.data.vertices[acc_backpack.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_bp.data[li].uv = (float(0.05 + np.clip((cox + 0.22)/0.44, 0, 1)*0.90), float(0.05 + np.clip((coz - 0.94)/0.64, 0, 1)*0.90))
set_weights(acc_backpack, lambda cm: {'spine_02_08': 0.7, 'spine_01_07': 0.3} if cm.z > 1.15 else {'spine_01_07': 0.65, 'pelvis_02': 0.35})

# --- ACC 6: Acc_SlingBag ---
bm_sb = bmesh.new()
bmesh.ops.create_cube(bm_sb, size=1.0)
for v in bm_sb.verts[-8:]:
    v.co = V(-0.185 + v.co.x * 0.135, -0.155 + v.co.y * 0.072, 1.035 + v.co.z * 0.195)
sb_pts = [
    (-0.185, -0.155, 1.130),
    (-0.040, -0.160, 1.295),
    (+0.135, -0.142, 1.505),
    (+0.135, +0.185, 1.505),
    (-0.040, +0.198, 1.280),
    (-0.218, +0.152, 1.080),
    (-0.218, -0.132, 1.080),
]
for i in range(len(sb_pts) - 1):
    p0, p1 = mathutils.Vector(sb_pts[i]), mathutils.Vector(sb_pts[i+1])
    w_s = 0.018
    bm_sb.faces.new((
        bm_sb.verts.new(V(p0.x - w_s, p0.y, p0.z)), bm_sb.verts.new(V(p0.x + w_s, p0.y, p0.z)),
        bm_sb.verts.new(V(p1.x + w_s, p1.y, p1.z)), bm_sb.verts.new(V(p1.x - w_s, p1.y, p1.z))
    ))
bmesh.ops.solidify(bm_sb, geom=bm_sb.faces[-6:], thickness=0.007 * S)
acc_sling = make_mesh_part("Acc_SlingBag", bm_sb, "Bag", smooth=False)
uv_sb = acc_sling.data.uv_layers.active
for poly in acc_sling.data.polygons:
    for li in poly.loop_indices:
        vco = acc_sling.data.vertices[acc_sling.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_sb.data[li].uv = (float(0.05 + np.clip((cox + 0.26)/0.44, 0, 1)*0.90), float(0.05 + np.clip((coz - 0.93)/0.58, 0, 1)*0.90))
set_weights(acc_sling, lambda cm: {'spine_02_08': 0.7, 'spine_01_07': 0.3} if cm.z > 1.25 else {'spine_01_07': 0.75, 'pelvis_02': 0.25})

bpy.data.objects.remove(base_body, do_unlink=True)

all_parts = sorted([o for o in bpy.data.objects if o.type == 'MESH'], key=lambda o: o.name)
for o in all_parts:
    tris = sum(len(p.vertices) - 2 for p in o.data.polygons)
    print(f"  [{gender.upper()}] {o.name:24s} | Tris={tris:4d}")

wardrobe_glb = os.path.join(assets_dir, f"gorpcore_wardrobe_{gender}.glb")
wardrobe_blend = os.path.join(assets_dir, f"gorpcore_wardrobe_{gender}.blend")
bpy.ops.export_scene.gltf(
    filepath=wardrobe_glb,
    export_format='GLB',
    export_apply=False,
    export_skins=True,
    export_yup=True
)
bpy.ops.wm.save_as_mainfile(filepath=wardrobe_blend)
print(f"EXPORTED SEAMLESS GLB: {wardrobe_glb} ({os.path.getsize(wardrobe_glb)} bytes)")
