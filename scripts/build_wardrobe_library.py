import bpy
import bmesh
import math
import mathutils
from mathutils.bvhtree import BVHTree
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
    n_bsdf.inputs["Roughness"].default_value = 0.88
    n_bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in n_bsdf.inputs:
        n_bsdf.inputs["Specular IOR Level"].default_value = 0.08
    links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
    return mat

MATS = {
    "Skin":     make_slot_material("Mat_Skin",     (0.82, 0.63, 0.51, 1.0)),
    "Top":      make_slot_material("Mat_Top",      (0.14, 0.14, 0.15, 1.0)),
    "Bottom":   make_slot_material("Mat_Bottom",   (0.42, 0.46, 0.30, 1.0)),
    "Shoes":    make_slot_material("Mat_Shoes",    (0.56, 0.57, 0.58, 1.0)),
    "Headwear": make_slot_material("Mat_Headwear", (0.08, 0.08, 0.09, 1.0)),
    "Shades":   make_slot_material("Mat_Shades",   (0.06, 0.07, 0.09, 1.0)),
    "Bag":      make_slot_material("Mat_Bag",      (0.17, 0.18, 0.20, 1.0)),
}

def apply_subsurf(obj, levels=1):
    if levels <= 0:
        return
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new(name="Subsurf", type='SUBSURF')
    mod.levels = levels
    mod.render_levels = levels
    mod.uv_smooth = 'PRESERVE_BOUNDARIES'
    bpy.ops.object.modifier_apply(modifier=mod.name)
    for p in obj.data.polygons:
        p.use_smooth = True

def make_mesh_part(name, bm, mat_key, smooth=True, subsurf_levels=0):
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
    if subsurf_levels > 0:
        apply_subsurf(obj, subsurf_levels)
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

def bake_vertex_ao(obj, strength=0.34, ray_dist_m=0.14):
    """Fast, noise-free 14-ray hemisphere BVHTree Ambient Occlusion baked into COLOR_0."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.normal_update()
    bvh = BVHTree.FromBMesh(bm)
    bm.verts.ensure_lookup_table()

    # 14 well-distributed hemisphere offsets in local tangent frame
    golden = math.pi * (3.0 - math.sqrt(5.0))
    hemi_dirs = []
    for i in range(14):
        y_h = 0.16 + 0.80 * (i + 0.5) / 14.0
        r_h = math.sqrt(max(0.0, 1.0 - y_h * y_h))
        th = golden * i
        hemi_dirs.append((math.cos(th) * r_h, math.sin(th) * r_h, y_h))

    max_dist = ray_dist_m * S
    eps = 0.0025 * S
    ao_vals = np.ones(len(bm.verts), dtype=np.float32)

    for vi, v in enumerate(bm.verts):
        n = v.normal.normalized()
        if n.length < 1e-4:
            continue
        up = mathutils.Vector((0, 0, 1)) if abs(n.z) < 0.9 else mathutils.Vector((1, 0, 0))
        t1 = n.cross(up).normalized()
        t2 = n.cross(t1).normalized()
        orig = v.co + n * eps
        occ = 0.0
        for dx, dy, dz in hemi_dirs:
            rdir = (t1 * dx + t2 * dy + n * dz).normalized()
            hit, _, _, dist = bvh.ray_cast(orig, rdir, max_dist)
            if hit is not None:
                occ += (1.0 - dist / max_dist) ** 0.7
        ao = 1.0 - strength * (occ / len(hemi_dirs))
        # Subtle vertical grounding / under-collar darkening
        cz = v.co.z / S
        if obj.name.startswith("Skin_") and 1.54 < cz < 1.61:
            ao *= 0.92
        ao_vals[vi] = float(np.clip(ao, 0.56, 1.0))

    bm.free()

    if "Color" in me.color_attributes:
        me.color_attributes.remove(me.color_attributes["Color"])
    col_attr = me.color_attributes.new(name="Color", type='BYTE_COLOR', domain='CORNER')
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            c = float(ao_vals[vi])
            col_attr.data[li].color = (c, c, c, 1.0)

def smooth_step(edge0, edge1, x):
    t = np.clip((x - edge0) / max(1e-5, (edge1 - edge0)), 0.0, 1.0)
    return float(t * t * (3.0 - 2.0 * t))

# =========================================================
# 1. BUTTERY-SMOOTH HEAD + SCULPTED 3D EARS + SMOOTH HANDS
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

def build_smooth_head_hands():
    obj = base_body.copy()
    obj.data = base_body.data.copy()
    obj.name = "Skin_HeadHands"
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.clear()
    obj.data.materials.append(MATS["Skin"])

    # Remove existing Armature modifier temporarily so SUBSURF applies cleanly while interpolating ALL vertex groups!
    for m in list(obj.modifiers):
        obj.modifiers.remove(m)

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
        keep = (
            (bool(bn_hit := (bnames & hand_head_bones)) and not (bool(bnames & {'head_022', 'neck_021'}) and abs(cx) > 0.105))
            or (cz > 1.565 and abs(cx) < 0.105)
        ) and not (0.11 < abs(cx) < 0.48)
        if not keep:
            del_f.append(f)
    bmesh.ops.delete(bm, geom=del_f, context='FACES')

    # Soften the sharp PS1 pyramid nose & subtly fuller Indonesian jawline BEFORE Subsurf!
    for v in bm.verts:
        cx, cy, cz = v.co.x / (X_MUL * S), v.co.y / (Y_MUL * S), v.co.z / S
        # Pull overly sharp PS1 nose cone slightly softer
        if abs(cx) < 0.028 and cy < -0.048 and 1.645 < cz < 1.705:
            cy_soft = cy + 0.008 * (1.0 - abs(cx) / 0.028)
            v.co.y = cy_soft * Y_MUL * S
        # Gently round the jaw width slightly for natural realistic face oval
        if 1.585 < cz < 1.655 and abs(cx) > 0.035 and abs(cx) < 0.105 and cy < 0.06:
            v.co.x *= 1.04

    bm.to_mesh(obj.data)
    bm.free()

    # Catmull-Clark SUBSURF Level 2 -> buttery-smooth anatomical face, jawline, neck & hands!
    apply_subsurf(obj, levels=2)

    # Add sculpted smooth anatomical 3D Ears directly into Skin_HeadHands!
    bm2 = bmesh.new()
    bm2.from_mesh(obj.data)
    d2 = bm2.verts.layers.deform.verify()
    head_vg_idx = obj.vertex_groups.find('head_022')

    for side in (+1.0, -1.0):
        # Sculpted C-curved ear shell (outer helix + inner cup, smoothly tapered)
        ear_bm = bmesh.new()
        bmesh.ops.create_uvsphere(ear_bm, u_segments=12, v_segments=8, radius=1.0)
        for ev in ear_bm.verts:
            # Flatten into ear dish tilted slightly backward (18 deg) & cupped slightly outward at top
            ex = ev.co.x * 0.014
            ey = ev.co.y * 0.020
            ez = ev.co.z * 0.031
            # Flare outer top ear slightly away from skull
            flare = 0.007 * max(0.0, ev.co.z + 0.3) + 0.004 * max(0.0, ev.co.y)
            # Tilt backward slightly
            ey_rot = ey - ez * 0.18
            # Slight concave ear concha cup on front outer face
            if ev.co.x * side > 0.2 and ev.co.y < 0.3 and abs(ev.co.z) < 0.55:
                ex -= 0.006 * side
            ev.co = V(
                (0.081 + flare) * side + ex,
                +0.048 + ey_rot,
                1.682 + ez
            )
        # Copy ear verts & faces into bm2 and weight 100% to head_022
        vmap = {}
        for ev in ear_bm.verts:
            nv = bm2.verts.new(ev.co)
            if head_vg_idx >= 0:
                nv[d2][head_vg_idx] = 1.0
            vmap[ev] = nv
        for ef in ear_bm.faces:
            try:
                f_new = bm2.faces.new([vmap[ev] for ev in ef.verts])
                f_new.smooth = True
            except ValueError:
                pass
        ear_bm.free()

    bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces[:])
    bm2.to_mesh(obj.data)
    bm2.free()
    for p in obj.data.polygons:
        p.use_smooth = True

    # Continuous Cylindrical-Blended Front Face + Sculpted Ear UV Mapping!
    while obj.data.uv_layers:
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    uv = obj.data.uv_layers.new(name="UVMap")
    for poly in obj.data.polygons:
        cx_p = sum(obj.data.vertices[vi].co.x for vi in poly.vertices) / (len(poly.vertices) * X_MUL * S)
        cy_p = sum(obj.data.vertices[vi].co.y for vi in poly.vertices) / (len(poly.vertices) * Y_MUL * S)
        cz_p = sum(obj.data.vertices[vi].co.z for vi in poly.vertices) / (len(poly.vertices) * S)

        is_ear  = (abs(cx_p) > 0.074) and (1.640 < cz_p < 1.725) and (0.015 < cy_p < 0.088)
        is_face = (not is_ear) and (cz_p > 1.565) and (cy_p < 0.048) and (poly.normal.y < -0.10) and (abs(cx_p) < 0.098)

        for li in poly.loop_indices:
            vco = obj.data.vertices[obj.data.loops[li].vertex_index].co
            cox, coy, coz = vco.x / (X_MUL * S), vco.y / (Y_MUL * S), vco.z / S
            if is_face:
                # Smooth cylindrical-blended projection across nose, eyes, lips, cheeks!
                theta = math.atan2(cox, max(0.015, -(coy - 0.045)))
                tx_lin = np.clip((cox - (-0.092)) / 0.184, 0.0, 1.0)
                tx_cyl = np.clip((theta / math.radians(64.0)) * 0.5 + 0.5, 0.0, 1.0)
                tx = 0.68 * tx_lin + 0.32 * tx_cyl
                tz = np.clip((coz - 1.568) / 0.212, 0.0, 1.0)
                u = 0.20 + tx * 0.60
                v = 0.10 + tz * 0.80
            elif is_ear:
                # Map directly onto painted ear zones in skin_face_praja.png!
                ty = np.clip((coy - 0.022) / 0.056, 0.0, 1.0)
                tz = np.clip((coz - 1.648) / 0.068, 0.0, 1.0)
                if cox < 0:
                    u = 0.075 + ty * 0.085
                else:
                    u = 0.925 - ty * 0.085
                v = 0.39 + tz * 0.18
            else:
                # Pure warm cheek skin swatch corner for neck, back skull, & hands
                u = 0.02 + np.clip((cox + 0.65) * 0.02, 0.0, 0.03)
                v = 0.92 + np.clip((coz - 0.9) * 0.03, 0.0, 0.04)
            uv.data[li].uv = (float(u), float(v))

    am = obj.modifiers.new(name="Armature", type='ARMATURE')
    am.object = arm
    bake_vertex_ao(obj, strength=0.22, ray_dist_m=0.09)
    return obj

def extract_forearms_smooth():
    obj = base_body.copy()
    obj.data = base_body.data.copy()
    obj.name = "Skin_Forearms"
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.clear()
    obj.data.materials.append(MATS["Skin"])
    for m in list(obj.modifiers):
        obj.modifiers.remove(m)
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
        keep = (
            abs(cx) >= 0.205 and abs(cx) <= 0.54
            and not (abs(cx) < 0.248 and cz > 1.438)
            and bool(bnames & {'arm_l_010', 'arm_r_024', 'forearm_l_011', 'forearm_r_025'})
        )
        if not keep:
            del_f.append(f)
    bmesh.ops.delete(bm, geom=del_f, context='FACES')
    bm.to_mesh(obj.data)
    bm.free()
    apply_subsurf(obj, levels=1)
    while obj.data.uv_layers:
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    uv = obj.data.uv_layers.new(name="UVMap")
    for poly in obj.data.polygons:
        for li in poly.loop_indices:
            uv.data[li].uv = (0.03, 0.94)
    am = obj.modifiers.new(name="Armature", type='ARMATURE')
    am.object = arm
    bake_vertex_ao(obj, strength=0.18, ray_dist_m=0.08)
    return obj

skin_head_hands = build_smooth_head_hands()
skin_forearms   = extract_forearms_smooth()

# =========================================================
# 2. BUTTERY-SMOOTH SUBDIVIDED MANIFOLD TOPS (BLOUSON SHELL + 3 SHOULDER CUTS!)
# =========================================================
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
            acromion_x = 0.212 if shoulder_style == "Squared" else 0.238
            pit_z = 1.352 if shoulder_style == "Squared" else 1.326
            if ax <= acromion_x + 0.003 and cm.z > 1.455:
                tc = smooth_step(0.105, acromion_x, ax)
                return {'spine_02_08': 1.0 - tc * 0.82, b_clav: tc * 0.76, b_arm: tc * 0.06}
            if ax < acromion_x - 0.012 and cm.z <= 1.455:
                if cm.z > 1.22:
                    ta = smooth_step(acromion_x - 0.050, acromion_x - 0.005, ax) * smooth_step(pit_z - 0.04, pit_z + 0.05, cm.z)
                    return {'spine_02_08': 1.0 - ta * 0.45, b_clav: ta * 0.25, b_arm: ta * 0.20}
                tp = smooth_step(0.87, 1.12, cm.z)
                return {'spine_01_07': tp * 0.75, 'pelvis_02': 1.0 - tp * 0.75}
            t_arm = smooth_step(acromion_x + 0.003, acromion_x + 0.024, ax)
            t_elbow = smooth_step(0.335, 0.415, ax)
            w_clav = (1.0 - t_arm) * 0.65
            w_sp   = (1.0 - t_arm) * 0.35
            w_uarm = t_arm * (1.0 - t_elbow)
            w_farm = t_arm * t_elbow
            return {'spine_02_08': w_sp, b_clav: w_clav, b_arm: w_uarm, b_farm: w_farm}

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

def apply_top_uv(obj, z_min=0.88, z_max=1.58, x_half=0.22):
    uv = obj.data.uv_layers.active
    for poly in obj.data.polygons:
        cx = sum(obj.data.vertices[vi].co.x for vi in poly.vertices) / (len(poly.vertices) * X_MUL * S)
        cy = sum(obj.data.vertices[vi].co.y for vi in poly.vertices) / (len(poly.vertices) * Y_MUL * S)
        cz = sum(obj.data.vertices[vi].co.z for vi in poly.vertices) / (len(poly.vertices) * S)
        is_front_chest = (abs(cx) < x_half) and (poly.normal.y < -0.12) and (cy < 0.048) and (cz < z_max + 0.015)
        for li in poly.loop_indices:
            vco = obj.data.vertices[obj.data.loops[li].vertex_index].co
            cox, coy, coz = vco.x / (X_MUL * S), vco.y / (Y_MUL * S), vco.z / S
            if is_front_chest:
                tx = np.clip((cox - (-x_half)) / (2.0 * x_half), 0.0, 1.0)
                tz = np.clip((coz - z_min) / max(1e-4, (z_max - z_min)), 0.0, 1.0)
                u = 0.14 + tx * 0.72
                v = 0.03 + tz * 0.94
            else:
                t1 = np.clip((abs(cox) + coy + 0.3) / 1.0, 0.0, 1.0)
                t2 = np.clip((coz - z_min) / 0.75, 0.0, 1.0)
                u = 0.24 + t1 * 0.12
                v = 0.10 + t2 * 0.42
            uv.data[li].uv = (float(u), float(v))

def sculpt_cloth_folds_top(obj, mode="hardshell"):
    """Apply subtle organic 3D cloth drapery ripples onto the subdivided smooth mesh!"""
    if mode == "tee":
        amp = 0.0022
    else:
        amp = 0.0042
    for v in obj.data.vertices:
        cx, cy, cz = v.co.x / (X_MUL * S), v.co.y / (Y_MUL * S), v.co.z / S
        ax = abs(cx)
        # Elastic hem gather ripples around lower torso (z=0.90..1.08)
        if ax < 0.22 and 0.90 < cz < 1.12:
            ang = math.atan2(cx, cy - 0.03)
            env = math.sin(np.clip((cz - 0.90) / 0.22, 0.0, 1.0) * math.pi)
            ripple = amp * env * (0.65 * math.sin(ang * 7.0 + cz * 18.0) + 0.35 * math.cos(ang * 11.0))
            v.co.x += math.sin(ang) * ripple * X_MUL * S
            v.co.y += math.cos(ang) * ripple * Y_MUL * S
        # Organic sleeve bend / cuff gather creases
        elif ax > 0.26 and ax < 0.51:
            env = math.sin(np.clip((ax - 0.26) / 0.25, 0.0, 1.0) * math.pi)
            fold = amp * 0.85 * env * math.sin(ax * 48.0 + cz * 22.0)
            v.co.z += fold * S
            v.co.y += fold * 0.6 * Y_MUL * S

def build_manifold_top_bm(mode="hardshell", shoulder_style="Squared"):
    bm = bmesh.new()

    ring12_dirs = [
        ( 0.00, -1.00), (+0.54, -0.86), (+0.92, -0.44), (+1.00, +0.02),
        (+0.92, +0.48), (+0.54, +0.86), ( 0.00, +1.00), (-0.54, +0.86),
        (-0.92, +0.48), (-1.00, +0.02), (-0.92, -0.44), (-0.54, -0.86),
    ]

    is_tee = (mode == "tee")
    is_shell = (mode in ("hardshell", "hoodup"))
    z_hem = 0.875 if is_tee else 0.892

    if shoulder_style == "Squared":
        if is_shell:
            torso_levels = [
                (z_hem, +0.028, 0.168, 0.126, 0.130),  # Elastic cinched blouson hem!
                (0.955, +0.028, 0.194, 0.146, 0.152),  # Blouson lower puff
                (1.125, +0.034, 0.192, 0.146, 0.152),
                (1.245, +0.042, 0.188, 0.146, 0.150),
                (1.352, +0.052, 0.184, 0.146, 0.148),
            ]
        else:
            torso_levels = [
                (z_hem, +0.026, 0.178, 0.132, 0.132),
                (1.045, +0.028, 0.174, 0.134, 0.134),
                (1.205, +0.038, 0.182, 0.144, 0.144),
                (1.352, +0.052, 0.184, 0.146, 0.148),
            ]
        sh_x, sh_z = 0.212, 1.498
        ah_x, ah_z = 0.204, 1.432
    elif shoulder_style == "Drop":
        if is_shell:
            # 1:1 Praja Turnaround Blouson Hardshell silhouette!
            torso_levels = [
                (z_hem, +0.028, 0.178, 0.132, 0.138),  # Elastic gathered blouson hem cinch!
                (0.958, +0.028, 0.214, 0.158, 0.168),  # Rounded blouson waist overhang
                (1.125, +0.036, 0.210, 0.156, 0.164),
                (1.235, +0.044, 0.206, 0.154, 0.160),
                (1.328, +0.050, 0.204, 0.152, 0.154),
            ]
        else:
            torso_levels = [
                (z_hem, +0.026, 0.192, 0.140, 0.140),
                (1.045, +0.030, 0.194, 0.144, 0.144),
                (1.195, +0.040, 0.200, 0.150, 0.150),
                (1.328, +0.050, 0.204, 0.152, 0.154),
            ]
        sh_x, sh_z = 0.238, 1.484
        ah_x, ah_z = 0.226, 1.412
    else:
        if is_shell:
            torso_levels = [
                (z_hem, +0.028, 0.180, 0.134, 0.138),
                (0.958, +0.028, 0.218, 0.160, 0.168),
                (1.125, +0.036, 0.214, 0.156, 0.162),
                (1.215, +0.042, 0.214, 0.156, 0.158),
                (1.295, +0.048, 0.214, 0.156, 0.156),
            ]
        else:
            torso_levels = [
                (z_hem, +0.026, 0.200, 0.146, 0.144),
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
        hem_inner.append(bm.verts.new(V(dx * 0.154, +0.028 + dy * 0.112, z_hem + 0.012)))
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

    n_rx  = 0.088 if is_tee else 0.104
    n_ryf = 0.088 if is_tee else 0.108
    n_ryb = 0.094 if is_tee else 0.114
    n_cy  = +0.056
    n_z   = 1.505 if is_tee else 1.512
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
                    (sl_pt(0.276), 0.074, 0.076),
                    (sl_pt(0.372), 0.070, 0.072),
                    (sl_pt(0.484), 0.068, 0.070),  # Slight blouson forearm puff before cuff
                    (sl_pt(0.532), 0.052, 0.053),  # Tight cuff support ring
                    (sl_pt(0.544), 0.048, 0.049),  # Clean overlap over wrist (zero gap!)
                ]
        elif shoulder_style == "Drop":
            p_sh = mathutils.Vector((0.232, c_uarm_l.y + 0.004, 1.406))
            def sl_pt(xa):
                t = (xa - 0.232) / (0.544 - 0.232)
                p = p_sh.lerp(p_wr, min(1.05, t))
                return mathutils.Vector((xa * side_sign, p.y, p.z))
            if is_tee:
                stations = [
                    (sl_pt(0.298), 0.076, 0.078),
                    (sl_pt(0.364), 0.073, 0.075),
                ]
            else:
                stations = [
                    (sl_pt(0.298), 0.092, 0.094),
                    (sl_pt(0.386), 0.088, 0.090),
                    (sl_pt(0.488), 0.082, 0.084),  # Relaxed turnaround blouson forearm gather!
                    (sl_pt(0.532), 0.054, 0.055),  # Tight elastic cuff support ring
                    (sl_pt(0.544), 0.050, 0.051),  # Clean wrist overlap (zero gap!)
                ]
        else:
            if is_tee:
                stations = [
                    (mathutils.Vector((0.255 * side_sign, c_uarm_l.y + 0.004, c_uarm_l.z + 0.025)), 0.096, 0.100),
                    (mathutils.Vector((0.342 * side_sign, c_uarm_l.y + 0.002, c_uarm_l.z - 0.048)), 0.094, 0.096),
                ]
            else:
                stations = [
                    (mathutils.Vector((0.255 * side_sign, c_uarm_l.y + 0.004, c_uarm_l.z + 0.022)), 0.096, 0.100),
                    (mathutils.Vector((0.365 * side_sign, (c_uarm_l.y + c_farm_l.y)*0.5 + 0.008, (c_uarm_l.z + c_farm_l.z)*0.5 - 0.008)), 0.090, 0.092),
                    (mathutils.Vector((0.484 * side_sign, c_farm_l.y, c_farm_l.z - 0.006)), 0.082, 0.084),
                    (mathutils.Vector((0.532 * side_sign, c_hand_l.y + 0.004, c_hand_l.z + 0.016)), 0.054, 0.055),
                    (mathutils.Vector((0.544 * side_sign, c_hand_l.y + 0.004, c_hand_l.z + 0.014)), 0.050, 0.051),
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
            pos_in = (pt_end - arm_dir * 0.014) + e_back * (db * ry_end * 0.72) + e_up * (du * rz_end * 0.72)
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
            c_top.append(bm.verts.new(V(cm.x * 0.84, +0.055 + (cm.y - 0.055) * 0.84, cm.z + 0.018)))
        for i in range(8):
            ni = (i + 1) % 8
            bm.faces.new((N[i], N[ni], c_top[ni], c_top[i]))

    elif mode == "hardshell":
        # Plush sloped funnel storm collar matching Praja Turnaround Side/Front/Back (dips neatly under chin, slopes up at nape!)
        c_mid, c_top, c_in = [], [], []
        col_dirs = [
            ( 0.00, -1.00), (+0.72, -0.72), (+1.00, +0.02), (+0.74, +0.74),
            ( 0.00, +1.00), (-0.74, +0.74), (-1.00, +0.02), (-0.72, -0.72),
        ]
        for dx, dy in col_dirs:
            back_slope = 0.022 * max(0.0, dy)
            back_roll = 0.028 if dy > 0.35 else 0.0
            c_mid.append(bm.verts.new(V(dx * (0.112 + back_roll * 0.25), +0.050 + dy * (0.112 if dy < 0 else 0.120 + back_roll), 1.546 + back_slope * 0.5)))
            c_top.append(bm.verts.new(V(dx * 0.108, +0.048 + dy * (0.108 if dy < 0 else 0.118 + back_roll * 0.3), 1.576 + back_slope)))
            c_in.append(bm.verts.new(V(dx * 0.086, +0.052 + dy * (0.088 if dy < 0 else 0.096), 1.556 + back_slope * 0.4)))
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
        relax_set = list({
            U_fc, U_fl, U_fr, U_bc, U_bl, U_br,
            Ah_fl, Ah_bl, S_l, Ah_fr, Ah_br, S_r,
            A[1], A[2], A[3], A[4], A[5], A[7], A[8], A[9], A[10], A[11],
            *s_verts_l[:6], *s_verts_r[:6], *hood_relax_verts
        })
        bmesh.ops.smooth_vert(bm, verts=relax_set, factor=0.34, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    else:
        relax_set = list({
            U_fc, U_fl, U_fr, U_bc, U_bl, U_br,
            Ah_fl, Ah_bl, Ah_fr, Ah_br, *hood_relax_verts
        })
        if relax_set:
            bmesh.ops.smooth_vert(bm, verts=relax_set, factor=0.16, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    return bm

for sh_style in ("Squared", "Drop", "Raglan"):
    for mode_key, base_name, z_lo, z_hi, has_hood in [
        ("hardshell", "Top_Hardshell",   0.892, 1.58, False),
        ("hoodup",    "Top_HoodUpShell", 0.892, 1.58, True),
        ("tee",       "Top_BoxyTee",     0.875, 1.51, False),
    ]:
        full_name = f"{base_name}_{sh_style}"
        # Catmull-Clark SUBSURF Level 2 -> buttery-smooth 0-jagged blouson silhouette!
        obj_t = make_mesh_part(full_name, build_manifold_top_bm(mode_key, sh_style), "Top", smooth=True, subsurf_levels=2)
        sculpt_cloth_folds_top(obj_t, mode_key)
        apply_top_uv(obj_t, z_lo, z_hi, 0.22)
        set_weights(obj_t, make_seamless_top_weights(include_hood_up=has_hood, shoulder_style=sh_style))
        bake_vertex_ao(obj_t, strength=0.32, ray_dist_m=0.15)

# =========================================================
# 3. BUTTERY-SMOOTH SUBDIVIDED TROUSERS (GATHERED BAGGY PANGO CARGO + STRAIGHT + SLIM + PARACHUTE)
# =========================================================
def seamless_pants_weights(cm):
    ax = abs(cm.x)
    b_thigh = 'thigh_l_03' if cm.x >= 0 else 'thigh_r_036'
    b_calf  = 'calf_l_04' if cm.x >= 0 else 'calf_r_037'
    if cm.z > 0.72:
        t_pelvis = smooth_step(0.72, 0.89, cm.z)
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
        is_back = poly.normal.y > 0.12
        for li in poly.loop_indices:
            vco = obj.data.vertices[obj.data.loops[li].vertex_index].co
            cox, coz = vco.x / (X_MUL * S), vco.z / S
            tx = np.clip((cox - (-x_half)) / (2.0 * x_half), 0.0, 1.0)
            tz = np.clip((coz - z_min) / max(1e-4, (z_max - z_min)), 0.0, 1.0)
            # Keep front drawstring cords strictly on FRONT waist (clean olive fabric on back waist!)
            if is_back:
                tz = min(tz, 0.78)
            uv.data[li].uv = (float(0.03 + tx * 0.94), float(0.03 + tz * 0.94))

def sculpt_cloth_folds_bottom(obj, baggy=False):
    amp = 0.0055 if baggy else 0.0022
    for v in obj.data.vertices:
        cx, cy, cz = v.co.x / (X_MUL * S), v.co.y / (Y_MUL * S), v.co.z / S
        if 0.11 < cz < 0.62:
            # Organic knee break & lower shin drapery gathers!
            leg_cx = 0.155 if cx >= 0 else -0.155
            ang = math.atan2(cx - leg_cx, cy - 0.015)
            # Stronger folds near ankle gather (0.14..0.34) & knee (0.42..0.52)
            env_ank = math.exp(-((cz - 0.22) / 0.11) ** 2)
            env_kne = math.exp(-((cz - 0.46) / 0.09) ** 2) * 0.65
            env = env_ank + env_kne
            ripple = amp * env * (0.6 * math.sin(ang * 5.0 + cz * 26.0) + 0.4 * math.cos(cz * 38.0 + ang * 2.0))
            v.co.x += math.sin(ang) * ripple * X_MUL * S
            v.co.y += math.cos(ang) * ripple * Y_MUL * S

def build_manifold_pants_bm(leg_profile, add_extruded_cargo=False, hip_dims=(0.184, 0.128, 0.136)):
    bm = bmesh.new()

    leg8_dirs = [
        ( 0.00, -1.00), (+0.71, -0.71), (+1.00,  0.00), (+0.71, +0.71),
        ( 0.00, +1.00), (-0.71, +0.71), (-1.00,  0.00), (-0.71, -0.71),
    ]

    z0, cx0, cy0, rx0, ryf0, ryb0 = leg_profile[0]
    C_front = bm.verts.new(V(0.000, cy0 - ryf0 * 0.92, z0 + 0.018))
    C_mid   = bm.verts.new(V(0.000, cy0 + 0.005,       z0 - 0.018))
    C_back  = bm.verts.new(V(0.000, cy0 + ryb0 * 0.94, z0 + 0.018))

    def make_leg_rings(side_sign):
        rings = []
        r_top = []
        for idx in range(5):
            dx, dy = leg8_dirs[idx]
            ry = ryf0 if dy < 0 else ryb0
            r_top.append(bm.verts.new(V((cx0 + dx * rx0) * side_sign, cy0 + dy * ry, z0)))
        r_top.extend([C_back, C_mid, C_front])
        rings.append(r_top)

        for ri, (z, cx_abs, cy, rx, ryf, ryb) in enumerate(leg_profile[1:], start=1):
            rv = []
            for si, (dx, dy) in enumerate(leg8_dirs):
                ry = ryf if dy < 0 else ryb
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
                if add_extruded_cargo and ri == 1 and si in {1, 2}:
                    cargo_faces.append(f)

        cuff = rings[-1]
        z_end, cx_end, cy_end, _, _, _ = leg_profile[-1]
        c_end = bm.verts.new(V(cx_end * side_sign, cy_end, z_end + 0.010))
        for si in range(8):
            nsi = (si + 1) % 8
            if side_sign > 0:
                bm.faces.new((cuff[si], cuff[nsi], c_end))
            else:
                bm.faces.new((cuff[nsi], cuff[si], c_end))

        return rings, cargo_faces

    l_rings, l_cargo = make_leg_rings(+1.0)
    r_rings, r_cargo = make_leg_rings(-1.0)

    L0, R0 = l_rings[0], r_rings[0]
    hip_loop_0 = [C_front, L0[0], L0[1], L0[2], L0[3], L0[4], C_back, R0[4], R0[3], R0[2], R0[1], R0[0]]

    pelvis12_dirs = [
        ( 0.00, -1.00), (+0.46, -0.90), (+0.84, -0.56), (+1.00,  0.00),
        (+0.84, +0.56), (+0.46, +0.90), ( 0.00, +1.00), (-0.46, +0.90),
        (-0.84, +0.56), (-1.00,  0.00), (-0.84, -0.56), (-0.46, -0.90),
    ]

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

    w_cap = bm.verts.new(V(0.0, +0.028, 0.948))
    for i in range(12):
        ni = (i + 1) % 12
        bm.faces.new((prev_p[ni], prev_p[i], w_cap))

    saddle_relax = list({*hip_loop_0, C_mid, *l_rings[1], *r_rings[1], *upper_p_verts[:12]})
    bmesh.ops.smooth_vert(bm, verts=saddle_relax, factor=0.32, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    # Crisp gusseted 3D Cargo Pockets with support bevel + overhanging top flap (stays crisp under Subsurf!)
    if add_extruded_cargo and (l_cargo or r_cargo):
        for side_sign, cfaces in ((+1.0, l_cargo), (-1.0, r_cargo)):
            res1 = bmesh.ops.extrude_face_region(bm, geom=cfaces)
            ex_verts1 = [e for e in res1["geom"] if isinstance(e, bmesh.types.BMVert)]
            for v in ex_verts1:
                v.co.x += 0.018 * side_sign * X_MUL * S
                v.co.z -= 0.004 * S
            # Second tight support extrusion for crisp structured cargo box rim!
            ex_faces1 = [e for e in res1["geom"] if isinstance(e, bmesh.types.BMFace)]
            res2 = bmesh.ops.extrude_face_region(bm, geom=ex_faces1)
            ex_verts2 = [e for e in res2["geom"] if isinstance(e, bmesh.types.BMVert)]
            for v in ex_verts2:
                v.co.x += 0.008 * side_sign * X_MUL * S
                if v.co.z / S > 0.59:
                    v.co.x += 0.005 * side_sign * X_MUL * S  # Crisp overhanging pocket flap!

    return bm

# --- BOTTOM 1: Bottom_StraightPants (Smooth Subdivided Classic Straight-Leg) ---
bm_b_str = build_manifold_pants_bm([
    (0.770, 0.092, +0.024, 0.086, 0.098, 0.104),
    (0.635, 0.120, +0.018, 0.088, 0.094, 0.096),
    (0.465, 0.144, +0.010, 0.084, 0.088, 0.088),
    (0.275, 0.166, +0.016, 0.082, 0.086, 0.086),
    (0.125, 0.182, +0.018, 0.082, 0.088, 0.086),
    (0.072, 0.188, +0.014, 0.082, 0.088, 0.084),
], add_extruded_cargo=False, hip_dims=(0.170, 0.108, 0.116))
bot_straight = make_mesh_part("Bottom_StraightPants", bm_b_str, "Bottom", smooth=True, subsurf_levels=2)
sculpt_cloth_folds_bottom(bot_straight, baggy=False)
apply_bottom_uv(bot_straight, 0.27, 0.072, 0.945)
set_weights(bot_straight, seamless_pants_weights)
bake_vertex_ao(bot_straight, strength=0.30, ray_dist_m=0.14)

# --- BOTTOM 2: Bottom_SlimTech (Smooth Subdivided Slim-Tapered Cut) ---
bm_b_slim = build_manifold_pants_bm([
    (0.770, 0.092, +0.024, 0.082, 0.092, 0.098),
    (0.635, 0.120, +0.018, 0.080, 0.084, 0.086),
    (0.465, 0.144, +0.010, 0.070, 0.074, 0.074),
    (0.275, 0.166, +0.016, 0.065, 0.069, 0.069),
    (0.125, 0.182, +0.018, 0.062, 0.066, 0.066),
    (0.080, 0.188, +0.014, 0.060, 0.064, 0.064),
], add_extruded_cargo=False, hip_dims=(0.164, 0.102, 0.110))
bot_slim = make_mesh_part("Bottom_SlimTech", bm_b_slim, "Bottom", smooth=True, subsurf_levels=2)
sculpt_cloth_folds_bottom(bot_slim, baggy=False)
apply_bottom_uv(bot_slim, 0.26, 0.080, 0.945)
set_weights(bot_slim, seamless_pants_weights)
bake_vertex_ao(bot_slim, strength=0.28, ray_dist_m=0.14)

# --- BOTTOM 3: Bottom_ParachutePants (Smooth Subdivided Wide Balloon Parachute) ---
bm_b1 = build_manifold_pants_bm([
    (0.770, 0.092, +0.024, 0.100, 0.122, 0.128),
    (0.640, 0.124, +0.018, 0.132, 0.136, 0.136),
    (0.470, 0.148, +0.008, 0.146, 0.148, 0.140),
    (0.275, 0.168, +0.018, 0.140, 0.142, 0.138),
    (0.135, 0.182, +0.020, 0.124, 0.128, 0.122),
    (0.082, 0.188, +0.014, 0.076, 0.084, 0.080),  # Gathered elastic drawcord cuff!
], add_extruded_cargo=False, hip_dims=(0.184, 0.128, 0.136))
bot_parachute = make_mesh_part("Bottom_ParachutePants", bm_b1, "Bottom", smooth=True, subsurf_levels=2)
sculpt_cloth_folds_bottom(bot_parachute, baggy=True)
apply_bottom_uv(bot_parachute, 0.31, 0.080, 0.945)
set_weights(bot_parachute, seamless_pants_weights)
bake_vertex_ao(bot_parachute, strength=0.35, ray_dist_m=0.16)

# --- BOTTOM 4: Bottom_HikingCargo (1:1 Praja Turnaround Baggy Gathered Pango Cargo + Gusseted 3D Pockets!) ---
bm_b2 = build_manifold_pants_bm([
    (0.770, 0.092, +0.024, 0.096, 0.114, 0.120),
    (0.625, 0.122, +0.018, 0.116, 0.120, 0.122),  # Cargo pocket upper thigh
    (0.455, 0.146, +0.010, 0.120, 0.126, 0.122),  # Relaxed full knee drape
    (0.255, 0.168, +0.018, 0.128, 0.134, 0.128),  # Billowing lower shin drape!
    (0.142, 0.182, +0.020, 0.116, 0.122, 0.116),  # Gathered ankle blouson puff over NB 990!
    (0.092, 0.188, +0.014, 0.074, 0.080, 0.078),  # Clean cinched elastic hem over tongue!
], add_extruded_cargo=True, hip_dims=(0.180, 0.120, 0.128))
bot_cargo = make_mesh_part("Bottom_HikingCargo", bm_b2, "Bottom", smooth=True, subsurf_levels=2)
sculpt_cloth_folds_bottom(bot_cargo, baggy=True)
apply_bottom_uv(bot_cargo, 0.30, 0.088, 0.945)
set_weights(bot_cargo, seamless_pants_weights)
bake_vertex_ao(bot_cargo, strength=0.36, ray_dist_m=0.16)

# =========================================================
# 4. SMOOTH SUBDIVIDED FOOTWEAR (NB 990v5 + XT-6 TRAIL + MID BOOT)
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
    obj = make_mesh_part(name, bm, "Shoes", smooth=True, subsurf_levels=1)
    uv = obj.data.uv_layers.active
    for poly in obj.data.polygons:
        for li in poly.loop_indices:
            vco = obj.data.vertices[obj.data.loops[li].vertex_index].co
            coy, coz = vco.y / (Y_MUL * S), vco.z / S
            u = 0.04 + np.clip((0.142 - coy) / 0.328, 0.0, 1.0) * 0.92
            v = 0.06 + np.clip(coz / (collar_h + 0.005), 0.0, 1.0) * 0.86
            uv.data[li].uv = (float(u), float(v))
    set_weights(obj, shoes_weights)
    bake_vertex_ao(obj, strength=0.25, ray_dist_m=0.08)
    return obj

shoes_trail = build_footwear("Shoes_TrailRunner", collar_h=0.092, sole_h=0.032, width_scale=1.00)
shoes_boot  = build_footwear("Shoes_HikingBoot",  collar_h=0.145, sole_h=0.042, width_scale=1.08)

def build_nb990():
    bm = bmesh.new()
    for s in (+1.0, -1.0):
        cx = 0.195 * s
        fp = [
            ( 0.000, -0.194), ( 0.046, -0.172), ( 0.070, -0.112), ( 0.074, -0.025),
            ( 0.068, +0.062), ( 0.052, +0.124), ( 0.000, +0.148), (-0.052, +0.124),
            (-0.068, +0.062), (-0.074, -0.025), (-0.070, -0.112), (-0.046, -0.172),
        ]
        r_out, r_out2, r_mid, r_vamp, r_col, r_in = [], [], [], [], [], []
        for dx, py in fp:
            z0 = 0.007 if py < -0.165 else 0.000
            r_out.append(bm.verts.new(V(cx + dx * 1.04, py * 1.00, z0)))
            r_out2.append(bm.verts.new(V(cx + dx * 1.07, py * 1.02, z0 + 0.012)))
            mid_z = 0.030 if py < -0.13 else (0.040 if py > 0.05 else 0.036)
            r_mid.append(bm.verts.new(V(cx + dx * 1.10, py * 1.03, mid_z)))
            if py < -0.13:
                vz, vy = 0.052, py * 0.92
            elif py < -0.04:
                vz, vy = 0.068, py * 0.92
            elif py < 0.04:
                vz, vy = 0.090, py * 0.90
            else:
                vz, vy = 0.096, py * 0.90
            r_vamp.append(bm.verts.new(V(cx + dx * 0.92, vy, vz)))
            if py < -0.08:
                cz_c, cy_c, cx_c = 0.060, py * 0.72, dx * 0.62
            elif py < 0.01:
                cz_c, cy_c, cx_c = 0.106, py * 0.78, dx * 0.68
            else:
                cz_c, cy_c, cx_c = 0.102, py * 0.80, dx * 0.76
            r_col.append(bm.verts.new(V(cx + cx_c, cy_c, cz_c)))
            r_in.append(bm.verts.new(V(cx + cx_c * 0.75, cy_c * 0.82, max(0.054, cz_c - 0.022))))

        n = len(fp)
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((r_out[i], r_out[ni], r_out2[ni], r_out2[i]))
            bm.faces.new((r_out2[i], r_out2[ni], r_mid[ni], r_mid[i]))
            bm.faces.new((r_mid[i], r_mid[ni], r_vamp[ni], r_vamp[i]))
            bm.faces.new((r_vamp[i], r_vamp[ni], r_col[ni], r_col[i]))
            bm.faces.new((r_col[i], r_col[ni], r_in[ni], r_in[i]))
        cb = bm.verts.new(V(cx, -0.02, 0.000))
        ct = bm.verts.new(V(cx, +0.02, 0.072))
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((r_out[ni], r_out[i], cb))
            bm.faces.new((r_in[i], r_in[ni], ct))

    obj = make_mesh_part("Shoes_NB990", bm, "Shoes", smooth=True, subsurf_levels=1)
    uv = obj.data.uv_layers.active
    for poly in obj.data.polygons:
        is_top_vamp = poly.normal.z > 0.45
        for li in poly.loop_indices:
            vco = obj.data.vertices[obj.data.loops[li].vertex_index].co
            cox, coy, coz = vco.x / (X_MUL * S), vco.y / (Y_MUL * S), vco.z / S
            if is_top_vamp:
                local_x = cox - (0.195 if cox >= 0 else -0.195)
                u = 0.08 + np.clip((local_x + 0.076) / 0.152, 0.0, 1.0) * 0.84
                v = 0.53 + np.clip((coy + 0.194) / 0.340, 0.0, 1.0) * 0.44
            else:
                u = 0.02 + np.clip((coy + 0.196) / 0.348, 0.0, 1.0) * 0.96
                v = 0.02 + np.clip(coz / 0.110, 0.0, 1.0) * 0.45
            uv.data[li].uv = (float(u), float(v))
    set_weights(obj, shoes_weights)
    bake_vertex_ao(obj, strength=0.28, ray_dist_m=0.08)
    return obj

shoes_nb990 = build_nb990()

def build_fuelcell_trail():
    sys.path.insert(0, "/tmp/ps2-studio-v2/scripts")
    import model_nb_fuelcell as fc_mod
    obj = fc_mod.build_nb_fuelcell_pair_object(
        name="Shoes_FuelCellTrail",
        x_offset=0.195,
        y_center_shift=-0.025,
        length=0.335,
        width=0.138,
        height=0.132,
        toe_out_deg=3.0,
    )
    for v in obj.data.vertices:
        v.co = V(v.co.x, v.co.y, v.co.z)
    obj.data.update()
    obj.parent = base_body.parent
    obj.matrix_parent_inverse = base_body.matrix_parent_inverse.copy()
    obj.matrix_basis = base_body.matrix_basis.copy()
    obj.data.materials.clear()
    obj.data.materials.append(MATS["Shoes"])
    set_weights(obj, shoes_weights)
    bake_vertex_ao(obj, strength=0.22, ray_dist_m=0.06)
    return obj

shoes_fuelcell = build_fuelcell_trail()

# =========================================================
# 5. ACCESSORIES + 1:1 SCULPTED SUBDIVIDED WAVY CURTAIN HAIR!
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
acc_beanie = make_mesh_part("Acc_Beanie", bm_be, "Headwear", smooth=True, subsurf_levels=1)
uv_be = acc_beanie.data.uv_layers.active
for poly in acc_beanie.data.polygons:
    for li in poly.loop_indices:
        vco = acc_beanie.data.vertices[acc_beanie.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_be.data[li].uv = (float(0.05 + np.clip((cox + 0.115)/0.23, 0, 1)*0.90), float(0.05 + np.clip((coz - 1.68)/0.17, 0, 1)*0.90))
set_weights(acc_beanie, lambda cm: {'head_022': 1.0})
bake_vertex_ao(acc_beanie, strength=0.22, ray_dist_m=0.08)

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
acc_cap = make_mesh_part("Acc_Cap", bm_cp, "Headwear", smooth=True, subsurf_levels=1)
uv_cp = acc_cap.data.uv_layers.active
for poly in acc_cap.data.polygons:
    for li in poly.loop_indices:
        vco = acc_cap.data.vertices[acc_cap.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_cp.data[li].uv = (float(0.06 + np.clip((cox + 0.11)/0.22, 0, 1)*0.88), float(0.06 + np.clip((coz - 1.71)/0.14, 0, 1)*0.88))
set_weights(acc_cap, lambda cm: {'head_022': 1.0})
bake_vertex_ao(acc_cap, strength=0.22, ray_dist_m=0.08)

# --- ACC 2B: Acc_MessyHair (1:1 Sculpted Subdivided Multi-Strand Curtain / Comma Wavy Hair!) ---
bm_hr = bmesh.new()

# 1. Inner snug skull-hugging hair shell that ARCHES CLEANLY OVER THE 3D EARS and tapers INWARD at back nape!
hr_levels = [
    (1.636, +0.064, 0.078, 0.018, 0.104),  # Tightly tapered back nape hugging neck (no bob/mullet tail!)
    (1.680, +0.060, 0.088, 0.050, 0.118),  # Ear-arch contour level
    (1.734, +0.056, 0.095, 0.088, 0.124),  # Temple volume
    (1.786, +0.054, 0.094, 0.095, 0.120),  # Natural crown height (not tall dome!)
    (1.818, +0.054, 0.064, 0.070, 0.078),  # Low flat-wavy crown dome
]
h_r = []
for ri, (z, cy, rx, ryf, ryb) in enumerate(hr_levels):
    rv = []
    for i in range(16):
        ang = (2.0 * math.pi * i) / 16
        sa, ca = math.sin(ang), math.cos(ang)
        r_f = ryf if ca >= 0 else ryb
        ear_mask = math.exp(-((ca - 0.05) / 0.36) ** 2) * (abs(sa) ** 3)
        if ri == 0:
            z_adj = 0.120 * max(0.0, ca + 0.25) + 0.086 * ear_mask
        elif ri == 1:
            z_adj = 0.074 * max(0.0, ca - 0.05) + 0.048 * ear_mask
        elif ri == 2 and ca > 0.45:
            part_open = math.exp(-((sa + 0.16) * 4.0) ** 2)
            z_adj = 0.026 * part_open + 0.010 * max(0.0, ca - 0.45)
        else:
            z_adj = 0.0
        rv.append(bm_hr.verts.new(V(sa * rx, cy - ca * r_f, z + z_adj)))
    h_r.append(rv)

for ri in range(len(h_r) - 1):
    for i in range(16):
        ni = (i + 1) % 16
        bm_hr.faces.new((h_r[ri][i], h_r[ri][ni], h_r[ri+1][ni], h_r[ri+1][i]))
hcr = bm_hr.verts.new(V(0.0, +0.054, 1.830))
for i in range(16):
    ni = (i + 1) % 16
    bm_hr.faces.new((h_r[-1][i], h_r[-1][ni], hcr))

# 2. Sculpted 3D Organic Tapered Hair Strands (smooth diamond-hex tubes tapering cleanly to fine tips!)
def add_sculpted_strand(ctrl_pts):
    """ctrl_pts: list of (x, y, z, width_m, thick_m) along strand root -> tapered tip."""
    rings = []
    n_pts = len(ctrl_pts)
    for k, (x, y, z, w, th) in enumerate(ctrl_pts):
        p = mathutils.Vector((x, y, z))
        if k == 0:
            tang = (mathutils.Vector(ctrl_pts[1][:3]) - p).normalized()
        elif k == n_pts - 1:
            tang = (p - mathutils.Vector(ctrl_pts[k-1][:3])).normalized()
        else:
            tang = (mathutils.Vector(ctrl_pts[k+1][:3]) - mathutils.Vector(ctrl_pts[k-1][:3])).normalized()
        # Outward radial direction from skull center (0, 0.052, 1.72)
        out_n = (p - mathutils.Vector((0.0, 0.052, 1.72))).normalized()
        side_v = tang.cross(out_n)
        if side_v.length < 1e-4:
            side_v = mathutils.Vector((1, 0, 0))
        else:
            side_v.normalize()
        out_v = side_v.cross(tang).normalized()
        if out_v.dot(out_n) < 0:
            out_v = -out_v

        # 6-point sleek lenticular strand cross-section (smooth ribbon, zero boxy corners!)
        ring_v = []
        for ca_s, sa_s in [(1.0, 0.0), (0.5, 0.86), (-0.5, 0.86), (-1.0, 0.0), (-0.5, -0.65), (0.5, -0.65)]:
            pos = p + side_v * (ca_s * w) + out_v * (sa_s * th)
            ring_v.append(bm_hr.verts.new(V(*pos)))
        rings.append(ring_v)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k+1]
        for j in range(6):
            nj = (j + 1) % 6
            bm_hr.faces.new((r0[j], r0[nj], r1[nj], r1[j]))

    # Sharp sculpted root & tip apexes
    p0 = mathutils.Vector(ctrl_pts[0][:3])
    p_end = mathutils.Vector(ctrl_pts[-1][:3])
    t_end = (p_end - mathutils.Vector(ctrl_pts[-2][:3])).normalized()
    v_root = bm_hr.verts.new(V(*p0))
    v_tip  = bm_hr.verts.new(V(*(p_end + t_end * 0.012)))
    for j in range(6):
        nj = (j + 1) % 6
        bm_hr.faces.new((rings[0][nj], rings[0][j], v_root))
        bm_hr.faces.new((rings[-1][j], rings[-1][nj], v_tip))

# FRONT CURTAIN / COMMA BANGS (sleek lower-profile wavy bangs sweeping cleanly outward, zero tall turban dome!)
add_sculpted_strand([
    (-0.014, -0.022, 1.806, 0.020, 0.010),
    (+0.020, -0.056, 1.786, 0.024, 0.012),
    (+0.056, -0.056, 1.762, 0.022, 0.010),
    (+0.084, -0.028, 1.738, 0.016, 0.008),
    (+0.094, +0.004, 1.714, 0.008, 0.004),
])
add_sculpted_strand([
    (-0.004, +0.006, 1.820, 0.022, 0.010),
    (+0.044, -0.030, 1.800, 0.025, 0.011),
    (+0.082, -0.010, 1.770, 0.020, 0.009),
    (+0.095, +0.026, 1.732, 0.011, 0.005),
])
add_sculpted_strand([
    (-0.008, -0.036, 1.792, 0.013, 0.007),
    (+0.024, -0.060, 1.768, 0.014, 0.007),
    (+0.050, -0.056, 1.746, 0.009, 0.005),
    (+0.066, -0.042, 1.732, 0.005, 0.003),
])
add_sculpted_strand([
    (-0.018, -0.022, 1.805, 0.020, 0.010),
    (-0.048, -0.052, 1.784, 0.023, 0.011),
    (-0.078, -0.040, 1.758, 0.020, 0.010),
    (-0.092, -0.006, 1.730, 0.014, 0.007),
    (-0.094, +0.014, 1.708, 0.007, 0.004),
])
add_sculpted_strand([
    (-0.012, +0.008, 1.818, 0.022, 0.010),
    (-0.054, -0.024, 1.798, 0.024, 0.011),
    (-0.088, -0.002, 1.766, 0.018, 0.009),
    (-0.095, +0.028, 1.728, 0.010, 0.005),
])

# TOUSLED LOW-PROFILE CROWN LOCKS (hugging crown cleanly without adding helmet height!)
for sx, sy0, sy1, sz in [
    (+0.026, +0.048, -0.018, 1.826),
    (-0.026, +0.050, -0.016, 1.825),
    (+0.054, +0.068, +0.032, 1.814),
    (-0.054, +0.068, +0.032, 1.814),
]:
    add_sculpted_strand([
        (sx * 0.4,  sy0,           sz,        0.022, 0.009),
        (sx * 1.12, (sy0+sy1)*0.5, sz - 0.010, 0.024, 0.010),
        (sx * 1.50, sy1,           sz - 0.036, 0.016, 0.008),
        (sx * 1.60, sy1 - 0.010,   sz - 0.062, 0.007, 0.004),
    ])

# SIDEBURN TUFTS + TAPERED BEHIND-EAR LOCKS (hugging neck cleanly!)
for s in (+1.0, -1.0):
    add_sculpted_strand([
        (0.092 * s, +0.008, 1.740, 0.012, 0.006),
        (0.090 * s, +0.018, 1.712, 0.010, 0.005),
        (0.086 * s, +0.024, 1.682, 0.006, 0.004),
        (0.084 * s, +0.026, 1.664, 0.003, 0.002),
    ])
    add_sculpted_strand([
        (0.084 * s, +0.042, 1.772, 0.020, 0.009),
        (0.092 * s, +0.072, 1.738, 0.022, 0.009),
        (0.084 * s, +0.092, 1.696, 0.016, 0.008),
        (0.068 * s, +0.094, 1.656, 0.009, 0.005),
    ])

# BACK OCCIPITAL / NAPE LOCKS (tapered smoothly INWARD toward neck — zero mullet tail!)
for bx in (-0.052, -0.017, +0.017, +0.052):
    add_sculpted_strand([
        (bx * 0.75, +0.096, 1.804, 0.022, 0.010),
        (bx * 1.00, +0.130, 1.756, 0.024, 0.010),
        (bx * 0.92, +0.124, 1.700, 0.018, 0.008),
        (bx * 0.72, +0.102, 1.644, 0.009, 0.005),
    ])

# Catmull-Clark SUBSURF Level 1 on the 16-ring skull + 19 sculpted 6-sided strands -> buttery smooth organic hair!
acc_hair = make_mesh_part("Acc_MessyHair", bm_hr, "Headwear", smooth=True, subsurf_levels=1)
uv_hr = acc_hair.data.uv_layers.active
for poly in acc_hair.data.polygons:
    for li in poly.loop_indices:
        vco = acc_hair.data.vertices[acc_hair.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_hr.data[li].uv = (float(0.05 + np.clip((cox + 0.13)/0.26, 0, 1)*0.90), float(0.05 + np.clip((coz - 1.62)/0.25, 0, 1)*0.90))
set_weights(acc_hair, lambda cm: {'head_022': 1.0})
bake_vertex_ao(acc_hair, strength=0.38, ray_dist_m=0.07)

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
acc_oval = make_mesh_part("Acc_OvalShades", bm_os, "Shades", smooth=True, subsurf_levels=1)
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
acc_visor = make_mesh_part("Acc_VisorShades", bm_vs, "Shades", smooth=True, subsurf_levels=1)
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
acc_backpack = make_mesh_part("Acc_Backpack", bm_bp, "Bag", smooth=True, subsurf_levels=1)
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
acc_sling = make_mesh_part("Acc_SlingBag", bm_sb, "Bag", smooth=True, subsurf_levels=1)
uv_sb = acc_sling.data.uv_layers.active
for poly in acc_sling.data.polygons:
    for li in poly.loop_indices:
        vco = acc_sling.data.vertices[acc_sling.data.loops[li].vertex_index].co
        cox, coz = vco.x / (X_MUL * S), vco.z / S
        uv_sb.data[li].uv = (float(0.05 + np.clip((cox + 0.26)/0.44, 0, 1)*0.90), float(0.05 + np.clip((coz - 0.93)/0.58, 0, 1)*0.90))
set_weights(acc_sling, lambda cm: {'spine_02_08': 0.7, 'spine_01_07': 0.3} if cm.z > 1.25 else {'spine_01_07': 0.75, 'pelvis_02': 0.25})

bpy.data.objects.remove(base_body, do_unlink=True)

all_parts = sorted([o for o in bpy.data.objects if o.type == 'MESH'], key=lambda o: o.name)
total_t = 0
for o in all_parts:
    tris = sum(len(p.vertices) - 2 for p in o.data.polygons)
    total_t += tris
    print(f"  [{gender.upper()}] {o.name:24s} | Tris={tris:5d}")
print(f"  [{gender.upper()}] TOTAL LIBRARY TRIS = {total_t}")

wardrobe_glb = os.path.join(assets_dir, f"gorpcore_wardrobe_{gender}.glb")
wardrobe_blend = os.path.join(assets_dir, f"gorpcore_wardrobe_{gender}.blend")
bpy.ops.export_scene.gltf(
    filepath=wardrobe_glb,
    export_format='GLB',
    export_apply=False,
    export_skins=True,
    export_yup=True,
    export_vertex_color='ACTIVE',
)
bpy.ops.wm.save_as_mainfile(filepath=wardrobe_blend)
print(f"EXPORTED SMOOTH 1:1 GLB: {wardrobe_glb} ({os.path.getsize(wardrobe_glb)} bytes)")
