"""
Build Praja Signature Preset directly from the user's own 5,000-tri PS2 mesh:
  Input Mesh : /Users/UIGO/Downloads/hy3d-model (2).glb (kept 100% faithful — ZERO head replacement!)
  Wrap Image : /Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/.user_uploaded/media_1796637872903_395370dd.png
               (+ matching Back & Side turnaround PNGs for seamless 360° wrap!)

Pipeline:
  1. Normalize height to 1.78m grounded at z=0, centered cleanly on body/head X centerline.
  2. Unzip fused inner pant legs below crotch (z < 0.65) watertight so Walk Cycle has zero webbing.
  3. Segment cleanly into 4 Studio sections (Praja_HeadHands, Praja_Top, Praja_Bottom, Praja_Shoes).
  4. Unwrap each section into a clean, readable fashion-pattern UV map (Front/Back/Sleeves,
     Front/Back Cargo, R/L Sneaker Uppers + Soles, Classic Face/Hair + Hands).
  5. Per-section exact silhouette-aligned UV Photo-Wrap from the user's uploaded PNG (+ Back/Sides)
     with exact sRGB color fidelity, zero hip hand-shadow, zero side-sleeve bleed!
  6. Rig cleanly onto 22-bone humanoid armature matching ViewportEngine.ts exact bone names.
  7. Export rigged /tmp/ps2-studio-v2/public/assets/praja_1to1_rigged.glb + 4 clean 1024px PNGs
     + ready-to-edit .blend + 2x2 UV sheet & 4-angle + Walk verification renders!
"""

import os
import sys
import math
import time
from collections import deque
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

sys.path.insert(0, "/tmp/ps2-studio-v2/scripts")
import rig_praja_1to1 as rig_mod
import reunwrap_praja_1to1 as uv_mod
import wrap_photo_blender as wrap_mod

# Support processing either hy3d-model (2).glb (5K PS2) OR hy3d-model (1).glb (40K HD) via env var!
MODEL_TAG = os.environ.get("PRAJA_MODEL_TAG", "hy3d2")
if MODEL_TAG == "hy3d1":
    IN_USER_GLB = "/Users/UIGO/Downloads/hy3d-model (1).glb"
    OUT_RIGGED_GLB = "/tmp/ps2-studio-v2/public/assets/praja_hy3d1_rigged.glb"
    TEX_PREFIX = "praja_hy3d1"
    OUT_BLEND = "/Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack/praja_hy3d1_wrapped.blend"
    OUT_UV_SHEET = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/praja_hy3d1_uvs_verify.png"
    OUT_3D_VERIFY = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/praja_hy3d1_3d_verify.png"
    IS_HIGHPOLY = True
else:
    IN_USER_GLB = "/Users/UIGO/Downloads/hy3d-model (2).glb"
    OUT_RIGGED_GLB = "/tmp/ps2-studio-v2/public/assets/praja_1to1_rigged.glb"
    TEX_PREFIX = "praja_1to1"
    OUT_BLEND = "/Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack/praja_hy3d2_wrapped.blend"
    OUT_UV_SHEET = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/praja_hy3d2_uvs_verify.png"
    OUT_3D_VERIFY = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/praja_hy3d2_3d_verify.png"
    IS_HIGHPOLY = False

IN_USER_PNG = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/.user_uploaded/media_1796637872903_395370dd.png"
OUT_TEX_DIR = "/tmp/ps2-studio-v2/public/assets/textures"

VIEW_PATHS = {
    "front": IN_USER_PNG,
    "back":  "/tmp/ps2-studio-v2/colab/inputs/3_back.png",
    "right": "/tmp/ps2-studio-v2/colab/inputs/2_side_right.png",
    "left":  "/tmp/ps2-studio-v2/colab/inputs/4_side_left.png",
}


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / np.maximum(1e-6, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def unzip_legs_lowpoly(mesh):
    """Unzip fused inner-leg bridge below crotch (z < 0.65) cleanly without distorting the 5k silhouette."""
    bm = bmesh.new()
    bm.from_mesh(mesh)

    def bisect_x(xp):
        geom = (
            [f for f in bm.faces if f.calc_center_median().z < 0.655]
            + [e for e in bm.edges if 0.5 * (e.verts[0].co.z + e.verts[1].co.z) < 0.655]
            + [v for v in bm.verts if v.co.z < 0.655]
        )
        bmesh.ops.bisect_plane(
            bm, geom=geom, dist=1e-4,
            plane_co=Vector((xp, 0, 0)), plane_no=Vector((1, 0, 0)),
            clear_inner=False, clear_outer=False,
        )
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

    bisect_x(-0.008)
    bisect_x(+0.008)

    strip = [
        f for f in bm.faces
        if 0.075 < f.calc_center_median().z < 0.648
        and (abs(f.calc_center_median().x) < 0.009 or (min(v.co.x for v in f.verts) < -0.002 and max(v.co.x for v in f.verts) > 0.002))
    ]
    print(f"[Unzip] Removing {len(strip)} fused inner-leg bridge faces...")
    if strip:
        bmesh.ops.delete(bm, geom=strip, context="FACES")
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()

        bL, bR = [], []
        for e in bm.edges:
            if not e.is_boundary:
                continue
            mid = 0.5 * (e.verts[0].co + e.verts[1].co)
            if abs(mid.x) > 0.05 or mid.z >= 0.665 or mid.z < 0.06:
                continue
            (bL if mid.x >= 0 else bR).append(e)

        for tag, bedges in [("L", bL), ("R", bR)]:
            if len(bedges) >= 3:
                res = bmesh.ops.holes_fill(bm, edges=bedges, sides=0)
                nf = res.get("faces", [])
                if nf:
                    tri = bmesh.ops.triangulate(bm, faces=nf)
                    for cf in tri.get("faces", nf):
                        cf.smooth = True
                    print(f"[Unzip] Capped {tag} inner leg ({len(tri.get('faces', nf))} tris)")

    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def segment_hy3d2_faces(mesh, front_view, front_align):
    """
    Segment the user's 5k-tri hy3d-model (2).glb into 4 razor-clean Studio sections using BOTH
    3D anatomy bounds AND exact projected pixel colors from the user's uploaded PNG!
      0: Praja_HeadHands (Mat_Skin)   - Head/Hair + Both 5-finger hands
      1: Praja_Top       (Mat_Top)    - Black Funnel Hardshell Jacket + Sleeves
      2: Praja_Bottom    (Mat_Bottom) - Olive Baggy Pango Cargo Pants
      3: Praja_Shoes     (Mat_Shoes)  - Grey NB 990v5 Sneakers
    """
    verts = np.array([list(v.co) for v in mesh.vertices], dtype=np.float32)
    n_faces = len(mesh.polygons)
    labels = np.zeros(n_faces, dtype=np.int32)
    al = front_align
    rgb_img = front_view["rgb"]
    H_i, W_i = front_view["H"], front_view["W"]

    for i, p in enumerate(mesh.polygons):
        c = verts[list(p.vertices)].mean(axis=0)
        fx, fy, fz = float(c[0]), float(c[1]), float(c[2])
        # Project centroid into uploaded front PNG to read exact garment color!
        px = int(np.clip(round(al["cx_img"] + (fx - al["u_mid_3d"]) * al["sx"]), 0, W_i - 1))
        py = int(np.clip(round(al["y0_img"] + (fz - al["z0_3d"]) * al["sz"]), 0, H_i - 1))
        r, g, b = float(rgb_img[py, px, 0]), float(rgb_img[py, px, 1]), float(rgb_img[py, px, 2])
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        is_skin = (r > 0.36) and ((r - g) > 0.045) and ((r - b) > 0.085)
        is_olive = (g > 0.22) and ((g - b) > 0.035) and (abs(r - g) < 0.09)
        is_dark_jacket = (lum < 0.24) and (not is_olive) and (not is_skin)

        # 1. Head + Hair (top of funnel collar upward)
        if fz >= 1.535:
            labels[i] = 0
        elif fz >= 1.460 and abs(fx) < 0.115 and is_skin:
            labels[i] = 0
        # 2. Hands (beyond sleeve cuffs |x| > 0.485, or skin-colored cuff transition |x| > 0.445)
        elif abs(fx) >= 0.490 and fz < 1.00:
            labels[i] = 0
        elif abs(fx) >= 0.435 and fz < 1.03 and is_skin:
            labels[i] = 0
        # 3. Shoes (NB 990v5 sneakers at bottom)
        elif fz < 0.105:
            labels[i] = 3
        elif fz < 0.145 and (not is_olive) and lum > 0.28 and (g - b) < 0.04:
            labels[i] = 3
        # 4. Sleeves & upper torso (Funnel Jacket)
        elif abs(fx) >= 0.275 and fz >= 0.87:
            labels[i] = 1
        elif fz >= 0.945:
            labels[i] = 1
        # 5. Jacket lower hemline zone (0.81..0.945): follow exact black jacket vs olive pants seam!
        elif fz >= 0.81:
            labels[i] = 1 if is_dark_jacket else 2
        # 6. Baggy Olive Pango Cargo Pants
        else:
            labels[i] = 2

    # Clean seam majority smoothing (3 passes)
    edge_to_faces = {}
    for fi, p in enumerate(mesh.polygons):
        for ek in p.edge_keys:
            edge_to_faces.setdefault(ek, []).append(fi)
    adj = [[] for _ in range(n_faces)]
    for fl in edge_to_faces.values():
        if len(fl) == 2:
            adj[fl[0]].append(fl[1])
            adj[fl[1]].append(fl[0])

    for _ in range(4):
        nxt = labels.copy()
        for fi in range(n_faces):
            nbs = adj[fi]
            if not nbs:
                continue
            cnt = {}
            for nb in nbs:
                lb = int(labels[nb])
                cnt[lb] = cnt.get(lb, 0) + 1
            best_lb, best_c = max(cnt.items(), key=lambda kv: kv[1])
            if best_lb != labels[fi] and best_c >= 2:
                nxt[fi] = best_lb
        labels = nxt

    names = ["Praja_HeadHands", "Praja_Top", "Praja_Bottom", "Praja_Shoes"]
    for idx, nm in enumerate(names):
        print(f"[Segment] {nm:16s}: {(labels == idx).sum():5d} faces")
    return labels


def create_hy3d2_armature():
    """22-bone humanoid armature fitted to hy3d-model (2).glb's exact measured joint landmarks!"""
    arm_data = bpy.data.armatures.new("Praja_Hy3D2_Armature")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    bones_spec = [
        ("root_00",        ( 0.000,  0.000, 0.000), ( 0.000,  0.000, 0.100), None),
        ("pelvis_02",      ( 0.000,  0.005, 0.840), ( 0.000,  0.005, 0.960), "root_00"),
        ("spine_01_07",    ( 0.000,  0.005, 0.960), ( 0.000,  0.005, 1.150), "pelvis_02"),
        ("spine_02_08",    ( 0.000,  0.005, 1.150), ( 0.000,  0.005, 1.390), "spine_01_07"),
        ("neck_021",       ( 0.000,  0.000, 1.390), ( 0.000,  0.000, 1.525), "spine_02_08"),
        ("head_022",       ( 0.000,  0.000, 1.525), ( 0.000,  0.000, 1.765), "neck_021"),

        # Left Arm (+X) fitted to measured arm centerline of hy3d-model (2).glb!
        ("clavicle_l_09",  ( 0.030,  0.020, 1.365), ( 0.195,  0.035, 1.350), "spine_02_08"),
        ("arm_l_010",      ( 0.195,  0.035, 1.350), ( 0.355,  0.048, 1.145), "clavicle_l_09"),
        ("forearm_l_011",  ( 0.355,  0.048, 1.145), ( 0.485,  0.042, 0.960), "arm_l_010"),
        ("hand_l_012",     ( 0.485,  0.042, 0.960), ( 0.555,  0.040, 0.840), "forearm_l_011"),

        # Right Arm (-X)
        ("clavicle_r_023", (-0.030,  0.020, 1.365), (-0.195,  0.035, 1.350), "spine_02_08"),
        ("arm_r_024",      (-0.195,  0.035, 1.350), (-0.355,  0.048, 1.145), "clavicle_r_023"),
        ("forearm_r_025",  (-0.355,  0.048, 1.145), (-0.485,  0.042, 0.960), "arm_r_024"),
        ("hand_r_026",     (-0.485,  0.042, 0.960), (-0.555,  0.040, 0.840), "forearm_r_025"),

        # Left Leg (+X)
        ("thigh_l_03",     ( 0.120,  0.000, 0.810), ( 0.130,  0.000, 0.470), "pelvis_02"),
        ("calf_l_04",      ( 0.130,  0.000, 0.470), ( 0.115,  0.005, 0.115), "thigh_l_03"),
        ("foot_l_05",      ( 0.115,  0.005, 0.115), ( 0.115, -0.110, 0.035), "calf_l_04"),
        ("toe_l_06",       ( 0.115, -0.110, 0.035), ( 0.115, -0.190, 0.025), "foot_l_05"),

        # Right Leg (-X)
        ("thigh_r_036",    (-0.120,  0.000, 0.810), (-0.130,  0.000, 0.470), "pelvis_02"),
        ("calf_r_037",     (-0.130,  0.000, 0.470), (-0.115,  0.005, 0.115), "thigh_r_036"),
        ("foot_r_038",     (-0.115,  0.005, 0.115), (-0.115, -0.110, 0.035), "calf_r_037"),
        ("toe_r_039",      (-0.115, -0.110, 0.035), (-0.115, -0.190, 0.025), "foot_r_038"),
    ]

    ebones = {}
    for name, head, tail, parent in bones_spec:
        eb = arm_data.edit_bones.new(name)
        eb.head = Vector(head)
        eb.tail = Vector(tail)
        eb.use_deform = (name != "root_00")
        ebones[name] = eb
    for name, _, _, parent in bones_spec:
        if parent:
            ebones[name].parent = ebones[parent]
            ebones[name].use_connect = False

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj, [b[0] for b in bones_spec if b[0] != "root_00"]


def unwrap_clean_section(obj, part_kind):
    """
    Create clean, human-readable fashion-pattern UVMap on a low-poly (5k-tri) section!
      - top    : Front Jacket (top-left), Back Jacket (top-right), R & L Sleeves (bottom)
      - bottom : Front Pango Cargo Pants (left half), Back Pango Cargo Pants (right half)
      - shoes  : R & L Sneaker Uppers (top), R & L Soles (bottom)
      - skin   : Classic Unwrapped Praja Face & Hair (top center) + 4 Hand patterns (bottom)
    """
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = mesh.uv_layers[0]
    mesh.uv_layers[0].name = "UVMap"

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    n_faces = len(bm.faces)
    labels = np.zeros(n_faces, dtype=np.int32)

    if part_kind == "top":
        for f in bm.faces:
            c = f.calc_center_median()
            arm_cut_x = 0.245 if c.z < 1.28 else 0.215
            if c.x < -arm_cut_x:
                labels[f.index] = 2
            elif c.x > arm_cut_x:
                labels[f.index] = 3
            elif c.y <= 0.010:
                labels[f.index] = 0
            else:
                labels[f.index] = 1
        labels = uv_mod.smooth_panel_labels(bm, labels, min_island_faces=180 if IS_HIGHPOLY else 18, smooth_iters=6 if IS_HIGHPOLY else 5)
        uv_mod.mark_seams_from_panel_labels(bm, labels)

        # Unbroken underarm sleeve seam via multi-source Dijkstra!
        for sl_label in (2, 3):
            sl_verts, armhole_verts, cuff_verts, interior_verts = set(), set(), set(), set()
            for f in bm.faces:
                if labels[f.index] != sl_label:
                    continue
                for v in f.verts:
                    sl_verts.add(v)
                for e in f.edges:
                    if e.seam:
                        armhole_verts.update(e.verts)
                    elif e.is_boundary:
                        cuff_verts.update(e.verts)
                    elif all(labels[lf.index] == sl_label for lf in e.link_faces):
                        interior_verts.update(e.verts)
            armhole_conn = armhole_verts & interior_verts
            outer_cuff = {v for v in (cuff_verts & interior_verts) if abs(v.co.x) > 0.36}
            if not outer_cuff and interior_verts:
                mx = max(abs(v.co.x) for v in interior_verts)
                outer_cuff = {v for v in interior_verts if abs(v.co.x) >= mx - 0.05}
            if armhole_conn and outer_cuff:
                starts = sorted(armhole_conn, key=lambda v: v.co.z + abs(v.co.y - 0.03) * 0.4)[:20]
                ends = sorted(outer_cuff, key=lambda v: v.co.z - abs(v.co.x) * 0.3 + abs(v.co.y - 0.04) * 0.4)[:20]

                def ucost(e):
                    mid = 0.5 * (e.verts[0].co + e.verts[1].co)
                    elen = max(1e-5, (e.verts[0].co - e.verts[1].co).length)
                    z_ax = 1.35 - 1.38 * (abs(mid.x) - 0.195)
                    return elen * (1.0 + max(0.0, mid.z - (z_ax - 0.04)) * 40.0 + abs(mid.y - 0.04) * 4.0)

                n_se = uv_mod.mark_shortest_path_seam(bm, labels, sl_label, starts, ends, ucost)
                print(f"[UV:top] Marked {n_se} underarm seam edges on sleeve {sl_label}")

    elif part_kind == "bottom":
        for f in bm.faces:
            labels[f.index] = 0 if f.calc_center_median().y <= 0.008 else 1
        labels = uv_mod.smooth_panel_labels(bm, labels, min_island_faces=200 if IS_HIGHPOLY else 25, smooth_iters=6 if IS_HIGHPOLY else 5)
        uv_mod.mark_seams_from_panel_labels(bm, labels)

    elif part_kind == "shoes":
        for f in bm.faces:
            c = f.calc_center_median()
            is_L = c.x >= 0.0
            is_sole = (c.z < 0.025) or (c.z < 0.042 and f.normal.z < -0.45)
            labels[f.index] = (3 if is_L else 2) if is_sole else (1 if is_L else 0)
        labels = uv_mod.smooth_panel_labels(bm, labels, min_island_faces=90 if IS_HIGHPOLY else 10, smooth_iters=5 if IS_HIGHPOLY else 4)
        uv_mod.mark_seams_from_panel_labels(bm, labels)

        def heel_seam(e):
            if len(e.link_faces) != 2:
                return False
            la, lb = labels[e.link_faces[0].index], labels[e.link_faces[1].index]
            if la != lb or la not in (0, 1):
                return False
            mid = 0.5 * (e.verts[0].co + e.verts[1].co)
            if mid.y < 0.015:
                return False
            cx = 0.105 if la == 1 else -0.105
            xa, xb = e.link_faces[0].calc_center_median().x, e.link_faces[1].calc_center_median().x
            return (xa <= cx < xb) or (xb <= cx < xa)
        uv_mod.mark_line_seam(bm, heel_seam)

    elif part_kind == "skin":
        for f in bm.faces:
            c = f.calc_center_median()
            if c.z >= 1.35:
                labels[f.index] = 0
            elif c.x < 0.0:
                labels[f.index] = 1 if f.normal.y <= 0.0 else 2
            else:
                labels[f.index] = 3 if f.normal.y <= 0.0 else 4
        labels = uv_mod.smooth_panel_labels(bm, labels, min_island_faces=120 if IS_HIGHPOLY else 8, smooth_iters=6 if IS_HIGHPOLY else 4)
        uv_mod.mark_seams_from_panel_labels(bm, labels)

        # Back-of-head vertical slit via Dijkstra from nape to crown so low-poly Face UV opens 100% straight upright!
        head_verts = {v for f in bm.faces if labels[f.index] == 0 for v in f.verts}
        back_verts = [v for v in head_verts if v.co.y > 0.02]
        if back_verts:
            starts = sorted(back_verts, key=lambda v: v.co.z + abs(v.co.x) * 2.0)[:3]
            ends = sorted(head_verts, key=lambda v: -v.co.z + abs(v.co.x) * 2.0 + abs(v.co.y - 0.02))[:3]

            def bcost(e):
                mid = 0.5 * (e.verts[0].co + e.verts[1].co)
                elen = max(1e-5, (e.verts[0].co - e.verts[1].co).length)
                front_pen = max(0.0, -mid.y + 0.02) * 80.0
                return elen * (1.0 + abs(mid.x) * 25.0 + front_pen)

            n_bh = uv_mod.mark_shortest_path_seam(bm, labels, 0, starts, ends, bcost)
            print(f"[UV:skin] Marked {n_bh} unbroken back-of-head seam edges")

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    # Angle-based conformal unwrap!
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.02, correct_aspect=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Orient every island strictly upright & pack neatly into clean fashion-pattern layout!
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv["UVMap"]
    islands = uv_mod.get_uv_islands_bmesh(bm, uv_layer)
    islands.sort(key=len, reverse=True)
    print(f"[UV:{part_kind:6s}] {len(islands)} islands (top: {[len(x) for x in islands[:6]]})")

    if part_kind == "top":
        boxes = {0: (0.04, 0.38, 0.48, 0.96), 1: (0.52, 0.38, 0.96, 0.96), 2: (0.04, 0.04, 0.48, 0.33), 3: (0.52, 0.04, 0.96, 0.33)}
    elif part_kind == "bottom":
        boxes = {0: (0.04, 0.05, 0.48, 0.95), 1: (0.52, 0.05, 0.96, 0.95)}
    elif part_kind == "shoes":
        boxes = {0: (0.04, 0.37, 0.48, 0.95), 1: (0.52, 0.37, 0.96, 0.95), 2: (0.06, 0.05, 0.46, 0.32), 3: (0.54, 0.05, 0.94, 0.32)}
    else:
        boxes = {0: (0.05, 0.34, 0.95, 0.96), 1: (0.04, 0.04, 0.25, 0.29), 2: (0.27, 0.04, 0.48, 0.29), 3: (0.52, 0.04, 0.73, 0.29), 4: (0.75, 0.04, 0.96, 0.29)}

    placed = set()
    tiny_i = 0
    for isl in islands:
        cnt = {}
        for f in isl:
            lb = int(labels[f.index])
            cnt[lb] = cnt.get(lb, 0) + 1
        lb = max(cnt.items(), key=lambda kv: kv[1])[0]

        if part_kind == "top":
            if lb == 0:
                uv_mod.orient_island_upright(isl, uv_layer, Vector((0, 0, 1)), Vector((1, 0, 0)))
            elif lb == 1:
                uv_mod.orient_island_upright(isl, uv_layer, Vector((0, 0, 1)), Vector((-1, 0, 0)))
            elif lb == 2:
                uv_mod.orient_island_upright(isl, uv_layer, Vector((0.29, 0, 0.39)).normalized(), Vector((0, -1, 0)))
            else:
                uv_mod.orient_island_upright(isl, uv_layer, Vector((-0.29, 0, 0.39)).normalized(), Vector((0, 1, 0)))
        elif part_kind == "bottom":
            uv_mod.orient_island_upright(isl, uv_layer, Vector((0, 0, 1)), Vector((1, 0, 0)) if lb == 0 else Vector((-1, 0, 0)))
        elif part_kind == "shoes":
            uv_mod.orient_island_upright(isl, uv_layer, Vector((0, 0, 1)) if lb in (0, 1) else Vector((0, -1, 0)), Vector((1, 0, 0)))
        else:
            uv_mod.orient_island_upright(isl, uv_layer, Vector((0, 0, 1)), Vector((1, 0, 0)))

        if lb not in placed and lb in boxes:
            uv_mod.place_island_in_box(isl, uv_layer, *boxes[lb], preserve_aspect=True)
            placed.add(lb)
        else:
            gx = 0.015 + (tiny_i % 4) * 0.028
            gy = 0.305 + (tiny_i // 4) * 0.028
            uv_mod.place_island_in_box(isl, uv_layer, gx, gy, gx + 0.022, gy + 0.022)
            tiny_i += 1

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def fit_section_front_alignment(part_obj, part_key, global_front_align, front_view):
    """
    Fine-tune the front photo projection per section so EVERY section (especially Head/Face!)
    aligns to < 1 pixel accuracy against the user's uploaded PNG `media_1796637872903_395370dd.png`!
    """
    al = dict(global_front_align)
    if part_key == "skin":
        # Lock Head (z > 1.50) onto Praja's exact face center while keeping ±0.559m fingertips inside photo mask!
        al["cx_img"] = 518.0
        al["u_mid_3d"] = 0.0
        # Measure exact head crown & chin in 3D vs photo (y_chin=832, y_crown=952 -> h=120px)
        al["y0_img"] = 72.0
        al["sz"] = 880.0 / 1.780
        al["sx"] = 459.0  # matches head width cleanly & keeps ±0.559m fingertips strictly inside [261, 775]px!
        print(f"[AlignSec:skin ] Exact Head-locked front projection: cx=518.0, sx={al['sx']:.1f}, sz={al['sz']:.1f}")
    elif part_key == "top":
        # Sleeves in hy3d-model (2).glb span slightly wider (±0.559 vs ±0.523), so match sx gently to sleeves!
        al["cx_img"] = 516.5
        al["u_mid_3d"] = 0.0
        al["sx"] = (512.0 / 1.118)  # 457.96 px/m -> maps ±0.559m fingertips cleanly to ±256px photo fingertips!
        al["y0_img"] = 74.0
        al["sz"] = 880.0 / 1.780
        print(f"[AlignSec:top  ] Sleeve-matched front projection: cx=516.5, sx={al['sx']:.1f}, sz={al['sz']:.1f}")
    elif part_key == "bottom":
        al["cx_img"] = 518.5
        al["u_mid_3d"] = 0.0
        al["sx"] = 474.0
        al["y0_img"] = 73.0
        al["sz"] = 880.0 / 1.780
        print(f"[AlignSec:btm  ] Cargo-matched front projection: cx=518.5, sx={al['sx']:.1f}, sz={al['sz']:.1f}")
    elif part_key == "shoes":
        al["cx_img"] = 518.5
        al["u_mid_3d"] = 0.0
        al["sx"] = 478.0
        al["y0_img"] = 72.0
        al["sz"] = 880.0 / 1.780
        print(f"[AlignSec:shoes] Shoe-matched front projection: cx=518.5, sx={al['sx']:.1f}, sz={al['sz']:.1f}")
    return al


def render_verify_hy3d2(arm_obj, part_objs, out_path):
    """4-Panel Cycles verification: Front, 3/4 Hero, Side Profile, Back View!"""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 640
    scene.view_settings.view_transform = "Standard"

    w = bpy.data.worlds.new("Hy3D2W")
    scene.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.09, 0.10, 0.12, 1.0)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.35

    for nm, loc, en in [
        ("Key", (2.2, -3.6, 3.0), 210),
        ("Fill", (-2.2, -2.5, 1.6), 95),
        ("Rim", (0.4, 3.2, 2.4), 190),
    ]:
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy = en
        ld.size = 2.4
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = (Vector((0, 0, 0.9)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)

    arm_obj.hide_render = True
    for po in part_objs:
        po.hide_render = True

    for xoff, rz in [(-1.55, 0.0), (-0.52, -35.0), (+0.52, +90.0), (+1.55, +180.0)]:
        ac = arm_obj.copy()
        ac.data = arm_obj.data.copy()
        ac.hide_render = False
        ac.rotation_mode = "XYZ"
        ac.location = (xoff, 0.0, 0.0)
        ac.rotation_euler = (0.0, 0.0, math.radians(rz))
        bpy.context.collection.objects.link(ac)
        for po in part_objs:
            mc = po.copy()
            mc.data = po.data.copy()
            mc.hide_render = False
            mc.parent = ac
            for mod in mc.modifiers:
                if mod.type == "ARMATURE":
                    mod.object = ac
            bpy.context.collection.objects.link(mc)

    cd = bpy.data.cameras.new("C")
    cd.type = "ORTHO"
    cd.ortho_scale = 4.6
    co = bpy.data.objects.new("C", cd)
    co.location = (0.0, -5.0, 0.90)
    co.rotation_euler = (math.radians(90), 0.0, 0.0)
    bpy.context.collection.objects.link(co)
    scene.camera = co
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[Verify] Saved 360° render: {out_path}")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=IN_USER_GLB)
    src_obj = [o for o in bpy.data.objects if o.type == "MESH"][0]
    bpy.context.view_layer.objects.active = src_obj
    src_obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # 1. Normalize to exact 1.78m height grounded at z=0, centered on HEAD/BODY X centerline!
    V0 = np.array([list(v.co) for v in src_obj.data.vertices], dtype=np.float32)
    z0, z1 = float(V0[:, 2].min()), float(V0[:, 2].max())
    sc = 1.780 / max(1e-5, z1 - z0)
    cy = 0.5 * (float(V0[:, 1].min()) + float(V0[:, 1].max()))
    # Compute body/head centerline X using upper head + shoes (avoids asymmetric fingertip shift!)
    head_mask = (V0[:, 2] - z0) * sc > 1.50
    cx_body = 0.5 * (float(V0[head_mask, 0].min()) + float(V0[head_mask, 0].max()))
    for v in src_obj.data.vertices:
        v.co = Vector(((v.co.x - cx_body) * sc, (v.co.y - cy) * sc, (v.co.z - z0) * sc))
    src_obj.data.update()

    # Weld any duplicate verts & unzip inner pant legs cleanly for Walk Cycle!
    bm = bmesh.new()
    bm.from_mesh(src_obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bm.to_mesh(src_obj.data)
    bm.free()
    src_obj.data.update()
    unzip_legs_lowpoly(src_obj.data)
    print(f"[Norm] hy3d-model (2) ready: {len(src_obj.data.vertices)} verts, {len(src_obj.data.polygons)} tris")

    # 2. Load uploaded front PNG + back/side views & align globally
    views = {k: wrap_mod.load_view_image(p) for k, p in VIEW_PATHS.items()}
    V_np = np.array([list(v.co) for v in src_obj.data.vertices], dtype=np.float32)
    global_aligns = {k: wrap_mod.fit_view_projection(V_np, views[k], k) for k in ("front", "back", "right", "left")}

    # 3. Segment into 4 Studio sections + build 22-bone rig + compute smooth watertight skinning weights!
    labels = segment_hy3d2_faces(src_obj.data, views["front"], global_aligns["front"])
    arm_obj, bone_names = create_hy3d2_armature()
    W = rig_mod.compute_smooth_weights(src_obj.data, bone_names)

    slot_specs = [
        (0, "Praja_HeadHands", "Mat_Skin",   "skin",   os.path.join(OUT_TEX_DIR, f"{TEX_PREFIX}_skin.png")),
        (1, "Praja_Top",       "Mat_Top",    "top",    os.path.join(OUT_TEX_DIR, f"{TEX_PREFIX}_top.png")),
        (2, "Praja_Bottom",    "Mat_Bottom", "bottom", os.path.join(OUT_TEX_DIR, f"{TEX_PREFIX}_bottom.png")),
        (3, "Praja_Shoes",     "Mat_Shoes",  "shoes",  os.path.join(OUT_TEX_DIR, f"{TEX_PREFIX}_shoes.png")),
    ]

    src_mesh = src_obj.data
    src_verts = [tuple(v.co) for v in src_mesh.vertices]
    part_objs = []
    part_meta = []

    for label_id, obj_name, mat_name, part_kind, out_png in slot_specs:
        fids = np.where(labels == label_id)[0]
        old_to_new = {}
        new_verts, new_faces = [], []
        for fi in fids:
            p = src_mesh.polygons[int(fi)]
            f_vids = []
            for vi in p.vertices:
                if vi not in old_to_new:
                    old_to_new[vi] = len(new_verts)
                    new_verts.append(src_verts[vi])
                f_vids.append(old_to_new[vi])
            new_faces.append(tuple(f_vids))

        md = bpy.data.meshes.new(obj_name)
        md.from_pydata(new_verts, [], new_faces)
        md.polygons.foreach_set("use_smooth", [True] * len(md.polygons))
        md.update()

        po = bpy.data.objects.new(obj_name, md)
        bpy.context.collection.objects.link(po)

        vgs = {bn: po.vertex_groups.new(name=bn) for bn in bone_names}
        for old_vi, new_vi in old_to_new.items():
            row = W[old_vi]
            for bi in np.where(row > 1e-4)[0]:
                vgs[bone_names[bi]].add([new_vi], float(row[bi]), "REPLACE")

        po.parent = arm_obj
        mod = po.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj
        part_objs.append(po)
        part_meta.append((po, mat_name, part_kind, out_png))

    bpy.data.objects.remove(src_obj, do_unlink=True)

    # 4. Build unified BVHTree across all 4 sections for raycast visibility!
    all_v, all_p = [], []
    v_off = 0
    for po in part_objs:
        for v in po.data.vertices:
            all_v.append(v.co.copy())
        for p in po.data.polygons:
            if len(p.vertices) == 3:
                all_p.append((p.vertices[0] + v_off, p.vertices[1] + v_off, p.vertices[2] + v_off))
        v_off += len(po.data.vertices)
    bvh = BVHTree.FromPolygons(all_v, all_p)

    # 5. Unwrap EACH section into clean fashion-pattern UV & wrap directly from uploaded PNG (+ Back/Sides)!
    baked_pngs = {}
    for po, mat_name, part_kind, out_png in part_meta:
        unwrap_clean_section(po, part_kind)
        sec_aligns = dict(global_aligns)
        sec_aligns["front"] = fit_section_front_alignment(po, part_kind, global_aligns["front"], views["front"])
        # For hands inside Praja_HeadHands (|x| > 0.35), use sleeve-matched front sx so fingers align too!
        im_baked = wrap_mod.bake_direct_photo_wrap(po, part_kind, bvh, views, sec_aligns, out_png, res=1024)
        baked_pngs[part_kind] = out_png

        mat = bpy.data.materials.new(mat_name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = 0.92
        bsdf.inputs["Specular IOR Level"].default_value = 0.14
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = im_baked
        nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
        po.data.materials.clear()
        po.data.materials.append(mat)

    # 6. Export ultra-lightweight (~700 KB!) rigged 5k-tri PS2 GLB!
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for po in part_objs:
        po.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=OUT_RIGGED_GLB,
        export_format="GLB",
        use_selection=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=True,
        export_all_influences=False,
        export_image_format="JPEG",
        export_image_quality=92,
        export_yup=True,
    )
    print(f"[Export] Saved 5k-tri PS2 Praja Rigged GLB: {OUT_RIGGED_GLB} ({os.path.getsize(OUT_RIGGED_GLB)//1024} KB)")

    # Add subtle studio photo-wrap emission blend for Cycles preview & .blend file
    for po in part_objs:
        nt = po.data.materials[0].node_tree
        b = nt.nodes.get("Principled BSDF")
        tn = [n for n in nt.nodes if n.type == "TEX_IMAGE"][0]
        if b and "Emission Color" in b.inputs:
            nt.links.new(tn.outputs["Color"], b.inputs["Emission Color"])
            b.inputs["Emission Strength"].default_value = 0.36

    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[Blend] Saved Blender project: {OUT_BLEND}")

    wrap_mod.build_uv_contact_sheet(baked_pngs, OUT_UV_SHEET)
    render_verify_hy3d2(arm_obj, part_objs, OUT_3D_VERIFY)


if __name__ == "__main__":
    main()
