"""
Clean, segment, and rig Praja's 1:1 Hunyuan3D-2mv textured GLB for PS2 Fashion & UV Studio v2.
- Welds UV-chart seam duplicate vertices while preserving all per-loop UVs
- Surgically cleans tiny side-view skin smudges on outer olive cargo hips & top hair speck
- Segments seamlessly into 4 Studio material slots (Praja_HeadHands, Praja_Top, Praja_Bottom, Praja_Shoes)
- Builds 22-bone humanoid armature matching ViewportEngine.ts exact bone names
- Applies smooth analytical + Laplacian-smoothed skinning weights (4 weights/vert max, normalized)
- Exports rigged /tmp/ps2-studio-v2/public/assets/praja_1to1_rigged.glb
- Saves cleaned 1024x1024 texture to /tmp/ps2-studio-v2/public/assets/textures/praja_1to1_atlas.png
- Renders 4-view verification (Clean Front, Clean Side/Hip, Walk Cycle Pose, 4-Part Segmentation)
"""

import os
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler, Matrix

IN_GLB = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/browser_sandbox/downloads/praja_1to1_textured.glb"
OUT_GLB = "/tmp/ps2-studio-v2/public/assets/praja_1to1_rigged.glb"
OUT_ATLAS_1K = "/tmp/ps2-studio-v2/public/assets/textures/praja_1to1_atlas.png"
OUT_VERIFY = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/praja_1to1_rigged_verify.png"


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / np.maximum(1e-6, (edge1 - edge0)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def split_pant_legs_cleanly(mesh):
    """
    Completely sever the thin fused inner-calf/inner-thigh webbing along x=0 below crotch (z < 0.650)
    by bisecting at x=-0.008 and x=+0.008, deleting the central strip, and capping both L and R inner
    trouser loops watertight with matching olive UVs. Guarantees ZERO webbing during Walk Cycle!
    """
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.active

    def bisect_below_crotch(x_plane):
        sub_geom = (
            [f for f in bm.faces if f.calc_center_median().z < 0.655]
            + [e for e in bm.edges if 0.5 * (e.verts[0].co.z + e.verts[1].co.z) < 0.655]
            + [v for v in bm.verts if v.co.z < 0.655]
        )
        bmesh.ops.bisect_plane(
            bm,
            geom=sub_geom,
            dist=1e-4,
            plane_co=Vector((x_plane, 0.0, 0.0)),
            plane_no=Vector((1.0, 0.0, 0.0)),
            clear_inner=False,
            clear_outer=False,
        )
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

    # 1. Insert razor-clean vertical cut lines at x = -0.007 and x = +0.007 below z = 0.655
    bisect_below_crotch(-0.007)
    bisect_below_crotch(+0.007)

    # 2. Delete ALL faces inside the central strip |x_center| < 0.008 below z = 0.648 (above shoes z > 0.08)
    strip_faces = []
    for f in bm.faces:
        c = f.calc_center_median()
        xs = [v.co.x for v in f.verts]
        if 0.075 < c.z < 0.648 and (abs(c.x) < 0.0085 or (min(xs) < -0.002 and max(xs) > 0.002)):
            strip_faces.append(f)

    print(f"[UnzipLegs] Removing {len(strip_faces)} fused inner-leg bridge faces below z=0.648...")
    if strip_faces:
        bmesh.ops.delete(bm, geom=strip_faces, context="FACES")
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        # Also clean any loose verts/edges left behind
        loose_verts = [v for v in bm.verts if not v.link_faces]
        if loose_verts:
            bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()

        # 3. Collect boundary edges on L (+X) and R (-X) separately and cap watertight!
        b_edges_L = []
        b_edges_R = []
        for e in bm.edges:
            if not e.is_boundary:
                continue
            mid = 0.5 * (e.verts[0].co + e.verts[1].co)
            if abs(mid.x) > 0.04 or mid.z >= 0.665 or mid.z < 0.07:
                continue
            if mid.x >= 0.0:
                b_edges_L.append(e)
            else:
                b_edges_R.append(e)

        for tag, bedges in [("L", b_edges_L), ("R", b_edges_R)]:
            if len(bedges) < 3:
                continue
            ref_uv = None
            for e in bedges:
                if e.link_faces:
                    for lp in e.link_faces[0].loops:
                        ref_uv = lp[uv_layer].uv.copy()
                        break
                if ref_uv is not None:
                    break
            res = bmesh.ops.holes_fill(bm, edges=bedges, sides=0)
            new_faces = res.get("faces", [])
            if new_faces:
                tri_res = bmesh.ops.triangulate(bm, faces=new_faces)
                cap_faces = set(tri_res.get("faces", new_faces))
                for cf in cap_faces:
                    cf.smooth = True
                    for lp in cf.loops:
                        copied = False
                        for nb_lp in lp.vert.link_loops:
                            if nb_lp.face not in cap_faces:
                                lp[uv_layer].uv = nb_lp[uv_layer].uv.copy()
                                copied = True
                                break
                        if not copied and ref_uv is not None:
                            lp[uv_layer].uv = ref_uv
                print(f"[UnzipLegs] Capped {tag} inner leg watertight ({len(cap_faces)} tris)")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def clean_texture_smudges(mesh, im):
    """
    Remove tiny skin-colored smudges on outer olive cargo hips (z in 0.56..0.95, |x| < 0.27)
    and tiny skin speck on top/back hair (z > 1.71 or (z > 1.56 and y > 0.015)).
    Operates directly on the 2048x2048 RGBA pixel buffer via UV triangle rasterization.
    """
    W, H = im.size[0], im.size[1]
    pix = np.array(im.pixels[:], dtype=np.float32).reshape(H, W, 4)
    uv_layer = mesh.uv_layers.active.data
    verts = np.array([list(v.co) for v in mesh.vertices], dtype=np.float32)

    # Compute true median olive cargo RGB from clean mid-leg region (0.28 < z < 0.58)
    olive_samples = []
    hair_samples = []
    for p in mesh.polygons:
        c = verts[list(p.vertices)].mean(axis=0)
        us = [uv_layer[li].uv[0] for li in p.loop_indices]
        vs = [uv_layer[li].uv[1] for li in p.loop_indices]
        u = int(np.clip(np.mean(us) * (W - 1), 0, W - 1))
        v = int(np.clip(np.mean(vs) * (H - 1), 0, H - 1))
        rgb = pix[v, u, :3]
        if 0.28 < c[2] < 0.58 and abs(c[0]) < 0.25:
            olive_samples.append(rgb)
        elif c[2] > 1.69 and c[1] > -0.04 and rgb[0] < 0.22:
            hair_samples.append(rgb)

    olive_med = np.median(np.array(olive_samples), axis=0) if olive_samples else np.array([0.38, 0.38, 0.28], dtype=np.float32)
    hair_med = np.median(np.array(hair_samples), axis=0) if hair_samples else np.array([0.11, 0.11, 0.12], dtype=np.float32)
    olive_lum = float(0.299 * olive_med[0] + 0.587 * olive_med[1] + 0.114 * olive_med[2])
    print(f"[Clean] Median olive RGB={olive_med.round(3)}, hair RGB={hair_med.round(3)}")

    hip_px_fixed = 0
    hair_px_fixed = 0

    # Paint masks for affected triangles
    hip_mask = np.zeros((H, W), dtype=bool)
    outer_hip_hand_mask = np.zeros((H, W), dtype=bool)
    hair_mask = np.zeros((H, W), dtype=bool)

    def mark_poly_uv_bbox(mask_arr, poly, pad=3):
        us = [uv_layer[li].uv[0] * (W - 1) for li in poly.loop_indices]
        vs = [uv_layer[li].uv[1] * (H - 1) for li in poly.loop_indices]
        u0 = max(0, int(math.floor(min(us))) - pad)
        u1 = min(W - 1, int(math.ceil(max(us))) + pad)
        v0 = max(0, int(math.floor(min(vs))) - pad)
        v1 = min(H - 1, int(math.ceil(max(vs))) + pad)
        if u1 - u0 > 120 or v1 - v0 > 120:
            return
        mask_arr[v0 : v1 + 1, u0 : u1 + 1] = True

    for p in mesh.polygons:
        c = verts[list(p.vertices)].mean(axis=0)
        fx, fy, fz = float(c[0]), float(c[1]), float(c[2])
        # General hip/pants skin smudge zone (never touches hands which are |x| > 0.35!)
        if 0.52 <= fz <= 0.94 and abs(fx) <= 0.27:
            mark_poly_uv_bbox(hip_mask, p, pad=4)
        # Specific outer-hip zone directly under hanging side-view hand (erases both skin & grey finger outlines!)
        if 0.72 <= fz <= 0.905 and 0.130 <= abs(fx) <= 0.265 and -0.095 <= fy <= 0.095:
            mark_poly_uv_bbox(outer_hip_hand_mask, p, pad=5)
        # Hair crown & back-of-head zone (never touches face front y < -0.05!)
        if (fz > 1.695) or (fz > 1.56 and fy > 0.015):
            mark_poly_uv_bbox(hair_mask, p, pad=3)

    # Pure-NumPy 3x3 binary dilation helper (no scipy needed)
    def dilate(mask, iters=2):
        out = mask.copy()
        for _ in range(iters):
            p = np.pad(out, 1, mode="constant", constant_values=False)
            out = (
                p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
                | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
                | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
            )
        return out

    # Detect warm skin pixels inside hip_mask AND non-olive grey/pink finger shadow inside outer_hip_hand_mask!
    R, G, B = pix[:, :, 0], pix[:, :, 1], pix[:, :, 2]
    lum_all = 0.299 * R + 0.587 * G + 0.114 * B
    skin_hip = hip_mask & (R > 0.28) & ((R - G) > 0.032) & ((R - B) > 0.075)
    # On outer hip directly below jacket hem, ANY pixel that isn't olive (low G-B or pinkish/grey finger shadow)
    # gets replaced with smooth olive cargo!
    is_clean_olive = (G > 0.23) & ((G - B) > 0.045) & ((R - G) <= 0.020)
    non_olive_outer_hip = outer_hip_hand_mask & (~is_clean_olive) & (lum_all > 0.19)
    skin_hip_dil = dilate(skin_hip | non_olive_outer_hip, iters=3) & (hip_mask | outer_hip_hand_mask)
    skin_hip_final = skin_hip | non_olive_outer_hip | (skin_hip_dil & (~is_clean_olive) & (lum_all > 0.20))
    hip_px_fixed = int(skin_hip_final.sum())

    if hip_px_fixed > 0:
        lum = lum_all[skin_hip_final]
        # Gently map luminance around olive_lum so bright skin & dark grey finger gaps become clean shaded olive
        scale = np.clip(0.88 + 0.14 * (lum / max(0.1, olive_lum) - 1.0), 0.78, 1.04)
        pix[skin_hip_final, 0] = np.clip(olive_med[0] * scale, 0.0, 1.0)
        pix[skin_hip_final, 1] = np.clip(olive_med[1] * scale, 0.0, 1.0)
        pix[skin_hip_final, 2] = np.clip(olive_med[2] * scale, 0.0, 1.0)

    # Detect stray warm/bright skin specks on hair crown/back
    skin_hair = hair_mask & (R > 0.30) & ((R - G) > 0.04) & ((R - B) > 0.08)
    skin_hair_final = dilate(skin_hair, iters=2) & hair_mask & (R > 0.22)
    hair_px_fixed = int(skin_hair_final.sum())
    if hair_px_fixed > 0:
        pix[skin_hair_final, 0] = hair_med[0]
        pix[skin_hair_final, 1] = hair_med[1]
        pix[skin_hair_final, 2] = hair_med[2]

    print(f"[Clean] Fixed {hip_px_fixed} hip smudge pixels & {hair_px_fixed} hair speck pixels!")
    im.pixels.foreach_set(pix.ravel())
    im.update()
    return pix


def segment_faces(mesh, pix):
    """
    Classify every polygon into:
      0: Praja_HeadHands (Mat_Skin)
      1: Praja_Top (Mat_Top)
      2: Praja_Bottom (Mat_Bottom)
      3: Praja_Shoes (Mat_Shoes)
    Uses 3D position + cleaned texture RGB + face-adjacency majority smoothing.
    """
    H, W = pix.shape[0], pix.shape[1]
    uv_layer = mesh.uv_layers.active.data
    verts = np.array([list(v.co) for v in mesh.vertices], dtype=np.float32)
    n_faces = len(mesh.polygons)
    labels = np.zeros(n_faces, dtype=np.int32)

    f_centers = np.zeros((n_faces, 3), dtype=np.float32)
    for i, p in enumerate(mesh.polygons):
        c = verts[list(p.vertices)].mean(axis=0)
        f_centers[i] = c
        fx, fy, fz = float(c[0]), float(c[1]), float(c[2])
        us = [uv_layer[li].uv[0] for li in p.loop_indices]
        vs = [uv_layer[li].uv[1] for li in p.loop_indices]
        u = int(np.clip(np.mean(us) * (W - 1), 0, W - 1))
        v = int(np.clip(np.mean(vs) * (H - 1), 0, H - 1))
        r, g, b = float(pix[v, u, 0]), float(pix[v, u, 1]), float(pix[v, u, 2])
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        is_skin = (r > 0.34) and ((r - g) > 0.045) and ((r - b) > 0.085)
        is_olive = (g > 0.24) and ((g - b) > 0.035) and (abs(r - g) < 0.09)
        is_dark_jacket = (lum < 0.24) and (not is_olive) and (not is_skin)

        # 1. Head + Hair (top of collar upward)
        if fz >= 1.525:
            labels[i] = 0
        elif fz >= 1.445 and abs(fx) < 0.105 and is_skin:
            labels[i] = 0
        # 2. Hands (beyond sleeve cuffs)
        elif abs(fx) >= 0.460 and fz < 0.99:
            labels[i] = 0
        elif abs(fx) >= 0.420 and fz < 1.02 and is_skin:
            labels[i] = 0
        # 3. Shoes (NB 990v5 sneakers at bottom)
        elif fz < 0.100:
            labels[i] = 3
        elif fz < 0.145 and (not is_olive) and lum > 0.28 and (g - b) < 0.04:
            labels[i] = 3
        # 4. Sleeves & upper torso (Funnel Jacket)
        elif abs(fx) >= 0.240 and fz >= 0.87:
            labels[i] = 1
        elif fz >= 0.955:
            labels[i] = 1
        # 5. Jacket hemline transition zone (0.80..0.955): follow exact black jacket vs olive cargo seam!
        elif fz >= 0.80:
            if is_dark_jacket:
                labels[i] = 1
            else:
                labels[i] = 2
        # 6. Baggy Olive Pango Cargo Pants
        else:
            labels[i] = 2

    # Build polygon adjacency via shared edges for clean seam smoothing
    edge_to_faces = {}
    for fi, p in enumerate(mesh.polygons):
        for ek in p.edge_keys:
            edge_to_faces.setdefault(ek, []).append(fi)
    f_adj = [[] for _ in range(n_faces)]
    for flist in edge_to_faces.values():
        if len(flist) == 2:
            a, b = flist
            f_adj[a].append(b)
            f_adj[b].append(a)

    # 4 passes of majority smoothing to remove isolated 1-2 triangle noise along seams
    for _ in range(4):
        new_labels = labels.copy()
        for fi in range(n_faces):
            nbs = f_adj[fi]
            if not nbs:
                continue
            counts = {}
            for nb in nbs:
                lb = int(labels[nb])
                counts[lb] = counts.get(lb, 0) + 1
            best_lb, best_cnt = max(counts.items(), key=lambda kv: kv[1])
            if best_lb != labels[fi] and best_cnt >= 2:
                new_labels[fi] = best_lb
        labels = new_labels

    names = ["Praja_HeadHands", "Praja_Top", "Praja_Bottom", "Praja_Shoes"]
    for idx, nm in enumerate(names):
        print(f"[Segment] {nm:16s}: {(labels == idx).sum():6d} faces")
    return labels


def create_armature():
    """Create 22-bone humanoid armature with exact bone names expected by ViewportEngine.ts."""
    arm_data = bpy.data.armatures.new("Praja_1to1_Armature")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    # Exact joint coordinates from measured geometry slices (Blender Z-up, -Y front, +X = Left)
    bones_spec = [
        # (name, head, tail, parent)
        ("root_00",        (0.000,  0.000, 0.000), (0.000,  0.000, 0.100), None),
        ("pelvis_02",      (0.000,  0.015, 0.840), (0.000,  0.015, 0.960), "root_00"),
        ("spine_01_07",    (0.000,  0.015, 0.960), (0.000,  0.015, 1.150), "pelvis_02"),
        ("spine_02_08",    (0.000,  0.015, 1.150), (0.000,  0.010, 1.390), "spine_01_07"),
        ("neck_021",       (0.000,  0.005, 1.390), (0.000, -0.005, 1.520), "spine_02_08"),
        ("head_022",       (0.000, -0.005, 1.520), (0.000, -0.010, 1.760), "neck_021"),

        # Left Arm (+X)
        ("clavicle_l_09",  ( 0.030,  0.015, 1.365), ( 0.185,  0.030, 1.350), "spine_02_08"),
        ("arm_l_010",      ( 0.185,  0.030, 1.350), ( 0.335,  0.020, 1.135), "clavicle_l_09"),
        ("forearm_l_011",  ( 0.335,  0.020, 1.135), ( 0.455, -0.002, 0.955), "arm_l_010"),
        ("hand_l_012",     ( 0.455, -0.002, 0.955), ( 0.515, -0.018, 0.845), "forearm_l_011"),

        # Right Arm (-X)
        ("clavicle_r_023", (-0.030,  0.015, 1.365), (-0.185,  0.030, 1.350), "spine_02_08"),
        ("arm_r_024",      (-0.185,  0.030, 1.350), (-0.335,  0.020, 1.135), "clavicle_r_023"),
        ("forearm_r_025",  (-0.335,  0.020, 1.135), (-0.455, -0.002, 0.955), "arm_r_024"),
        ("hand_r_026",     (-0.455, -0.002, 0.955), (-0.515, -0.018, 0.845), "forearm_r_025"),

        # Left Leg (+X)
        ("thigh_l_03",     ( 0.115,  0.010, 0.810), ( 0.125,  0.010, 0.470), "pelvis_02"),
        ("calf_l_04",      ( 0.125,  0.010, 0.470), ( 0.115,  0.020, 0.115), "thigh_l_03"),
        ("foot_l_05",      ( 0.115,  0.020, 0.115), ( 0.115, -0.105, 0.035), "calf_l_04"),
        ("toe_l_06",       ( 0.115, -0.105, 0.035), ( 0.115, -0.185, 0.025), "foot_l_05"),

        # Right Leg (-X)
        ("thigh_r_036",    (-0.115,  0.010, 0.810), (-0.125,  0.010, 0.470), "pelvis_02"),
        ("calf_r_037",     (-0.125,  0.010, 0.470), (-0.115,  0.020, 0.115), "thigh_r_036"),
        ("foot_r_038",     (-0.115,  0.020, 0.115), (-0.115, -0.105, 0.035), "calf_r_037"),
        ("toe_r_039",      (-0.115, -0.105, 0.035), (-0.115, -0.185, 0.025), "foot_r_038"),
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


def compute_smooth_weights(mesh, bone_names):
    """
    Compute clean analytical + Laplacian-smoothed skinning weights on the welded mesh
    BEFORE splitting into 4 meshes (guarantees 100% seamless watertight boundaries!).
    """
    verts = np.array([list(v.co) for v in mesh.vertices], dtype=np.float32)
    N = len(verts)
    B = len(bone_names)
    bidx = {nm: i for i, nm in enumerate(bone_names)}
    W = np.zeros((N, B), dtype=np.float32)

    x = verts[:, 0]
    y = verts[:, 1]
    z = verts[:, 2]
    ax = np.abs(x)

    # Arm centerline in (|x|, z): shoulder (0.185, 1.35) -> elbow (0.335, 1.135) -> wrist (0.455, 0.955) -> tip (0.515, 0.845)
    # Parameter s along arm vector from shoulder (0.185, 1.35) toward wrist (0.455, 0.955)
    dx_s = ax - 0.185
    dz_s = z - 1.350
    arm_dir_x, arm_dir_z = 0.270, -0.395
    arm_len = math.hypot(arm_dir_x, arm_dir_z)  # ~0.478m
    arm_dir_x /= arm_len
    arm_dir_z /= arm_len
    s_arm = dx_s * arm_dir_x + dz_s * arm_dir_z  # 0 at shoulder, ~0.26 at elbow, ~0.48 at wrist, ~0.61 at fingertips
    # Perpendicular distance to arm axis
    perp_arm = np.abs(dx_s * (-arm_dir_z) + dz_s * arm_dir_x)

    # Arm membership mask: smoothly rises outside torso width (|x| > 0.16..0.24) and above z=0.78
    # Note: below z=1.12, torso extends to |x| ~ 0.22; sleeves sit outside |x| > 0.235!
    # At shoulder height (z ~ 1.35), shoulder pivot is at |x| = 0.185
    torso_edge_x = np.where(z < 1.20, 0.225, 0.225 - 0.060 * smoothstep(1.20, 1.36, z))
    w_is_arm = smoothstep(torso_edge_x - 0.025, torso_edge_x + 0.035, ax) * smoothstep(0.76, 0.83, z)
    # Also ensure anything clearly detached on arm (|x| > 0.26 and z > 0.76) is 100% arm!
    w_is_arm = np.where((ax > 0.265) & (z > 0.75), 1.0, w_is_arm)
    # Never give arm weight to head (z > 1.48) or legs (z < 0.76)
    w_is_arm *= (1.0 - smoothstep(1.45, 1.52, z))

    # Along the arm: split between clavicle, upper arm, forearm, hand
    w_clav_arm = (1.0 - smoothstep(-0.02, 0.06, s_arm)) * smoothstep(0.10, 0.18, ax)
    w_uarm = smoothstep(-0.02, 0.06, s_arm) * (1.0 - smoothstep(0.21, 0.31, s_arm))
    w_farm = smoothstep(0.21, 0.31, s_arm) * (1.0 - smoothstep(0.43, 0.50, s_arm))
    w_hand = smoothstep(0.43, 0.50, s_arm)
    # Normalize arm chain
    arm_sum = np.maximum(1e-6, w_clav_arm + w_uarm + w_farm + w_hand)
    w_clav_arm /= arm_sum
    w_uarm /= arm_sum
    w_farm /= arm_sum
    w_hand /= arm_sum

    is_L = (x >= 0.0).astype(np.float32)
    is_R = 1.0 - is_L

    # Assign arm weights
    W[:, bidx["clavicle_l_09"]] += w_is_arm * w_clav_arm * is_L
    W[:, bidx["arm_l_010"]]     += w_is_arm * w_uarm * is_L
    W[:, bidx["forearm_l_011"]] += w_is_arm * w_farm * is_L
    W[:, bidx["hand_l_012"]]    += w_is_arm * w_hand * is_L

    W[:, bidx["clavicle_r_023"]] += w_is_arm * w_clav_arm * is_R
    W[:, bidx["arm_r_024"]]      += w_is_arm * w_uarm * is_R
    W[:, bidx["forearm_r_025"]]  += w_is_arm * w_farm * is_R
    W[:, bidx["hand_r_026"]]     += w_is_arm * w_hand * is_R

    # Remaining body (1 - w_is_arm): Legs + Pelvis + Spine + Neck + Head
    w_body = 1.0 - w_is_arm

    # Head / Neck / Upper Spine / Lower Spine / Pelvis / Legs by Z
    w_head  = smoothstep(1.48, 1.56, z)
    w_neck  = smoothstep(1.37, 1.45, z) * (1.0 - w_head)
    w_sp2   = smoothstep(1.08, 1.24, z) * (1.0 - smoothstep(1.37, 1.45, z))
    w_sp1   = smoothstep(0.88, 1.02, z) * (1.0 - smoothstep(1.08, 1.24, z))
    w_pelv  = smoothstep(0.69, 0.86, z) * (1.0 - smoothstep(0.88, 1.02, z))
    w_legs  = 1.0 - smoothstep(0.69, 0.86, z)

    # Shoulder-region clavicle subtle influence on upper torso shoulder cap (1.28 < z < 1.44, 0.08 < |x| < 0.20)
    w_sh_clav = smoothstep(1.26, 1.36, z) * (1.0 - smoothstep(1.42, 1.48, z)) * smoothstep(0.08, 0.17, ax) * 0.45
    W[:, bidx["clavicle_l_09"]]  += w_body * w_sp2 * w_sh_clav * is_L
    W[:, bidx["clavicle_r_023"]] += w_body * w_sp2 * w_sh_clav * is_R
    W[:, bidx["spine_02_08"]]    += w_body * w_sp2 * (1.0 - w_sh_clav)
    W[:, bidx["spine_01_07"]]    += w_body * w_sp1
    W[:, bidx["pelvis_02"]]      += w_body * w_pelv
    W[:, bidx["neck_021"]]       += w_body * w_neck
    W[:, bidx["head_022"]]       += w_body * w_head

    # Legs vertical breakdown: thigh (0.47..0.82), calf (0.115..0.47), foot (<0.115)
    w_thigh = smoothstep(0.41, 0.53, z)
    w_calf  = smoothstep(0.095, 0.155, z) * (1.0 - w_thigh)
    w_foot  = 1.0 - smoothstep(0.095, 0.155, z)

    W[:, bidx["thigh_l_03"]]  += w_body * w_legs * w_thigh * is_L
    W[:, bidx["calf_l_04"]]   += w_body * w_legs * w_calf  * is_L
    W[:, bidx["foot_l_05"]]   += w_body * w_legs * w_foot  * is_L

    W[:, bidx["thigh_r_036"]] += w_body * w_legs * w_thigh * is_R
    W[:, bidx["calf_r_037"]]  += w_body * w_legs * w_calf  * is_R
    W[:, bidx["foot_r_038"]]  += w_body * w_legs * w_foot  * is_R

    # Gentle 3-iteration Laplacian weight smoothing along edges
    # (NEVER smooth across x=0 below crotch z < 0.72 so legs stay 100% crisp and independent!)
    adj = [[] for _ in range(N)]
    for e in mesh.edges:
        a, b = e.vertices[0], e.vertices[1]
        if verts[a, 2] < 0.72 and verts[b, 2] < 0.72 and (verts[a, 0] * verts[b, 0] < 0):
            continue
        adj[a].append(b)
        adj[b].append(a)

    for _ in range(3):
        W_next = W.copy()
        for i in range(N):
            # Keep head above 1.56 and shoes below 0.085 crisp & rigid
            if verts[i, 2] > 1.56 or verts[i, 2] < 0.085:
                continue
            nbs = adj[i]
            if not nbs:
                continue
            W_next[i] = 0.65 * W[i] + 0.35 * W[nbs].mean(axis=0)
        W = W_next

    # Keep top 4 weights per vertex and normalize strictly to 1.0
    for i in range(N):
        row = W[i]
        if row.sum() < 1e-6:
            row[bidx["pelvis_02"]] = 1.0
        else:
            top4 = np.argpartition(row, -4)[-4:]
            mask = np.zeros(B, dtype=bool)
            mask[top4] = True
            row[~mask] = 0.0
            row /= row.sum()
        W[i] = row

    return W


def render_verify(arm_obj, part_objs, out_path):
    """Render 4-panel Cycles verification: Clean Front, Clean Side/Hip, Walk Pose, Segmentation Map."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 640
    scene.render.film_transparent = False

    # Studio dark background
    world = bpy.data.worlds.new("VerifyWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.07, 0.08, 0.10, 1.0)
        bg.inputs[1].default_value = 0.9

    # Studio lights
    for nm, loc, energy in [
        ("Key", (2.5, -3.5, 3.2), 450),
        ("Fill", (-2.5, -2.5, 1.8), 180),
        ("Rim", (0.5, 3.0, 2.5), 280),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = energy
        ld.size = 2.0
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        direction = Vector((0, 0, 0.9)) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)

    # Create 4 copies side by side at x = -1.65, -0.55, +0.55, +1.65!
    # Panel 1 (-1.65): Clean Neutral Front
    # Panel 2 (-0.55): Clean Side/3-4 showing fixed outer hip (rotated +70 deg Z)
    # Panel 3 (+0.55): Walk Cycle Pose test (verify knees/arms/hips deform cleanly!)
    # Panel 4 (+1.65): Segmentation Color Map (Head=Orange, Top=Blue, Bottom=Lime, Shoes=Coral)
    seg_colors = {
        "Praja_HeadHands": (0.95, 0.68, 0.42, 1.0),
        "Praja_Top":       (0.22, 0.72, 0.98, 1.0),
        "Praja_Bottom":    (0.75, 0.95, 0.22, 1.0),
        "Praja_Shoes":     (0.98, 0.48, 0.25, 1.0),
    }

    def clone_rig(x_off, rot_z_deg=0.0, pose_walk=False, seg_mat=False):
        a_copy = arm_obj.copy()
        a_copy.data = arm_obj.data.copy()
        a_copy.hide_render = False
        a_copy.location = (x_off, 0.0, 0.0)
        a_copy.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
        bpy.context.collection.objects.link(a_copy)

        for po in part_objs:
            mc = po.copy()
            mc.data = po.data.copy()
            mc.hide_render = False
            mc.parent = a_copy
            for mod in mc.modifiers:
                if mod.type == "ARMATURE":
                    mod.object = a_copy
            if seg_mat:
                col = seg_colors[po.name]
                sm = bpy.data.materials.new(f"Seg_{po.name}")
                sm.use_nodes = True
                bsdf = sm.node_tree.nodes.get("Principled BSDF")
                bsdf.inputs["Base Color"].default_value = col
                bsdf.inputs["Roughness"].default_value = 0.75
                mc.data.materials.clear()
                mc.data.materials.append(sm)
            bpy.context.collection.objects.link(mc)

        if pose_walk:
            bpy.context.view_layer.update()
            # Apply walk stride pose in pose mode!
            def rot_pb(bname, ax, deg):
                pb = a_copy.pose.bones.get(bname)
                if not pb:
                    return
                pb.rotation_mode = "QUATERNION"
                m_bone = pb.bone.matrix_local.to_3x3()
                local_ax = m_bone.inverted() @ Vector(ax)
                q = Matrix.Rotation(math.radians(deg), 3, local_ax).to_quaternion()
                pb.rotation_quaternion = q @ pb.rotation_quaternion

            rot_pb("arm_l_010",     (0, 1, 0),  16)  # drop L arm down toward body
            rot_pb("arm_r_024",     (0, 1, 0), -16)  # drop R arm down toward body
            rot_pb("arm_l_010",     (1, 0, 0), -18)  # swing L arm forward
            rot_pb("arm_r_024",     (1, 0, 0),  20)  # swing R arm back
            rot_pb("forearm_l_011", (1, 0, 0), -20)
            rot_pb("thigh_l_03",    (1, 0, 0),  22)  # L thigh back
            rot_pb("thigh_r_036",   (1, 0, 0), -24)  # R thigh forward
            rot_pb("calf_l_04",     (1, 0, 0),  28)  # bend L knee back
            rot_pb("calf_r_037",    (1, 0, 0),   8)
            rot_pb("head_022",      (0, 0, 1),  10)

    # Hide originals during multi-panel render
    arm_obj.hide_render = True
    for po in part_objs:
        po.hide_render = True

    clone_rig(-1.55, rot_z_deg=0.0)
    clone_rig(-0.52, rot_z_deg=68.0)
    clone_rig(+0.52, rot_z_deg=-24.0, pose_walk=True)
    clone_rig(+1.55, rot_z_deg=-15.0, seg_mat=True)

    cam_data = bpy.data.cameras.new("VerifyCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 4.6
    cam_obj = bpy.data.objects.new("VerifyCam", cam_data)
    cam_obj.location = (0.0, -5.0, 0.90)
    cam_obj.rotation_euler = (math.radians(90), 0.0, 0.0)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[Verify] Saved render to {out_path}")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=IN_GLB)

    src_obj = [o for o in bpy.data.objects if o.type == "MESH"][0]
    bpy.context.view_layer.objects.active = src_obj
    src_obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Step 1: Weld coincident UV-seam vertices cleanly (keeps all per-loop UVs intact!)
    bm = bmesh.new()
    bm.from_mesh(src_obj.data)
    n_before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    n_after = len(bm.verts)
    bm.to_mesh(src_obj.data)
    bm.free()
    src_obj.data.update()
    print(f"[Weld] Verts: {n_before} -> {n_after} (polys: {len(src_obj.data.polygons)})")

    # Step 1b: Surgically unzip fused inner-leg bridge below crotch so legs walk 100% independently!
    split_pant_legs_cleanly(src_obj.data)
    print(f"[AfterUnzip] Verts: {len(src_obj.data.vertices)}, polys: {len(src_obj.data.polygons)}")

    # Step 2: Surgically clean tiny hip smudge & hair speck on the 2048x2048 texture
    im = bpy.data.images["Image_0"]
    clean_pix = clean_texture_smudges(src_obj.data, im)

    # IMPORTANT: Build a BRAND-NEW Blender image from clean_pix (never im.copy() on packed GLB image!)
    os.makedirs(os.path.dirname(OUT_ATLAS_1K), exist_ok=True)
    H_px, W_px = clean_pix.shape[0], clean_pix.shape[1]
    im_1k = bpy.data.images.new("praja_1to1_atlas", width=W_px, height=H_px, alpha=True)
    im_1k.colorspace_settings.name = "sRGB"
    im_1k.pixels.foreach_set(clean_pix.ravel())
    im_1k.update()
    im_1k.scale(1024, 1024)
    im_1k.filepath_raw = OUT_ATLAS_1K
    im_1k.file_format = "PNG"
    im_1k.save()
    print(f"[Atlas] Saved CLEANED 1024x1024 PNG to {OUT_ATLAS_1K} ({os.path.getsize(OUT_ATLAS_1K)//1024} KB)")

    # Step 3: Segment faces cleanly into 4 Studio material slots
    labels = segment_faces(src_obj.data, clean_pix)

    # Step 4: Create 22-bone armature + compute watertight analytical weights on full welded mesh
    arm_obj, bone_names = create_armature()
    W = compute_smooth_weights(src_obj.data, bone_names)

    # Step 5: Build 4 clean Blender mesh objects preserving exact UVs and identical boundary weights!
    slot_specs = [
        (0, "Praja_HeadHands", "Mat_Skin"),
        (1, "Praja_Top",       "Mat_Top"),
        (2, "Praja_Bottom",    "Mat_Bottom"),
        (3, "Praja_Shoes",     "Mat_Shoes"),
    ]

    # Pack cleaned 1K image once so GLB is standalone-viewable AND lightweight!
    im_1k.pack()

    src_mesh = src_obj.data
    src_uv = src_mesh.uv_layers.active.data
    src_verts = [tuple(v.co) for v in src_mesh.vertices]
    part_objs = []

    for label_id, obj_name, mat_name in slot_specs:
        face_ids = np.where(labels == label_id)[0]
        # Remap vertices used by this part
        old_to_new = {}
        new_verts = []
        new_faces = []
        new_face_uvs = []
        for fi in face_ids:
            p = src_mesh.polygons[int(fi)]
            f_vids = []
            f_uvs = []
            for vi, li in zip(p.vertices, p.loop_indices):
                if vi not in old_to_new:
                    old_to_new[vi] = len(new_verts)
                    new_verts.append(src_verts[vi])
                f_vids.append(old_to_new[vi])
                uv = src_uv[li].uv
                f_uvs.append((uv[0], uv[1]))
            new_faces.append(tuple(f_vids))
            new_face_uvs.append(f_uvs)

        md = bpy.data.meshes.new(obj_name)
        md.from_pydata(new_verts, [], new_faces)
        md.polygons.foreach_set("use_smooth", [True] * len(md.polygons))
        uv_layer = md.uv_layers.new(name="UVMap")
        for poly, f_uvs in zip(md.polygons, new_face_uvs):
            for li, uv_val in zip(poly.loop_indices, f_uvs):
                uv_layer.data[li].uv = uv_val
        md.update()

        po = bpy.data.objects.new(obj_name, md)
        bpy.context.collection.objects.link(po)

        # Assign material referencing the single shared packed 1K atlas
        mat = bpy.data.materials.new(mat_name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = 0.88
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = im_1k
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        md.materials.append(mat)

        # Create vertex groups matching exact bone names & copy weights
        vgs = {bn: po.vertex_groups.new(name=bn) for bn in bone_names}
        for old_vi, new_vi in old_to_new.items():
            row = W[old_vi]
            for bi in np.where(row > 1e-4)[0]:
                vgs[bone_names[bi]].add([new_vi], float(row[bi]), "REPLACE")

        # Parent to Armature & add Armature modifier
        po.parent = arm_obj
        mod = po.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj
        part_objs.append(po)
        print(f"[Build] {obj_name:16s}: {len(new_verts):5d} verts, {len(new_faces):5d} tris, mat={mat_name}")

    # Remove original unrigged source object + 2K source image before exporting
    bpy.data.objects.remove(src_obj, do_unlink=True)
    bpy.data.images.remove(im, do_unlink=True)

    # Select armature + 4 segmented skinned meshes and export clean rigged GLB!
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for po in part_objs:
        po.select_set(True)

    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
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
    print(f"[Export] Saved rigged GLB to {OUT_GLB} ({os.path.getsize(OUT_GLB)//1024} KB)")

    # Render 4-panel verification!
    render_verify(arm_obj, part_objs, OUT_VERIFY)


if __name__ == "__main__":
    main()
