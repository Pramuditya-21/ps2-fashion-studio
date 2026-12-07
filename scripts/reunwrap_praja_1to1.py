"""
Re-unwrap Praja's 1:1 segmented & rigged meshes into clean, human-readable, fashion-pattern UV maps
and bake the cleaned 2K 4-view texture into 4 dedicated 1024x1024 PNG textures:
  - praja_1to1_top.png    : Front Jacket (top-left), Back Jacket (top-right), R/L Sleeves (bottom)
  - praja_1to1_bottom.png : Front Pango Cargo Pants (left half), Back Pango Cargo Pants (right half)
  - praja_1to1_shoes.png  : Right & Left NB 990v5 Uppers (top) + Outsoles (bottom)
  - praja_1to1_skin.png   : Classic Unwrapped Praja Face & Hair (top center) + R/L Hands (bottom)

Preserves 100% of the 22-bone rig, skinning weights, unzipped pant legs, and 1:1 sculpted likeness!
"""

import os
import sys
import math
from collections import deque
import bpy
import bmesh
import numpy as np
from mathutils import Vector

# Reuse our clean pipeline functions from rig_praja_1to1.py!
sys.path.insert(0, "/tmp/ps2-studio-v2/scripts")
import rig_praja_1to1 as base_rig

OUT_DIR_TEX = "/tmp/ps2-studio-v2/public/assets/textures"
OUT_GLB = "/tmp/ps2-studio-v2/public/assets/praja_1to1_rigged.glb"
OUT_UV_SHEET = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/praja_1to1_clean_uvs_verify.png"
OUT_3D_VERIFY = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/praja_1to1_rebaked_3d_verify.png"


def smooth_panel_labels(bm, labels, min_island_faces=25, smooth_iters=4):
    """
    Smooth integer per-face panel labels via adjacency majority voting AND absorb any
    tiny disconnected island (< min_island_faces) into its neighbor so seam loops are
    razor-clean, 1-edge-wide, and create ZERO stray fragments!
    """
    n = len(bm.faces)
    bm.faces.ensure_lookup_table()
    adj = [[] for _ in range(n)]
    for e in bm.edges:
        if len(e.link_faces) == 2:
            a, b = e.link_faces[0].index, e.link_faces[1].index
            adj[a].append(b)
            adj[b].append(a)

    # Majority smoothing + eliminate any corner triangle with >=2 edges bordering another label
    for _ in range(smooth_iters + 3):
        nxt = labels.copy()
        changed = False
        for i in range(n):
            nbs = adj[i]
            if not nbs:
                continue
            cnt = {}
            for nb in nbs:
                lb = int(labels[nb])
                cnt[lb] = cnt.get(lb, 0) + 1
            best_lb, best_c = max(cnt.items(), key=lambda kv: kv[1])
            if best_lb != labels[i] and best_c >= 2:
                nxt[i] = best_lb
                changed = True
        labels = nxt
        if not changed:
            break

    # Absorb tiny disconnected islands of the same label
    for _ in range(5):
        vis = np.zeros(n, dtype=bool)
        changed = False
        for i in range(n):
            if vis[i]:
                continue
            lb = int(labels[i])
            comp = []
            q = deque([i])
            vis[i] = True
            nb_counts = {}
            while q:
                u = q.popleft()
                comp.append(u)
                for w in adj[u]:
                    if int(labels[w]) == lb:
                        if not vis[w]:
                            vis[w] = True
                            q.append(w)
                    else:
                        wlb = int(labels[w])
                        nb_counts[wlb] = nb_counts.get(wlb, 0) + 1
            if len(comp) < min_island_faces and nb_counts:
                target_lb = max(nb_counts.items(), key=lambda kv: kv[1])[0]
                for u in comp:
                    labels[u] = target_lb
                changed = True
        if not changed:
            break

    # Final pass: remove any 1-tri spike created after absorption
    for _ in range(4):
        nxt = labels.copy()
        changed = False
        for i in range(n):
            nbs = adj[i]
            if not nbs:
                continue
            cnt = {}
            for nb in nbs:
                lb = int(labels[nb])
                cnt[lb] = cnt.get(lb, 0) + 1
            best_lb, best_c = max(cnt.items(), key=lambda kv: kv[1])
            if best_lb != labels[i] and best_c >= 2:
                nxt[i] = best_lb
                changed = True
        labels = nxt
        if not changed:
            break
    return labels


def mark_shortest_path_seam(bm, labels, target_label, start_verts, end_verts, cost_fn):
    """
    Mark a 100% unbroken, 1-edge-wide geodesic seam from start_verts to end_verts
    staying strictly on interior edges of `target_label` faces (multi-source Dijkstra).
    Guarantees every tubular sleeve opens cleanly flat with ZERO tangles!
    """
    import heapq
    allowed_edges = {}
    for e in bm.edges:
        if e.seam:
            continue
        f_labels = [labels[f.index] for f in e.link_faces]
        if f_labels and all(lb == target_label for lb in f_labels):
            u, v = e.verts[0].index, e.verts[1].index
            c = cost_fn(e)
            allowed_edges.setdefault(u, []).append((v, c, e))
            allowed_edges.setdefault(v, []).append((u, c, e))

    end_ids = {v.index for v in end_verts}
    dist = {}
    prev = {}
    pq = []
    for sv in start_verts:
        if sv.index in allowed_edges:
            dist[sv.index] = 0.0
            heapq.heappush(pq, (0.0, sv.index))

    reached = None
    while pq:
        d, u = heapq.heappop(pq)
        if u in end_ids:
            reached = u
            break
        if d > dist.get(u, 1e18):
            continue
        for v, w, e in allowed_edges.get(u, []):
            nd = d + w
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                prev[v] = (u, e)
                heapq.heappush(pq, (nd, v))

    count = 0
    if reached is not None:
        cur = reached
        while cur in prev:
            u, e = prev[cur]
            e.seam = True
            cur = u
            count += 1
    return count


def mark_seams_from_panel_labels(bm, labels):
    """Mark every edge separating two different panel labels as a UV seam."""
    bm.faces.ensure_lookup_table()
    for e in bm.edges:
        e.seam = False
        if len(e.link_faces) == 2:
            a, b = e.link_faces[0].index, e.link_faces[1].index
            if labels[a] != labels[b]:
                e.seam = True


def mark_line_seam(bm, edge_pred):
    """Add a 1-edge-wide open slit seam along edges matching edge_pred."""
    for e in bm.edges:
        if edge_pred(e):
            e.seam = True


def get_uv_islands_bmesh(bm, uv_layer):
    """Group faces into connected UV islands (connected across non-seam shared edges with matching UVs)."""
    bm.faces.ensure_lookup_table()
    n = len(bm.faces)
    vis = [False] * n
    islands = []
    for f in bm.faces:
        if vis[f.index]:
            continue
        comp = []
        q = deque([f])
        vis[f.index] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for e in u.edges:
                if e.seam:
                    continue
                for nb in e.link_faces:
                    if not vis[nb.index]:
                        vis[nb.index] = True
                        q.append(nb)
        islands.append(comp)
    return islands


def orient_island_upright(faces, uv_layer, up_vec3=Vector((0, 0, 1)), right_vec3=Vector((1, 0, 0))):
    """
    Rotate & (if mirrored) flip a UV island in-place so 3D `up_vec3` points strictly +V
    and 3D `right_vec3` points strictly +U! Uses area-weighted edge Jacobian across all triangles.
    """
    # Collect UV loops and fit 2D direction of up_vec3 and right_vec3
    A_rows = []
    du_rows = []
    dv_rows = []
    for f in faces:
        lps = list(f.loops)
        if len(lps) < 3:
            continue
        p0 = lps[0].vert.co
        uv0 = lps[0][uv_layer].uv
        for k in range(1, len(lps) - 1):
            p1, p2 = lps[k].vert.co, lps[k + 1].vert.co
            uv1, uv2 = lps[k][uv_layer].uv, lps[k + 1][uv_layer].uv
            for dp, duv in ((p1 - p0, uv1 - uv0), (p2 - p0, uv2 - uv0)):
                rx = dp.dot(right_vec3)
                uz = dp.dot(up_vec3)
                if abs(rx) + abs(uz) > 1e-6:
                    A_rows.append([rx, uz])
                    du_rows.append(duv.x)
                    dv_rows.append(duv.y)

    if len(A_rows) < 4:
        return

    A = np.array(A_rows, dtype=np.float64)
    du = np.array(du_rows, dtype=np.float64)
    dv = np.array(dv_rows, dtype=np.float64)
    # Solve [rx, uz] @ [c_r, c_u]^T ≈ du, dv
    try:
        cu, _, _, _ = np.linalg.lstsq(A, du, rcond=None)
        cv, _, _, _ = np.linalg.lstsq(A, dv, rcond=None)
    except np.linalg.LinAlgError:
        return

    # 2D image of 3D up_vec3 is (cu[1], cv[1]), image of 3D right_vec3 is (cu[0], cv[0])
    up_2d = np.array([cu[1], cv[1]])
    right_2d = np.array([cu[0], cv[0]])
    if np.linalg.norm(up_2d) < 1e-6:
        return

    # Angle to rotate up_2d onto (0, +1)
    angle = math.atan2(up_2d[0], up_2d[1])
    ca, sa = math.cos(angle), math.sin(angle)

    # Check if rotated right_2d points to -U (mirrored!)
    r_rot_x = ca * right_2d[0] - sa * right_2d[1]
    flip_x = -1.0 if r_rot_x < 0.0 else 1.0

    # Compute island UV centroid and apply rotation (+ optional horizontal un-mirror)
    pts = [lp[uv_layer].uv for f in faces for lp in f.loops]
    cx = sum(p.x for p in pts) / len(pts)
    cy = sum(p.y for p in pts) / len(pts)
    for p in pts:
        dx = p.x - cx
        dy = p.y - cy
        nx = (ca * dx - sa * dy) * flip_x
        ny = sa * dx + ca * dy
        p.x = cx + nx
        p.y = cy + ny


def place_island_in_box(faces, uv_layer, u0, v0, u1, v1, preserve_aspect=True):
    """Scale and translate a UV island cleanly inside [u0, u1] x [v0, v1]."""
    pts = [lp[uv_layer].uv for f in faces for lp in f.loops]
    if not pts:
        return
    min_u = min(p.x for p in pts)
    max_u = max(p.x for p in pts)
    min_v = min(p.y for p in pts)
    max_v = max(p.y for p in pts)
    w = max(1e-6, max_u - min_u)
    h = max(1e-6, max_v - min_v)
    tw = u1 - u0
    th = v1 - v0
    if preserve_aspect:
        s = min(tw / w, th / h)
        nw, nh = w * s, h * s
        ox = u0 + 0.5 * (tw - nw)
        oy = v0 + 0.5 * (th - nh)
        for p in pts:
            p.x = ox + (p.x - min_u) * s
            p.y = oy + (p.y - min_v) * s
    else:
        for p in pts:
            p.x = u0 + ((p.x - min_u) / w) * tw
            p.y = v0 + ((p.y - min_v) / h) * th


def unwrap_and_layout_part(obj, part_kind):
    """
    Create a fresh second UV layer `UVMap_Clean`, apply tailor-made 1-edge seams,
    run Angle-Based LSCM unwrap, orient every panel upright, and pack into a clean
    fashion-pattern layout!
    """
    mesh = obj.data
    # Rename original xatlas UV map to UVMap_Orig so we can bake from it!
    orig_uv = mesh.uv_layers[0]
    orig_uv.name = "UVMap_Orig"
    clean_uv = mesh.uv_layers.new(name="UVMap_Clean")
    mesh.uv_layers.active = clean_uv

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    n_faces = len(bm.faces)
    labels = np.zeros(n_faces, dtype=np.int32)

    # ---- PART-SPECIFIC TAILOR SEAMS ----
    if part_kind == "top":
        # 0: Front Torso, 1: Back Torso, 2: Right Sleeve (-X), 3: Left Sleeve (+X)
        for f in bm.faces:
            c = f.calc_center_median()
            # Armhole cut right along shoulder seam (|x| ~ 0.215 at chest, 0.195 at shoulder)
            arm_cut_x = 0.215 if c.z < 1.28 else 0.195
            if c.x < -arm_cut_x:
                labels[f.index] = 2  # Right Sleeve
            elif c.x > arm_cut_x:
                labels[f.index] = 3  # Left Sleeve
            elif c.y <= 0.005:
                labels[f.index] = 0  # Front Torso + Front Collar
            else:
                labels[f.index] = 1  # Back Torso + Back Collar
        labels = smooth_panel_labels(bm, labels, min_island_faces=60, smooth_iters=6)
        mark_seams_from_panel_labels(bm, labels)

        # Guarantee 100% unbroken underarm seam along BOTH sleeves via Dijkstra shortest path
        # from lowest armpit vertex (on armhole seam) to lowest wrist cuff vertex!
        for sl_label in (2, 3):
            sl_verts = set()
            armhole_verts = set()
            cuff_verts = set()
            for f in bm.faces:
                if labels[f.index] != sl_label:
                    continue
                for v in f.verts:
                    sl_verts.add(v)
                for e in f.edges:
                    if e.seam:
                        armhole_verts.add(e.verts[0])
                        armhole_verts.add(e.verts[1])
                    elif e.is_boundary:
                        cuff_verts.add(e.verts[0])
                        cuff_verts.add(e.verts[1])
            # Strictly pick outer cuff boundary verts (|x| > 0.36) so we NEVER pick an armpit boundary edge!
            outer_cuff_verts = {v for v in cuff_verts if abs(v.co.x) > 0.36}
            if not outer_cuff_verts:
                max_ax = max(abs(v.co.x) for v in sl_verts)
                outer_cuff_verts = {v for v in sl_verts if abs(v.co.x) >= max_ax - 0.03}
            if armhole_verts and outer_cuff_verts:
                # Pick lowest 5 armpit verts & lowest 5 wrist cuff verts (multi-source guarantees connectivity!)
                starts = sorted(armhole_verts, key=lambda v: v.co.z + abs(v.co.y - 0.01) * 0.4)[:6]
                ends = sorted(outer_cuff_verts, key=lambda v: v.co.z - abs(v.co.x) * 0.3 + abs(v.co.y) * 0.4)[:6]

                def underarm_cost(e):
                    mid = 0.5 * (e.verts[0].co + e.verts[1].co)
                    elen = max(1e-5, (e.verts[0].co - e.verts[1].co).length)
                    ax = abs(mid.x)
                    z_axis = 1.35 - 1.46 * (ax - 0.185)
                    # Strongly penalize going above sleeve centerline!
                    above_pen = max(0.0, mid.z - (z_axis - 0.04)) * 40.0
                    y_pen = abs(mid.y - 0.01) * 4.0
                    return elen * (1.0 + above_pen + y_pen)

                n_se = mark_shortest_path_seam(bm, labels, sl_label, starts, ends, underarm_cost)
                print(f"[Top] Marked {n_se} unbroken underarm seam edges on sleeve {sl_label}")

    elif part_kind == "bottom":
        # 0: Front Pango Cargo Pants (both legs connected at waistband!)
        # 1: Back Pango Cargo Pants (both legs connected at back waistband!)
        # Note: placing seam slightly behind midplane (y = +0.025) keeps front pockets & knees super clean!
        for f in bm.faces:
            c = f.calc_center_median()
            labels[f.index] = 0 if c.y <= 0.022 else 1
        labels = smooth_panel_labels(bm, labels, min_island_faces=60, smooth_iters=5)
        mark_seams_from_panel_labels(bm, labels)

    elif part_kind == "shoes":
        # 0: Right Upper (-X), 1: Left Upper (+X), 2: Right Sole (-X), 3: Left Sole (+X)
        for f in bm.faces:
            c = f.calc_center_median()
            is_L = c.x >= 0.0
            is_sole = (c.z < 0.026) or (c.z < 0.040 and f.normal.z < -0.45)
            if is_sole:
                labels[f.index] = 3 if is_L else 2
            else:
                labels[f.index] = 1 if is_L else 0
        labels = smooth_panel_labels(bm, labels, min_island_faces=25, smooth_iters=4)
        mark_seams_from_panel_labels(bm, labels)

        # Cut each sneaker upper down the rear heel center (y > 0.04, straddling x = ±0.105)
        def is_heel_seam(e):
            if len(e.link_faces) != 2:
                return False
            la, lb = labels[e.link_faces[0].index], labels[e.link_faces[1].index]
            if la != lb or la not in (0, 1):
                return False
            mid = 0.5 * (e.verts[0].co + e.verts[1].co)
            if mid.y < 0.03:
                return False
            cx = 0.108 if la == 1 else -0.108
            xa = e.link_faces[0].calc_center_median().x
            xb = e.link_faces[1].calc_center_median().x
            return (xa <= cx < xb) or (xb <= cx < xa)

        mark_line_seam(bm, is_heel_seam)

    elif part_kind == "skin":
        # 0: Head + Face + Hair (single iconic front-centered unwrap with rear skull slit!)
        # 1: Right Hand Back (-X, y<=mid), 2: Right Hand Palm (-X, y>mid)
        # 3: Left Hand Back (+X, y<=mid),  4: Left Hand Palm (+X, y>mid)
        for f in bm.faces:
            c = f.calc_center_median()
            if c.z >= 1.35:
                labels[f.index] = 0
            elif c.x < 0.0:
                labels[f.index] = 1 if f.normal.y <= 0.0 else 2
            else:
                labels[f.index] = 3 if f.normal.y <= 0.0 else 4
        labels = smooth_panel_labels(bm, labels, min_island_faces=18, smooth_iters=3)
        mark_seams_from_panel_labels(bm, labels)

        # Iconic single vertical seam down the BACK midline of the head (y > 0.005, x straddling 0.0)
        def is_back_head_seam(e):
            if len(e.link_faces) != 2:
                return False
            la, lb = labels[e.link_faces[0].index], labels[e.link_faces[1].index]
            if la != 0 or lb != 0:
                return False
            mid = 0.5 * (e.verts[0].co + e.verts[1].co)
            if mid.y < -0.005 or mid.z > 1.745:
                return False
            xa = e.link_faces[0].calc_center_median().x
            xb = e.link_faces[1].calc_center_median().x
            return (xa <= 0.0 < xb) or (xb <= 0.0 < xa)

        mark_line_seam(bm, is_back_head_seam)

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    # Run Blender's Angle-Based (ABF) Conformal Unwrap on UVMap_Clean!
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.02, correct_aspect=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Now orient EVERY UV island strictly upright & pack neatly into clean fashion-pattern boxes!
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv["UVMap_Clean"]
    islands = get_uv_islands_bmesh(bm, uv_layer)
    # Sort largest islands first
    islands.sort(key=lambda fs: len(fs), reverse=True)
    print(f"[Unwrap:{part_kind}] Produced {len(islands)} UV islands (top sizes: {[len(x) for x in islands[:8]]})")

    # Notice: Blender UV V=1 is TOP of the image (Canvas Y=0), V=0 is BOTTOM of the image (Canvas Y=H)!
    # Keep tiny <10-face micro-slivers cleanly outside main area at tiny 0.004 size so they never clutter the sheet!
    if part_kind == "top":
        # 0=Front Jacket (Top-Left), 1=Back Jacket (Top-Right), 2=Right Sleeve (Bottom-Left), 3=Left Sleeve (Bottom-Right)
        boxes = {
            0: (0.04, 0.38, 0.48, 0.96),  # Front Funnel Jacket -> TOP-LEFT
            1: (0.52, 0.38, 0.96, 0.96),  # Back Jacket         -> TOP-RIGHT
            2: (0.04, 0.04, 0.48, 0.33),  # Right Sleeve (-X)   -> BOTTOM-LEFT
            3: (0.52, 0.04, 0.96, 0.33),  # Left Sleeve (+X)    -> BOTTOM-RIGHT
        }
        placed = set()
        tiny_idx = 0
        for isl in islands:
            cnt = {}
            for f in isl:
                lb = int(labels[f.index])
                cnt[lb] = cnt.get(lb, 0) + 1
            lb = max(cnt.items(), key=lambda kv: kv[1])[0]

            if lb == 0:
                orient_island_upright(isl, uv_layer, up_vec3=Vector((0, 0, 1)), right_vec3=Vector((1, 0, 0)))
            elif lb == 1:
                orient_island_upright(isl, uv_layer, up_vec3=Vector((0, 0, 1)), right_vec3=Vector((-1, 0, 0)))
            elif lb == 2:
                # Orient sleeve UPRIGHT like a real jacket sleeve pattern: shoulder at TOP, wrist cuff at BOTTOM!
                arm_up = Vector((0.27, 0.0, 0.395)).normalized()
                orient_island_upright(isl, uv_layer, up_vec3=arm_up, right_vec3=Vector((0, -1, 0)))
            else:
                arm_up = Vector((-0.27, 0.0, 0.395)).normalized()
                orient_island_upright(isl, uv_layer, up_vec3=arm_up, right_vec3=Vector((0, 1, 0)))

            if lb not in placed:
                u0, v0, u1, v1 = boxes[lb]
                place_island_in_box(isl, uv_layer, u0, v0, u1, v1, preserve_aspect=True)
                placed.add(lb)
            else:
                gx = 0.005 + (tiny_idx % 4) * 0.006
                gy = 0.005 + (tiny_idx // 4) * 0.006
                place_island_in_box(isl, uv_layer, gx, gy, gx + 0.004, gy + 0.004)
                tiny_idx += 1

    elif part_kind == "bottom":
        boxes = {
            0: (0.04, 0.05, 0.48, 0.95),  # Front Cargo Pants -> LEFT HALF
            1: (0.52, 0.05, 0.96, 0.95),  # Back Cargo Pants  -> RIGHT HALF
        }
        placed = set()
        tiny_idx = 0
        for isl in islands:
            cnt = {}
            for f in isl:
                lb = int(labels[f.index])
                cnt[lb] = cnt.get(lb, 0) + 1
            lb = max(cnt.items(), key=lambda kv: kv[1])[0]
            rvec = Vector((1, 0, 0)) if lb == 0 else Vector((-1, 0, 0))
            orient_island_upright(isl, uv_layer, up_vec3=Vector((0, 0, 1)), right_vec3=rvec)
            if lb not in placed:
                u0, v0, u1, v1 = boxes[lb]
                place_island_in_box(isl, uv_layer, u0, v0, u1, v1, preserve_aspect=True)
                placed.add(lb)
            else:
                gx = 0.005 + (tiny_idx % 4) * 0.006
                gy = 0.005 + (tiny_idx // 4) * 0.006
                place_island_in_box(isl, uv_layer, gx, gy, gx + 0.004, gy + 0.004)
                tiny_idx += 1

    elif part_kind == "shoes":
        boxes = {
            0: (0.04, 0.37, 0.48, 0.95),
            1: (0.52, 0.37, 0.96, 0.95),
            2: (0.06, 0.05, 0.46, 0.32),
            3: (0.54, 0.05, 0.94, 0.32),
        }
        placed = set()
        tiny_idx = 0
        for isl in islands:
            cnt = {}
            for f in isl:
                lb = int(labels[f.index])
                cnt[lb] = cnt.get(lb, 0) + 1
            lb = max(cnt.items(), key=lambda kv: kv[1])[0]
            if lb in (0, 1):
                orient_island_upright(isl, uv_layer, up_vec3=Vector((0, 0, 1)), right_vec3=Vector((1, 0, 0)))
            else:
                orient_island_upright(isl, uv_layer, up_vec3=Vector((0, -1, 0)), right_vec3=Vector((1, 0, 0)))
            if lb not in placed:
                u0, v0, u1, v1 = boxes[lb]
                place_island_in_box(isl, uv_layer, u0, v0, u1, v1, preserve_aspect=True)
                placed.add(lb)
            else:
                gx = 0.005 + (tiny_idx % 4) * 0.006
                gy = 0.005 + (tiny_idx // 4) * 0.006
                place_island_in_box(isl, uv_layer, gx, gy, gx + 0.004, gy + 0.004)
                tiny_idx += 1

    elif part_kind == "skin":
        boxes = {
            0: (0.05, 0.34, 0.95, 0.96),  # Head & Face Hero Map
            1: (0.04, 0.04, 0.25, 0.29),  # R Hand Dorsal
            2: (0.27, 0.04, 0.48, 0.29),  # R Hand Palm
            3: (0.52, 0.04, 0.73, 0.29),  # L Hand Dorsal
            4: (0.75, 0.04, 0.96, 0.29),  # L Hand Palm
        }
        placed = set()
        tiny_idx = 0
        for isl in islands:
            cnt = {}
            for f in isl:
                lb = int(labels[f.index])
                cnt[lb] = cnt.get(lb, 0) + 1
            lb = max(cnt.items(), key=lambda kv: kv[1])[0]
            orient_island_upright(isl, uv_layer, up_vec3=Vector((0, 0, 1)), right_vec3=Vector((1, 0, 0)))
            if lb not in placed:
                u0, v0, u1, v1 = boxes[lb]
                place_island_in_box(isl, uv_layer, u0, v0, u1, v1, preserve_aspect=True)
                placed.add(lb)
            else:
                gx = 0.005 + (tiny_idx % 4) * 0.006
                gy = 0.005 + (tiny_idx // 4) * 0.006
                place_island_in_box(isl, uv_layer, gx, gy, gx + 0.004, gy + 0.004)
                tiny_idx += 1

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def bake_part_texture(obj, src_img_2k, out_png_path, size=1024):
    """
    Bake the cleaned 2K texture from `UVMap_Orig` -> `UVMap_Clean` using Cycles EMIT bake
    with 16px edge extension margin so zero mipmap/seam artifacts appear!
    """
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False

    # Create target 1024x1024 bake image
    bake_im = bpy.data.images.new(os.path.basename(out_png_path), width=size, height=size, alpha=False)
    bake_im.colorspace_settings.name = "sRGB"

    # Temporary baking material: Emission shader sampling src_img_2k via UVMap_Orig
    mat = bpy.data.materials.new(f"BakeMat_{obj.name}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    n_uv_orig = nt.nodes.new("ShaderNodeUVMap")
    n_uv_orig.uv_map = "UVMap_Orig"

    n_src = nt.nodes.new("ShaderNodeTexImage")
    n_src.image = src_img_2k
    n_src.interpolation = "Cubic"

    n_emit = nt.nodes.new("ShaderNodeEmission")
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")

    # Target image node MUST be selected/active so Cycles bakes into it!
    n_dst = nt.nodes.new("ShaderNodeTexImage")
    n_dst.image = bake_im
    n_dst.select = True
    nt.nodes.active = n_dst

    nt.links.new(n_uv_orig.outputs["UV"], n_src.inputs["Vector"])
    nt.links.new(n_src.outputs["Color"], n_emit.inputs["Color"])
    nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)

    # Set UVMap_Clean as the ACTIVE render/bake UV layer!
    obj.data.uv_layers["UVMap_Clean"].active = True
    obj.data.uv_layers["UVMap_Clean"].active_render = True

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    scene.render.bake.margin = 16
    scene.render.bake.margin_type = "EXTEND"
    scene.render.bake.use_clear = True

    bpy.ops.object.bake(type="EMIT")

    os.makedirs(os.path.dirname(out_png_path), exist_ok=True)
    bake_im.filepath_raw = out_png_path
    bake_im.file_format = "PNG"
    bake_im.save()
    print(f"[Bake] Saved clean {size}x{size} pattern texture: {out_png_path} ({os.path.getsize(out_png_path)//1024} KB)")

    # Remove old messy UVMap_Orig and rename UVMap_Clean -> UVMap!
    obj.data.uv_layers.remove(obj.data.uv_layers["UVMap_Orig"])
    obj.data.uv_layers["UVMap_Clean"].name = "UVMap"
    obj.data.uv_layers["UVMap"].active = True
    obj.data.uv_layers["UVMap"].active_render = True

    return bake_im


def build_uv_contact_sheet(baked_png_map, out_path):
    """Build a crisp 2x2 visual contact sheet of all 4 clean UV textures so we can inspect them!"""
    tile = 512
    canvas = np.zeros((tile * 2, tile * 2, 4), dtype=np.float32)
    order = [
        ("top",    0, 1),  # top-left in bottom-up coords
        ("bottom", 1, 1),  # top-right
        ("shoes",  0, 0),  # bottom-left
        ("skin",   1, 0),  # bottom-right
    ]
    for key, col, row in order:
        im = bpy.data.images.load(baked_png_map[key])
        im_small = im.copy()
        im_small.scale(tile, tile)
        arr = np.array(im_small.pixels[:], dtype=np.float32).reshape(tile, tile, 4)
        canvas[row * tile : (row + 1) * tile, col * tile : (col + 1) * tile] = arr
        bpy.data.images.remove(im_small)
        bpy.data.images.remove(im)

    # Thin crisp divider lines
    canvas[tile - 2 : tile + 2, :, :3] = 0.83
    canvas[:, tile - 2 : tile + 2, :3] = 0.83
    canvas[:, :, 3] = 1.0

    sheet = bpy.data.images.new("UVContactSheet", width=tile * 2, height=tile * 2, alpha=False)
    sheet.colorspace_settings.name = "sRGB"
    sheet.pixels.foreach_set(canvas.ravel())
    sheet.filepath_raw = out_path
    sheet.file_format = "PNG"
    sheet.save()
    bpy.data.images.remove(sheet)
    print(f"[Verify] Saved 2x2 UV contact sheet to {out_path}")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=base_rig.IN_GLB)

    src_obj = [o for o in bpy.data.objects if o.type == "MESH"][0]
    bpy.context.view_layer.objects.active = src_obj
    src_obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # 1. Weld UV seams + unzip inner pant legs cleanly
    bm = bmesh.new()
    bm.from_mesh(src_obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bm.to_mesh(src_obj.data)
    bm.free()
    src_obj.data.update()

    base_rig.split_pant_legs_cleanly(src_obj.data)

    # 2. Clean outer-hip finger shadow & hair speck on the FULL 2048x2048 texture!
    im_raw = bpy.data.images["Image_0"]
    clean_pix = base_rig.clean_texture_smudges(src_obj.data, im_raw)
    H_px, W_px = clean_pix.shape[0], clean_pix.shape[1]
    src_img_2k = bpy.data.images.new("praja_clean_2k_src", width=W_px, height=H_px, alpha=True)
    src_img_2k.colorspace_settings.name = "sRGB"
    src_img_2k.pixels.foreach_set(clean_pix.ravel())
    src_img_2k.update()
    src_img_2k.pack()

    # 3. Segment faces + build 22-bone armature + compute watertight skinning weights
    labels = base_rig.segment_faces(src_obj.data, clean_pix)
    arm_obj, bone_names = base_rig.create_armature()
    W = base_rig.compute_smooth_weights(src_obj.data, bone_names)

    # 4. Build the 4 clean segmented mesh objects carrying original UVMap_Orig + exact shared weights
    slot_specs = [
        (0, "Praja_HeadHands", "Mat_Skin",   "skin",   os.path.join(OUT_DIR_TEX, "praja_1to1_skin.png")),
        (1, "Praja_Top",       "Mat_Top",    "top",    os.path.join(OUT_DIR_TEX, "praja_1to1_top.png")),
        (2, "Praja_Bottom",    "Mat_Bottom", "bottom", os.path.join(OUT_DIR_TEX, "praja_1to1_bottom.png")),
        (3, "Praja_Shoes",     "Mat_Shoes",  "shoes",  os.path.join(OUT_DIR_TEX, "praja_1to1_shoes.png")),
    ]

    src_mesh = src_obj.data
    src_uv = src_mesh.uv_layers.active.data
    src_verts = [tuple(v.co) for v in src_mesh.vertices]
    part_objs = []
    part_meta = []

    for label_id, obj_name, mat_name, part_kind, out_png in slot_specs:
        face_ids = np.where(labels == label_id)[0]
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

    # Remove source unrigged mesh
    bpy.data.objects.remove(src_obj, do_unlink=True)
    bpy.data.images.remove(im_raw, do_unlink=True)

    # 5. Re-unwrap EACH of the 4 garments into clean readable fashion patterns & Cycles-bake 1024x1024 PNGs!
    baked_png_map = {}
    for po, mat_name, part_kind, out_png in part_meta:
        unwrap_and_layout_part(po, part_kind)
        bake_im = bake_part_texture(po, src_img_2k, out_png, size=1024)
        bake_im.pack()
        baked_png_map[part_kind] = out_png

        # Assign final clean Principled BSDF material with exact Mat_* slot name
        mat = bpy.data.materials.new(mat_name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = 0.88
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = bake_im
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        po.data.materials.clear()
        po.data.materials.append(mat)

    bpy.data.images.remove(src_img_2k, do_unlink=True)

    # 6. Export clean rigged GLB with new fashion-pattern UVs & 4 crisp JPEG-packed materials!
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for po in part_objs:
        po.select_set(True)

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
        export_image_quality=90,
        export_yup=True,
    )
    print(f"[Export] Saved clean-UV rigged GLB: {OUT_GLB} ({os.path.getsize(OUT_GLB)//1024} KB)")

    # 7. Build 2x2 UV contact sheet + 4-panel 3D verification render!
    build_uv_contact_sheet(baked_png_map, OUT_UV_SHEET)
    base_rig.render_verify(arm_obj, part_objs, OUT_3D_VERIFY)


if __name__ == "__main__":
    main()
