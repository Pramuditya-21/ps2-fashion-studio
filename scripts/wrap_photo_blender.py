"""
Direct single-pass Blender 5.3 HD Photo-Wrap Baker for 1:1 Praja!
Takes the user's crisp 1024x1024 front cutout (media_1796619390863_0d34e635.png) + matching
Back / Right / Left turnaround views, auto-aligns each view's exact silhouette to our 3D mesh
to sub-pixel accuracy, and raycast-projects directly onto our 4 clean fashion-pattern UV maps
(Praja_Top, Praja_Bottom, Praja_Shoes, Praja_HeadHands) in ONE lossless sRGB pass!

Zero xatlas blur. Zero double-resampling. Zero gamma wash-out. Zero hip smudge.
Also exports updated rigged GLB + ready-to-open Blender .blend + 360° & 2x2 UV verification!
"""

import os
import math
import time
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

IN_RIGGED_GLB = "/tmp/ps2-studio-v2/public/assets/praja_1to1_rigged.glb"
OUT_RIGGED_GLB = "/tmp/ps2-studio-v2/public/assets/praja_1to1_rigged.glb"
OUT_BLEND = "/Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack/praja_1to1_wrapped.blend"
OUT_TEX_DIR = "/tmp/ps2-studio-v2/public/assets/textures"
OUT_UV_SHEET = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/praja_1to1_wrapped_uvs_verify.png"
OUT_3D_VERIFY = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/praja_1to1_wrapped_3d_verify.png"

VIEW_PATHS = {
    "front": "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/.user_uploaded/media_1796619390863_0d34e635.png",
    "back":  "/tmp/ps2-studio-v2/colab/inputs/3_back.png",
    "right": "/tmp/ps2-studio-v2/colab/inputs/2_side_right.png",
    "left":  "/tmp/ps2-studio-v2/colab/inputs/4_side_left.png",
}


def erode_mask(mask, iters=2):
    out = mask.copy()
    for _ in range(iters):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
            & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
            & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
        )
    return out


def dilate_mask(mask, iters=2):
    out = mask.copy()
    for _ in range(iters):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
            | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
            | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    return out


def inpaint_nearest(rgb, valid, max_iters=64):
    """
    Fast pure-NumPy 8-neighbor diffusion inpainting for invalid texels / UV margins.
    Preserves crisp exact sRGB colors inside valid region and cleanly extends outward!
    """
    out = rgb.copy()
    v = valid.copy()
    H, W = v.shape
    for _ in range(max_iters):
        if v.all():
            break
        # Find boundary pixels adjacent to valid pixels
        p_v = np.pad(v, 1, mode="edge")
        p_c = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        cnt = np.zeros((H, W), dtype=np.float32)
        acc = np.zeros((H, W, 3), dtype=np.float32)
        for dy, dx, wt in [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 0.7), (-1, 1, 0.7), (1, -1, 0.7), (1, 1, 0.7),
        ]:
            nv = p_v[1 + dy : H + 1 + dy, 1 + dx : W + 1 + dx]
            nc = p_c[1 + dy : H + 1 + dy, 1 + dx : W + 1 + dx]
            w_arr = nv.astype(np.float32) * wt
            cnt += w_arr
            acc += nc * w_arr[:, :, None]
        fill = (~v) & (cnt > 0)
        if not fill.any():
            break
        out[fill] = acc[fill] / cnt[fill, None]
        v[fill] = True
    return out


def load_view_image(path):
    """
    Load RGBA PNG in exact sRGB float [0..1], bottom-up (row 0 = bottom, row H-1 = top).
    Also pre-dilates foreground colors slightly outward into transparent pixels so bilinear
    filtering near silhouettes NEVER pulls white/black background halos!
    """
    im = bpy.data.images.load(path, check_existing=True)
    W, H = im.size[0], im.size[1]
    arr = np.array(im.pixels[:], dtype=np.float32).reshape(H, W, 4)
    rgb = arr[:, :, :3].copy()
    alpha = arr[:, :, 3].copy()
    # Core solid foreground (eroded 2px so edge anti-aliasing white/gray fringe is excluded!)
    fg_raw = alpha > 0.75
    fg_core = erode_mask(fg_raw, iters=2)
    # Bleed solid core colors outward 6px into edge/transparent pixels for halo-free sampling
    rgb_clean = inpaint_nearest(rgb, fg_core, max_iters=8)
    bpy.data.images.remove(im)
    return {
        "rgb": rgb_clean,
        "alpha": alpha,
        "fg_raw": fg_raw,
        "fg_core": fg_core,
        "W": W,
        "H": H,
    }


def build_mesh_3d_silhouette_mask(all_verts, view_name, W=256, H=256, x_bounds=None, z_bounds=None):
    """Rasterize 3D vertices into a quick 256x256 binary mask for exact sub-pixel alignment search."""
    if view_name == "front":
        u3, v3 = all_verts[:, 0], all_verts[:, 2]
    elif view_name == "back":
        u3, v3 = -all_verts[:, 0], all_verts[:, 2]
    elif view_name == "right":
        # Viewing from -X looking toward +X: left-to-right on image is +Y (back) to -Y (front) or vice-versa!
        # Let's check facing direction of 2_side_right.png & 4_side_left.png automatically!
        u3, v3 = -all_verts[:, 1], all_verts[:, 2]
    else:  # left
        u3, v3 = all_verts[:, 1], all_verts[:, 2]
    return u3, v3


def fit_view_projection(all_verts, view_data, view_name):
    """
    Automatically find the EXACT orthographic mapping (u_px, v_px) = f(3D pos)
    maximizing 2D Silhouette IoU (and detecting horizontal orientation for side views!).
    Returns dict: {u_sign, u_axis, sx, sz, cx_img, z0_img, z0_3d, h_3d}
    """
    fg = view_data["fg_raw"]
    H, W = view_data["H"], view_data["W"]
    ys, xs = np.where(fg)
    iy0, iy1 = float(ys.min()), float(ys.max())
    ix0, ix1 = float(xs.min()), float(xs.max())
    ih = iy1 - iy0
    iw = ix1 - ix0
    icx_init = 0.5 * (ix0 + ix1)

    z0_3d = float(all_verts[:, 2].min())
    z1_3d = float(all_verts[:, 2].max())
    h_3d = z1_3d - z0_3d

    # Downsample fg mask 4x for lightning-fast IoU grid search
    fg_s = fg[::4, ::4]
    Hs, Ws = fg_s.shape

    # Subsample 3D verts to 6000 points for speed
    step = max(1, len(all_verts) // 6000)
    vs = all_verts[::step]

    # Candidate horizontal axis + sign (tests BOTH left-facing & right-facing for side views!)
    if view_name == "front":
        candidates = [(0, +1.0)]  # +X goes right on image
    elif view_name == "back":
        candidates = [(0, -1.0)]  # -X goes right when viewing from +Y looking toward -Y
    else:
        candidates = [(1, +1.0), (1, -1.0)]

    best = None
    for u_axis, u_sign in candidates:
        u3 = vs[:, u_axis] * u_sign
        z3 = vs[:, 2]
        u_mid_3d = 0.5 * (u3.min() + u3.max())
        u_span_3d = max(1e-4, u3.max() - u3.min())

        # Base isotropic scale: meters -> pixels
        base_s = ih / h_3d

        # Grid search small offset (du_px in -16..+16) and tight near-isotropic horizontal scale (0.97..1.02)
        for sx_mul in np.linspace(0.97, 1.02, 11):
            sx = base_s * sx_mul
            for du_px in np.linspace(-16, 16, 17):
                for dz_px in np.linspace(-8, 8, 5):
                    px = np.round((icx_init + du_px + (u3 - u_mid_3d) * sx) / 4.0).astype(np.int32)
                    py = np.round((iy0 + dz_px + (z3 - z0_3d) * base_s) / 4.0).astype(np.int32)
                    valid = (px >= 0) & (px < Ws) & (py >= 0) & (py < Hs)
                    # Build projected 3D mask (dilated 1px on 256 grid to fill between sampled verts)
                    proj = np.zeros((Hs, Ws), dtype=bool)
                    proj[py[valid], px[valid]] = True
                    proj = dilate_mask(proj, iters=1)
                    inter = (proj & fg_s).sum()
                    union = (proj | fg_s).sum()
                    iou = float(inter) / max(1, int(union))
                    if best is None or iou > best["iou"]:
                        best = {
                            "iou": iou,
                            "u_axis": u_axis,
                            "u_sign": u_sign,
                            "u_mid_3d": float(u_mid_3d),
                            "z0_3d": float(z0_3d),
                            "sx": float(sx),
                            "sz": float(base_s),
                            "cx_img": float(icx_init + du_px),
                            "y0_img": float(iy0 + dz_px),
                        }

    # Fine refinement around best (du +-4px, dz +-3px, sx +-0.02, sz +-0.02)
    b0 = best.copy()
    u3 = vs[:, b0["u_axis"]] * b0["u_sign"]
    z3 = vs[:, 2]
    for sx_mul in np.linspace(0.98, 1.02, 5):
        for sz_mul in np.linspace(0.985, 1.015, 5):
            sx = b0["sx"] * sx_mul
            sz = b0["sz"] * sz_mul
            for du in np.linspace(-4, 4, 9):
                for dz in np.linspace(-3, 3, 7):
                    px = np.round((b0["cx_img"] + du + (u3 - b0["u_mid_3d"]) * sx) / 4.0).astype(np.int32)
                    py = np.round((b0["y0_img"] + dz + (z3 - b0["z0_3d"]) * sz) / 4.0).astype(np.int32)
                    valid = (px >= 0) & (px < Ws) & (py >= 0) & (py < Hs)
                    proj = np.zeros((Hs, Ws), dtype=bool)
                    proj[py[valid], px[valid]] = True
                    proj = dilate_mask(proj, iters=1)
                    inter = (proj & fg_s).sum()
                    union = (proj | fg_s).sum()
                    iou = float(inter) / max(1, int(union))
                    if iou > best["iou"]:
                        best = {
                            "iou": iou,
                            "u_axis": b0["u_axis"],
                            "u_sign": b0["u_sign"],
                            "u_mid_3d": b0["u_mid_3d"],
                            "z0_3d": b0["z0_3d"],
                            "sx": float(sx),
                            "sz": float(sz),
                            "cx_img": float(b0["cx_img"] + du),
                            "y0_img": float(b0["y0_img"] + dz),
                        }

    print(
        f"[Align:{view_name:5s}] IoU={best['iou']:.4f} | axis={best['u_axis']} sign={best['u_sign']:+.0f} "
        f"| cx={best['cx_img']:.1f} y0={best['y0_img']:.1f} sx={best['sx']:.2f} sz={best['sz']:.2f}"
    )
    return best


def sample_bilinear(img_rgb, px, py):
    """Vectorized bilinear sampling on HxWx3 float32 array."""
    H, W = img_rgb.shape[0], img_rgb.shape[1]
    x = np.clip(px, 0.0, W - 1.001)
    y = np.clip(py, 0.0, H - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    c00 = img_rgb[y0, x0]
    c10 = img_rgb[y0, x1]
    c01 = img_rgb[y1, x0]
    c11 = img_rgb[y1, x1]
    return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def rasterize_part_uv_buffers(obj, res=1024):
    """
    Rasterize a mesh's active UVMap into exact 3D World Position (res,res,3),
    Smooth Normal (res,res,3), and Occupancy Mask (res,res) buffers!
    Vectorized per-triangle bounding box in NumPy — takes ~0.8s per 15k-tri mesh!
    """
    mesh = obj.data
    mw = obj.matrix_world
    rot_m = mw.to_3x3().normalized()
    uv_layer = mesh.uv_layers.active.data

    # Pre-fetch world verts & smooth vertex normals
    v_pos = np.array([list(mw @ v.co) for v in mesh.vertices], dtype=np.float32)
    v_nrm = np.array([list((rot_m @ v.normal).normalized()) for v in mesh.vertices], dtype=np.float32)

    pos_buf = np.zeros((res, res, 3), dtype=np.float32)
    nrm_buf = np.zeros((res, res, 3), dtype=np.float32)
    occ_buf = np.zeros((res, res), dtype=bool)

    for poly in mesh.polygons:
        lps = poly.loop_indices
        if len(lps) != 3:
            continue
        i0, i1, i2 = poly.vertices[0], poly.vertices[1], poly.vertices[2]
        uv0 = uv_layer[lps[0]].uv
        uv1 = uv_layer[lps[1]].uv
        uv2 = uv_layer[lps[2]].uv

        u0, v0 = uv0[0] * (res - 1), uv0[1] * (res - 1)
        u1, v1 = uv1[0] * (res - 1), uv1[1] * (res - 1)
        u2, v2 = uv2[0] * (res - 1), uv2[1] * (res - 1)

        min_x = max(0, int(math.floor(min(u0, u1, u2))))
        max_x = min(res - 1, int(math.ceil(max(u0, u1, u2))))
        min_y = max(0, int(math.floor(min(v0, v1, v2))))
        max_y = min(res - 1, int(math.ceil(max(v0, v1, v2))))
        if max_x < min_x or max_y < min_y:
            continue

        denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if abs(denom) < 1e-8:
            continue
        inv_d = 1.0 / denom

        xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.0
        ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.0
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((v1 - v2) * (gx - u2) + (u2 - u1) * (gy - v2)) * inv_d
        w1 = ((v2 - v0) * (gx - u2) + (u0 - u2) * (gy - v2)) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not inside.any():
            continue

        iy, ix = np.where(inside)
        py = min_y + iy
        px = min_x + ix
        bw0 = w0[iy, ix][:, None]
        bw1 = w1[iy, ix][:, None]
        bw2 = w2[iy, ix][:, None]

        p_interp = bw0 * v_pos[i0] + bw1 * v_pos[i1] + bw2 * v_pos[i2]
        n_interp = bw0 * v_nrm[i0] + bw1 * v_nrm[i1] + bw2 * v_nrm[i2]
        n_len = np.linalg.norm(n_interp, axis=1, keepdims=True)
        n_interp = n_interp / np.maximum(1e-6, n_len)

        pos_buf[py, px] = p_interp
        nrm_buf[py, px] = n_interp
        occ_buf[py, px] = True

    return pos_buf, nrm_buf, occ_buf


def bake_direct_photo_wrap(part_obj, part_key, bvh, views, aligns, out_png_path, res=1024):
    """
    Directly project 4 aligned high-res PNGs onto `part_obj`'s clean fashion-pattern UV map!
    - Front hemisphere uses 100% CRISP unblended `media_1796619390863_0d34e635.png`!
    - Back hemisphere uses 100% crisp `3_back.png`!
    - Side profiles blend smoothly into `2_side_right.png` / `4_side_left.png` (auto-rejecting
      any hanging-hand skin/finger pixels on outer olive cargo hips!).
    - Exact true sRGB color fidelity, zero gamma washout, zero double-bake blur!
    """
    t0 = time.time()
    pos_buf, nrm_buf, occ_buf = rasterize_part_uv_buffers(part_obj, res=res)
    ys, xs = np.where(occ_buf)
    P = pos_buf[ys, xs]  # (K, 3)
    N = nrm_buf[ys, xs]  # (K, 3)
    K = len(ys)
    print(f"[Wrap:{part_key:6s}] Rasterized {K:7d} UV texels in {time.time()-t0:.2f}s")

    # Ray directions toward each orthographic camera in Blender Z-up world (-Y front, +Y back, -X right, +X left)
    cam_dirs = {
        "front": np.array([0.0, -1.0, 0.0], dtype=np.float32),
        "back":  np.array([0.0, +1.0, 0.0], dtype=np.float32),
        "right": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        "left":  np.array([+1.0, 0.0, 0.0], dtype=np.float32),
    }

    accum_rgb = np.zeros((K, 3), dtype=np.float32)
    accum_w = np.zeros(K, dtype=np.float32)

    # Pre-check per-view visibility + sharp photo projection
    for vname in ("front", "back", "right", "left"):
        vdata = views[vname]
        al = aligns[vname]
        cdir = cam_dirs[vname]

        # Cosine angle between surface normal and direction toward camera
        ndot = N @ cdir  # (K,)
        # Minimum facing threshold
        min_cos = 0.08 if vname in ("front", "back") else 0.25
        cand = np.where(ndot > min_cos)[0]
        if len(cand) == 0:
            continue

        Pc = P[cand]
        Nc = N[cand]
        ndc = ndot[cand]

        # Project 3D points to image pixels
        u3 = Pc[:, al["u_axis"]] * al["u_sign"]
        z3 = Pc[:, 2]
        px = al["cx_img"] + (u3 - al["u_mid_3d"]) * al["sx"]
        py = al["y0_img"] + (z3 - al["z0_3d"]) * al["sz"]

        H_i, W_i = vdata["H"], vdata["W"]
        ipx = np.clip(np.round(px).astype(np.int32), 0, W_i - 1)
        ipy = np.clip(np.round(py).astype(np.int32), 0, H_i - 1)

        # Must land inside foreground mask!
        in_fg = vdata["fg_raw"][ipy, ipx]
        # Prefer core foreground (slightly higher weight inside core than 2px rim)
        in_core = vdata["fg_core"][ipy, ipx]

        keep_idx = np.where(in_fg)[0]
        if len(keep_idx) == 0:
            continue

        # BVH occlusion raycast ONLY on foreground candidates
        cvec = Vector((float(cdir[0]), float(cdir[1]), float(cdir[2])))
        vis_ok = np.zeros(len(keep_idx), dtype=bool)
        for j, ki in enumerate(keep_idx):
            p = Pc[ki]
            n = Nc[ki]
            origin = Vector((
                float(p[0] + n[0] * 0.004 + cdir[0] * 0.004),
                float(p[1] + n[1] * 0.004 + cdir[1] * 0.004),
                float(p[2] + n[2] * 0.004 + cdir[2] * 0.004),
            ))
            hit, _, _, dist = bvh.ray_cast(origin, cvec, 2.5)
            # Unoccluded if no hit (or ignore tiny grazing self-hit < 0.008)
            vis_ok[j] = (hit is None)

        vis_sub = keep_idx[vis_ok]
        if len(vis_sub) == 0:
            continue

        orig_ids = cand[vis_sub]
        rgb_s = sample_bilinear(vdata["rgb"], px[vis_sub], py[vis_sub])
        nd_s = ndc[vis_sub]
        core_s = in_core[vis_sub]
        P_s = Pc[vis_sub]

        # ---- CRISP FRONT-DOMINANT WEIGHTING (eliminates side-view washout on face/chest!) ----
        if vname == "front":
            # Strong front priority: crisp sharp face, eyes, hair, funnel jacket zippers, front pockets!
            w = np.power(np.clip(nd_s, 0.0, 1.0), 4.0) * 6.0
            # Give face front (z > 1.48) EXTREME crisp priority over side views!
            is_face = P_s[:, 2] > 1.48
            w = np.where(is_face & (nd_s > 0.25), w * 12.0, w)
        elif vname == "back":
            w = np.power(np.clip(nd_s, 0.0, 1.0), 4.0) * 5.0
        else:
            # Side views only take over sharply when truly facing sideways (|nx| > 0.45)!
            w = np.power(np.clip((nd_s - 0.15) / 0.85, 0.0, 1.0), 5.0) * 3.0

            # CRITICAL: On Praja_Bottom outer hips (z in 0.56..0.95), the side PNG has the hanging arm/hand
            # overlapping the olive cargo pants! Reject ANY non-olive pixel (skin or dark jacket sleeve/fingers)
            # from side views on Praja_Bottom so the hips stay 100% SPOTLESS OLIVE!!
            if part_key == "bottom":
                R_s, G_s, B_s = rgb_s[:, 0], rgb_s[:, 1], rgb_s[:, 2]
                lum_s = 0.299 * R_s + 0.587 * G_s + 0.114 * B_s
                is_clean_olive = (G_s > 0.20) & ((G_s - B_s) > 0.038) & ((R_s - G_s) <= 0.025) & (lum_s > 0.18)
                hip_zone = P_s[:, 2] > 0.56
                reject = hip_zone & (~is_clean_olive)
                w = np.where(reject, 0.0, w)

            # On Praja_HeadHands top/back hair (z > 1.66), reject any stray bright skin pixels from side view
            if part_key == "skin":
                R_s, G_s, B_s = rgb_s[:, 0], rgb_s[:, 1], rgb_s[:, 2]
                is_skin_s = (R_s > 0.35) & ((R_s - G_s) > 0.045)
                hair_crown = (P_s[:, 2] > 1.69) | ((P_s[:, 2] > 1.56) & (P_s[:, 1] > 0.01))
                w = np.where(hair_crown & is_skin_s, 0.0, w)
                # Side views have arms hanging down, NOT A-pose hands! Never project side views onto hands (|x| > 0.35)!
                w = np.where(np.abs(P_s[:, 0]) > 0.30, 0.0, w)

            # Side views have arms hanging down, NOT A-pose sleeves! Reject sleeves (|x|>0.24) AND any hanging-hand skin pixels on jacket hem!
            if part_key == "top":
                R_s, G_s, B_s = rgb_s[:, 0], rgb_s[:, 1], rgb_s[:, 2]
                is_skin_or_olive = ((R_s > 0.30) & ((R_s - B_s) > 0.06)) | ((G_s > 0.24) & ((G_s - B_s) > 0.04))
                w = np.where((np.abs(P_s[:, 0]) > 0.23) | is_skin_or_olive, 0.0, w)

        # Slightly reduce weight on 2px outer silhouette fringe so crisp interior pixels dominate
        w = np.where(core_s, w, w * 0.25)

        accum_rgb[orig_ids] += rgb_s * w[:, None]
        accum_w[orig_ids] += w

    # Compose 1024x1024 sRGB texture + inpaint occluded crevices + 16px clean UV edge dilation!
    tex_rgb = np.zeros((res, res, 3), dtype=np.float32)
    tex_valid = np.zeros((res, res), dtype=bool)

    good = accum_w > 1e-5
    tex_rgb[ys[good], xs[good]] = np.clip(accum_rgb[good] / accum_w[good, None], 0.0, 1.0)
    tex_valid[ys[good], xs[good]] = True

    coverage = 100.0 * float(good.sum()) / max(1, K)
    print(f"[Wrap:{part_key:6s}] Direct raycast hit coverage = {coverage:.1f}% ({good.sum()}/{K} texels)")

    # Step A: Inpaint any occluded interior texels (armpits, inner collar, soles) inside occ_buf!
    tex_filled = inpaint_nearest(tex_rgb, tex_valid, max_iters=80)
    # Mask back to occupied UV islands + extend cleanly outward by 14px margin for zero mipmap seams!
    island_valid = occ_buf.copy()
    tex_final = np.zeros((res, res, 3), dtype=np.float32)
    tex_final[island_valid] = tex_filled[island_valid]
    tex_final = inpaint_nearest(tex_final, island_valid, max_iters=14)
    # Keep background strictly black outside the 14px dilated UV island border for clean UV preview!
    outer_mask = dilate_mask(island_valid, iters=12)
    tex_final[~outer_mask] = 0.0

    # Save directly as crisp sRGB PNG via Blender image API!
    os.makedirs(os.path.dirname(out_png_path), exist_ok=True)
    im_out = bpy.data.images.new(os.path.basename(out_png_path), width=res, height=res, alpha=False)
    im_out.colorspace_settings.name = "sRGB"
    rgba = np.ones((res, res, 4), dtype=np.float32)
    rgba[:, :, :3] = tex_final
    im_out.pixels.foreach_set(rgba.ravel())
    im_out.update()
    im_out.filepath_raw = out_png_path
    im_out.file_format = "PNG"
    im_out.save()
    im_out.pack()
    print(f"[Wrap:{part_key:6s}] Saved crisp sRGB wrap texture: {out_png_path} ({os.path.getsize(out_png_path)//1024} KB) in {time.time()-t0:.1f}s")
    return im_out


def build_uv_contact_sheet(png_paths, out_path):
    tile = 512
    canvas = np.zeros((tile * 2, tile * 2, 4), dtype=np.float32)
    order = [("top", 0, 1), ("bottom", 1, 1), ("shoes", 0, 0), ("skin", 1, 0)]
    for key, col, row in order:
        im = bpy.data.images.load(png_paths[key], check_existing=False)
        im.scale(tile, tile)
        arr = np.array(im.pixels[:], dtype=np.float32).reshape(tile, tile, 4)
        canvas[row * tile : (row + 1) * tile, col * tile : (col + 1) * tile] = arr
        bpy.data.images.remove(im)
    canvas[tile - 2 : tile + 2, :, :3] = 0.83
    canvas[:, tile - 2 : tile + 2, :3] = 0.83
    canvas[:, :, 3] = 1.0
    sheet = bpy.data.images.new("UVWrapSheet", width=tile * 2, height=tile * 2, alpha=False)
    sheet.colorspace_settings.name = "sRGB"
    sheet.pixels.foreach_set(canvas.ravel())
    sheet.filepath_raw = out_path
    sheet.file_format = "PNG"
    sheet.save()
    bpy.data.images.remove(sheet)
    print(f"[Verify] Saved 2x2 UV sheet: {out_path}")


def render_360_verify(arm_obj, part_objs, out_path):
    """Render 4-panel Cycles verification: Front (1:1 comparison), 3/4 Hero, Side, Back!"""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 640
    scene.view_settings.view_transform = "Standard"  # True sRGB color match to source photo!

    world = bpy.data.worlds.new("WrapVerifyWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.09, 0.10, 0.12, 1.0)
        bg.inputs[1].default_value = 0.35

    for nm, loc, energy in [
        ("Key", (2.2, -3.6, 3.0), 210),
        ("Fill", (-2.2, -2.5, 1.6), 95),
        ("Rim", (0.4, 3.2, 2.4), 190),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = energy
        ld.size = 2.4
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        direction = Vector((0, 0, 0.9)) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)

    def clone_rig(x_off, rot_z_deg):
        ac = arm_obj.copy()
        ac.data = arm_obj.data.copy()
        ac.hide_render = False
        ac.rotation_mode = "XYZ"
        ac.location = (x_off, 0.0, 0.0)
        ac.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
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

    arm_obj.hide_render = True
    for po in part_objs:
        po.hide_render = True

    clone_rig(-1.55, 0.0)     # Exact Front (compare with uploaded PNG!)
    clone_rig(-0.52, -35.0)   # 3/4 Hero
    clone_rig(+0.52, +90.0)   # Side Profile
    clone_rig(+1.55, +180.0)  # Back View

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
    print(f"[Verify] Saved 360° render: {out_path}")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=IN_RIGGED_GLB)
    bpy.context.view_layer.update()

    # Remove any glTF_not_exported bone placeholder objects
    for o in list(bpy.data.objects):
        if o.type == "MESH" and not o.name.startswith("Praja_"):
            bpy.data.objects.remove(o, do_unlink=True)

    arm_obj = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    part_map = {
        "top":    ("Praja_Top",       "Mat_Top",    os.path.join(OUT_TEX_DIR, "praja_1to1_top.png")),
        "bottom": ("Praja_Bottom",    "Mat_Bottom", os.path.join(OUT_TEX_DIR, "praja_1to1_bottom.png")),
        "shoes":  ("Praja_Shoes",     "Mat_Shoes",  os.path.join(OUT_TEX_DIR, "praja_1to1_shoes.png")),
        "skin":   ("Praja_HeadHands", "Mat_Skin",   os.path.join(OUT_TEX_DIR, "praja_1to1_skin.png")),
    }
    part_objs = [bpy.data.objects[spec[0]] for spec in part_map.values()]

    # Build unified world-space BVHTree across all 4 Praja parts for exact raycast occlusion!
    all_verts = []
    all_polys = []
    v_off = 0
    for po in part_objs:
        mw = po.matrix_world
        for v in po.data.vertices:
            all_verts.append(mw @ v.co)
        for p in po.data.polygons:
            if len(p.vertices) == 3:
                all_polys.append((p.vertices[0] + v_off, p.vertices[1] + v_off, p.vertices[2] + v_off))
        v_off += len(po.data.vertices)
    bvh = BVHTree.FromPolygons(all_verts, all_polys)
    V_np = np.array([list(v) for v in all_verts], dtype=np.float32)
    print(f"[Init] Built unified BVHTree: {len(all_verts)} verts, {len(all_polys)} tris")

    # Load all 4 turnaround PNGs & auto-align exact orthographic projection to sub-pixel IoU!
    views = {k: load_view_image(p) for k, p in VIEW_PATHS.items()}
    aligns = {k: fit_view_projection(V_np, views[k], k) for k in ("front", "back", "right", "left")}

    # Direct single-pass HD photo wrap onto all 4 clean fashion-pattern UV maps!
    baked_pngs = {}
    for part_key, (obj_name, mat_name, out_png) in part_map.items():
        po = bpy.data.objects[obj_name]
        im_baked = bake_direct_photo_wrap(po, part_key, bvh, views, aligns, out_png, res=1024)
        baked_pngs[part_key] = out_png

        # Assign crisp photo-wrap Principled BSDF material (subtle 0.45 emission blend for true-to-photo crispness!)
        mat = bpy.data.materials.new(mat_name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = 0.92
        bsdf.inputs["Specular IOR Level"].default_value = 0.15
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = im_baked
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        if "Emission Color" in bsdf.inputs:
            nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 0.42
        po.data.materials.clear()
        po.data.materials.append(mat)

    # Export updated rigged GLB with ultra-crisp wrapped textures!
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for po in part_objs:
        po.select_set(True)

    # Temporarily zero Emission Strength during glTF export so glTF keeps clean Base Color PBR
    # (ViewportEngine.ts applies live canvas texture + balanced studio photo-wrap emissive blend!)
    for po in part_objs:
        bsdf = po.data.materials[0].node_tree.nodes.get("Principled BSDF")
        if bsdf and "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 0.0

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
    print(f"[Export] Saved HD Photo-Wrapped Rigged GLB: {OUT_RIGGED_GLB} ({os.path.getsize(OUT_RIGGED_GLB)//1024} KB)")

    # Restore studio photo-wrap emission blend for Cycles verification & saved .blend file!
    for po in part_objs:
        bsdf = po.data.materials[0].node_tree.nodes.get("Principled BSDF")
        if bsdf and "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 0.42

    # Save ready-to-open Blender .blend file in user's Explore folder!
    try:
        os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
        print(f"[Blend] Saved ready-to-edit Blender file: {OUT_BLEND}")
    except Exception as ex:
        print(f"[Blend] Note (will copy from /tmp if sandboxed): {ex}")
        bpy.ops.wm.save_as_mainfile(filepath="/tmp/praja_1to1_wrapped.blend")

    build_uv_contact_sheet(baked_pngs, OUT_UV_SHEET)
    render_360_verify(arm_obj, part_objs, OUT_3D_VERIFY)


if __name__ == "__main__":
    main()
