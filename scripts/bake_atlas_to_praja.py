"""
Direct 3D-to-Atlas Texture Baker for Praja HD 40K (hy3d-model 1) & Praja 5K (hy3d-model 2)!
Projects the user's hand-crafted stylized PS2 character sheet (`media_1796639496163_954e5a43.jpg`)
directly onto our existing 4 clean fashion-pattern UV maps (`Praja_Top`, `Praja_Bottom`,
`Praja_Shoes`, `Praja_HeadHands`) in ONE crisp sRGB pass with ZERO background bleed:

  - Praja_HeadHands : Head Front + Left/Right Side Profiles + Back Hair + Stylized Hands
  - Praja_Top       : Front Funnel Jacket + Back Jacket + R/L Vertical Sleeve Patterns
  - Praja_Bottom    : Silhouette-Fitted Baggy Pango Cargo Pants (per-leg!) + Side Cargo Pockets
  - Praja_Shoes     : NB 990v5 Side Profile ("N" logo + midsole) + Top-Down Laces/Toebox + Outsole

Outputs:
  - /tmp/ps2-studio-v2/public/assets/textures/praja_atlas_40k_{top,bottom,shoes,skin}.png
  - /tmp/ps2-studio-v2/public/assets/textures/praja_atlas_5k_{top,bottom,shoes,skin}.png
  - Verification renders & 2x2 UV sheets + Sprite Mask debug sheet!
"""

import os
import sys
import math
import time
from collections import deque
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, "/tmp/ps2-studio-v2/scripts")
import wrap_photo_blender as wrap_mod
import build_praja_hy3d2 as build_mod

ATLAS_SRC = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/.user_uploaded/media_1796639496163_954e5a43.jpg"
OUT_TEX_DIR = "/tmp/ps2-studio-v2/public/assets/textures"
BRAIN_DIR = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d"

TARGETS = [
    {
        "tag": "40k",
        "blend": "/Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack/praja_hy3d1_wrapped.blend",
        "orig_skin_tex": "/tmp/ps2-studio-v2/public/assets/textures/praja_hy3d1_skin.png",
        "tex_prefix": "praja_atlas_40k",
        "uv_verify": os.path.join(BRAIN_DIR, "praja_atlas_40k_uvs_verify.png"),
        "render_verify": os.path.join(BRAIN_DIR, "praja_atlas_40k_3d_verify.png"),
        "out_glb": "/tmp/ps2-studio-v2/public/assets/praja_hy3d1_rigged.glb",
        "out_blend": "/Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack/praja_hy3d1_atlas.blend",
    },
    {
        "tag": "5k",
        "blend": "/Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack/praja_hy3d2_wrapped.blend",
        "orig_skin_tex": "/tmp/ps2-studio-v2/public/assets/textures/praja_1to1_skin.png",
        "tex_prefix": "praja_atlas_5k",
        "uv_verify": os.path.join(BRAIN_DIR, "praja_atlas_5k_uvs_verify.png"),
        "render_verify": os.path.join(BRAIN_DIR, "praja_atlas_5k_3d_verify.png"),
        "out_glb": "/tmp/ps2-studio-v2/public/assets/praja_1to1_rigged.glb",
        "out_blend": "/Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack/praja_hy3d2_atlas.blend",
    },
]


def exterior_bg_flood_mask(rgb_crop, bg_thresh=0.048, seed_border=True, keep_largest=True, zero_rects=None, bleed_erode=1):
    """
    Extract a 100% solid foreground mask from a black-background sprite crop WITHOUT punching
    holes in interior dark ink lines or dark hair/jacket folds!
    1. Optionally zeroes known corner swatch/guide rects (`(x0, y0, x1, y1)` in crop coords).
    2. Flood-fills near-black exterior background starting strictly from the crop border.
    3. Keeps only the largest connected foreground component (eliminates stray dashed UI lines).
    4. Returns `(rgb_bleed, fg_core, fg_raw)` where `rgb_bleed` has foreground colors smoothly
       extended outward so bilinear filtering NEVER picks up black background halos!
    """
    H, W, _ = rgb_crop.shape
    work = rgb_crop.copy()
    if zero_rects:
        for (rx0, ry0, rx1, ry1) in zero_rects:
            work[max(0, ry0):min(H, ry1), max(0, rx0):min(W, rx1)] = 0.0

    max_c = work.max(axis=2)
    is_dark = max_c <= bg_thresh

    # 1. Exterior BFS from border dark pixels
    bg = np.zeros((H, W), dtype=bool)
    q = deque()
    for x in range(W):
        if is_dark[0, x] and not bg[0, x]:
            bg[0, x] = True
            q.append((0, x))
        if is_dark[H - 1, x] and not bg[H - 1, x]:
            bg[H - 1, x] = True
            q.append((H - 1, x))
    for y in range(H):
        if is_dark[y, 0] and not bg[y, 0]:
            bg[y, 0] = True
            q.append((y, 0))
        if is_dark[y, W - 1] and not bg[y, W - 1]:
            bg[y, W - 1] = True
            q.append((y, W - 1))

    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < H and 0 <= nx < W and not bg[ny, nx] and is_dark[ny, nx]:
                bg[ny, nx] = True
                q.append((ny, nx))

    fg = ~bg

    # 2. Keep largest connected foreground component (drops dashed lines / stray swatches)
    if keep_largest and fg.any():
        vis = np.zeros((H, W), dtype=bool)
        best_comp = []
        for y in range(H):
            for x in range(W):
                if fg[y, x] and not vis[y, x]:
                    comp = []
                    cq = deque([(y, x)])
                    vis[y, x] = True
                    while cq:
                        py, px = cq.popleft()
                        comp.append((py, px))
                        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            ny, nx = py + dy, px + dx
                            if 0 <= ny < H and 0 <= nx < W and fg[ny, nx] and not vis[ny, nx]:
                                vis[ny, nx] = True
                                cq.append((ny, nx))
                    if len(comp) > len(best_comp):
                        best_comp = comp
        fg_clean = np.zeros((H, W), dtype=bool)
        if best_comp:
            ys, xs = zip(*best_comp)
            fg_clean[np.array(ys), np.array(xs)] = True
        fg = fg_clean

    # Tighten crop to exact foreground bounding box with 2px margin!
    ys, xs = np.where(fg)
    if len(xs) == 0:
        return work, fg, fg
    y0, y1 = max(0, int(ys.min())), min(H, int(ys.max()) + 1)
    x0, x1 = max(0, int(xs.min())), min(W, int(xs.max()) + 1)
    crop_rgb = rgb_crop[y0:y1, x0:x1].copy()
    crop_fg = fg[y0:y1, x0:x1].copy()
    fg_core = wrap_mod.erode_mask(crop_fg, iters=bleed_erode)
    if not fg_core.any():
        fg_core = crop_fg
    rgb_bleed = wrap_mod.inpaint_nearest(crop_rgb, fg_core, max_iters=40)
    return rgb_bleed, fg_core, crop_fg


def load_atlas_sprites(path):
    """Load the user's 1024x1024 stylized atlas and extract every clean halo-free sprite."""
    im = bpy.data.images.load(path, check_existing=True)
    W, H = im.size[0], im.size[1]
    # Top-down array: row 0 = top of image, row H-1 = bottom of image
    rgb_top = np.array(im.pixels[:], dtype=np.float32).reshape(H, W, 4)[::-1, :, :3].copy()
    bpy.data.images.remove(im)

    def crop(x0, y0, x1, y1, bg_thresh=0.048, zero_rects=None, keep_largest=True, bleed_erode=1):
        sub = rgb_top[y0:y1, x0:x1].copy()
        rgb_b, fg_c, fg_r = exterior_bg_flood_mask(
            sub, bg_thresh=bg_thresh, keep_largest=keep_largest, zero_rects=zero_rects, bleed_erode=bleed_erode
        )
        return {"rgb": rgb_b, "fg_core": fg_c, "fg": fg_r, "H": rgb_b.shape[0], "W": rgb_b.shape[1]}

    sprites = {
        # Top row: Head & Hair + Hands
        "head_front":   crop(32, 32, 194, 236, bg_thresh=0.048, bleed_erode=3),
        "head_side_L":  crop(190, 32, 354, 236, bg_thresh=0.048, bleed_erode=3),
        "head_side_R":  crop(360, 36, 510, 238, bg_thresh=0.048, bleed_erode=3),
        "hand_L":       crop(712, 40, 854, 226, bg_thresh=0.055, zero_rects=[(100, 0, 142, 35)]),
        "hand_R":       crop(852, 40, 992, 226, bg_thresh=0.055, zero_rects=[(0, 0, 40, 35)]),

        # Middle row: Funnel Jacket (Front, Back, Left & Right Vertical Sleeves)
        # Note: jacket_front starts at x=398 to cleanly clip off the left attached sleeve stub,
        # and zeroes top-left/top-right color swatch squares!
        "jacket_front": crop(
            398, 222, 646, 540, bg_thresh=0.032,
            zero_rects=[(0, 0, 42, 36), (184, 0, 248, 38)],
        ),
        "jacket_back":  crop(646, 226, 892, 540, bg_thresh=0.032),
        "sleeve_L":     crop(20, 260, 136, 532, bg_thresh=0.032),
        "sleeve_R":     crop(886, 260, 1002, 532, bg_thresh=0.032),

        # Bottom row: Pango Pants (Baggy + Stylized + Standalone Cargo Pocket) & NB 990v5 Sneakers
        "pocket_cargo":   crop(18, 568, 114, 688, bg_thresh=0.045),
        "pants_stylized": crop(104, 548, 376, 1004, bg_thresh=0.042),
        "pants_baggy":    crop(384, 550, 648, 922, bg_thresh=0.042),
        "shoe_top":       crop(676, 742, 770, 976, bg_thresh=0.048),
        "shoe_side":      crop(776, 748, 1006, 874, bg_thresh=0.048),
    }

    for k, s in sprites.items():
        cov = 100.0 * s["fg"].mean()
        print(f"[AtlasSprite] {k:15s}: {s['W']:3d}x{s['H']:3d}  fg={cov:5.1f}%")
    return sprites


def save_sprite_debug_sheet(sprites, out_path):
    """Save a 4x3 debug montage of extracted sprites (with red fg outlines) for instant visual QA."""
    keys = [
        "head_front", "head_side_L", "hand_L", "hand_R",
        "jacket_front", "jacket_back", "sleeve_L", "sleeve_R",
        "pants_baggy", "pants_stylized", "pocket_cargo", "shoe_side",
    ]
    cell = 256
    rows, cols = 3, 4
    canvas = np.full((rows * cell, cols * cell, 3), 0.14, dtype=np.float32)
    for idx, k in enumerate(keys):
        r, c = idx // cols, idx % cols
        sp = sprites[k]
        H, W = sp["H"], sp["W"]
        # Fit into cell-16 preserving aspect
        sc = min((cell - 16) / max(1, W), (cell - 16) / max(1, H))
        nw, nh = max(1, int(round(W * sc))), max(1, int(round(H * sc)))
        ys = np.clip((np.arange(nh) / sc).astype(np.int32), 0, H - 1)
        xs = np.clip((np.arange(nw) / sc).astype(np.int32), 0, W - 1)
        vis = sp["rgb"][np.ix_(ys, xs)].copy()
        fgs = sp["fg"][np.ix_(ys, xs)]
        vis[~fgs] = np.array([0.08, 0.12, 0.16], dtype=np.float32)
        ox = c * cell + (cell - nw) // 2
        oy = r * cell + (cell - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = vis

    # Flip top-down -> bottom-up for Blender image saving
    rgba = np.ones((rows * cell, cols * cell, 4), dtype=np.float32)
    rgba[:, :, :3] = canvas[::-1, :, :]
    im = bpy.data.images.new("AtlasDebug", width=cols * cell, height=rows * cell, alpha=False)
    im.colorspace_settings.name = "sRGB"
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = out_path
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)
    print(f"[Debug] Saved extracted sprite sheet: {out_path}")


def sample_sprite(sp, ux, vy):
    """
    Sample a top-down sprite at normalized coordinates ux ∈ [0,1] (left->right)
    and vy ∈ [0,1] (top->bottom). Returns (rgb_Nx3, inside_fg_N).
    """
    H, W = sp["H"], sp["W"]
    px = np.clip(ux, 0.0, 1.0) * (W - 1.0)
    py = np.clip(vy, 0.0, 1.0) * (H - 1.0)
    rgb = wrap_mod.sample_bilinear(sp["rgb"], px, py)
    ix = np.clip(np.round(px).astype(np.int32), 0, W - 1)
    iy = np.clip(np.round(py).astype(np.int32), 0, H - 1)
    in_fg = sp["fg"][iy, ix] & (ux >= -0.02) & (ux <= 1.02) & (vy >= -0.02) & (vy <= 1.02)
    return rgb, in_fg


def row_fg_spans(fg_mask, split_mid=False):
    """
    Precompute per-row horizontal [x0, x1] foreground spans (in normalized [0..1])
    for silhouette-fitted horizontal projection!
    If `split_mid=True`, computes separate Left-leg and Right-leg spans below crotch.
    """
    H, W = fg_mask.shape
    full_x0 = np.zeros(H, dtype=np.float32)
    full_x1 = np.ones(H, dtype=np.float32)
    left_x0 = np.zeros(H, dtype=np.float32)
    left_x1 = np.full(H, 0.48, dtype=np.float32)
    right_x0 = np.full(H, 0.52, dtype=np.float32)
    right_x1 = np.ones(H, dtype=np.float32)
    mid = W // 2

    last_f = (0.05, 0.95)
    last_l = (0.05, 0.46)
    last_r = (0.54, 0.95)
    for y in range(H):
        xs = np.where(fg_mask[y])[0]
        if len(xs) >= 4:
            last_f = (float(xs.min()) / (W - 1), float(xs.max()) / (W - 1))
        full_x0[y], full_x1[y] = last_f

        if split_mid:
            xls = xs[xs < mid]
            xrs = xs[xs >= mid]
            if len(xls) >= 4:
                last_l = (float(xls.min()) / (W - 1), float(xls.max()) / (W - 1))
            if len(xrs) >= 4:
                last_r = (float(xrs.min()) / (W - 1), float(xrs.max()) / (W - 1))
            left_x0[y], left_x1[y] = last_l
            right_x0[y], right_x1[y] = last_r

    return full_x0, full_x1, left_x0, left_x1, right_x0, right_x1


def _smoothstep(edge0, edge1, x):
    denom = np.asarray(edge1, dtype=np.float32) - np.asarray(edge0, dtype=np.float32)
    denom = np.where(np.abs(denom) < 1e-6, np.where(denom < 0.0, -1e-6, 1e-6), denom)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _upscale_and_sharpen_sprite(sp, scale=2, amount=0.52):
    """
    2x Catmull-Rom / bicubic-like smooth upscale + edge-preserving unsharp mask on small portrait
    sprites (`141x194`) so irises, eyelashes, eyebrows, lips, and hair strokes bake razor-crisp!
    """
    rgb = sp["rgb"]
    fg = sp["fg"]
    H, W, _ = rgb.shape
    nH, nW = H * scale, W * scale

    # Separable cubic interpolation (Catmull-Rom a=-0.5) in pure NumPy
    def _cubic_1d(arr, new_len, axis):
        old_len = arr.shape[axis]
        coords = np.linspace(0.0, old_len - 1.0, new_len, dtype=np.float32)
        i0 = np.floor(coords).astype(np.int32)
        t = coords - i0
        t2, t3 = t * t, t * t * t
        w_m1 = -0.5 * t3 + t2 - 0.5 * t
        w_0  =  1.5 * t3 - 2.5 * t2 + 1.0
        w_p1 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
        w_p2 =  0.5 * t3 - 0.5 * t2

        def _take(idx):
            c = np.clip(idx, 0, old_len - 1)
            return np.take(arr, c, axis=axis)

        sh = [1] * arr.ndim
        sh[axis] = new_len
        out = (
            _take(i0 - 1) * w_m1.reshape(sh)
            + _take(i0)     * w_0.reshape(sh)
            + _take(i0 + 1) * w_p1.reshape(sh)
            + _take(i0 + 2) * w_p2.reshape(sh)
        )
        return np.clip(out, 0.0, 1.0)

    up = _cubic_1d(_cubic_1d(rgb, nH, axis=0), nW, axis=1)

    # Gentle edge-preserving unsharp mask (5-tap separable binomial blur)
    p = np.pad(up, ((2, 2), (2, 2), (0, 0)), mode="edge")
    blur_y = (p[:-4] + 4 * p[1:-3] + 6 * p[2:-2] + 4 * p[3:-1] + p[4:]) / 16.0
    blur = (blur_y[:, :-4] + 4 * blur_y[:, 1:-3] + 6 * blur_y[:, 2:-2] + 4 * blur_y[:, 3:-1] + blur_y[:, 4:]) / 16.0
    detail = up - blur
    # Softly dampen high-frequency micro-noise on smooth skin while keeping eyes/brows/lips/hair sharp
    mag = np.linalg.norm(detail, axis=2, keepdims=True)
    gate = _smoothstep(0.015, 0.055, mag)
    sharp = np.clip(up + detail * (amount * gate), 0.0, 1.0)

    # Upsample fg mask nearest
    yi = np.clip(np.round(np.linspace(0, H - 1, nH)).astype(np.int32), 0, H - 1)
    xi = np.clip(np.round(np.linspace(0, W - 1, nW)).astype(np.int32), 0, W - 1)
    fg_up = fg[np.ix_(yi, xi)]
    return {"rgb": sharp, "fg": fg_up, "fg_core": fg_up, "H": nH, "W": nW}


def _match_skin_tone(sp_side, sp_front):
    """
    Color-match cheek/skin pixels of `sp_side` to the exact mean & warmth of `sp_front` skin
    so Front-to-Side transition across the cheekbone & temple is 100% seamless!
    """
    rf, ff = sp_front["rgb"], sp_front["fg"]
    rs, fs = sp_side["rgb"].copy(), sp_side["fg"]

    def _skin_mask(rgb, fg):
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        return fg & (r > 0.42) & (g > 0.30) & ((r - b) > 0.06) & ((r - g) > 0.03)

    mf = _skin_mask(rf, ff)
    ms = _skin_mask(rs, fs)
    if mf.sum() < 50 or ms.sum() < 50:
        return sp_side

    mean_f = rf[mf].mean(axis=0)
    std_f = rf[mf].std(axis=0) + 1e-4
    mean_s = rs[ms].mean(axis=0)
    std_s = rs[ms].std(axis=0) + 1e-4

    # Soft skin weight (0 on black hair, 1 on warm skin) so dark hair isn't shifted!
    r, g, b = rs[:, :, 0], rs[:, :, 1], rs[:, :, 2]
    skin_w = _smoothstep(0.24, 0.45, r) * _smoothstep(0.02, 0.08, r - b)
    # Match mean + gentle 50% std match for identical luminous painterly warmth
    gain = np.clip(0.5 + 0.5 * (std_f / std_s), 0.85, 1.18)
    matched = np.clip((rs - mean_s[None, None, :]) * gain[None, None, :] + mean_f[None, None, :], 0.0, 1.0)
    rs_out = rs * (1.0 - skin_w[:, :, None]) + matched * skin_w[:, :, None]
    return dict(sp_side, rgb=rs_out)


def bake_head_hands(obj, sprites, out_path, orig_skin_tex=None, res=1024):
    """
    High-precision stylized Head/Hair & Hands baker:
      - 2x bicubic upscaled + edge-preserving sharpened portrait sprites (crisp eyes, brows, lips!)
      - Skin-tone matched Front + Side profiles (zero two-tone seam!)
      - Piecewise 3D landmark warp locking eyes, nose tip/nostrils, lips & chin to exact 3D sculpt!
      - Smooth azimuth cubic blend (zero vertical cheek cut, zero spiky bangs cut!)
      - Analytical 3D funnel-collar crease curve with silky 6mm feather (zero sawtooth jawline!)
    """
    t0 = time.time()
    pos_buf, nrm_buf, occ_buf = wrap_mod.rasterize_part_uv_buffers(obj, res=res)
    ys, xs = np.where(occ_buf)
    P = pos_buf[ys, xs]
    N = nrm_buf[ys, xs]
    px, py, pz = P[:, 0], P[:, 1], P[:, 2]
    nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]

    # Original photo-wrap skin texture ONLY used for clean sleeve wrist cuffs (NOT jagged collar!)
    orig_rgb = None
    if orig_skin_tex and os.path.exists(orig_skin_tex):
        im_o = bpy.data.images.load(orig_skin_tex, check_existing=False)
        oW, oH = im_o.size[0], im_o.size[1]
        arr_o = np.array(im_o.pixels[:], dtype=np.float32).reshape(oH, oW, 4)[:, :, :3]
        bpy.data.images.remove(im_o)
        oy = np.clip((ys * (oH - 1) / max(1, res - 1)).astype(np.int32), 0, oH - 1)
        ox = np.clip((xs * (oW - 1) / max(1, res - 1)).astype(np.int32), 0, oW - 1)
        orig_rgb = arr_o[oy, ox]

    # Pre-upscale & color-match head sprites once!
    sp_front = _upscale_and_sharpen_sprite(sprites["head_front"], scale=2, amount=0.55)
    sp_side_matched = _match_skin_tone(sprites["head_side_L"], sprites["head_front"])
    sp_side = _upscale_and_sharpen_sprite(sp_side_matched, scale=2, amount=0.45)

    M = len(xs)
    col = np.zeros((M, 3), dtype=np.float32)
    hit = np.zeros(M, dtype=bool)

    # ---- A. HEAD & HAIR (z >= 1.35) ----
    is_head = pz >= 1.35
    if is_head.any():
        h_idx = np.where(is_head)[0]
        hx, hy, hz = px[h_idx], py[h_idx], pz[h_idx]
        hnx, hny, hnz = nx[h_idx], ny[h_idx], nz[h_idx]

        # Measure exact 3D nose tip & head bounds strictly above collar (z >= 1.615)
        pure_h = hz >= 1.615
        z_crown = float(hz.max())
        nose_band = (hz >= 1.585) & (hz <= 1.645) & (np.abs(hx) < 0.04)
        if nose_band.any():
            nb_i = np.argmin(hy[nose_band])
            x_nose = float(hx[nose_band][nb_i])
            y_nose = float(hy[nose_band][nb_i])
            z_nose = float(hz[nose_band][nb_i])
        else:
            x_nose, y_nose, z_nose = -0.0056, -0.1240, 1.6095

        y_back = float(np.percentile(hy[pure_h], 99.4))
        y_center = 0.008  # exact skull vertical axis

        # 1. Exact piecewise-linear 3D-to-sprite vertical landmark warp!
        #    Preserves Praja's exact natural almond eye height & locks eyes, nose tip/nostrils,
        #    lips & chin dead-on to the 3D sculpt!
        z_keys = np.array([1.495, 1.544, 1.576, z_nose - 0.005, 1.648, 1.693, z_crown], dtype=np.float32)
        vy_keys = np.array([0.990, 0.845, 0.720, 0.595,          0.450, 0.300, 0.000], dtype=np.float32)
        vy_head = np.interp(hz, z_keys, vy_keys).astype(np.float32)

        # 2. Front face projection locked strictly onto 3D nose midline (x_nose);
        #    0.222m span keeps cheekbones inside [0.16..0.84] so head_front's outer ears NEVER ghost onto mid-cheek!
        ux_front = np.clip(0.5 + ((hx - x_nose) / 0.222), 0.0, 1.0)
        c_front, _ = sample_sprite(sp_front, ux_front, vy_head)

        # 3. Symmetrical Side profile projection (skin-matched head_side_L on BOTH -X and +X sides!)
        #    Maps y_back -> ux=0.02 (back of hair), y_nose -> ux=0.98 (nose tip), ears land dead-on ux~0.40!
        ux_side = np.clip(0.02 + 0.96 * (y_back - hy) / max(1e-4, y_back - y_nose), 0.0, 1.0)
        c_side, _ = sample_sprite(sp_side, ux_side, vy_head)

        # 4. Back of head (+Y): lush stylized dark painterly hair sampled seamlessly from sp_side back-hair!
        dx_h = hx - x_nose
        dy_fwd = -(hy - y_center)  # +dy_fwd is dead-front (-Y), -dy_fwd is dead-back (+Y)
        az_rad = np.arctan2(dx_h, dy_fwd)
        az_deg = np.degrees(np.abs(az_rad))  # 0°=front nose, 90°=ears, 180°=back center

        back_sin = np.sin(np.arctan2(dx_h, np.maximum(1e-4, -dy_fwd)))
        ux_back = 0.20 + 0.12 * back_sin
        vy_back = np.clip(0.06 + 0.50 * ((z_crown - hz) / max(1e-4, z_crown - 1.54)), 0.05, 0.58)
        c_back_hair, _ = sample_sprite(sp_side, ux_back, vy_back)
        nape_w = _smoothstep(1.592, 1.562, hz)[:, None]
        c_nape_skin = np.array([0.66, 0.49, 0.41], dtype=np.float32)
        c_back = c_back_hair * (1.0 - nape_w) + c_nape_skin * nape_w

        # 5. SILKY SMOOTH AZIMUTH BLENDING (ZERO ghost ear on mid-cheek, ZERO cheek seam!)
        #    - 0°..32°  : 100% crisp Front face (eyes, brows, bangs, nose, lips, front cheeks)
        #    - 32°..58° : cubic smoothstep Front -> color-matched Side (finishes BEFORE head_front's ears!)
        #    - 58°..118°: 100% Side profile (clean cheek, sideburns, ears, side hair)
        #    - 118°..148°: cubic smoothstep Side -> lush Back hair
        w_f_to_s = _smoothstep(32.0, 58.0, az_deg)
        w_s_to_b = _smoothstep(118.0, 148.0, az_deg)

        c_fs = c_front * (1.0 - w_f_to_s[:, None]) + c_side * w_f_to_s[:, None]
        head_col = c_fs * (1.0 - w_s_to_b[:, None]) + c_back * w_s_to_b[:, None]

        # ---- 6. SILKY ANALYTICAL 3D FUNNEL COLLAR BOUNDARY (ZERO sawtooth jawline!) ----
        r_neck = np.hypot(dx_h, hy - y_center)
        z_rim = np.interp(
            az_deg,
            [0.0, 35.0, 65.0, 90.0, 125.0, 180.0],
            [1.536, 1.564, 1.582, 1.594, 1.608, 1.612],
        )
        r_rim = np.interp(
            az_deg,
            [0.0, 35.0, 65.0, 90.0, 125.0, 180.0],
            [0.095, 0.100, 0.096, 0.100, 0.100, 0.100],
        )
        # Smooth collar factor: 1.0 when below collar rim AND flared outward (or deep inside collar)
        w_below = _smoothstep(z_rim + 0.004, z_rim - 0.005, hz)
        w_flare = np.maximum(
            _smoothstep(r_rim - 0.005, r_rim + 0.005, r_neck),
            _smoothstep(z_rim - 0.010, z_rim - 0.020, hz),
        )
        w_collar = w_below * w_flare

        # Subtle natural jaw ambient shadow in the 10mm right above collar rim (gives crisp jaw pop!)
        jaw_ao = 1.0 - 0.12 * _smoothstep(z_rim + 0.016, z_rim - 0.002, hz) * (1.0 - w_collar)
        head_col = head_col * jaw_ao[:, None]

        # Sample matching stylized charcoal-black collar fabric from jacket_front / jacket_back!
        vy_col = np.clip(0.03 + 0.13 * (1.60 - hz) / 0.08, 0.03, 0.17)
        ux_cf = np.clip(0.5 + (hx / 0.28), 0.28, 0.72)
        c_cf, _ = sample_sprite(sprites["jacket_front"], ux_cf, vy_col)
        c_cb, _ = sample_sprite(sprites["jacket_back"], ux_cf, vy_col)
        wf_c = np.clip(0.5 - hny * 2.0, 0.0, 1.0)[:, None]
        c_collar = c_cf * wf_c + c_cb * (1.0 - wf_c)

        head_col = head_col * (1.0 - w_collar[:, None]) + c_collar * w_collar[:, None]
        col[h_idx] = head_col
        hit[h_idx] = True

    # ---- B. HANDS (z < 1.35) + BLACK SLEEVE WRIST CUFFS ----
    for side_sign, sp_key, sl_key in ((-1.0, "hand_L", "sleeve_L"), (1.0, "hand_R", "sleeve_R")):
        m_hand = (pz < 1.35) & ((px * side_sign) > 0.0)
        if not m_hand.any():
            continue
        hi = np.where(m_hand)[0]
        hp = P[hi]
        sp_h = sprites[sp_key]
        fg_inner = wrap_mod.erode_mask(sp_h["fg_core"], iters=2)
        if fg_inner.any():
            h_rgb_clean = wrap_mod.inpaint_nearest(sp_h["rgb"], fg_inner, max_iters=32)
        else:
            h_rgb_clean = sp_h["rgb"]
        sp_h_clean = dict(sp_h, rgb=h_rgb_clean)

        wrist = np.array([side_sign * 0.455, float(np.median(hp[:, 1])), 0.990], dtype=np.float32)
        tip_dir = np.array([side_sign * 0.65, 0.0, -0.76], dtype=np.float32)
        tip_dir /= np.linalg.norm(tip_dir)
        d_len = (hp - wrist) @ tip_dir
        l0, l1 = float(np.percentile(d_len, 2.0)), float(np.percentile(d_len, 99.0))
        t_len = np.clip((d_len - l0) / max(1e-4, l1 - l0), 0.0, 1.0)
        y0, y1 = float(np.percentile(hp[:, 1], 2.0)), float(np.percentile(hp[:, 1], 98.0))
        t_wid = np.clip((hp[:, 1] - y0) / max(1e-4, y1 - y0), 0.0, 1.0)

        if side_sign < 0.0:
            ux_h = 0.80 - 0.60 * t_wid
        else:
            ux_h = 0.20 + 0.60 * t_wid
        vy_h = 0.94 - 0.84 * t_len
        c_h, _ = sample_sprite(sp_h_clean, ux_h, vy_h)

        if orig_rgb is not None:
            o_ha = orig_rgb[hi]
            o_lum = 0.299 * o_ha[:, 0] + 0.587 * o_ha[:, 1] + 0.114 * o_ha[:, 2]
            is_cuff = (np.abs(hp[:, 0]) < 0.488) & (o_lum < 0.27) & ((o_ha[:, 0] - o_ha[:, 2]) < 0.075)
            if is_cuff.any():
                c_cuff, _ = sample_sprite(sprites[sl_key], np.full(is_cuff.sum(), 0.5, dtype=np.float32), np.full(is_cuff.sum(), 0.94, dtype=np.float32))
                c_h[is_cuff] = c_cuff

        col[hi] = c_h
        hit[hi] = True

    _finalize_and_save_uv_texture(col, hit, ys, xs, occ_buf, out_path, res, "skin", t0)


def bake_top_jacket(obj, sprites, out_path, res=1024):
    """Bake stylized Funnel Hardshell Jacket (Front Torso + Back Torso + L/R Sleeves) onto Mat_Top."""
    t0 = time.time()
    pos_buf, nrm_buf, occ_buf = wrap_mod.rasterize_part_uv_buffers(obj, res=res)
    ys, xs = np.where(occ_buf)
    P = pos_buf[ys, xs]
    N = nrm_buf[ys, xs]
    px, py, pz = P[:, 0], P[:, 1], P[:, 2]
    nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]

    M = len(xs)
    col = np.zeros((M, 3), dtype=np.float32)
    hit = np.zeros(M, dtype=bool)

    # Precompute row spans for silhouette-fitted Front & Back torso!
    jf = sprites["jacket_front"]
    jb = sprites["jacket_back"]
    jf_x0, jf_x1, _, _, _, _ = row_fg_spans(jf["fg"], split_mid=False)
    jb_x0, jb_x1, _, _, _, _ = row_fg_spans(jb["fg"], split_mid=False)

    # Measure torso bounds (|x| < 0.24)
    t_mask = np.abs(px) < 0.245
    z_top = float(np.percentile(pz[t_mask], 99.6))
    z_bot = float(np.percentile(pz[t_mask], 0.5))
    x_torso_max = 0.240

    # --- 1. Torso Front & Back ---
    vy_t = np.clip((z_top - pz) / max(1e-4, z_top - z_bot), 0.0, 0.999)
    # Row-fitted horizontal mapping inside torso silhouette so funnel collar, zipper, pockets & hem land dead-on!
    t_norm_f = np.clip(0.5 + px / (2.0 * x_torso_max), 0.0, 1.0)
    rf_row = np.clip((vy_t * (jf["H"] - 1)).astype(np.int32), 0, jf["H"] - 1)
    ux_jf = jf_x0[rf_row] + t_norm_f * (jf_x1[rf_row] - jf_x0[rf_row])
    c_jf, _ = sample_sprite(jf, ux_jf, vy_t)

    # Back jacket: viewer looking from +Y sees +X on left, -X on right -> flip x!
    t_norm_b = np.clip(0.5 - px / (2.0 * x_torso_max), 0.0, 1.0)
    rb_row = np.clip((vy_t * (jb["H"] - 1)).astype(np.int32), 0, jb["H"] - 1)
    ux_jb = jb_x0[rb_row] + t_norm_b * (jb_x1[rb_row] - jb_x0[rb_row])
    c_jb, _ = sample_sprite(jb, ux_jb, vy_t)

    w_f = np.clip(0.5 - ny * 2.2, 0.0, 1.0)
    c_torso = c_jf * w_f[:, None] + c_jb * (1.0 - w_f[:, None])

    # --- 2. Left & Right Vertical Sleeves ---
    sl_L = sprites["sleeve_L"]
    sl_R = sprites["sleeve_R"]
    sL_x0, sL_x1, _, _, _, _ = row_fg_spans(sl_L["fg"], split_mid=False)
    sR_x0, sR_x1, _, _, _, _ = row_fg_spans(sl_R["fg"], split_mid=False)

    c_sleeve = np.zeros((M, 3), dtype=np.float32)
    for side_sign, sp_sl, sx0, sx1 in ((-1.0, sl_L, sL_x0, sL_x1), (1.0, sl_R, sR_x0, sR_x1)):
        m_s = (px * side_sign) >= 0.16
        if not m_s.any():
            continue
        si = np.where(m_s)[0]
        sp_p = P[si]
        sp_n = N[si]
        # Arm axis: shoulder (±0.20, 0.035, 1.36) -> cuff (±0.47, 0.042, 0.96)
        sh = np.array([side_sign * 0.195, 0.035, 1.375], dtype=np.float32)
        cf = np.array([side_sign * 0.470, 0.042, 0.955], dtype=np.float32)
        ax = cf - sh
        ax_len = float(np.linalg.norm(ax))
        ax_u = ax / ax_len

        rel = sp_p - sh
        t_arm = np.clip((rel @ ax_u) / ax_len, 0.0, 0.995)

        # Circumferential angle around sleeve: 0.5 at outer top of arm, 0.0/1.0 underarm!
        # Radial vector perpendicular to arm axis
        rad = rel - ((rel @ ax_u)[:, None] * ax_u[None, :])
        # Build front (-Y) and outer-up orthogonal basis
        front_b = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        up_b = np.cross(ax_u, front_b)
        if up_b[2] < 0:
            up_b = -up_b
        up_b /= max(1e-5, np.linalg.norm(up_b))

        rf = rad @ front_b
        ru = rad @ up_b
        ang = np.arctan2(rf, ru)  # 0 at outer top, ±pi at underarm
        t_circ = np.clip(0.5 + (ang / math.pi) * 0.48, 0.02, 0.98)

        row_i = np.clip((t_arm * (sp_sl["H"] - 1)).astype(np.int32), 0, sp_sl["H"] - 1)
        ux_sl = sx0[row_i] + t_circ * (sx1[row_i] - sx0[row_i])
        c_s, _ = sample_sprite(sp_sl, ux_sl, t_arm)
        c_sleeve[si] = c_s

    # Smooth shoulder blend between torso & sleeves across |x| ∈ [0.205 .. 0.255] (lowered near armpit)
    arm_cut = np.where(pz < 1.28, 0.240, 0.215)
    t_sl = np.clip((np.abs(px) - (arm_cut - 0.025)) / 0.050, 0.0, 1.0)
    col = c_torso * (1.0 - t_sl[:, None]) + c_sleeve * t_sl[:, None]
    hit[:] = True

    _finalize_and_save_uv_texture(col, hit, ys, xs, occ_buf, out_path, res, "top", t0)


def bake_bottom_pants(obj, sprites, out_path, res=1024):
    """
    Bake stylized Baggy Olive Pango Cargo Pants with per-row, per-leg silhouette-fitted mapping
    (ZERO black crotch-gap bleed!) + crisp outer-thigh Cargo Pocket side projection!
    """
    t0 = time.time()
    pos_buf, nrm_buf, occ_buf = wrap_mod.rasterize_part_uv_buffers(obj, res=res)
    ys, xs = np.where(occ_buf)
    P = pos_buf[ys, xs]
    N = nrm_buf[ys, xs]
    px, py, pz = P[:, 0], P[:, 1], P[:, 2]
    nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]

    M = len(xs)
    sp_p = sprites["pants_baggy"]
    sp_pk = sprites["pocket_cargo"]
    H_p = sp_p["H"]
    f_x0, f_x1, l_x0, l_x1, r_x0, r_x1 = row_fg_spans(sp_p["fg"], split_mid=True)

    # Measure 3D pants vertical span & per-slice horizontal bounds
    z_top = float(np.percentile(pz, 99.6))
    z_bot = float(np.percentile(pz, 0.4))
    z_crotch = 0.655

    # Precompute 3D per-height-bin [x0, x1] spans for waist and each leg!
    NB = 64
    b_full = np.zeros((NB, 2), dtype=np.float32)
    b_rleg = np.zeros((NB, 2), dtype=np.float32)  # 3D Right leg (x < 0)
    b_lleg = np.zeros((NB, 2), dtype=np.float32)  # 3D Left leg  (x >= 0)
    z_edges = np.linspace(z_bot, z_top, NB + 1)
    for b in range(NB):
        m = (pz >= z_edges[b]) & (pz <= z_edges[b + 1])
        if m.sum() >= 10:
            xs_b = px[m]
            b_full[b] = [np.percentile(xs_b, 1.5), np.percentile(xs_b, 98.5)]
            mr = xs_b < 0.0
            ml = xs_b >= 0.0
            b_rleg[b] = [np.percentile(xs_b[mr], 1.5), np.percentile(xs_b[mr], 98.5)] if mr.sum() >= 5 else [-0.25, -0.01]
            b_lleg[b] = [np.percentile(xs_b[ml], 1.5), np.percentile(xs_b[ml], 98.5)] if ml.sum() >= 5 else [0.01, 0.25]
        else:
            b_full[b] = [-0.24, 0.24]
            b_rleg[b] = [-0.25, -0.01]
            b_lleg[b] = [0.01, 0.25]

    vy = np.clip((z_top - pz) / max(1e-4, z_top - z_bot), 0.0, 0.998)
    row_i = np.clip((vy * (H_p - 1)).astype(np.int32), 0, H_p - 1)
    bi = np.clip(((pz - z_bot) / max(1e-4, z_top - z_bot) * (NB - 1)).astype(np.int32), 0, NB - 1)

    # Full-width normalized u (above crotch) & per-leg normalized u (below crotch)
    u_full = np.clip((px - b_full[bi, 0]) / np.maximum(1e-4, b_full[bi, 1] - b_full[bi, 0]), 0.01, 0.99)
    ux_full = f_x0[row_i] + u_full * (f_x1[row_i] - f_x0[row_i])

    u_rl = np.clip((px - b_rleg[bi, 0]) / np.maximum(1e-4, b_rleg[bi, 1] - b_rleg[bi, 0]), 0.02, 0.98)
    ux_rl = l_x0[row_i] + u_rl * (l_x1[row_i] - l_x0[row_i])

    u_ll = np.clip((px - b_lleg[bi, 0]) / np.maximum(1e-4, b_lleg[bi, 1] - b_lleg[bi, 0]), 0.02, 0.98)
    ux_ll = r_x0[row_i] + u_ll * (r_x1[row_i] - r_x0[row_i])

    ux_legs = np.where(px < 0.0, ux_rl, ux_ll)
    leg_w = np.clip((z_crotch + 0.03 - pz) / 0.06, 0.0, 1.0)
    ux_p = ux_full * (1.0 - leg_w) + ux_legs * leg_w

    # On back of pants (+Y), gently mirror horizontal x inside upper pelvis so fly seam doesn't show on back!
    is_back_pelvis = (ny > 0.25) & (pz > z_crotch - 0.02)
    # Sample smooth olive hip region (slightly shifted off-center from fly) for back waist center
    ux_back = np.where(
        is_back_pelvis & (np.abs(px) < 0.06),
        np.where(px < 0.0, ux_p - 0.09, ux_p + 0.09),
        ux_p,
    )
    c_main, _ = sample_sprite(sp_p, ux_back, vy)

    # Outer thigh Cargo Pockets (±X side faces at z ∈ [0.45, 0.68], y ∈ [-0.11, +0.11])
    pk_z0, pk_z1 = 0.455, 0.685
    pk_y0, pk_y1 = -0.105, 0.105
    in_pk_zone = (np.abs(px) > 0.16) & (pz >= pk_z0) & (pz <= pk_z1) & (py >= pk_y0) & (py <= pk_y1) & ((px * nx) > 0.0)
    if in_pk_zone.any():
        pi = np.where(in_pk_zone)[0]
        ux_pk = np.clip((py[pi] - pk_y0) / (pk_y1 - pk_y0), 0.0, 1.0)
        vy_pk = np.clip((pk_z1 - pz[pi]) / (pk_z1 - pk_z0), 0.0, 1.0)
        c_pk, fg_pk = sample_sprite(sp_pk, ux_pk, vy_pk)
        # Soft feather on outer pocket rectangle + strong side-normal gate
        fx = np.minimum(ux_pk, 1.0 - ux_pk) / 0.12
        fy = np.minimum(vy_pk, 1.0 - vy_pk) / 0.12
        side_g = np.clip((np.abs(nx[pi]) - 0.45) / 0.35, 0.0, 1.0)
        w_pk = np.clip(np.minimum(fx, fy), 0.0, 1.0) * side_g * fg_pk.astype(np.float32)
        c_main[pi] = c_main[pi] * (1.0 - w_pk[:, None]) + c_pk * w_pk[:, None]

    hit = np.ones(M, dtype=bool)
    _finalize_and_save_uv_texture(c_main, hit, ys, xs, occ_buf, out_path, res, "bottom", t0)


def bake_shoes(obj, sprites, out_path, res=1024):
    """
    Bake stylized Grey NB 990v5 Sneakers onto Mat_Shoes:
      - Sides (|nx|): `shoe_side` (crisp "N" logo, grey suede, white ENCAP midsole, black outsole)
      - Top & Toebox (nz > 0.3 / front -ny): `shoe_top` (crisp white criss-cross laces + suede toe)
      - Sole (z < 0.018): clean dark charcoal rubber outsole matching the sneaker bottom
    """
    t0 = time.time()
    pos_buf, nrm_buf, occ_buf = wrap_mod.rasterize_part_uv_buffers(obj, res=res)
    ys, xs = np.where(occ_buf)
    P = pos_buf[ys, xs]
    N = nrm_buf[ys, xs]
    px, py, pz = P[:, 0], P[:, 1], P[:, 2]
    nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]

    M = len(xs)
    col = np.zeros((M, 3), dtype=np.float32)
    hit = np.ones(M, dtype=bool)

    sp_side = sprites["shoe_side"]
    sp_top = sprites["shoe_top"]

    for side_sign in (-1.0, 1.0):
        m_sh = (px * side_sign) >= 0.0 if side_sign > 0 else (px < 0.0)
        if not m_sh.any():
            continue
        si = np.where(m_sh)[0]
        sp_p = P[si]
        sp_n = N[si]
        sx, sy, sz = sp_p[:, 0], sp_p[:, 1], sp_p[:, 2]
        snx, sny, snz = sp_n[:, 0], sp_n[:, 1], sp_n[:, 2]

        y_toe = float(np.percentile(sy, 1.0))   # front-most (-Y)
        y_heel = float(np.percentile(sy, 99.0))  # back-most (+Y)
        z_bot = float(sz.min())
        z_top = float(np.percentile(sz, 99.2))
        x_lo = float(np.percentile(sx, 2.0))
        x_hi = float(np.percentile(sx, 98.0))

        # 1. Side profile: shoe_side has toe at ux=0.0, heel at ux=1.0, outsole at vy=0.98, collar at vy=0.05
        ux_s = np.clip((sy - y_toe) / max(1e-4, y_heel - y_toe), 0.0, 1.0)
        vy_s = np.clip((z_top - sz) / max(1e-4, z_top - z_bot), 0.0, 1.0)
        c_side, fg_side = sample_sprite(sp_side, ux_s, vy_s)

        # 2. Top-down view: shoe_top has heel at vy=0.0, toe at vy=1.0, shoe width across ux ∈ [0.05..0.95]
        ux_t = np.clip((sx - x_lo) / max(1e-4, x_hi - x_lo), 0.0, 1.0)
        vy_t = np.clip((y_heel - sy) / max(1e-4, y_heel - y_toe), 0.0, 1.0)
        c_top, fg_top = sample_sprite(sp_top, ux_t, vy_t)

        # Blend top laces/toebox vs side "N" logo cleanly by surface normal & height!
        # Lower midsole/outsole (z < 0.042) & rear heel collar (sy > y_heel - 0.05) stay on side profile!
        front_top_gate = np.clip((y_heel - 0.035 - sy) / 0.045, 0.0, 1.0)
        w_top = (
            np.clip((snz - 0.30) / 0.42, 0.0, 1.0)
            + np.clip((-sny - 0.55) / 0.35, 0.0, 1.0) * np.clip((sz - 0.032) / 0.03, 0.0, 1.0)
        )
        w_top = np.clip(w_top, 0.0, 1.0) * np.clip((sz - 0.030) / 0.025, 0.0, 1.0) * front_top_gate
        c_shoe = c_side * (1.0 - w_top[:, None]) + c_top * w_top[:, None]

        # Clean grey suede heel collar rim at back of ankle (eliminates bright white ankle rim under pants!)
        is_heel_rim = (sz > 0.088) & (sy > y_heel - 0.075)
        heel_grey = np.array([0.46, 0.48, 0.50], dtype=np.float32)
        c_shoe = np.where(is_heel_rim[:, None], c_shoe * 0.35 + heel_grey * 0.65, c_shoe)

        # Bottom rubber sole (nz < -0.45 or sz < 0.016)
        is_sole = (snz < -0.45) | (sz < 0.016)
        sole_col = np.array([0.19, 0.20, 0.21], dtype=np.float32)
        # Subtle lighter midfoot shank stripe on outsole
        mid_arch = (ux_s > 0.38) & (ux_s < 0.62) & (np.abs(ux_t - 0.5) < 0.28)
        sole_arr = np.where(mid_arch[:, None], np.array([0.42, 0.43, 0.45], dtype=np.float32), sole_col)
        c_shoe = np.where(is_sole[:, None], sole_arr, c_shoe)

        col[si] = c_shoe

    _finalize_and_save_uv_texture(col, hit, ys, xs, occ_buf, out_path, res, "shoes", t0)


def _finalize_and_save_uv_texture(col, hit, ys, xs, occ_buf, out_path, res, label, t0):
    """Assemble UV image, dilate crisp margins outward 16px (zero seam lines!), and save sRGB PNG."""
    tex_rgb = np.zeros((res, res, 3), dtype=np.float32)
    tex_valid = np.zeros((res, res), dtype=bool)
    tex_rgb[ys[hit], xs[hit]] = col[hit]
    tex_valid[ys[hit], xs[hit]] = True

    # Inpaint any tiny uncovered interior UV texels + dilate 16px UV seam bleed outward
    tex_filled = wrap_mod.inpaint_nearest(tex_rgb, tex_valid, max_iters=24)
    bleed_mask = wrap_mod.dilate_mask(occ_buf, iters=12)
    tex_final = np.where(bleed_mask[:, :, None], tex_filled, 0.0)
    tex_final = np.clip(tex_final, 0.0, 1.0)

    rgba = np.ones((res, res, 4), dtype=np.float32)
    rgba[:, :, :3] = tex_final
    im = bpy.data.images.new(f"Atlas_{label}", width=res, height=res, alpha=False)
    im.colorspace_settings.name = "sRGB"
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = out_path
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)
    kb = os.path.getsize(out_path) // 1024
    print(f"[AtlasBake:{label:6s}] Saved {out_path} ({kb} KB) in {time.time() - t0:.1f}s")


def apply_textures_and_verify(target, sprites):
    """Open target .blend, bake all 4 atlas textures, re-bind materials, and render 360° + 2x2 UV verify!"""
    print(f"\n==================== BAKING ATLAS -> {target['tag'].upper()} ====================")
    bpy.ops.wm.open_mainfile(filepath=target["blend"])

    arm_obj = None
    part_objs = {}
    name_to_key = {
        "Praja_HeadHands": "skin",
        "Praja_Top": "top",
        "Praja_Bottom": "bottom",
        "Praja_Shoes": "shoes",
    }
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            arm_obj = obj
        elif obj.type == "MESH" and obj.name in name_to_key:
            part_objs[name_to_key[obj.name]] = obj

    tex_paths = {
        k: os.path.join(OUT_TEX_DIR, f"{target['tex_prefix']}_{k}.png")
        for k in ("skin", "top", "bottom", "shoes")
    }

    bake_head_hands(part_objs["skin"], sprites, tex_paths["skin"], orig_skin_tex=target.get("orig_skin_tex"))
    bake_top_jacket(part_objs["top"], sprites, tex_paths["top"])
    bake_bottom_pants(part_objs["bottom"], sprites, tex_paths["bottom"])
    bake_shoes(part_objs["shoes"], sprites, tex_paths["shoes"])

    # Re-bind newly baked stylized textures to materials & export GLB + Blender file + verify renders!
    for key, obj in part_objs.items():
        mat = obj.data.materials[0]
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf and "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 0.0
        for node in nt.nodes:
            if node.type == "TEX_IMAGE":
                img = bpy.data.images.load(tex_paths[key], check_existing=False)
                img.colorspace_settings.name = "sRGB"
                img.pack()
                node.image = img

    # Export updated GLB (with compact embedded JPEG textures) & save .blend!
    bpy.ops.object.select_all(action="DESELECT")
    if arm_obj:
        arm_obj.select_set(True)
    for obj in part_objs.values():
        obj.select_set(True)
    if arm_obj:
        bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=target["out_glb"],
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
        export_skins=True,
        export_all_influences=False,
        export_image_format="JPEG",
        export_image_quality=92,
        export_yup=True,
    )
    print(f"[Export] Updated {target['out_glb']} ({os.path.getsize(target['out_glb']) // 1024} KB)")

    # Restore studio preview emission for .blend & Cycles 360° render
    for obj in part_objs.values():
        nt = obj.data.materials[0].node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf and "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 0.36

    bpy.ops.wm.save_as_mainfile(filepath=target["out_blend"])
    print(f"[Blend] Saved {target['out_blend']}")

    # 2x2 UV sheet verification
    wrap_mod.build_uv_contact_sheet(tex_paths, target["uv_verify"])

    # 360° 4-panel Cycles verification render
    build_mod.render_verify_hy3d2(arm_obj, list(part_objs.values()), target["render_verify"])


def main():
    sprites = load_atlas_sprites(ATLAS_SRC)
    save_sprite_debug_sheet(sprites, os.path.join(BRAIN_DIR, "praja_atlas_sprites_debug.png"))
    only_tag = os.environ.get("ATLAS_ONLY_TAG", "").strip().lower()
    for target in TARGETS:
        if only_tag and target["tag"] != only_tag:
            continue
        apply_textures_and_verify(target, sprites)


if __name__ == "__main__":
    main()
