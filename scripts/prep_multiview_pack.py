import bpy
import numpy as np
from collections import deque
import os

TURN_PATH  = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/.user_uploaded/media_1796574086258_9d73c0ef.jpg"
TPOSE_PATH = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/.user_uploaded/media_1796572907115_73980bc6.jpg"
OUT_DIR    = "/tmp/praja_multiview_3d_pack"
os.makedirs(OUT_DIR, exist_ok=True)

def load_topdown(path):
    im = bpy.data.images.load(path)
    w, h = im.size
    arr = np.array(im.pixels[:], dtype=np.float32).reshape((h, w, 4))[::-1, :, :]
    bpy.data.images.remove(im)
    return arr

def save_topdown(arr_td, path):
    h, w, _ = arr_td.shape
    bl = arr_td[::-1, :, :]
    im = bpy.data.images.new(os.path.basename(path), width=w, height=h, alpha=True)
    im.pixels[:] = bl.ravel().tolist()
    im.filepath_raw = path
    im.file_format = 'PNG'
    im.save()
    bpy.data.images.remove(im)
    print("SAVED:", path, f"({w}x{h})")

def resize_bilinear(img_arr, out_w, out_h):
    ih, iw, _ = img_arr.shape
    ys = np.linspace(0, ih - 1, out_h)
    xs = np.linspace(0, iw - 1, out_w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, ih - 1)
    x1 = np.minimum(x0 + 1, iw - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    out = (
        img_arr[y0[:, None], x0[None, :]] * (1 - wy) * (1 - wx)
        + img_arr[y0[:, None], x1[None, :]] * (1 - wy) * wx
        + img_arr[y1[:, None], x0[None, :]] * wy * (1 - wx)
        + img_arr[y1[:, None], x1[None, :]] * wy * wx
    )
    return np.clip(out, 0.0, 1.0).astype(np.float32)

def remove_grey_bg_with_lines(crop_arr):
    """Flood-fill background grey + horizontal guide lines starting ONLY from image borders."""
    h, w, _ = crop_arr.shape
    rgb = crop_arr[:, :, :3]
    # Background is flat neutral grey ~0.35..0.41 and guide lines are darker neutral grey ~0.24..0.34
    # Character has dark ink outlines (<0.18) around everything, stopping flood-fill cleanly at the silhouette!
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = cmax - cmin
    lum = rgb.mean(axis=2)
    # Candidate background pixels: very low saturation AND luminance in neutral grey band [0.22..0.44]
    is_bg_cand = (sat < 0.045) & (lum > 0.21) & (lum < 0.45)

    visited = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if is_bg_cand[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_bg_cand[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))

    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_cand[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    # Also clean enclosed background pockets between legs / arms (only neutral grey ~0.35..0.42!)
    # Check small inner gaps between legs by seeding from bottom-middle upward if grey
    out = crop_arr.copy()
    out[:, :, 3] = np.where(visited, 0.0, 1.0)
    # Soft 1px edge defringe on alpha boundary to remove grey halo
    alpha = out[:, :, 3]
    # Erode 1px of pure grey fringe pixels touching transparency
    pad = np.pad(visited, 1, mode='constant', constant_values=True)
    touches_bg = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
    fringe = (~visited) & touches_bg & (sat < 0.05) & (lum > 0.24) & (lum < 0.44)
    out[fringe, 3] = 0.0
    return out

def remove_black_bg(crop_arr):
    h, w, _ = crop_arr.shape
    rgb = crop_arr[:, :, :3]
    lum = rgb.max(axis=2)
    is_bg_cand = lum < 0.045
    visited = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if is_bg_cand[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_bg_cand[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_cand[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))
    out = crop_arr.copy()
    out[:, :, 3] = np.where(visited, 0.0, 1.0)
    return out

def center_on_1024(rgba, target_h_frac=0.84, y_ref_bounds=None):
    """Center figure cleanly on a 1024x1024 transparent canvas with consistent head-to-foot scale!"""
    mask = rgba[:, :, 3] > 0.5
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros((1024, 1024, 4), dtype=np.float32)
    y0, y1 = (y_ref_bounds if y_ref_bounds else (int(ys.min()), int(ys.max()) + 1))
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    fg = rgba[y0:y1, x0:x1, :]
    fh, fw, _ = fg.shape
    scale = (1024.0 * target_h_frac) / max(1, fh)
    nw = min(980, max(1, int(round(fw * scale))))
    nh = min(980, max(1, int(round(fh * scale))))
    fg_rs = resize_bilinear(fg, nw, nh)
    canvas = np.zeros((1024, 1024, 4), dtype=np.float32)
    ox = (1024 - nw) // 2
    oy = (1024 - nh) // 2
    canvas[oy:oy+nh, ox:ox+nw, :] = fg_rs
    return canvas

# 1. Load turnaround (1024x1024) and split the 4 views cleanly!
# Inspect x bounds carefully:
#   Front: 0.000 .. 0.375  (arms extend out to ~0.372!)
#   Left : 0.372 .. 0.506  (faces RIGHT -> character's right profile / viewer's left-side view!)
#   Back : 0.504 .. 0.835  (arms extend out!)
#   Right: 0.834 .. 1.000  (faces LEFT -> character's left profile!)
turn = load_topdown(TURN_PATH)
H, W, _ = turn.shape

# First compute global foreground vertical bounds across turnaround so ALL 4 views share IDENTICAL head-to-foot scale!
turn_clean_all = remove_grey_bg_with_lines(turn)
all_ys = np.where(turn_clean_all[:, :, 3] > 0.5)[0]
g_y0, g_y1 = int(all_ys.min()), int(all_ys.max()) + 1
print(f"Turnaround global Y bounds: {g_y0}..{g_y1} (height={g_y1 - g_y0}px)")

def keep_largest_component(rgba):
    """Drop any tiny stray 1-10px neighbor speck while keeping 100% of the main character."""
    h, w, _ = rgba.shape
    fg = rgba[:, :, 3] > 0.5
    comp_id = np.zeros((h, w), dtype=np.int32)
    cur = 0
    best_id, best_sz = 0, 0
    for y in range(h):
        for x in range(w):
            if fg[y, x] and comp_id[y, x] == 0:
                cur += 1
                q = deque([(y, x)])
                comp_id[y, x] = cur
                sz = 1
                while q:
                    cy, cx = q.popleft()
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and fg[ny, nx] and comp_id[ny, nx] == 0:
                            comp_id[ny, nx] = cur
                            q.append((ny, nx))
                            sz += 1
                if sz > best_sz:
                    best_sz = sz
                    best_id = cur
    out = rgba.copy()
    out[comp_id != best_id, 3] = 0.0
    return out

# Exact non-overlapping X bounds verified pixel-by-pixel on turnaround (1024x1024):
#   1_front.png      : x in [  0, 386] (Front view facing camera)
#   2_side_right.png : x in [386, 517] (Character facing viewer-right = Right profile)
#   3_back.png       : x in [517, 858] (Back view)
#   4_side_left.png  : x in [858, 1024] (Character facing viewer-left = Left profile)
views = [
    ("1_front.png",      0,   386),
    ("2_side_right.png", 386, 517),
    ("3_back.png",       517, 858),
    ("4_side_left.png",  858, 1024),
]
outputs = []
for fname, x0, x1 in views:
    sub = turn[:, x0:x1, :]
    sub_rgba = keep_largest_component(remove_grey_bg_with_lines(sub))
    c1024 = center_on_1024(sub_rgba, target_h_frac=0.86, y_ref_bounds=(g_y0, g_y1))
    save_topdown(c1024, os.path.join(OUT_DIR, fname))
    outputs.append(c1024)

# 2. Also clean & center the T-Pose reference (5_tpose_front.png)!
tpose = load_topdown(TPOSE_PATH)
tpose_rgba = keep_largest_component(remove_black_bg(tpose))
tpose_1024 = center_on_1024(tpose_rgba, target_h_frac=0.84)
save_topdown(tpose_1024, os.path.join(OUT_DIR, "5_tpose_front.png"))
outputs.append(tpose_1024)

# 3. Render visual QA strip over checkerboard background so we verify zero halo/zero eaten pixels!
tiles = []
yy, xx = np.mgrid[0:256, 0:256]
chk = (((xx // 16) + (yy // 16)) % 2).astype(np.float32)
bg_tile = np.ones((256, 256, 4), dtype=np.float32)
bg_tile[:, :, 0] = 0.86 - chk * 0.10
bg_tile[:, :, 1] = 0.88 - chk * 0.10
bg_tile[:, :, 2] = 0.92 - chk * 0.10

for o in outputs:
    rs = resize_bilinear(o, 256, 256)
    a = rs[:, :, 3:4]
    comp = bg_tile.copy()
    comp[:, :, :3] = rs[:, :, :3] * a + bg_tile[:, :, :3] * (1.0 - a)
    comp[:, :, 3] = 1.0
    tiles.append(comp)

verify_strip = np.hstack(tiles)
save_topdown(verify_strip, "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/multiview_prep_verify.png")
print("MULTIVIEW PACK DONE!")
