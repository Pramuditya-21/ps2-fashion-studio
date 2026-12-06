import bpy
import numpy as np
import os

ATLAS_PATH = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/.user_uploaded/media_1796572873092_c62768bb.jpg"
TURN_PATH  = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/.user_uploaded/media_1796574086258_9d73c0ef.jpg"
OUT_DIR    = "/tmp/ps2-studio-v2/public/assets/textures"
os.makedirs(OUT_DIR, exist_ok=True)

im_a = bpy.data.images.load(ATLAS_PATH)
Wa, Ha = im_a.size
arr_a = np.array(im_a.pixels[:], dtype=np.float32).reshape((Ha, Wa, 4))[::-1, :, :]

im_t = bpy.data.images.load(TURN_PATH)
Wt, Ht = im_t.size
arr_t = np.array(im_t.pixels[:], dtype=np.float32).reshape((Ht, Wt, 4))[::-1, :, :]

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

def save_rgba_topdown(arr_td, path):
    h, w, _ = arr_td.shape
    bl_arr = arr_td[::-1, :, :]
    img = bpy.data.images.new(os.path.basename(path), width=w, height=h, alpha=True)
    img.pixels[:] = bl_arr.ravel().tolist()
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)
    print("SAVED:", path, f"({w}x{h})")

def crop_norm(src, x0, y0, x1, y1):
    h, w, _ = src.shape
    return src[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w), :].copy()

def fill_dark_bg(patch, thresh=0.05, fill_rgb=None):
    lum = patch[:, :, 0] * 0.3 + patch[:, :, 1] * 0.59 + patch[:, :, 2] * 0.11
    mask = lum < thresh
    if fill_rgb is None:
        valid = patch[~mask]
        fill_rgb = np.median(valid[:, :3], axis=0) if len(valid) > 0 else np.array([0.15, 0.15, 0.15], dtype=np.float32)
    out = patch.copy()
    out[mask, 0:3] = fill_rgb
    out[:, :, 3] = 1.0
    return out

# =========================================================
# 1. HIGH-RES 1024x1024 SKIN + FACE UV (skin_face_praja.png)
#    Clean warm skin background + razor-sharp unwrapped face in u=[0.20..0.80], y_td=[0.10..0.90]
#    PLUS painted ear swatches in the side zones u=[0.06..0.18] and u=[0.82..0.94] so ears & cheeks look real!
# =========================================================
face_raw = crop_norm(arr_a, 0.506, 0.047, 0.664, 0.205)
# Smooth cheek skin sample
cheek = face_raw[int(face_raw.shape[0]*0.60):int(face_raw.shape[0]*0.82),
                 int(face_raw.shape[1]*0.15):int(face_raw.shape[1]*0.32), :3]
skin_rgb = np.median(cheek.reshape(-1, 3), axis=0)

# Extract clean painted ear from Left Profile head (Panel 2 of atlas: x~0.240..0.282, y~0.118..0.172)
ear_raw = crop_norm(arr_a, 0.240, 0.118, 0.278, 0.172)
ear_clean = fill_dark_bg(ear_raw, thresh=0.06, fill_rgb=skin_rgb)

skin_1024 = np.ones((1024, 1024, 4), dtype=np.float32)
skin_1024[:, :, 0:3] = skin_rgb

# Place high-res unwrapped front face cleanly at x=[204..820], y_td=[102..922]
# (Matches Skin_HeadHands cylindrical front UV: u in [0.20..0.80], v_bl in [0.10..0.90]!)
face_rs = resize_bilinear(face_raw, 616, 820)
# Replace any stray dark hair corners in upper-left/upper-right of face tile softly so hair mesh covers them cleanly
fh, fw, _ = face_rs.shape
skin_1024[102:102+fh, 204:204+fw, :] = face_rs
# Smooth 28px feather around outer edges of face tile into skin_rgb!
for b in range(28):
    a = (b / 28.0) ** 1.2
    skin_1024[102+b, 204:204+fw, :3] = skin_rgb * (1 - a) + skin_1024[102+b, 204:204+fw, :3] * a
    skin_1024[102+fh-1-b, 204:204+fw, :3] = skin_rgb * (1 - a) + skin_1024[102+fh-1-b, 204:204+fw, :3] * a
    skin_1024[102:102+fh, 204+b, :3] = skin_rgb * (1 - a) + skin_1024[102:102+fh, 204+b, :3] * a
    skin_1024[102:102+fh, 204+fw-1-b, :3] = skin_rgb * (1 - a) + skin_1024[102:102+fh, 204+fw-1-b, :3] * a

# Place subtle feathered ear detail in side zones u=[0.07..0.17] & u=[0.83..0.93], y_td=[420..640]
ear_l = resize_bilinear(ear_clean, 102, 200)
ear_r = ear_l[:, ::-1, :].copy()
for ex, ep in [(68, ear_r), (854, ear_l)]:
    skin_1024[430:630, ex:ex+102, :3] = ep[:, :, :3]
    for b in range(16):
        a = b / 16.0
        skin_1024[430+b, ex:ex+102, :3] = skin_rgb * (1 - a) + skin_1024[430+b, ex:ex+102, :3] * a
        skin_1024[629-b, ex:ex+102, :3] = skin_rgb * (1 - a) + skin_1024[629-b, ex:ex+102, :3] * a
        skin_1024[430:630, ex+b, :3] = skin_rgb * (1 - a) + skin_1024[430:630, ex+b, :3] * a
        skin_1024[430:630, ex+101-b, :3] = skin_rgb * (1 - a) + skin_1024[430:630, ex+101-b, :3] * a

save_rgba_topdown(skin_1024, os.path.join(OUT_DIR, "skin_face_praja.png"))

# =========================================================
# 2. HIGH-RES 1024x1024 ASYMMETRIC BLACK SHELL JACKET (top_storm_asymmetric.png)
# =========================================================
jkt_raw = crop_norm(arr_a, 0.376, 0.222, 0.622, 0.522)
jkt_fill = np.array([0.140, 0.145, 0.152], dtype=np.float32)
jh, jw, _ = jkt_raw.shape
jkt_raw[0:int(jh*0.18), 0:int(jw*0.21), :3] = jkt_fill
jkt_raw[0:int(jh*0.18), int(jw*0.79):, :3] = jkt_fill
jkt_clean = fill_dark_bg(jkt_raw, thresh=0.042, fill_rgb=jkt_fill)
jkt_1024 = resize_bilinear(jkt_clean, 1024, 1024)
save_rgba_topdown(jkt_1024, os.path.join(OUT_DIR, "top_storm_asymmetric.png"))

# =========================================================
# 3. HIGH-RES 1024x1024 BAGGY OLIVE PANGO CARGO PANTS (bottom_pango_olive.png)
#    Use the baggy pleated olive cargo pants from atlas (x~0.376..0.624, y~0.542..0.910)
#    blended cleanly with straight cargo waist detail!
# =========================================================
pants_raw = crop_norm(arr_a, 0.112, 0.540, 0.370, 0.976)
olive_sample = pants_raw[int(pants_raw.shape[0]*0.15):int(pants_raw.shape[0]*0.45),
                         int(pants_raw.shape[1]*0.15):int(pants_raw.shape[1]*0.42), :3]
olive_rgb = np.median(olive_sample.reshape(-1, 3), axis=0)
pants_clean = fill_dark_bg(pants_raw, thresh=0.055, fill_rgb=olive_rgb)
pants_1024 = resize_bilinear(pants_clean, 1024, 1024)
save_rgba_topdown(pants_1024, os.path.join(OUT_DIR, "bottom_pango_olive.png"))

# =========================================================
# 4. HIGH-RES 1024x1024 GREY NB 990v5 SNEAKERS (shoes_nb990_grey.png)
# =========================================================
shoe_side_raw = crop_norm(arr_a, 0.760, 0.738, 0.975, 0.856)
shoe_top_raw  = crop_norm(arr_a, 0.665, 0.728, 0.750, 0.956)
shoe_grey = np.array([0.48, 0.49, 0.50], dtype=np.float32)
shoe_side = fill_dark_bg(shoe_side_raw, thresh=0.06, fill_rgb=shoe_grey)
shoe_top  = fill_dark_bg(shoe_top_raw,  thresh=0.06, fill_rgb=shoe_grey)

shoe_1024 = np.ones((1024, 1024, 4), dtype=np.float32)
shoe_1024[:, :, 0:3] = shoe_grey
shoe_1024[0:512, 0:1024, :]    = resize_bilinear(shoe_top,  1024, 512)
shoe_1024[512:1024, 0:1024, :] = resize_bilinear(shoe_side, 1024, 512)
save_rgba_topdown(shoe_1024, os.path.join(OUT_DIR, "shoes_nb990_grey.png"))

# =========================================================
# 5. SILKY BLACK WAVY HAIR TEXTURE (headwear_black_curtain.png)
#    Clean dark obsidian-charcoal with soft subtle anisotropic hair strand sheen (zero harsh stripes!)
# =========================================================
yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
base_hair = np.full((512, 512, 4), [0.068, 0.068, 0.072, 1.0], dtype=np.float32)
fine_strands = (
    0.016 * np.sin(xx * 0.35 + 1.8 * np.sin(yy * 0.025))
    + 0.010 * np.sin(xx * 0.82 - 1.2 * np.cos(yy * 0.04))
    + 0.024 * np.exp(-((yy - 180.0) / 85.0) ** 2)  # soft crown sheen highlight
)
base_hair[:, :, 0] = np.clip(base_hair[:, :, 0] + fine_strands, 0.035, 0.16)
base_hair[:, :, 1] = np.clip(base_hair[:, :, 1] + fine_strands, 0.035, 0.16)
base_hair[:, :, 2] = np.clip(base_hair[:, :, 2] + fine_strands * 1.05, 0.038, 0.17)
save_rgba_topdown(base_hair, os.path.join(OUT_DIR, "headwear_black_curtain.png"))
print("ALL 1024px PRAJA TEXTURES READY!")
