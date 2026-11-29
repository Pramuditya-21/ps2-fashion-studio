import bpy
import numpy as np
import os
import sys

argv = sys.argv[sys.argv.index("--") + 1:]
atlas1_path = argv[0]
atlas2_path = argv[1]
out_tex_dir = argv[2]
os.makedirs(out_tex_dir, exist_ok=True)

def load_rgba(path):
    img = bpy.data.images.load(path)
    w, h = img.size
    return np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))

def save_crop(arr, u0, v0, u1, v1, out_name, size=512):
    h, w = arr.shape[:2]
    y0, y1 = int(v0 * h), int(v1 * h)
    x0, x1 = int(u0 * w), int(u1 * w)
    crop = arr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    ys = np.linspace(0, ch - 1, size).astype(int)
    xs = np.linspace(0, cw - 1, size).astype(int)
    res = crop[np.ix_(ys, xs)].copy()
    res[:, :, 3] = 1.0
    out_path = os.path.join(out_tex_dir, out_name)
    im = bpy.data.images.new(out_name, width=size, height=size, alpha=False)
    im.pixels = res.flatten().tolist()
    im.filepath_raw = out_path
    im.file_format = 'PNG'
    im.save()
    print("SAVED_TEX:", out_path)

a1 = load_rgba(atlas1_path)
# Atlas 1: Top-Left=Hardshell, Top-Right=Olive Parachute, Bot-Left-Top=Camo Beanie, Bot-Left-Bot=Salomon Shoe, Bot-Right=Face
save_crop(a1, 0.00, 0.50, 0.50, 1.00, "top_hardshell_black.png")
save_crop(a1, 0.50, 0.50, 1.00, 1.00, "bottom_parachute_olive.png")
save_crop(a1, 0.00, 0.25, 0.50, 0.50, "headwear_camo_beanie.png")
save_crop(a1, 0.00, 0.00, 0.50, 0.22, "shoes_salomon_tan.png")
save_crop(a1, 0.50, 0.00, 1.00, 0.50, "skin_face_01.png")

if atlas2_path and os.path.exists(atlas2_path):
    a2 = load_rgba(atlas2_path)
    # Atlas 2: Top-Left=Boxy Hiker Tee, Top-Right=Khaki Cargo, Bot-Left=Cordura Backpack, Bot-Right=Iridescent Visor Shades
    save_crop(a2, 0.00, 0.50, 0.50, 1.00, "top_hiker_tee_charcoal.png")
    save_crop(a2, 0.50, 0.50, 1.00, 1.00, "bottom_cargo_khaki.png")
    save_crop(a2, 0.00, 0.00, 0.50, 0.50, "bag_cordura_black.png")
    save_crop(a2, 0.50, 0.00, 1.00, 0.50, "shades_iridescent_visor.png")

# Generate sleek dark Oakley shades + wavy chestnut hair starter PNGs procedurally!
rng = np.random.default_rng(7)
sh_dark = np.ones((128, 128, 4), dtype=np.float32)
sh_dark[:, :, :3] = [0.05, 0.055, 0.075]
sh_dark[40:88, 18:110, :3] = [0.11, 0.13, 0.17]  # subtle cool lens sheen
im_sh = bpy.data.images.new("shades_black_oval.png", width=128, height=128, alpha=False)
im_sh.pixels = sh_dark.flatten().tolist()
im_sh.filepath_raw = os.path.join(out_tex_dir, "shades_black_oval.png")
im_sh.file_format = 'PNG'
im_sh.save()

# Wavy golden-brown hair texture for Inspo #1
hair = np.ones((256, 256, 4), dtype=np.float32)
xs = np.linspace(0, 12 * np.pi, 256)[None, :]
ys = np.linspace(0, 6 * np.pi, 256)[:, None]
strand = 0.5 + 0.5 * np.sin(xs + np.sin(ys) * 1.4)
n = rng.normal(0, 0.06, (256, 256))
base_c = np.array([0.46, 0.31, 0.18], dtype=np.float32)
hi_c   = np.array([0.66, 0.48, 0.28], dtype=np.float32)
for c in range(3):
    hair[:, :, c] = np.clip(base_c[c] * (1.0 - strand * 0.55) + hi_c[c] * (strand * 0.55) + n, 0.08, 0.9)
im_hr = bpy.data.images.new("headwear_messy_hair.png", width=256, height=256, alpha=False)
im_hr.pixels = hair.flatten().tolist()
im_hr.filepath_raw = os.path.join(out_tex_dir, "headwear_messy_hair.png")
im_hr.file_format = 'PNG'
im_hr.save()
print("ALL_STARTER_TEXTURES_READY")
