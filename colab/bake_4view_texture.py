import os
import time
import numpy as np
import torch
import trimesh
import xatlas
import cv2
from PIL import Image

t0 = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[4-View Baker] Device: {device}")

# 1. Load Stage 1 Hunyuan3D-2mv 40k-face sculpted mesh
mesh_path = "/content/praja_shape_only.glb"
mesh = trimesh.load(mesh_path, force="mesh")
print(f"Loaded shape mesh: {len(mesh.vertices)} verts, {len(mesh.faces)} faces, extents={mesh.extents}")

# 2. Auto-orient mesh to canonical glTF space: +Y UP, +Z FRONT, +X VIEWER-RIGHT (char left)
verts = mesh.vertices.astype(np.float32).copy()
faces = mesh.faces.astype(np.int32).copy()

ext = verts.max(0) - verts.min(0)
up_ax = int(np.argmax(ext))
if up_ax == 2:
    # Z-up -> Y-up: (x, y, z) -> (x, z, -y)
    verts = np.stack([verts[:, 0], verts[:, 2], -verts[:, 1]], axis=1)
elif up_ax == 0:
    verts = np.stack([-verts[:, 1], verts[:, 0], verts[:, 2]], axis=1)

# Ensure arms/width is along X (wider than depth Z)
ext = verts.max(0) - verts.min(0)
if ext[2] > ext[0] * 1.05:
    # Rotate 90 deg around Y: (x, y, z) -> (z, y, -x)
    verts = np.stack([verts[:, 2], verts[:, 1], -verts[:, 0]], axis=1)

# Ensure FRONT is +Z using feet/toes (shoes protrude forward from ankles!)
ymin, ymax = verts[:, 1].min(), verts[:, 1].max()
H = ymax - ymin
feet_mask = verts[:, 1] < (ymin + 0.08 * H)
shin_mask = (verts[:, 1] >= (ymin + 0.10 * H)) & (verts[:, 1] < (ymin + 0.25 * H))
z_feet_mean = verts[feet_mask, 2].mean() if feet_mask.any() else 0.0
z_shin_mean = verts[shin_mask, 2].mean() if shin_mask.any() else 0.0
print(f"Orientation check: z_feet={z_feet_mean:.4f}, z_shin={z_shin_mean:.4f}")
if z_feet_mean < z_shin_mean:
    print("Flipping 180 deg around Y so toes/face point +Z!")
    verts[:, 0] = -verts[:, 0]
    verts[:, 2] = -verts[:, 2]

# Normalize scale to clean 1.78m real human height grounded at y=0, centered X/Z!
ymin, ymax = verts[:, 1].min(), verts[:, 1].max()
scale = 1.78 / max(1e-5, (ymax - ymin))
verts[:, 0] -= 0.5 * (verts[:, 0].min() + verts[:, 0].max())
verts[:, 2] -= 0.5 * (verts[:, 2].min() + verts[:, 2].max())
verts[:, 1] -= ymin
verts *= scale

mesh_aligned = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
trimesh.repair.fix_normals(mesh_aligned)
v_normals = mesh_aligned.vertex_normals.astype(np.float32).copy()

# 3. Clean non-overlapping UV unwrap via xatlas
print("Unwrapping UVs with xatlas...")
vmapping, new_faces, uvs = xatlas.parametrize(mesh_aligned.vertices, mesh_aligned.faces)
new_verts = mesh_aligned.vertices[vmapping].astype(np.float32)
new_norms = v_normals[vmapping].astype(np.float32)
uvs = uvs.astype(np.float32)
new_faces = new_faces.astype(np.int32)
print(f"xatlas done in {time.time()-t0:.1f}s: {len(new_verts)} uv-verts, {len(new_faces)} faces")

# 4. Vectorized GPU triangle rasterizer helper (used for BOTH UV G-buffer & 4-View Ortho Z-buffers!)
def rasterize_triangles_gpu(tri_2d, tri_attrs, res, mode="nearest"):
    """
    tri_2d:    (F, 3, 2) float32 in pixel coords [0, res)
    tri_attrs: (F, 3, C) float32
    mode: 'nearest' (overwrite) or 'zmax' (keep largest attr[..., 0] = depth)
    """
    F = tri_2d.shape[0]
    C = tri_attrs.shape[2]
    # Process in chunks to keep VRAM < 1 GB
    if mode == "zmax":
        out_z = torch.full((res * res,), -1e9, device=device, dtype=torch.float32)
    else:
        out_attr = torch.zeros((res * res, C), device=device, dtype=torch.float32)
        out_mask = torch.zeros((res * res,), device=device, dtype=torch.bool)

    t2 = torch.from_numpy(tri_2d).to(device)
    ta = torch.from_numpy(tri_attrs).to(device)

    # Bounding boxes per triangle
    x_min = torch.clamp(torch.floor(t2[:, :, 0].min(dim=1).values).long(), 0, res - 1)
    x_max = torch.clamp(torch.ceil(t2[:, :, 0].max(dim=1).values).long(), 0, res - 1)
    y_min = torch.clamp(torch.floor(t2[:, :, 1].min(dim=1).values).long(), 0, res - 1)
    y_max = torch.clamp(torch.ceil(t2[:, :, 1].max(dim=1).values).long(), 0, res - 1)

    bw = (x_max - x_min + 1).clamp(min=1)
    bh = (y_max - y_min + 1).clamp(min=1)
    max_w = int(bw.max().item())
    max_h = int(bh.max().item())
    # Split large-bbox triangles vs small-bbox triangles cleanly via chunking by pixel budget
    areas = (bw * bh).cpu().numpy()
    order = np.argsort(areas)

    idx = 0
    while idx < F:
        # Take batch whose sum of bbox areas <= 4,000,000 pixels (fast & safe!)
        cur_end = idx + 1
        acc_area = int(areas[order[idx]])
        while cur_end < F and (cur_end - idx) < 4096 and (acc_area + int(areas[order[cur_end]])) <= 3500000:
            acc_area += int(areas[order[cur_end]])
            cur_end += 1

        b_idx = torch.from_numpy(order[idx:cur_end]).to(device)
        idx = cur_end

        p0 = t2[b_idx, 0]  # (B, 2)
        p1 = t2[b_idx, 1]
        p2 = t2[b_idx, 2]
        a0 = ta[b_idx, 0]  # (B, C)
        a1 = ta[b_idx, 1]
        a2 = ta[b_idx, 2]

        bx0, bx1 = x_min[b_idx], x_max[b_idx]
        by0, by1 = y_min[b_idx], y_max[b_idx]
        mbw = int((bx1 - bx0 + 1).max().item())
        mbh = int((by1 - by0 + 1).max().item())

        gy = torch.arange(mbh, device=device, dtype=torch.float32)[None, :, None] + by0[:, None, None].float()
        gx = torch.arange(mbw, device=device, dtype=torch.float32)[None, None, :] + bx0[:, None, None].float()
        px = gx + 0.5
        py = gy + 0.5
        in_box = (gx <= bx1[:, None, None].float()) & (gy <= by1[:, None, None].float())

        # Barycentric coordinates
        v0x = (p1[:, 0] - p0[:, 0])[:, None, None]
        v0y = (p1[:, 1] - p0[:, 1])[:, None, None]
        v1x = (p2[:, 0] - p0[:, 0])[:, None, None]
        v1y = (p2[:, 1] - p0[:, 1])[:, None, None]
        denom = v0x * v1y - v1x * v0y
        valid_tri = denom.abs() > 1e-8
        inv_d = torch.where(valid_tri, 1.0 / torch.where(valid_tri, denom, torch.ones_like(denom)), torch.zeros_like(denom))

        dx = px - p0[:, 0][:, None, None]
        dy = py - p0[:, 1][:, None, None]
        w1 = (dx * v1y - dy * v1x) * inv_d
        w2 = (v0x * dy - v0y * dx) * inv_d
        w0 = 1.0 - w1 - w2

        inside = in_box & valid_tri & (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not inside.any():
            continue

        bi, yi, xi = torch.where(inside)
        pix_x = (bx0[bi] + xi).long()
        pix_y = (by0[bi] + yi).long()
        flat_idx = pix_y * res + pix_x

        bw0 = w0[bi, yi, xi].unsqueeze(1)
        bw1 = w1[bi, yi, xi].unsqueeze(1)
        bw2 = w2[bi, yi, xi].unsqueeze(1)
        interp = bw0 * a0[bi] + bw1 * a1[bi] + bw2 * a2[bi]

        if mode == "zmax":
            out_z.scatter_reduce_(0, flat_idx, interp[:, 0], reduce="amax", include_self=True)
        else:
            out_attr[flat_idx] = interp
            out_mask[flat_idx] = True

    if mode == "zmax":
        return out_z.view(res, res)
    return out_attr.view(res, res, C), out_mask.view(res, res)

# 5. Rasterize 2048x2048 UV G-buffer (position + smooth normal per texel!)
TEX_RES = 2048
print(f"Rasterizing {TEX_RES}x{TEX_RES} UV G-buffer on GPU...")
tri_uv = uvs[new_faces] * float(TEX_RES)  # (F, 3, 2)
# Flip V so row 0 is top of image (matching PIL/glTF UV convention: v_gl = 1 - y_img)
tri_uv_img = tri_uv.copy()
tri_uv_img[:, :, 1] = float(TEX_RES) - tri_uv[:, :, 1]

tri_pn = np.concatenate([new_verts[new_faces], new_norms[new_faces]], axis=2)  # (F, 3, 6)
uv_pn, uv_mask = rasterize_triangles_gpu(tri_uv_img, tri_pn, TEX_RES, mode="nearest")
uv_pos = uv_pn[:, :, :3]
uv_nrm = uv_pn[:, :, 3:6]
uv_nrm = uv_nrm / (uv_nrm.norm(dim=2, keepdim=True).clamp(min=1e-6))
print(f"UV G-buffer done ({time.time()-t0:.1f}s) | covered texels: {int(uv_mask.sum().item())}")

# 6. Load 4 Turnaround PNGs & Compute Tight Foreground Bounding Boxes
INPUT_FILES = {
    "front": "/content/inputs/1_front.png",
    "right": "/content/inputs/2_side_right.png",
    "back":  "/content/inputs/3_back.png",
    "left":  "/content/inputs/4_side_left.png",
}

bmin = new_verts.min(axis=0)  # [xmin, ymin, zmin]
bmax = new_verts.max(axis=0)  # [xmax, ymax, zmax]
bx0, by0, bz0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
bx1, by1, bz1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
span_x = max(1e-5, bx1 - bx0)
span_y = max(1e-5, by1 - by0)
span_z = max(1e-5, bz1 - bz0)

# Camera view specs: (name, view_dir_3d, proj_u_fn, proj_depth_fn, weight_boost)
# Right-hand check:
#   front: cam at +Z -> u = (x - bx0)/span_x, depth = +z
#   back : cam at -Z -> u = (bx1 - x)/span_x, depth = -z
#   right (2_side_right.png, facing viewer-right): cam at -X -> u = (z - bz0)/span_z, depth = -x
#   left  (4_side_left.png,  facing viewer-left) : cam at +X -> u = (bz1 - z)/span_z, depth = +x
VIEW_SPECS = [
    ("front", np.array([ 0.0, 0.0,  1.0], np.float32), lambda p: (p[..., 0] - bx0) / span_x, lambda p:  p[..., 2], 1.35),
    ("back",  np.array([ 0.0, 0.0, -1.0], np.float32), lambda p: (bx1 - p[..., 0]) / span_x, lambda p: -p[..., 2], 1.15),
    ("right", np.array([-1.0, 0.0,  0.0], np.float32), lambda p: (p[..., 2] - bz0) / span_z, lambda p: -p[..., 0], 1.00),
    ("left",  np.array([ 1.0, 0.0,  0.0], np.float32), lambda p: (bz1 - p[..., 2]) / span_z, lambda p:  p[..., 0], 1.00),
]

ZRES = 1024
acc_rgb = torch.zeros((TEX_RES, TEX_RES, 3), device=device, dtype=torch.float32)
acc_w   = torch.zeros((TEX_RES, TEX_RES, 1), device=device, dtype=torch.float32)

v_tri = new_verts[new_faces]  # (F, 3, 3)

for vname, vdir_np, u_fn, d_fn, boost in VIEW_SPECS:
    img_pil = Image.open(INPUT_FILES[vname]).convert("RGBA")
    img_np = np.array(img_pil, dtype=np.float32) / 255.0
    ih, iw, _ = img_np.shape

    # Tight foreground bounding box in PNG so mesh bounds lock 1:1 to artwork bounds!
    amask = img_np[:, :, 3] > 0.5
    ys, xs = np.where(amask)
    px0, px1 = float(xs.min()), float(xs.max())
    py0, py1 = float(ys.min()), float(ys.max())
    pw = max(1.0, px1 - px0)
    ph = max(1.0, py1 - py0)

    # 6a. Rasterize Orthographic Z-buffer for occlusion testing!
    tu = u_fn(v_tri) * (ZRES - 1)
    tv = ((by1 - v_tri[..., 1]) / span_y) * (ZRES - 1)
    td = d_fn(v_tri)[..., None]
    tri_cam2d = np.stack([tu, tv], axis=2).astype(np.float32)
    zbuf = rasterize_triangles_gpu(tri_cam2d, td.astype(np.float32), ZRES, mode="zmax")

    # 6b. Evaluate visibility + normal weight + exact RGBA sample on all valid UV texels!
    u_tex = u_fn(uv_pos)
    v_tex = (by1 - uv_pos[..., 1]) / span_y
    d_tex = d_fn(uv_pos)

    zx = torch.clamp((u_tex * (ZRES - 1)).round().long(), 0, ZRES - 1)
    zy = torch.clamp((v_tex * (ZRES - 1)).round().long(), 0, ZRES - 1)
    z_front = zbuf[zy, zx]

    # Occlusion tolerance = 2.8cm (cleanly blocks behind-arm ribcage & inner thighs while passing surface!)
    visible = uv_mask & (d_tex >= (z_front - 0.028)) & (u_tex >= -0.02) & (u_tex <= 1.02) & (v_tex >= -0.02) & (v_tex <= 1.02)

    vdir_t = torch.from_numpy(vdir_np).to(device)
    ndv = (uv_nrm * vdir_t).sum(dim=2).clamp(min=0.0)
    # Sharp normal falloff (power 4) keeps Front face & Side profiles crisp with smooth transitions!
    w = (ndv ** 4) * visible.float() * boost

    # Bilinear sample from tight-cropped turnaround PNG!
    img_t = torch.from_numpy(img_np).to(device).permute(2, 0, 1).unsqueeze(0)  # (1, 4, H, W)
    sx = (px0 + u_tex.clamp(0.0, 1.0) * pw) / (iw - 1.0) * 2.0 - 1.0
    sy = (py0 + v_tex.clamp(0.0, 1.0) * ph) / (ih - 1.0) * 2.0 - 1.0
    grid = torch.stack([sx, sy], dim=2).unsqueeze(0)  # (1, TEX_RES, TEX_RES, 2)
    sampled = torch.nn.functional.grid_sample(img_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
    s_rgb = sampled[:3].permute(1, 2, 0)
    s_a   = (sampled[3] > 0.55).float()

    w = w * s_a
    acc_rgb += s_rgb * w.unsqueeze(2)
    acc_w   += w.unsqueeze(2)
    print(f"  Projected {vname:5s} | visible texels={(w > 1e-4).sum().item()}")

# 7. Normalize & cleanly fill any occluded armpit/under-chin/crotch crevices + 12px UV seam dilation!
has_color = (acc_w[:, :, 0] > 1e-5)
tex_rgb = torch.zeros((TEX_RES, TEX_RES, 3), device=device, dtype=torch.float32)
tex_rgb[has_color] = acc_rgb[has_color] / acc_w[has_color]

tex_np = (tex_rgb.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
known_np = has_color.cpu().numpy()
valid_np = uv_mask.cpu().numpy()

# Fast multi-pass pull dilation to fill both occluded crevices AND UV island seam margins!
hole_mask = (~known_np).astype(np.uint8)
# Use cv2.inpaint on small occluded holes inside UV islands first, then dilate outward 16px
# Fast iterative dilation in numpy/cv2 (fills cleanly without any black fringe!)
cur_rgb = tex_np.astype(np.float32)
cur_known = known_np.astype(np.float32)
kernel = np.ones((5, 5), np.float32)
for step in range(28):
    if cur_known.all():
        break
    num = cv2.filter2D(cur_rgb * cur_known[:, :, None], -1, kernel, borderType=cv2.BORDER_REPLICATE)
    den = cv2.filter2D(cur_known, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    fill_here = (cur_known < 0.5) & (den > 1e-4)
    if not fill_here.any():
        break
    cur_rgb[fill_here] = num[fill_here] / den[fill_here, None]
    cur_known[fill_here] = 1.0

final_tex_u8 = np.clip(cur_rgb, 0, 255).astype(np.uint8)
tex_pil = Image.fromarray(final_tex_u8, mode="RGB")
tex_pil.save("/content/praja_1to1_albedo_2k.png")

# 8. Export final 1:1 textured GLB!
mat = trimesh.visual.material.PBRMaterial(
    name="Mat_Praja_1to1",
    baseColorTexture=tex_pil,
    metallicFactor=0.0,
    roughnessFactor=0.88,
)
# Trimesh expects standard bottom-left UV origin (matching our uv_img flip!)
visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
final_mesh = trimesh.Trimesh(vertices=new_verts, faces=new_faces, vertex_normals=new_norms, visual=visual, process=False)

out_glb = "/content/praja_1to1_textured.glb"
final_mesh.export(out_glb)
sz_mb = os.path.getsize(out_glb) / (1024 * 1024)
print(f"BAKE_4VIEW_SUCCESS: {out_glb} ({sz_mb:.2f} MB) in {time.time()-t0:.1f}s!")
