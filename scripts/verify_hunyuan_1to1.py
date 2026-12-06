import bpy
import math
import os

GLB_PATH = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/browser_sandbox/downloads/praja_1to1_textured.glb"
OUT_PNG  = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/hunyuan_praja_1to1_verify.png"

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB_PATH)

meshes = [o for o in bpy.data.objects if o.type == 'MESH']
print("IMPORTED MESHES:", [(m.name, len(m.data.vertices), len(m.data.polygons)) for m in meshes])
m0 = meshes[0]
for p in m0.data.polygons:
    p.use_smooth = True

# Compute world bounds
bpy.context.view_layer.update()
xs, ys, zs = [], [], []
for v in m0.data.vertices:
    w = m0.matrix_world @ v.co
    xs.append(w.x); ys.append(w.y); zs.append(w.z)
print(f"WORLD BOUNDS: x=[{min(xs):.3f},{max(xs):.3f}] y=[{min(ys):.3f},{max(ys):.3f}] z=[{min(zs):.3f},{max(zs):.3f}]")

# Duplicate into 4-view turnaround (Front | 3/4 | Side | Back)
# Note: glTF +Z front imports into Blender as -Y front, +Z up!
def spawn_view(x_off, yaw_deg):
    d = m0.copy()
    d.data = m0.data
    bpy.context.scene.collection.objects.link(d)
    d.location.x += x_off
    d.rotation_mode = 'XYZ'
    d.rotation_euler.z += math.radians(yaw_deg)

spawn_view(-1.32,   0.0)
spawn_view(-0.44, +38.0)
spawn_view(+0.44, +90.0)
m0.location.x += 1.32
m0.rotation_mode = 'XYZ'
m0.rotation_euler.z += math.radians(180.0)

world = bpy.data.worlds.new("World")
bpy.context.scene.world = world
bg = world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
bg.inputs["Strength"].default_value = 1.95

cam_data = bpy.data.cameras.new("Cam")
cam_data.type = 'ORTHO'
cam_data.ortho_scale = 3.75
cam = bpy.data.objects.new("Cam", cam_data)
bpy.context.scene.collection.objects.link(cam)
cam.location = (0.0, -4.5, (min(zs) + max(zs)) * 0.5)
cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
bpy.context.scene.camera = cam

sun_data = bpy.data.lights.new("Sun", type='SUN')
sun_data.energy = 1.8
sun = bpy.data.objects.new("Sun", sun_data)
bpy.context.scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(55), math.radians(10), math.radians(22))

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 28
scene.cycles.use_denoising = False
scene.render.resolution_x = 1600
scene.render.resolution_y = 920
scene.render.filepath = OUT_PNG
bpy.ops.render.render(write_still=True)
print("HUNYUAN_VERIFY_RENDERED:", OUT_PNG)
