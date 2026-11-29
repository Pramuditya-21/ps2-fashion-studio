import bpy
import math
import mathutils
import os

bpy.ops.wm.open_mainfile(filepath="/tmp/ps2-fashion-studio/assets/gorpcore_wardrobe_male.blend")
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
root_empty = next(o for o in bpy.data.objects if o.parent is None)

def assign_tex(mat_name, png_path):
    mat = bpy.data.materials.get(mat_name)
    if not mat or not os.path.exists(png_path):
        return
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(png_path)
    tex.interpolation = 'Closest'
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

assign_tex("Mat_Top", "/tmp/ps2-studio-v2/public/assets/textures/top_hiker_tee_charcoal.png")
assign_tex("Mat_Bottom", "/tmp/ps2-studio-v2/public/assets/textures/bottom_cargo_khaki.png")
assign_tex("Mat_Skin", "/tmp/ps2-studio-v2/public/assets/textures/skin_face_01.png")
assign_tex("Mat_Headwear", "/tmp/ps2-studio-v2/public/assets/textures/headwear_messy_hair.png")
assign_tex("Mat_Shoes", "/tmp/ps2-studio-v2/public/assets/textures/shoes_salomon_tan.png")

bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='POSE')
pb = arm.pose.bones

def rot_world(bname, axis, deg):
    if bname not in pb:
        return
    b = pb[bname]
    mw3 = (arm.matrix_world @ b.matrix).to_3x3()
    la = (mw3.inverted() @ mathutils.Vector(axis)).normalized()
    b.rotation_mode = 'QUATERNION'
    b.rotation_quaternion = b.rotation_quaternion @ mathutils.Quaternion(la, math.radians(deg))

rot_world('arm_l_010', (0, 1, 0), +28.0)
rot_world('arm_r_024', (0, 1, 0), -28.0)
rot_world('forearm_l_011', (0, 1, 0), +8.0)
rot_world('forearm_r_025', (0, 1, 0), -8.0)
rot_world('forearm_l_011', (1, 0, 0), +12.0)
rot_world('forearm_r_025', (1, 0, 0), +12.0)
bpy.ops.object.mode_set(mode='OBJECT')

orig_objs = list(bpy.data.objects)
common = {"Skin_HeadHands", "Skin_Forearms", "Top_BoxyTee_Drop", "Shoes_TrailRunner", "Acc_MessyHair"}

def spawn_col(x_off, bottom_name):
    bpy.ops.object.select_all(action='DESELECT')
    for o in orig_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = root_empty
    bpy.ops.object.duplicate()
    dups = list(bpy.context.selected_objects)
    droot = next(o for o in dups if o.parent is None)
    droot.location.x += x_off
    vis_set = set(common) | {bottom_name}
    for o in dups:
        if o.type == 'MESH':
            bname = o.name.split('.')[0]
            vis = bname in vis_set
            o.hide_render = not vis
            o.hide_viewport = not vis

# Left -> Right: Slim | Straight | 3D Cargo | Parachute
spawn_col(-1.14, "Bottom_SlimTech")
spawn_col(-0.38, "Bottom_StraightPants")
spawn_col(+0.38, "Bottom_HikingCargo")

root_empty.location.x += 1.14
c_vis = set(common) | {"Bottom_ParachutePants"}
for o in orig_objs:
    if o.type == 'MESH':
        vis = o.name in c_vis
        o.hide_render = not vis
        o.hide_viewport = not vis

world = bpy.data.worlds.new("World")
bpy.context.scene.world = world
bg = world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0.11, 0.12, 0.14, 1.0)
bg.inputs["Strength"].default_value = 1.85

cam_data = bpy.data.cameras.new("Cam")
cam_data.type = 'ORTHO'
cam_data.ortho_scale = 3.22
cam = bpy.data.objects.new("Cam", cam_data)
bpy.context.scene.collection.objects.link(cam)
cam.location = (0.0, -4.5, 0.90)
cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
bpy.context.scene.camera = cam

sun_data = bpy.data.lights.new("Sun", type='SUN')
sun_data.energy = 2.5
sun = bpy.data.objects.new("Sun", sun_data)
bpy.context.scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(58), math.radians(10), math.radians(24))

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 28
scene.cycles.use_denoising = False
scene.render.resolution_x = 1600
scene.render.resolution_y = 980
out_png = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/pants_variants_verify.png"
scene.render.filepath = out_png
bpy.ops.render.render(write_still=True)
print("PANTS_VARIANTS_RENDERED:", out_png)
