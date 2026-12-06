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
    tex.interpolation = 'Linear'
    # Multiply Vertex Color AO over the base texture!
    vcol = nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Color"
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs["Factor"].default_value = 1.0
    links.new(tex.outputs["Color"], mix.inputs["A"])
    links.new(vcol.outputs["Color"], mix.inputs["B"])
    links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

assign_tex("Mat_Top",      "/tmp/ps2-studio-v2/public/assets/textures/top_storm_asymmetric.png")
assign_tex("Mat_Bottom",   "/tmp/ps2-studio-v2/public/assets/textures/bottom_pango_olive.png")
assign_tex("Mat_Skin",     "/tmp/ps2-studio-v2/public/assets/textures/skin_face_praja.png")
assign_tex("Mat_Headwear", "/tmp/ps2-studio-v2/public/assets/textures/headwear_black_curtain.png")
assign_tex("Mat_Shoes",    "/tmp/ps2-studio-v2/public/assets/textures/shoes_nb990_grey.png")

# Pose matching 1:1 Turnaround: STRAIGHT vertical standing legs + relaxed natural A-pose arms!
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

# Straighten splayed thighs inward (-5.0/+5.0 deg) & level feet flat on ground!
rot_world('thigh_l_03', (0, 1, 0), +4.6)
rot_world('thigh_r_036', (0, 1, 0), -4.6)
rot_world('foot_l_05', (0, 1, 0), -4.6)
rot_world('foot_r_038', (0, 1, 0), +4.6)

# Relaxed A-pose arms matching Front/Back turnaround (not pinned to hips!)
rot_world('arm_l_010', (0, 1, 0), +14.0)
rot_world('arm_r_024', (0, 1, 0), -14.0)
bpy.ops.object.mode_set(mode='OBJECT')

vis_set = {"Skin_HeadHands", "Top_Hardshell_Drop", "Bottom_HikingCargo", "Shoes_NB990", "Acc_MessyHair"}
orig_objs = list(bpy.data.objects)

def spawn_angle(x_off, yaw_deg):
    bpy.ops.object.select_all(action='DESELECT')
    for o in orig_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = root_empty
    bpy.ops.object.duplicate()
    dups = list(bpy.context.selected_objects)
    droot = next(o for o in dups if o.parent is None)
    droot.location.x += x_off
    droot.rotation_mode = 'XYZ'
    droot.rotation_euler.z += math.radians(yaw_deg)
    for o in dups:
        if o.type == 'MESH':
            bname = o.name.split('.')[0]
            vis = bname in vis_set
            o.hide_render = not vis
            o.hide_viewport = not vis

# 4-View Turnaround: Front | 3/4 | Side | Back
spawn_angle(-1.14,   0.0)
spawn_angle(-0.38, +38.0)
spawn_angle(+0.38, +90.0)

root_empty.location.x += 1.14
root_empty.rotation_mode = 'XYZ'
root_empty.rotation_euler.z += math.radians(180.0)
for o in orig_objs:
    if o.type == 'MESH':
        vis = o.name in vis_set
        o.hide_render = not vis
        o.hide_viewport = not vis

world = bpy.data.worlds.new("World")
bpy.context.scene.world = world
bg = world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
bg.inputs["Strength"].default_value = 1.90

cam_data = bpy.data.cameras.new("Cam")
cam_data.type = 'ORTHO'
cam_data.ortho_scale = 3.32
cam = bpy.data.objects.new("Cam", cam_data)
bpy.context.scene.collection.objects.link(cam)
cam.location = (0.0, -4.5, 0.92)
cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
bpy.context.scene.camera = cam

sun_data = bpy.data.lights.new("Sun", type='SUN')
sun_data.energy = 2.4
sun = bpy.data.objects.new("Sun", sun_data)
bpy.context.scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(56), math.radians(12), math.radians(24))

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 32
scene.cycles.use_denoising = False
scene.render.resolution_x = 1600
scene.render.resolution_y = 980
out_png = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/praja_smooth_turnaround_verify.png"
scene.render.filepath = out_png
bpy.ops.render.render(write_still=True)
print("PRAJA_SMOOTH_RENDERED:", out_png)
