import bpy
import math
import mathutils
import os

bpy.ops.wm.open_mainfile(filepath="/tmp/ps2-fashion-studio/assets/gorpcore_wardrobe_male.blend")

arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
root_empty = next(o for o in bpy.data.objects if o.parent is None)

# Load real starter textures onto Mat_Top, Mat_Bottom, Mat_Skin so lighting + texels match WebGL 1:1!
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

assign_tex("Mat_Top", "/tmp/ps2-studio-v2/public/assets/textures/top_hardshell_black.png")
assign_tex("Mat_Bottom", "/tmp/ps2-studio-v2/public/assets/textures/bottom_parachute_olive.png")
assign_tex("Mat_Skin", "/tmp/ps2-studio-v2/public/assets/textures/skin_face_01.png")
assign_tex("Mat_Headwear", "/tmp/ps2-studio-v2/public/assets/textures/headwear_camo_beanie.png")
assign_tex("Mat_Shoes", "/tmp/ps2-studio-v2/public/assets/textures/shoes_salomon_tan.png")

# Pose original into natural Clavicle + Arm Gorp Stance!
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='POSE')
pb = arm.pose.bones

def rot_world(bname, axis, deg):
    if bname not in pb:
        return
    b = pb[bname]
    mw3 = (arm.matrix_world @ b.matrix).to_3x3()
    la = mw3.inverted() @ mathutils.Vector(axis)
    la.normalize()
    b.rotation_mode = 'QUATERNION'
    b.rotation_quaternion = b.rotation_quaternion @ mathutils.Quaternion(la, math.radians(deg))

rot_world('clavicle_l_09', (0, 1, 0), +9.0)
rot_world('clavicle_r_023', (0, 1, 0), -9.0)
rot_world('arm_l_010', (0, 1, 0), +21.0)
rot_world('arm_r_024', (0, 1, 0), -21.0)
rot_world('forearm_l_011', (0, 1, 0), +9.0)
rot_world('forearm_r_025', (0, 1, 0), -9.0)
rot_world('forearm_l_011', (1, 0, 0), +14.0)
rot_world('forearm_r_025', (1, 0, 0), +14.0)
bpy.ops.object.mode_set(mode='OBJECT')

orig_objs = list(bpy.data.objects)

def spawn_variant(x_off, z_deg, vis_set, alt_top_tex=None):
    bpy.ops.object.select_all(action='DESELECT')
    for o in orig_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = root_empty
    bpy.ops.object.duplicate()
    dups = list(bpy.context.selected_objects)
    droot = next(o for o in dups if o.parent is None)
    droot.location.x += x_off
    droot.rotation_mode = 'QUATERNION'
    droot.rotation_quaternion = mathutils.Quaternion((0, 0, 1), math.radians(z_deg)) @ droot.rotation_quaternion
    for o in dups:
        if o.type == 'MESH':
            bname = o.name.split('.')[0]
            vis = bname in vis_set
            o.hide_render = not vis
            o.hide_viewport = not vis
            if vis and alt_top_tex and bname.startswith("Top_"):
                m = o.data.materials[0].copy()
                for n in m.node_tree.nodes:
                    if n.type == 'TEX_IMAGE':
                        n.image = bpy.data.images.load(alt_top_tex)
                o.data.materials[0] = m

# Left (-0.82): Boxy Tee + Cargo (posed arms down — checks Screenshot #1 shoulder & collar!)
spawn_variant(
    -0.82, -18.0,
    {"Skin_HeadHands", "Skin_Forearms", "Top_BoxyTee", "Bottom_HikingCargo", "Shoes_HikingBoot", "Acc_MessyHair"},
    alt_top_tex="/tmp/ps2-studio-v2/public/assets/textures/top_hiker_tee_charcoal.png"
)
# Right (+0.82): Storm Hood-Up + Parachute (checks seamless collar-to-hood & raglan shoulder!)
spawn_variant(
    +0.82, +18.0,
    {"Skin_HeadHands", "Top_HoodUpShell", "Bottom_ParachutePants", "Shoes_TrailRunner", "Acc_VisorShades"}
)
# Center (0.0): Hardshell + Parachute (checks Screenshot #2 waist/crotch & shoulder!)
c_vis = {"Skin_HeadHands", "Top_Hardshell", "Bottom_ParachutePants", "Shoes_TrailRunner", "Acc_Beanie", "Acc_OvalShades"}
for o in orig_objs:
    if o.type == 'MESH':
        vis = o.name in c_vis
        o.hide_render = not vis
        o.hide_viewport = not vis

world = bpy.data.worlds.new("World")
bpy.context.scene.world = world
bg = world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
bg.inputs["Strength"].default_value = 1.75

# Medium-close camera framing hips/crotch -> shoulders -> hood at high resolution!
cam_data = bpy.data.cameras.new("Cam")
cam_data.type = 'ORTHO'
cam_data.ortho_scale = 2.45
cam = bpy.data.objects.new("Cam", cam_data)
bpy.context.scene.collection.objects.link(cam)
cam.location = (0.0, -4.0, 1.24)
cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
bpy.context.scene.camera = cam

sun_data = bpy.data.lights.new("Sun", type='SUN')
sun_data.energy = 2.4
sun = bpy.data.objects.new("Sun", sun_data)
bpy.context.scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(58), math.radians(10), math.radians(24))

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 28
scene.cycles.use_denoising = False
scene.render.resolution_x = 1500
scene.render.resolution_y = 950
out_png = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/seamless_closeup_verify.png"
scene.render.filepath = out_png
bpy.ops.render.render(write_still=True)
print("CLOSEUP_VERIFY_DONE:", out_png)
