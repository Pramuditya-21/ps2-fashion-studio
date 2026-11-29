import bpy
import math
import mathutils
import numpy as np
import os

def render_row(top_prefix, top_tex, bottom_name, bottom_tex, head_acc, shades_acc, out_path):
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

    assign_tex("Mat_Top", top_tex)
    assign_tex("Mat_Bottom", bottom_tex)
    assign_tex("Mat_Skin", "/tmp/ps2-studio-v2/public/assets/textures/skin_face_01.png")
    assign_tex("Mat_Headwear", "/tmp/ps2-studio-v2/public/assets/textures/headwear_camo_beanie.png" if head_acc == "Acc_Beanie" else "/tmp/ps2-studio-v2/public/assets/textures/headwear_messy_hair.png")
    assign_tex("Mat_Shades", "/tmp/ps2-studio-v2/public/assets/textures/shades_black_oval.png")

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

    rot_world('arm_l_010', (0, 1, 0), +28.0)
    rot_world('arm_r_024', (0, 1, 0), -28.0)
    rot_world('forearm_l_011', (0, 1, 0), +8.0)
    rot_world('forearm_r_025', (0, 1, 0), -8.0)
    rot_world('forearm_l_011', (1, 0, 0), +12.0)
    rot_world('forearm_r_025', (1, 0, 0), +12.0)
    bpy.ops.object.mode_set(mode='OBJECT')

    orig_objs = list(bpy.data.objects)
    base_vis = {"Skin_HeadHands", bottom_name, head_acc}
    if shades_acc:
        base_vis.add(shades_acc)
    if top_prefix == "Top_BoxyTee":
        base_vis.add("Skin_Forearms")

    def spawn_col(x_off, sh_suffix, rag_clav=False):
        bpy.ops.object.select_all(action='DESELECT')
        for o in orig_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = root_empty
        bpy.ops.object.duplicate()
        dups = list(bpy.context.selected_objects)
        droot = next(o for o in dups if o.parent is None)
        droot.location.x += x_off
        if rag_clav:
            darm = next(o for o in dups if o.type == 'ARMATURE')
            bpy.context.view_layer.objects.active = darm
            bpy.ops.object.mode_set(mode='POSE')
            for bn, dg in [('clavicle_l_09', +7.0), ('clavicle_r_023', -7.0)]:
                if bn in darm.pose.bones:
                    b = darm.pose.bones[bn]
                    mw3 = (darm.matrix_world @ b.matrix).to_3x3()
                    la = (mw3.inverted() @ mathutils.Vector((0, 1, 0))).normalized()
                    b.rotation_mode = 'QUATERNION'
                    b.rotation_quaternion = b.rotation_quaternion @ mathutils.Quaternion(la, math.radians(dg))
            bpy.ops.object.mode_set(mode='OBJECT')
        vis_set = set(base_vis) | {f"{top_prefix}_{sh_suffix}"}
        for o in dups:
            if o.type == 'MESH':
                bname = o.name.split('.')[0]
                vis = bname in vis_set
                o.hide_render = not vis
                o.hide_viewport = not vis

    # Left = Squared, Center = Drop-Boxy, Right = Raglan
    spawn_col(-0.80, "Squared", rag_clav=False)
    spawn_col(+0.80, "Raglan",  rag_clav=True)

    c_vis = set(base_vis) | {f"{top_prefix}_Drop"}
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
    cam_data.ortho_scale = 2.38
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = (0.0, -4.0, 1.34)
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
    scene.render.resolution_x = 1560
    scene.render.resolution_y = 740
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)

r_tee = "/tmp/row_tee.png"
r_jkt = "/tmp/row_jkt.png"
render_row(
    "Top_BoxyTee",
    "/tmp/ps2-studio-v2/public/assets/textures/top_hiker_tee_charcoal.png",
    "Bottom_HikingCargo",
    "/tmp/ps2-studio-v2/public/assets/textures/bottom_cargo_khaki.png",
    "Acc_MessyHair",
    None,
    r_tee,
)
render_row(
    "Top_Hardshell",
    "/tmp/ps2-studio-v2/public/assets/textures/top_hardshell_black.png",
    "Bottom_ParachutePants",
    "/tmp/ps2-studio-v2/public/assets/textures/bottom_parachute_olive.png",
    "Acc_Beanie",
    "Acc_OvalShades",
    r_jkt,
)

# Stack both rows cleanly into final comparison sheet (note Blender image pixels are bottom-to-top!)
im_top = bpy.data.images.load(r_tee)
im_bot = bpy.data.images.load(r_jkt)
w, h = im_top.size
arr_top = np.array(im_top.pixels[:], dtype=np.float32).reshape((h, w, 4))
arr_bot = np.array(im_bot.pixels[:], dtype=np.float32).reshape((h, w, 4))
sep = np.full((6, w, 4), [0.22, 0.24, 0.28, 1.0], dtype=np.float32)
stacked = np.vstack([arr_bot, sep, arr_top])

out_img = bpy.data.images.new("StackedVerify", width=w, height=stacked.shape[0], alpha=True)
out_img.pixels[:] = stacked.ravel().tolist()
out_png = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/shoulder_variants_verify.png"
out_img.filepath_raw = out_png
out_img.file_format = 'PNG'
out_img.save()
print("SHOULDER_VARIANTS_RENDERED:", out_png)
