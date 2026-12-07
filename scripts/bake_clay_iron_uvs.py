"""
Blender 5.3 Cycles 3D Material UV Wrap Baker:
  1. Sculpt Clay  (Warm Museum/Chavant Sculpting Clay with true 3D AO, ridge highlights & fine clay grain)
  2. Forged Iron  (Brushed Dark Steel / Besi with true 3D AO cavities, burnished edge wear & brushed-metal grain)

Bakes directly onto the existing 4 clean fashion-pattern UV maps (`Praja_Top`, `Praja_Bottom`,
`Praja_Shoes`, `Praja_HeadHands`) for BOTH 40K (hy3d-model 1) and 5K (hy3d-model 2), PLUS
generates seamless tileable `mat_sculpt_clay.png` and `mat_forged_iron.png` for the 25-mesh
modular Male/Female wardrobe!

Also renders 360° Cycles verification sheets & 2x2 UV contact sheets for both Clay and Iron!
"""

import os
import sys
import math
import time
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, "/tmp/ps2-studio-v2/scripts")
import wrap_photo_blender as wrap_mod
import build_praja_hy3d2 as build_mod

OUT_TEX_DIR = "/tmp/ps2-studio-v2/public/assets/textures"
BRAIN_DIR = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d"

TARGETS = [
    {
        "tag": "40k",
        "blend": "/Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack/praja_hy3d1_atlas.blend",
        "clay_prefix": "praja_clay_40k",
        "iron_prefix": "praja_iron_40k",
        "blackmetal_prefix": "praja_blackmetal_40k",
        "render_verify": True,
    },
    {
        "tag": "5k",
        "blend": "/Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack/praja_hy3d2_atlas.blend",
        "clay_prefix": "praja_clay_5k",
        "iron_prefix": "praja_iron_5k",
        "blackmetal_prefix": "praja_blackmetal_5k",
        "render_verify": False,
    },
]

PART_ORDER = [
    ("Praja_Top", "top"),
    ("Praja_Bottom", "bottom"),
    ("Praja_Shoes", "shoes"),
    ("Praja_HeadHands", "skin"),
]


def _setup_cycles_bake_scene(samples=16):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    scene.render.bake.use_selected_to_active = False
    scene.render.bake.margin = 16
    scene.render.bake.margin_type = "EXTEND"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def build_clay_bake_material():
    """
    Warm Museum Chavant/ZBrush Sculpt Clay emission baker:
      - True 3D raytraced Ambient Occlusion tucked into every jacket fold, cargo crease, & facial recess
      - Subtle 3D Pointiness ridge catch on fold peaks & facial planes
      - Multi-scale 3D hand-sculpted matte clay micro-grain & subtle ceramic speckles (zero UV seams!)
      - Gentle top-down hemispherical sculptural wrap so every crease pops cleanly!
    """
    mat = bpy.data.materials.new("Bake_SculptClay")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    # 3D Object/World Coordinates
    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    # 1. True 3D Ambient Occlusion across ALL meshes (collar->neck, jacket->pants, creases!)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.only_local = False
    ao.inputs["Distance"].default_value = 0.14

    ao_ramp = nt.nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.18
    ao_ramp.color_ramp.elements[0].color = (0.16, 0.13, 0.11, 1.0)   # rich warm terracotta-grey crevice
    ao_ramp.color_ramp.elements[1].position = 0.92
    ao_ramp.color_ramp.elements[1].color = (0.56, 0.51, 0.45, 1.0)   # warm sculpted studio clay putty (linear!)
    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

    # 2. Fine 3D clay pore grain + subtle hand-sculpted rake striations
    n_coarse = nt.nodes.new("ShaderNodeTexNoise")
    n_coarse.inputs["Scale"].default_value = 26.0
    n_coarse.inputs["Detail"].default_value = 6.0
    n_coarse.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], n_coarse.inputs["Vector"])

    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = 165.0
    n_fine.inputs["Detail"].default_value = 8.0
    n_fine.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], n_fine.inputs["Vector"])

    mix_noise = nt.nodes.new("ShaderNodeMix")
    mix_noise.data_type = "FLOAT"
    mix_noise.inputs["Factor"].default_value = 0.45
    nt.links.new(n_coarse.outputs["Fac"], mix_noise.inputs["A"])
    nt.links.new(n_fine.outputs["Fac"], mix_noise.inputs["B"])

    # Subtle mineral tonal variation (±10%)
    grain_ramp = nt.nodes.new("ShaderNodeValToRGB")
    grain_ramp.color_ramp.elements[0].position = 0.25
    grain_ramp.color_ramp.elements[0].color = (0.88, 0.87, 0.85, 1.0)
    grain_ramp.color_ramp.elements[1].position = 0.78
    grain_ramp.color_ramp.elements[1].color = (1.06, 1.05, 1.03, 1.0)
    nt.links.new(mix_noise.outputs["Result"], grain_ramp.inputs["Fac"])

    mul_grain = nt.nodes.new("ShaderNodeMix")
    mul_grain.data_type = "RGBA"
    mul_grain.blend_type = "MULTIPLY"
    mul_grain.inputs["Factor"].default_value = 0.85
    nt.links.new(ao_ramp.outputs["Color"], mul_grain.inputs["A"])
    nt.links.new(grain_ramp.outputs["Color"], mul_grain.inputs["B"])

    # 3. 3D Curvature / Pointiness warm highlight on sharp sculpted ridges!
    pt_ramp = nt.nodes.new("ShaderNodeValToRGB")
    pt_ramp.color_ramp.elements[0].position = 0.485
    pt_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    pt_ramp.color_ramp.elements[1].position = 0.565
    pt_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(geom.outputs["Pointiness"], pt_ramp.inputs["Fac"])

    mix_ridge = nt.nodes.new("ShaderNodeMix")
    mix_ridge.data_type = "RGBA"
    mix_ridge.blend_type = "MIX"
    mix_ridge.inputs["B"].default_value = (0.72, 0.66, 0.60, 1.0)  # warm chalky ridge highlight
    # Scale ridge factor gently to 0.35
    math_rf = nt.nodes.new("ShaderNodeMath")
    math_rf.operation = "MULTIPLY"
    math_rf.inputs[1].default_value = 0.38
    nt.links.new(pt_ramp.outputs["Color"], math_rf.inputs[0])
    nt.links.new(math_rf.outputs["Value"], mix_ridge.inputs["Factor"])
    nt.links.new(mul_grain.outputs["Result"], mix_ridge.inputs["A"])

    # 4. Subtle top-down sculpture wrap (Normal.Z) for natural studio form readability
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    nz_map = nt.nodes.new("ShaderNodeMapRange")
    nz_map.inputs["From Min"].default_value = -1.0
    nz_map.inputs["From Max"].default_value = 1.0
    nz_map.inputs["To Min"].default_value = 0.84
    nz_map.inputs["To Max"].default_value = 1.08
    nt.links.new(sep_n.outputs["Z"], nz_map.inputs["Value"])

    mul_wrap = nt.nodes.new("ShaderNodeMix")
    mul_wrap.data_type = "RGBA"
    mul_wrap.blend_type = "MULTIPLY"
    mul_wrap.inputs["Factor"].default_value = 1.0
    nt.links.new(mix_ridge.outputs["Result"], mul_wrap.inputs["A"])
    nt.links.new(nz_map.outputs["Result"], mul_wrap.inputs["B"])

    nt.links.new(mul_wrap.outputs["Result"], emit.inputs["Color"])
    return mat


def build_iron_bake_material():
    """
    Forged Brushed Iron / Gunmetal Steel ("Besi") emission baker:
      - Deep oxidized gunmetal/blackened-iron crevices from true 3D Ambient Occlusion
      - Crisp burnished raw-silver steel edge wear along convex folds & seams (Pointiness!)
      - Seamless 3D directional brushed-steel micro-streaks + subtle hammered forged iron texture
      - Cool industrial steel tone designed to pair with Three.js `metalness=0.88, roughness=0.27` + RoomEnvironment!
    """
    mat = bpy.data.materials.new("Bake_ForgedIron")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    # 1. True 3D Ambient Occlusion -> high-contrast gunmetal cavities vs cool brushed steel flats!
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.only_local = False
    ao.inputs["Distance"].default_value = 0.16

    ao_ramp = nt.nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.20
    ao_ramp.color_ramp.elements[0].color = (0.045, 0.052, 0.062, 1.0)  # deep oxidized forged-iron crevice
    e_mid = ao_ramp.color_ramp.elements.new(0.62)
    e_mid.color = (0.28, 0.31, 0.35, 1.0)                               # cool gunmetal iron midtone
    ao_ramp.color_ramp.elements[2].position = 0.94
    ao_ramp.color_ramp.elements[2].color = (0.50, 0.54, 0.59, 1.0)      # clean brushed raw steel (linear!)
    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

    # 2. Directional 3D Brushed Steel Streaks (high Z-frequency anisotropic grain in 3D space!)
    mp_brush = nt.nodes.new("ShaderNodeMapping")
    mp_brush.inputs["Scale"].default_value = (10.0, 10.0, 115.0)
    nt.links.new(tc.outputs["Object"], mp_brush.inputs["Vector"])

    n_brush = nt.nodes.new("ShaderNodeTexNoise")
    n_brush.inputs["Scale"].default_value = 2.6
    n_brush.inputs["Detail"].default_value = 10.0
    n_brush.inputs["Roughness"].default_value = 0.68
    nt.links.new(mp_brush.outputs["Vector"], n_brush.inputs["Vector"])

    # Subtle hammered / cast iron macro patina
    n_forged = nt.nodes.new("ShaderNodeTexNoise")
    n_forged.inputs["Scale"].default_value = 18.0
    n_forged.inputs["Detail"].default_value = 5.0
    n_forged.inputs["Roughness"].default_value = 0.58
    nt.links.new(tc.outputs["Object"], n_forged.inputs["Vector"])

    mix_grain = nt.nodes.new("ShaderNodeMix")
    mix_grain.data_type = "FLOAT"
    mix_grain.inputs["Factor"].default_value = 0.38
    nt.links.new(n_brush.outputs["Fac"], mix_grain.inputs["A"])
    nt.links.new(n_forged.outputs["Fac"], mix_grain.inputs["B"])

    steel_grain_ramp = nt.nodes.new("ShaderNodeValToRGB")
    steel_grain_ramp.color_ramp.elements[0].position = 0.25
    steel_grain_ramp.color_ramp.elements[0].color = (0.76, 0.78, 0.81, 1.0)
    steel_grain_ramp.color_ramp.elements[1].position = 0.78
    steel_grain_ramp.color_ramp.elements[1].color = (1.18, 1.20, 1.24, 1.0)
    nt.links.new(mix_grain.outputs["Result"], steel_grain_ramp.inputs["Fac"])

    mul_steel = nt.nodes.new("ShaderNodeMix")
    mul_steel.data_type = "RGBA"
    mul_steel.blend_type = "MULTIPLY"
    mul_steel.inputs["Factor"].default_value = 0.90
    nt.links.new(ao_ramp.outputs["Color"], mul_steel.inputs["A"])
    nt.links.new(steel_grain_ramp.outputs["Color"], mul_steel.inputs["B"])

    # 3. Burnished Silver/Chrome Edge Wear on high-curvature convex folds (Pointiness!)
    pt_ramp = nt.nodes.new("ShaderNodeValToRGB")
    pt_ramp.color_ramp.elements[0].position = 0.502
    pt_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    pt_ramp.color_ramp.elements[1].position = 0.560
    pt_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(geom.outputs["Pointiness"], pt_ramp.inputs["Fac"])

    math_ew = nt.nodes.new("ShaderNodeMath")
    math_ew.operation = "MULTIPLY"
    math_ew.inputs[1].default_value = 0.62
    nt.links.new(pt_ramp.outputs["Color"], math_ew.inputs[0])

    mix_edge = nt.nodes.new("ShaderNodeMix")
    mix_edge.data_type = "RGBA"
    mix_edge.blend_type = "MIX"
    mix_edge.inputs["B"].default_value = (0.80, 0.85, 0.92, 1.0)  # bright burnished chrome-steel ridge!
    nt.links.new(math_ew.outputs["Value"], mix_edge.inputs["Factor"])
    nt.links.new(mul_steel.outputs["Result"], mix_edge.inputs["A"])

    # 4. Subtle vertical metallic horizon gradient (Normal.Z) for unmistakable steel sheen even without HDRI
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    nz_ramp = nt.nodes.new("ShaderNodeValToRGB")
    nz_ramp.color_ramp.elements[0].position = 0.15
    nz_ramp.color_ramp.elements[0].color = (0.78, 0.80, 0.84, 1.0)
    e_h = nz_ramp.color_ramp.elements.new(0.55)
    e_h.color = (0.98, 1.00, 1.03, 1.0)
    nz_ramp.color_ramp.elements[2].position = 0.88
    nz_ramp.color_ramp.elements[2].color = (1.16, 1.19, 1.24, 1.0)
    nz_01 = nt.nodes.new("ShaderNodeMapRange")
    nz_01.inputs["From Min"].default_value = -1.0
    nz_01.inputs["From Max"].default_value = 1.0
    nt.links.new(sep_n.outputs["Z"], nz_01.inputs["Value"])
    nt.links.new(nz_01.outputs["Result"], nz_ramp.inputs["Fac"])

    mul_metal = nt.nodes.new("ShaderNodeMix")
    mul_metal.data_type = "RGBA"
    mul_metal.blend_type = "MULTIPLY"
    mul_metal.inputs["Factor"].default_value = 0.90
    nt.links.new(mix_edge.outputs["Result"], mul_metal.inputs["A"])
    nt.links.new(nz_ramp.outputs["Color"], mul_metal.inputs["B"])

    nt.links.new(mul_metal.outputs["Result"], emit.inputs["Color"])
    return mat


def build_blackmetal_bake_material():
    """
    Black Metal / Anodized Obsidian Titanium ("Metal Item") emission baker:
      - Pitch-black anodized obsidian crevices from true 3D Ambient Occlusion
      - Sleek dark anthracite-gunmetal metallic body with fine directional brushed titanium grain
      - Sharp smoked-pewter edge wear catching every convex jacket fold, collar lip & cargo crease
      - Designed for Three.js `metalness=0.94, roughness=0.22, envMapIntensity=2.05` (liquid obsidian steel!)
    """
    mat = bpy.data.materials.new("Bake_BlackMetal")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    # 1. Deep obsidian 3D Ambient Occlusion -> pitch-black recesses, sleek dark-gunmetal flats!
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.only_local = False
    ao.inputs["Distance"].default_value = 0.16

    ao_ramp = nt.nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.22
    ao_ramp.color_ramp.elements[0].color = (0.008, 0.009, 0.012, 1.0)  # abyssal black metal cavity
    e_mid = ao_ramp.color_ramp.elements.new(0.60)
    e_mid.color = (0.042, 0.046, 0.055, 1.0)                            # dark anodized obsidian steel
    ao_ramp.color_ramp.elements[2].position = 0.94
    ao_ramp.color_ramp.elements[2].color = (0.095, 0.104, 0.120, 1.0)   # dark smoked gunmetal highlight (linear!)
    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

    # 2. Ultra-fine directional anodized titanium micro-brushing
    mp_brush = nt.nodes.new("ShaderNodeMapping")
    mp_brush.inputs["Scale"].default_value = (12.0, 12.0, 140.0)
    nt.links.new(tc.outputs["Object"], mp_brush.inputs["Vector"])

    n_brush = nt.nodes.new("ShaderNodeTexNoise")
    n_brush.inputs["Scale"].default_value = 2.8
    n_brush.inputs["Detail"].default_value = 10.0
    n_brush.inputs["Roughness"].default_value = 0.65
    nt.links.new(mp_brush.outputs["Vector"], n_brush.inputs["Vector"])

    n_patina = nt.nodes.new("ShaderNodeTexNoise")
    n_patina.inputs["Scale"].default_value = 20.0
    n_patina.inputs["Detail"].default_value = 5.0
    n_patina.inputs["Roughness"].default_value = 0.55
    nt.links.new(tc.outputs["Object"], n_patina.inputs["Vector"])

    mix_grain = nt.nodes.new("ShaderNodeMix")
    mix_grain.data_type = "FLOAT"
    mix_grain.inputs["Factor"].default_value = 0.35
    nt.links.new(n_brush.outputs["Fac"], mix_grain.inputs["A"])
    nt.links.new(n_patina.outputs["Fac"], mix_grain.inputs["B"])

    grain_ramp = nt.nodes.new("ShaderNodeValToRGB")
    grain_ramp.color_ramp.elements[0].position = 0.25
    grain_ramp.color_ramp.elements[0].color = (0.72, 0.74, 0.78, 1.0)
    grain_ramp.color_ramp.elements[1].position = 0.78
    grain_ramp.color_ramp.elements[1].color = (1.25, 1.28, 1.34, 1.0)
    nt.links.new(mix_grain.outputs["Result"], grain_ramp.inputs["Fac"])

    mul_grain = nt.nodes.new("ShaderNodeMix")
    mul_grain.data_type = "RGBA"
    mul_grain.blend_type = "MULTIPLY"
    mul_grain.inputs["Factor"].default_value = 0.90
    nt.links.new(ao_ramp.outputs["Color"], mul_grain.inputs["A"])
    nt.links.new(grain_ramp.outputs["Color"], mul_grain.inputs["B"])

    # 3. Smoked gunmetal/pewter edge wear along crisp fold peaks so silhouette reads boldly!
    pt_ramp = nt.nodes.new("ShaderNodeValToRGB")
    pt_ramp.color_ramp.elements[0].position = 0.506
    pt_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    pt_ramp.color_ramp.elements[1].position = 0.562
    pt_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(geom.outputs["Pointiness"], pt_ramp.inputs["Fac"])

    math_ew = nt.nodes.new("ShaderNodeMath")
    math_ew.operation = "MULTIPLY"
    math_ew.inputs[1].default_value = 0.58
    nt.links.new(pt_ramp.outputs["Color"], math_ew.inputs[0])

    mix_edge = nt.nodes.new("ShaderNodeMix")
    mix_edge.data_type = "RGBA"
    mix_edge.blend_type = "MIX"
    mix_edge.inputs["B"].default_value = (0.28, 0.31, 0.36, 1.0)  # smoked pewter metallic ridge catch!
    nt.links.new(math_ew.outputs["Value"], mix_edge.inputs["Factor"])
    nt.links.new(mul_grain.outputs["Result"], mix_edge.inputs["A"])

    nt.links.new(mix_edge.outputs["Result"], emit.inputs["Color"])
    return mat


def bake_pack_for_blend(target, mat_kind, mat_builder, prefix, res=1024):
    """Open target blend, assign procedural 3D material to all 4 meshes, and bake EMIT onto each UVMap!"""
    t0 = time.time()
    print(f"\n==================== BAKING {mat_kind.upper()} -> {target['tag'].upper()} ====================")
    bpy.ops.wm.open_mainfile(filepath=target["blend"])
    _setup_cycles_bake_scene(samples=16)

    arm_obj = None
    part_objs = {}
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            arm_obj = obj
        elif obj.type == "MESH" and obj.name in dict(PART_ORDER):
            part_objs[obj.name] = obj
            obj.hide_render = False
            obj.hide_viewport = False

    # Assign a dedicated copy of the procedural shader to each part so each has its own target Image Texture node
    baked_paths = {}
    for obj_name, slot_key in PART_ORDER:
        obj = part_objs[obj_name]
        mat = mat_builder()
        mat.name = f"Bake_{mat_kind}_{slot_key}"
        obj.data.materials.clear()
        obj.data.materials.append(mat)

    for obj_name, slot_key in PART_ORDER:
        t_p = time.time()
        obj = part_objs[obj_name]
        mat = obj.data.materials[0]
        nt = mat.node_tree

        img = bpy.data.images.new(f"{prefix}_{slot_key}", width=res, height=res, alpha=False)
        img.colorspace_settings.name = "sRGB"

        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = img
        for n in nt.nodes:
            n.select = False
        tex_node.select = True
        nt.nodes.active = tex_node

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        bpy.ops.object.bake(type="EMIT", pass_filter={"EMIT"}, margin=16, use_clear=True)

        out_png = os.path.join(OUT_TEX_DIR, f"{prefix}_{slot_key}.png")
        img.filepath_raw = out_png
        img.file_format = "PNG"
        img.save()
        baked_paths[slot_key] = out_png
        kb = os.path.getsize(out_png) // 1024
        print(f"[Bake:{mat_kind:4s}:{slot_key:6s}] Saved {out_png} ({kb} KB) in {time.time() - t_p:.1f}s")

    if target["render_verify"]:
        uv_sheet = os.path.join(BRAIN_DIR, f"{prefix}_uvs_verify.png")
        wrap_mod.build_uv_contact_sheet(baked_paths, uv_sheet)

        # Apply baked textures to realistic preview PBR materials (Matte Clay vs Shiny Forged Iron!) & render 360°!
        for obj_name, slot_key in PART_ORDER:
            obj = part_objs[obj_name]
            mat = bpy.data.materials.new(f"Preview_{mat_kind}_{slot_key}")
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = nt.nodes.get("Principled BSDF")
            tn = nt.nodes.new("ShaderNodeTexImage")
            im = bpy.data.images.load(baked_paths[slot_key], check_existing=False)
            im.colorspace_settings.name = "sRGB"
            tn.image = im
            nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
            if mat_kind == "blackmetal":
                bsdf.inputs["Metallic"].default_value = 0.95
                bsdf.inputs["Roughness"].default_value = 0.21
                if "Emission Color" in bsdf.inputs:
                    nt.links.new(tn.outputs["Color"], bsdf.inputs["Emission Color"])
                    bsdf.inputs["Emission Strength"].default_value = 0.06
            elif mat_kind == "iron":
                bsdf.inputs["Metallic"].default_value = 0.90
                bsdf.inputs["Roughness"].default_value = 0.28
                if "Emission Color" in bsdf.inputs:
                    nt.links.new(tn.outputs["Color"], bsdf.inputs["Emission Color"])
                    bsdf.inputs["Emission Strength"].default_value = 0.14
            else:
                bsdf.inputs["Metallic"].default_value = 0.0
                bsdf.inputs["Roughness"].default_value = 0.86
                bsdf.inputs["Specular IOR Level"].default_value = 0.18
                if "Emission Color" in bsdf.inputs:
                    nt.links.new(tn.outputs["Color"], bsdf.inputs["Emission Color"])
                    bsdf.inputs["Emission Strength"].default_value = 0.16
            obj.data.materials.clear()
            obj.data.materials.append(mat)

        render_out = os.path.join(BRAIN_DIR, f"{prefix}_3d_verify.png")
        build_mod.render_verify_hy3d2(arm_obj, [part_objs[k] for k, _ in PART_ORDER], render_out)

    print(f"[Done:{mat_kind}:{target['tag']}] Finished in {time.time() - t0:.1f}s")


def generate_tileable_swatches(res=512):
    """
    Generate crisp seamless tileable `mat_sculpt_clay.png` & `mat_forged_iron.png` (512x512)
    for the 25-mesh modular Male/Female wardrobe and mix-and-match slots!
    """
    rng = np.random.default_rng(42)

    def periodic_fbm(H, W, freqs, weights, aniso_x=1.0, aniso_y=1.0):
        # Seamless periodic noise via FFT random phases!
        yy, xx = np.meshgrid(np.linspace(0, 2 * math.pi, H, endpoint=False), np.linspace(0, 2 * math.pi, W, endpoint=False), indexing="ij")
        acc = np.zeros((H, W), dtype=np.float32)
        for f, w in zip(freqs, weights):
            spec = np.zeros((H, W), dtype=np.complex64)
            fx_max = max(1, int(f * aniso_x))
            fy_max = max(1, int(f * aniso_y))
            for iy in range(-fy_max, fy_max + 1):
                for ix in range(-fx_max, fx_max + 1):
                    if ix == 0 and iy == 0:
                        continue
                    r2 = (ix / max(1e-4, fx_max)) ** 2 + (iy / max(1e-4, fy_max)) ** 2
                    if r2 <= 1.0:
                        phase = rng.uniform(0, 2 * math.pi)
                        amp = rng.normal(0, 1.0) / (1.0 + r2 * 2.0)
                        spec[iy % H, ix % W] = amp * np.exp(1j * phase)
            layer = np.fft.ifft2(spec).real.astype(np.float32)
            layer = (layer - layer.mean()) / (layer.std() + 1e-6)
            acc += layer * w
        acc = (acc - acc.mean()) / (acc.std() + 1e-6)
        return acc

    # 1. Seamless Sculpt Clay swatch
    c_macro = periodic_fbm(res, res, [4, 10], [0.65, 0.35])
    c_fine = rng.normal(0, 1.0, (res, res)).astype(np.float32)
    clay_val = np.clip(0.75 + 0.055 * c_macro + 0.018 * c_fine, 0.55, 0.90)
    clay_rgb = np.stack([
        np.clip(clay_val * 1.04, 0, 1),
        np.clip(clay_val * 0.99, 0, 1),
        np.clip(clay_val * 0.93, 0, 1),
    ], axis=2)

    # 2. Seamless Brushed Forged Iron swatch (horizontal brushed streaks + hammered iron variation!)
    i_brush = periodic_fbm(res, res, [6, 16], [0.55, 0.45], aniso_x=0.35, aniso_y=3.2)
    i_macro = periodic_fbm(res, res, [5, 12], [0.65, 0.35])
    i_micro = rng.normal(0, 1.0, (res, res)).astype(np.float32)
    # Smooth horizontal micro-streak blur
    i_streak = 0.25 * np.roll(i_micro, -2, axis=1) + 0.5 * i_micro + 0.25 * np.roll(i_micro, 2, axis=1)
    iron_val = np.clip(0.58 + 0.085 * i_brush + 0.055 * i_macro + 0.032 * i_streak, 0.28, 0.88)
    iron_rgb = np.stack([
        np.clip(iron_val * 0.95, 0, 1),
        np.clip(iron_val * 0.99, 0, 1),
        np.clip(iron_val * 1.05, 0, 1),
    ], axis=2)

    # 3. Seamless Black Metal (Anodized Obsidian Titanium) swatch
    bm_val = np.clip(0.24 + 0.055 * i_brush + 0.035 * i_macro + 0.022 * i_streak, 0.08, 0.44)
    bm_rgb = np.stack([
        np.clip(bm_val * 0.93, 0, 1),
        np.clip(bm_val * 0.98, 0, 1),
        np.clip(bm_val * 1.08, 0, 1),
    ], axis=2)

    for fname, arr in (
        ("mat_sculpt_clay.png", clay_rgb),
        ("mat_forged_iron.png", iron_rgb),
        ("mat_black_metal.png", bm_rgb),
    ):
        out_p = os.path.join(OUT_TEX_DIR, fname)
        rgba = np.ones((res, res, 4), dtype=np.float32)
        rgba[:, :, :3] = arr
        im = bpy.data.images.new(fname, width=res, height=res, alpha=False)
        im.colorspace_settings.name = "sRGB"
        im.pixels.foreach_set(rgba.ravel())
        im.filepath_raw = out_p
        im.file_format = "PNG"
        im.save()
        bpy.data.images.remove(im)
        print(f"[Swatch] Saved seamless {out_p} ({os.path.getsize(out_p) // 1024} KB)")


def main():
    only = os.environ.get("ONLY_MAT", "").strip().lower()
    generate_tileable_swatches(res=512)
    for target in TARGETS:
        if not only or only == "clay":
            bake_pack_for_blend(target, "clay", build_clay_bake_material, target["clay_prefix"], res=1024)
        if not only or only == "iron":
            bake_pack_for_blend(target, "iron", build_iron_bake_material, target["iron_prefix"], res=1024)
        if not only or only == "blackmetal":
            bake_pack_for_blend(target, "blackmetal", build_blackmetal_bake_material, target["blackmetal_prefix"], res=1024)


if __name__ == "__main__":
    main()
