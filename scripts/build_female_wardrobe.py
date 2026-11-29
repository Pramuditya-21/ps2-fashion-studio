import bpy
import os
import sys

# Reuse build_wardrobe_library logic adapted cleanly for female/scene.gltf proportions!
with open("/tmp/ps2-fashion-studio/scripts/build_wardrobe_library.py", "r") as f:
    src = f.read()

# Swap male -> female glTF & output filenames, and adjust Y depth slightly (0.87x) for female silhouette
src_f = src.replace("/tmp/psx_explore/male/scene.gltf", "/tmp/psx_explore/female/scene.gltf")
src_f = src_f.replace("gorpcore_wardrobe_male.glb", "gorpcore_wardrobe_female.glb")
src_f = src_f.replace("gorpcore_wardrobe_male.blend", "gorpcore_wardrobe_female.blend")
src_f = src_f.replace("wardrobe_3looks_verify.png", "wardrobe_3looks_female_verify.png")
src_f = src_f.replace(
    "return mathutils.Vector((xm * S, ym * S, zm * S))",
    "return mathutils.Vector((xm * 0.96 * S, ym * 0.87 * S, zm * S))"
)

exec(compile(src_f, "build_female_wardrobe.py", "exec"))
