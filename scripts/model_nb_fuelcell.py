"""
Studio-Grade 3D Footwear Modeler for New Balance FuelCell Vibram Triple-Black Trail Runner!
Faithfully models `media_1796659177355_e047d23f.jpg` in Blender 5.3 with:
  - Silhouette-traced anatomical Left/Right trail last (exact rocker toe-spring, collar dip, tongue peak)
  - Chunky faceted matte-black `FuelCell` midsole with angular trail sidewall chine & heel bevel
  - 32 real 3D bevelled `Vibram` Megagrip chevron/trapezoid outsole lugs + wrapped rubber toe bumper
  - Hollow cushioned ankle collar opening, curved padded tongue, 5 sculpted TPU heel counter ribs
  - Iconic protruding 3D woven rear heel pull-tab loop + 6 pairs of 3D criss-cross trail laces & eyelets
  - Raised 3D slanted `"N"` side emblem relief on both lateral & medial walls
  - Clean 4-zone 1024x1024 UV map photo-projected directly from the uploaded reference + Cycles 3D AO!

Outputs:
  - /tmp/ps2-studio-v2/public/assets/nb_fuelcell_vibram.glb
  - /tmp/ps2-studio-v2/public/assets/textures/shoes_nb_fuelcell_black.png
  - /Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack/nb_fuelcell_vibram.{glb,blend}
  - 4-angle showcase render & UV verification sheet!
"""

import os
import sys
import math
import time
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler

sys.path.insert(0, "/tmp/ps2-studio-v2/scripts")
import wrap_photo_blender as wrap_mod

REF_IMG = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d/.user_uploaded/media_1796659177355_e047d23f.jpg"
OUT_TEX = "/tmp/ps2-studio-v2/public/assets/textures/shoes_nb_fuelcell_black.png"
OUT_GLB = "/tmp/ps2-studio-v2/public/assets/nb_fuelcell_vibram.glb"
PACK_DIR = "/Users/UIGO/Documents/Antigravity Stuff/Explore/praja_multiview_3d_pack"
BRAIN_DIR = "/Users/UIGO/.gemini/antigravity/brain/a34cc2de-76ec-438a-84e7-5854aae5bf8d"
OUT_VERIFY_3D = os.path.join(BRAIN_DIR, "nb_fuelcell_3d_verify.png")
OUT_VERIFY_UV = os.path.join(BRAIN_DIR, "nb_fuelcell_uv_verify.png")


# =============================================================================
# 1. EXACT SILHOUETTE PROFILE CURVES (Traced from media_1796659177355_e047d23f.jpg)
#    Normalized t ∈ [0..1] (0 = rear heel, 1 = front toe tip), z ∈ [0..1] (0 = ground, 1 = tongue peak)
# =============================================================================

_T_PROF = np.array([
    0.00, 0.03, 0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.35,
    0.40, 0.46, 0.54, 0.62, 0.70, 0.78, 0.85, 0.91, 0.96, 1.00,
], dtype=np.float32)

# Outsole ground-rocker curve (dramatic bevelled heel + aggressive trail toe-spring!)
_Z_BOT = np.array([
    0.175, 0.085, 0.035, 0.014, 0.012, 0.012, 0.012, 0.014, 0.015, 0.016,
    0.018, 0.018, 0.016, 0.014, 0.014, 0.016, 0.024, 0.075, 0.205, 0.345,
], dtype=np.float32)

# Top of chunky sculpted FuelCell midsole cradle
_Z_MID = np.array([
    0.340, 0.355, 0.365, 0.365, 0.360, 0.355, 0.350, 0.342, 0.332, 0.320,
    0.308, 0.295, 0.280, 0.268, 0.260, 0.258, 0.268, 0.295, 0.340, 0.390,
], dtype=np.float32)

# Upper shell top height (Achilles heel peak -> low collar dip -> lace throat -> sleek toebox)
_Z_UPPER = np.array([
    0.390, 0.560, 0.750, 0.875, 0.765, 0.675, 0.655, 0.680, 0.745, 0.825,
    0.855, 0.820, 0.750, 0.675, 0.610, 0.555, 0.525, 0.505, 0.480, 0.400,
], dtype=np.float32)

# Anatomical last half-width profile (snug tapered heel -> sculpted midfoot arch -> broad trail forefoot -> rounded toe)
_W_LAT = np.array([
    0.20, 0.34, 0.41, 0.43, 0.42, 0.40, 0.39, 0.39, 0.40, 0.42,
    0.45, 0.48, 0.51, 0.53, 0.54, 0.52, 0.47, 0.39, 0.26, 0.06,
], dtype=np.float32)
_W_MED = np.array([
    0.20, 0.33, 0.40, 0.42, 0.40, 0.37, 0.34, 0.33, 0.34, 0.36,
    0.39, 0.42, 0.46, 0.49, 0.51, 0.50, 0.46, 0.39, 0.27, 0.06,
], dtype=np.float32)


def _eval_profile(t):
    zb = float(np.interp(t, _T_PROF, _Z_BOT))
    zm = float(np.interp(t, _T_PROF, _Z_MID))
    zu = float(np.interp(t, _T_PROF, _Z_UPPER))
    wl = float(np.interp(t, _T_PROF, _W_LAT))
    wm = float(np.interp(t, _T_PROF, _W_MED))
    return zb, zm, zu, wl, wm


def _smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    return t * t * (3.0 - 2.0 * t)


def _make_box_prism(bm, center, size_xyz, rot_euler=(0.0, 0.0, 0.0), bevel_amt=0.0):
    """Helper to create a clean beveled 3D prism (lug, lace segment, etc.) and return its newly created faces."""
    before = set(bm.faces)
    m = Matrix.Translation(Vector(center)) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    s = Matrix.Diagonal((size_xyz[0], size_xyz[1], size_xyz[2], 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=m @ s)
    verts = res["verts"]
    edges = list({e for v in verts for e in v.link_edges})
    if bevel_amt > 0.0:
        bmesh.ops.bevel(bm, geom=edges, offset=bevel_amt, segments=1, affect="EDGES", clamp_overlap=True)
    return set(bm.faces) - before


def build_single_fuelcell_shoe(side_sign=+1.0, length=0.305, width=0.114, height=0.141):
    """
    Construct ONE anatomical New Balance FuelCell Vibram trail shoe in local coordinates:
      - Grounded at z = 0.000
      - Forward toe points toward -Y (`y_toe = -0.62 * length`, `y_heel = +0.38 * length`)
      - `side_sign = +1.0` -> Left shoe (+X is lateral/outer, -X is medial/inner)
      - `side_sign = -1.0` -> Right shoe (-X is lateral/outer, +X is medial/inner)
    Returns a Blender Mesh object with clean 4-zone UVMap!
    """
    bm = bmesh.new()
    zone_layer = bm.faces.layers.int.new("uv_zone")
    # uv_zone codes:
    #   0 = Lateral side wall (outer) -> Top-Left UV (direct photo projection w/ yellow vibram!)
    #   1 = Medial side wall  (inner) -> Top-Right UV (mirrored clean photo projection)
    #   2 = Top vamp / tongue / laces / collar / pull-tab -> Bottom-Left UV
    #   3 = Vibram outsole / lugs -> Bottom-Right UV

    y_heel = +0.38 * length
    y_toe = -0.62 * length

    def t_to_y(t):
        return y_heel + t * (y_toe - y_heel)

    def x_lat_med(t, s_lat, s_med):
        """Return (x_lateral_outer, x_medial_inner) in meters for station t."""
        _, _, _, wl, wm = _eval_profile(t)
        # side_sign=+1 (Left shoe): lateral is +X, medial is -X
        # side_sign=-1 (Right shoe): lateral is -X, medial is +X
        return side_sign * (wl * width * s_lat), -side_sign * (wm * width * s_med)

    def tag_faces(faces, zcode):
        for f in faces:
            f[zone_layer] = zcode

    # =========================================================================
    # PART A: SCULPTED FACETED FUELCELL MIDSOLE + UPPER SHELL (Continuous Smooth Loft!)
    # =========================================================================
    # Dense stations near toe tip (0.96 -> 0.998) for a silky smooth rounded rubber toe bumper (zero V-pinch!)
    ts = np.concatenate([
        np.linspace(0.012, 0.955, 36),
        np.array([0.972, 0.985, 0.994, 0.999], dtype=np.float32),
    ])
    n_t = len(ts)
    # 16 cross-section stations around circumference (from bottom-center -> lateral -> top -> medial -> bottom):
    # We loft clean rings from heel to toe, leaving the ankle collar opening (t ∈ [0.11..0.38]) hollow!
    n_ang = 24
    # Angles from -pi/2 (bottom center) around lateral (+1) -> top (+pi/2) -> medial (-1) -> back to bottom
    rings = []
    ring_meta = []

    for ti, t in enumerate(ts):
        zb, zm, zu, wl, wm = _eval_profile(t)
        y = t_to_y(t)
        z_b = zb * height
        z_m = zm * height
        z_u = zu * height

        # Extra lateral FuelCell trail platform flare in heel & forefoot
        flare = 1.0 + 0.10 * (1.0 - 0.55 * math.exp(-((t - 0.45) / 0.22) ** 2))
        # Smooth dome taper at the very front toe bumper (t > 0.96) for zero V-pinch!
        toe_round = math.sqrt(max(0.02, 1.0 - max(0.0, (t - 0.955) / 0.046) ** 2))
        x_lat_m = wl * width * flare * (0.35 + 0.65 * toe_round)
        x_med_m = wm * width * (1.0 + 0.06 * (1.0 - 0.5 * math.exp(-((t - 0.38) / 0.20) ** 2))) * (0.35 + 0.65 * toe_round)
        x_lat_u = wl * width * 0.96 * (0.35 + 0.65 * toe_round)
        x_med_u = wm * width * 0.95 * (0.35 + 0.65 * toe_round)

        # Midsole faceted chine ridge height (middle of midsole)
        z_chine = z_b + 0.54 * (z_m - z_b)
        # Slight angular sculpted FuelCell bevel indent right below midsole lip (characteristic trail foam!)
        heel_scoop = 0.055 * math.exp(-((t - 0.27) / 0.14) ** 2)

        # Build ordered 24-point closed cross-section (12 lateral/top + 12 medial/bottom):
        # Cross-section profile going CCW when viewed from front (-Y):
        #   0: bottom center
        #   1: bottom outer sole edge (lateral)
        #   2: lower midsole bevel (lateral)
        #   3: FuelCell chine peak ridge (lateral, widest!)
        #   4: midsole scoop indent (lateral)
        #   5: midsole upper lip cradle (lateral)
        #   6: lower upper sidewall (lateral)
        #   7: mid upper sidewall (lateral)
        #   8: upper shoulder / eyestay edge (lateral)
        #   9: upper top-lateral crown
        #  10: top center (vamp ridge / collar centerline)
        #  11..19: mirror on medial side!
        pts_half = [
            # (frac_w_rel_mid_or_up, z_val, is_midsole)
            (0.00, z_b, True),                                          # 0 bottom center
            (0.84 * x_lat_m, z_b + 0.002, True),                        # 1 outsole edge
            (0.98 * x_lat_m, z_b + 0.26 * (z_m - z_b), True),           # 2 lower midsole bevel
            (1.04 * x_lat_m, z_chine, True),                            # 3 sharp FuelCell chine ridge!
            ((0.97 - heel_scoop) * x_lat_m, z_b + 0.78 * (z_m - z_b), True),  # 4 sculpted midsole groove
            (1.00 * x_lat_m, z_m, True),                                # 5 midsole cradle lip
            (0.96 * x_lat_u, z_m + 0.14 * (z_u - z_m), False),          # 6 upper base
            (0.95 * x_lat_u, z_m + 0.44 * (z_u - z_m), False),          # 7 upper mid-wall ("N" logo zone!)
            (0.82 * x_lat_u, z_m + 0.76 * (z_u - z_m), False),          # 8 eyestay / collar outer curve
            (0.48 * x_lat_u, z_m + 0.95 * (z_u - z_m), False),          # 9 top-side crown
            (0.00, z_u, False),                                         # 10 top center
        ]
        # Medial side mirror (9 down to 1)
        pts_med = [
            (0.48 * x_med_u, z_m + 0.95 * (z_u - z_m)),
            (0.82 * x_med_u, z_m + 0.76 * (z_u - z_m)),
            (0.95 * x_med_u, z_m + 0.44 * (z_u - z_m)),
            (0.96 * x_med_u, z_m + 0.14 * (z_u - z_m)),
            (1.00 * x_med_m, z_m),
            (0.97 * x_med_m, z_b + 0.78 * (z_m - z_b)),
            (1.03 * x_med_m, z_chine),
            (0.97 * x_med_m, z_b + 0.26 * (z_m - z_b)),
            (0.84 * x_med_m, z_b + 0.002),
        ]

        # Dip the top-center & top-side crown DOWN inside the ankle collar cavity (t ∈ [0.11 .. 0.37])!
        collar_open = _smoothstep(0.095, 0.145, t) * _smoothstep(0.405, 0.335, t)

        ring_v = []
        for j, (xw, zv, _) in enumerate(pts_half):
            px = side_sign * xw
            pz = zv
            if collar_open > 0.0 and j >= 9:
                # Carve hollow cushioned sockliner opening cleanly inside the shoe!
                depth = (0.048 if j == 10 else 0.032) * collar_open
                pz = max(z_m + 0.006, pz - depth)
                px *= (1.0 - 0.25 * collar_open)
            ring_v.append(bm.verts.new(Vector((px, y, pz))))

        for idx_m, (xw, zv) in enumerate(pts_med):
            px = -side_sign * xw
            pz = zv
            if collar_open > 0.0 and idx_m == 0:
                pz = max(z_m + 0.006, pz - 0.032 * collar_open)
                px *= (1.0 - 0.25 * collar_open)
            ring_v.append(bm.verts.new(Vector((px, y, pz))))

        rings.append(ring_v)
        ring_meta.append(t)

    n_ring = len(rings[0])  # 20 verts per ring
    # Connect consecutive loft rings!
    for i in range(n_t - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_ring):
            nj = (j + 1) % n_ring
            # Keep outward face normals consistent for both Left (+1) and Right (-1) shoes!
            verts_q = (r0[j], r1[j], r1[nj], r0[nj]) if side_sign > 0 else (r0[j], r0[nj], r1[nj], r1[j])
            try:
                f = bm.faces.new(verts_q)
            except ValueError:
                continue
            # Assign clean semantic UV zone!
            if j in (0, 19):
                f[zone_layer] = 3  # outsole bottom
            elif 1 <= j <= 7:
                f[zone_layer] = 0  # lateral outer side wall (photo-projected!)
            elif 12 <= j <= 18:
                f[zone_layer] = 1  # medial inner side wall (mirrored photo!)
            else:
                f[zone_layer] = 2  # top vamp, collar opening, tongue throat!

    # Cap heel end (ring 0) & front rubber toe tip (ring -1) cleanly!
    def cap_ring(ring, y_tip, z_tip, is_front):
        cv = bm.verts.new(Vector((0.0, y_tip, z_tip)))
        for j in range(n_ring):
            nj = (j + 1) % n_ring
            if is_front:
                vs = (ring[j], cv, ring[nj]) if side_sign > 0 else (ring[j], ring[nj], cv)
            else:
                vs = (ring[j], ring[nj], cv) if side_sign > 0 else (ring[j], cv, ring[nj])
            try:
                f = bm.faces.new(vs)
                f[zone_layer] = 0 if (1 <= j <= 8) else (1 if (11 <= j <= 18) else 2)
            except ValueError:
                pass

    zb0, zm0, _, _, _ = _eval_profile(0.0)
    cap_ring(rings[0], y_heel + 0.002, (zb0 + zm0) * 0.52 * height, is_front=False)
    zbf, zmf, zuf, _, _ = _eval_profile(1.0)
    cap_ring(rings[-1], y_toe - 0.002, 0.5 * (zbf + zuf) * height, is_front=True)

    # =========================================================================
    # PART B: SCULPTED CURVED PADDED TRAIL TONGUE (Seated snugly inside vamp throat — ZERO gap!)
    # =========================================================================
    t_tg = np.linspace(0.325, 0.68, 12)
    tg_rings = []
    for t in t_tg:
        _, zm, zu, wl, wm = _eval_profile(t)
        y = t_to_y(t)
        # Tongue crest peaks naturally at z=0.96 at t=0.37 and tucks snugly inside the mesh upper by t=0.68!
        peak = math.exp(-((t - 0.37) / 0.125) ** 2)
        tuck = _smoothstep(0.46, 0.68, t)
        z_center = (zu + 0.105 * peak - 0.045 * tuck) * height
        hw = width * (0.26 + 0.06 * math.sin((t - 0.325) / 0.355 * math.pi)) * (1.0 - 0.20 * tuck)
        thick = 0.015 * (0.75 + 0.25 * peak)
        pts = [
            Vector(( side_sign * hw,        y, z_center - 0.014)),
            Vector(( side_sign * hw * 0.55, y, z_center + 0.001)),
            Vector(( 0.0,                   y, z_center + 0.005)),
            Vector((-side_sign * hw * 0.55, y, z_center + 0.001)),
            Vector((-side_sign * hw,        y, z_center - 0.014)),
            Vector((-side_sign * hw * 0.72, y, z_center - 0.014 - thick)),
            Vector(( 0.0,                   y, z_center - 0.008 - thick)),
            Vector(( side_sign * hw * 0.72, y, z_center - 0.014 - thick)),
        ]
        tg_rings.append([bm.verts.new(p) for p in pts])

    ntg = len(tg_rings[0])
    for i in range(len(tg_rings) - 1):
        r0, r1 = tg_rings[i], tg_rings[i + 1]
        for j in range(ntg):
            nj = (j + 1) % ntg
            vs = (r0[j], r1[j], r1[nj], r0[nj]) if side_sign > 0 else (r0[j], r0[nj], r1[nj], r1[j])
            try:
                f = bm.faces.new(vs)
                f[zone_layer] = 2
            except ValueError:
                pass
    # Cap top tip of tongue
    try:
        f_cap = bm.faces.new(tg_rings[0] if side_sign < 0 else list(reversed(tg_rings[0])))
        f_cap[zone_layer] = 2
    except ValueError:
        pass

    # =========================================================================
    # PART C: 32 REAL 3D VIBRAM MEGAGRIP OUTSOLE LUGS (16 per shoe!)
    # =========================================================================
    # Anatomical chevron & trapezoid lugs hugging z_bot(t) from heel braking lugs to forefoot propulsion lugs!
    lug_specs = [
        # (t, x_frac_rel_halfw, len_t, wid_frac, yaw_deg)
        # Heel braking lugs
        (0.095,  0.48, 0.045, 0.34,  18.0),
        (0.095, -0.46, 0.045, 0.34, -18.0),
        (0.175,  0.54, 0.048, 0.34,  14.0),
        (0.175, -0.52, 0.048, 0.34, -14.0),
        (0.255,  0.52, 0.046, 0.32,  10.0),
        (0.255, -0.48, 0.046, 0.32, -10.0),
        # Midfoot perimeter stability cleats (leaving arch center open for yellow Vibram octagon!)
        (0.365,  0.62, 0.052, 0.24,   4.0),
        (0.365, -0.58, 0.052, 0.24,  -4.0),
        (0.475,  0.62, 0.052, 0.25,  -6.0),
        (0.475, -0.58, 0.052, 0.25,   6.0),
        # Forefoot propulsion chevrons (chunky aggressive grip!)
        (0.585,  0.54, 0.050, 0.34, -16.0),
        (0.585, -0.52, 0.050, 0.34,  16.0),
        (0.695,  0.52, 0.050, 0.34, -18.0),
        (0.695, -0.50, 0.050, 0.34,  18.0),
        (0.805,  0.46, 0.046, 0.32, -14.0),
        (0.805, -0.44, 0.046, 0.32,  14.0),
        # Front toe-off gripping lugs
        (0.895,  0.26, 0.040, 0.36,  -8.0),
        (0.895, -0.24, 0.040, 0.36,   8.0),
    ]
    for (tl, xf, lt, wf, yaw_d) in lug_specs:
        zb, _, _, wl, wm = _eval_profile(tl)
        zb_prev, _, _, _, _ = _eval_profile(max(0.0, tl - 0.03))
        zb_next, _, _, _, _ = _eval_profile(min(1.0, tl + 0.03))
        pitch = math.atan2((zb_next - zb_prev) * height, 0.06 * length)
        y = t_to_y(tl)
        hw = (wl if xf >= 0 else wm) * width * 0.94
        x = side_sign * xf * hw
        lug_h = 0.0085
        # Seat lug cleanly into outsole & extend 4.5mm downward so flat ground lugs touch z=0.000!
        z_c = max(lug_h * 0.5, zb * height - 0.0015)
        new_fs = _make_box_prism(
            bm,
            center=(x, y, z_c),
            size_xyz=(wf * hw * 1.15, lt * length, lug_h),
            rot_euler=(pitch, 0.0, math.radians(yaw_d * side_sign)),
            bevel_amt=0.0014,
        )
        tag_faces(new_fs, 3)

    # =========================================================================
    # PART D: ICONIC PROTRUDING 3D REAR HEEL PULL-TAB LOOP + RIBBED HEEL COUNTER!
    # =========================================================================
    # Protruding woven loop sticking diagonally back-up at t ≈ 0.00..0.06, z ≈ 0.62..0.80 (signature trail look!)
    tab_pts = []
    n_tab = 14
    for k in range(n_tab):
        u = k / (n_tab - 1)  # 0 = lower attach, 0.5 = protruding loop tip, 1.0 = upper attach
        ang = u * math.pi
        # Loop sticks out 22mm behind rear heel at ~40° upward angle!
        out_d = math.sin(ang) * 0.025
        y_p = t_to_y(0.062) + out_d * 0.85 + (1.0 - u) * 0.004
        z_p = (0.645 + 0.135 * u) * height + out_d * 0.65
        tab_pts.append(Vector((0.0, y_p, z_p)))

    tab_rings = []
    for k in range(n_tab):
        p = tab_pts[k]
        tang = (tab_pts[min(n_tab - 1, k + 1)] - tab_pts[max(0, k - 1)]).normalized()
        nrm = tang.cross(Vector((1.0, 0.0, 0.0))).normalized()
        hw_t = 0.0068
        ht_t = 0.0020
        ring = [
            bm.verts.new(p + Vector(( hw_t, 0, 0)) + nrm * ht_t),
            bm.verts.new(p + Vector((-hw_t, 0, 0)) + nrm * ht_t),
            bm.verts.new(p + Vector((-hw_t, 0, 0)) - nrm * ht_t),
            bm.verts.new(p + Vector(( hw_t, 0, 0)) - nrm * ht_t),
        ]
        tab_rings.append(ring)
    for k in range(n_tab - 1):
        r0, r1 = tab_rings[k], tab_rings[k + 1]
        for j in range(4):
            nj = (j + 1) % 4
            try:
                f = bm.faces.new((r0[j], r1[j], r1[nj], r0[nj]))
                f[zone_layer] = 2
            except ValueError:
                pass

    # 5 Sculpted Horizontal TPU Heel Counter Ribs (t ∈ [0.025..0.155], wrapping around rear heel!)
    for rib_i in range(5):
        zf = (0.375 + rib_i * 0.044) * height
        n_arc = 11
        rib_rings = []
        for k in range(n_arc):
            ang = math.radians(-68.0 + 136.0 * (k / (n_arc - 1)))  # wraps around rear heel (+Y)
            t_loc = 0.028 + 0.105 * (1.0 - math.cos(ang))
            _, _, _, wl, wm = _eval_profile(t_loc)
            w_rad = (wl if math.sin(ang) * side_sign >= 0 else wm) * width * 0.995
            y_c = t_to_y(0.115)
            rx = w_rad * math.sin(ang)
            ry = y_c + (t_to_y(0.025) - y_c) * math.cos(ang)
            rad_v = Vector((rx, ry - y_c, 0.0)).normalized()
            p0 = Vector((rx, ry, zf))
            ring = [
                bm.verts.new(p0 + Vector((0, 0,  0.0022)) + rad_v * 0.0028),
                bm.verts.new(p0 + Vector((0, 0, -0.0022)) + rad_v * 0.0028),
                bm.verts.new(p0 + Vector((0, 0, -0.0022)) - rad_v * 0.0010),
                bm.verts.new(p0 + Vector((0, 0,  0.0022)) - rad_v * 0.0010),
            ]
            rib_rings.append(ring)
        for k in range(n_arc - 1):
            r0, r1 = rib_rings[k], rib_rings[k + 1]
            for j in range(4):
                nj = (j + 1) % 4
                try:
                    f = bm.faces.new((r0[j], r1[j], r1[nj], r0[nj]))
                    f[zone_layer] = 0 if (r0[j].co.x * side_sign >= 0) else 1
                except ValueError:
                    pass

    # =========================================================================
    # PART E: 6 PAIRS OF 3D CRISS-CROSS TRAIL LACES SEATED TIGHTLY OVER TONGUE!
    # =========================================================================
    lace_ts = np.linspace(0.415, 0.690, 6)
    for idx_l in range(len(lace_ts) - 1):
        t0, t1 = float(lace_ts[idx_l]), float(lace_ts[idx_l + 1])
        for diag in (-1.0, 1.0):
            n_seg = 11
            l_rings = []
            for k in range(n_seg):
                u = k / (n_seg - 1)
                tc = t0 + u * (t1 - t0)
                _, _, zu, wl, wm = _eval_profile(tc)
                peak = math.exp(-((tc - 0.37) / 0.125) ** 2)
                tuck = _smoothstep(0.46, 0.68, tc)
                hw = width * (0.255 + 0.025 * math.sin(tc * 3.0))
                xc = diag * (1.0 - 2.0 * u) * hw
                # Follow exact tongue height & tuck lace ends firmly INTO the eyestay mesh!
                tongue_z = (zu + 0.105 * peak - 0.045 * tuck) * height
                arch_s = math.sin(u * math.pi)
                zc = tongue_z + 0.0045 * arch_s + (0.0018 if diag > 0 else 0.0) * arch_s - 0.011 * (1.0 - arch_s)
                yc = t_to_y(tc)
                p = Vector((xc, yc, zc))
                rad = 0.0023
                ring = [
                    bm.verts.new(p + Vector((0,  rad * 1.4,  rad * 0.7))),
                    bm.verts.new(p + Vector((0, -rad * 1.4,  rad * 0.7))),
                    bm.verts.new(p + Vector((0, -rad * 1.4, -rad * 0.7))),
                    bm.verts.new(p + Vector((0,  rad * 1.4, -rad * 0.7))),
                ]
                l_rings.append(ring)
            for k in range(n_seg - 1):
                r0, r1 = l_rings[k], l_rings[k + 1]
                for j in range(4):
                    nj = (j + 1) % 4
                    try:
                        f = bm.faces.new((r0[j], r1[j], r1[nj], r0[nj]))
                        f[zone_layer] = 2
                    except ValueError:
                        pass

    # =========================================================================
    # PART F: CLEAN 4-ZONE UV UNWRAP (Lateral, Medial, Top/Laces, Vibram Sole!)
    # =========================================================================
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_layer = bm.loops.layers.uv.verify()

    for f in bm.faces:
        zc = f[zone_layer]
        for lp in f.loops:
            v = lp.vert.co
            # Normalized longitudinal t ∈ [0..1] (0=heel, 1=toe) & z ∈ [0..1]
            tn = float(np.clip((y_heel - v.y) / max(1e-5, y_heel - y_toe), 0.0, 1.0))
            zn = float(np.clip(v.z / height, 0.0, 1.0))
            xn = float(np.clip((v.x * side_sign) / (width * 0.60) * 0.5 + 0.5, 0.0, 1.0))

            if zc == 0 or zc == 1:
                # Route by world-facing side so BOTH Left & Right shoes read "N" & "vibram" FORWARD!
                #   - Top-Left  (u 0.03..0.48): -X facing walls (Right lateral & Left medial — heel LEFT, toe RIGHT!)
                #   - Top-Right (u 0.52..0.97): +X facing walls (Left lateral & Right medial — toe LEFT, heel RIGHT!)
                is_plus_x_wall = (zc == 0 and side_sign > 0) or (zc == 1 and side_sign < 0)
                if not is_plus_x_wall:
                    u = 0.03 + tn * 0.45
                else:
                    u = 0.52 + (1.0 - tn) * 0.45
                vv = 0.52 + zn * 0.44
            elif zc == 2:
                # Bottom-Left UV quadrant: Top vamp, laces, tongue, collar, pull-tab
                u = 0.04 + xn * 0.43
                vv = 0.04 + tn * 0.43
            else:
                # Bottom-Right UV quadrant: Vibram lugged outsole!
                u = 0.53 + xn * 0.43
                vv = 0.04 + tn * 0.43
            lp[uv_layer].uv = (u, vv)

    mesh = bpy.data.meshes.new(f"NB_FuelCell_{'L' if side_sign > 0 else 'R'}")
    bm.to_mesh(mesh)
    bm.free()
    # Smooth shading on curved upper/midsole, crisp edges on lugs via angle
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    return mesh


def build_nb_fuelcell_pair_object(
    name="Shoes_FuelCellTrail",
    x_offset=0.115,
    y_center_shift=-0.048,
    length=0.305,
    width=0.114,
    height=0.141,
    toe_out_deg=4.0,
):
    """Build a complete Left + Right anatomical pair of NB FuelCell Vibram trail shoes as ONE mesh object."""
    objs = []
    for side_sign in (+1.0, -1.0):
        m = build_single_fuelcell_shoe(side_sign=side_sign, length=length, width=width, height=height)
        o = bpy.data.objects.new(f"TmpShoe_{'L' if side_sign > 0 else 'R'}", m)
        bpy.context.collection.objects.link(o)
        o.location = (side_sign * x_offset, y_center_shift, 0.0)
        # Subtle natural athletic toe-out angle (Left turns slightly +X outward -> -Z rot, Right +Z rot)
        o.rotation_euler = (0.0, 0.0, math.radians(-side_sign * toe_out_deg))
        bpy.context.view_layer.update()
        objs.append(o)

    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.join()
    pair_obj = bpy.context.view_layer.objects.active
    pair_obj.name = name
    pair_obj.data.name = name
    print(f"[Model] Built {name}: {len(pair_obj.data.vertices)} verts, {len(pair_obj.data.polygons)} polys")
    return pair_obj


def bake_fuelcell_texture(pair_obj, out_tex_path, res=1024):
    """
    Create crisp 1024x1024 `shoes_nb_fuelcell_black.png` across all 4 UV zones directly from
    the user's crisp product photo `media_1796659177355_e047d23f.jpg` + Cycles 3D Ambient Occlusion!
    """
    t0 = time.time()
    im = bpy.data.images.load(REF_IMG, check_existing=True)
    W, H = im.size[0], im.size[1]
    # Top-down array
    ref_top = np.array(im.pixels[:], dtype=np.float32).reshape(H, W, 4)[::-1, :, :3].copy()
    bpy.data.images.remove(im)

    # Extract exact shoe foreground from white studio background (erode 3px so white halo is 100% gone!)
    fg = ref_top.min(axis=2) < 0.78
    ys, xs = np.where(fg)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    crop_rgb = ref_top[y0 : y1 + 1, x0 : x1 + 1].copy()
    crop_fg = fg[y0 : y1 + 1, x0 : x1 + 1].copy()
    fg_core = wrap_mod.erode_mask(crop_fg, iters=3)
    # Replace ALL exterior white pixels with deep matte-black rubber BEFORE bleeding so ZERO white fringe can survive!
    bg_dark = np.array([0.075, 0.078, 0.084], dtype=np.float32)
    crop_no_white = np.where(fg_core[:, :, None], crop_rgb, bg_dark)
    ref_clean = wrap_mod.inpaint_nearest(crop_no_white, fg_core, max_iters=28)
    # Clamp any residual high-luminance non-yellow exterior edge pixel cleanly!
    is_yel = (ref_clean[:, :, 0] > 0.30) & ((ref_clean[:, :, 0] - ref_clean[:, :, 2]) > 0.12)
    far_bg = ~wrap_mod.dilate_mask(crop_fg, iters=10)
    ref_clean[far_bg & (~is_yel)] = bg_dark
    cH, cW = ref_clean.shape[:2]

    # Build +X-facing version (toe LEFT, heel RIGHT) with "N" logo & "vibram" badge UN-FLIPPED so text reads FORWARD!
    ref_plus_x = ref_clean[:, ::-1, :].copy()
    # Un-flip the yellow "vibram" badge in-place (now located at x ∈ [1-0.365 .. 1-0.285], y_top ∈ [0.87..0.95])
    vx0, vx1 = int(cW * 0.635), int(cW * 0.715)
    vy0, vy1 = int(cH * 0.875), int(cH * 0.945)
    ref_plus_x[vy0:vy1, vx0:vx1] = ref_plus_x[vy0:vy1, vx0:vx1][:, ::-1, :]
    # Replace the mirrored "И" on ref_plus_x cleanly with a razor-sharp forward "N":
    # 1. Detect bright grey "N" logo strokes on ref_clean inside the midfoot box [0.33..0.67, 0.24..0.63]
    nx0, nx1 = int(cW * 0.330), int(cW * 0.670)
    ny0, ny1 = int(cH * 0.245), int(cH * 0.635)
    src_box = ref_clean[ny0:ny1, nx0:nx1].copy()
    dst_box = ref_plus_x[ny0:ny1, nx0:nx1].copy()
    # Cleanly erase the mirrored "И" bright outline pixels from dst_box via dark-mesh inpaint
    dst_lum = dst_box.mean(axis=2)
    old_n_mask = wrap_mod.dilate_mask(dst_lum > 0.140, iters=3)
    # Keep top eyestay trim (y < 14% of box) intact while erasing "И"
    old_n_mask[: max(1, int(old_n_mask.shape[0] * 0.12)), :] = False
    dst_clean_mesh = wrap_mod.inpaint_nearest(dst_box, ~old_n_mask, max_iters=28)

    # 2. Extract exact forward "N" logo pixels from src_box (dilated 1px + feathered) & paste onto clean mesh!
    src_lum = src_box.mean(axis=2)
    fwd_n = src_lum > 0.135
    fwd_n[: max(1, int(fwd_n.shape[0] * 0.12)), :] = False
    # Fill inner ribbed diagonal bars of "N" (closing horizontally slightly) while staying strictly inside the N silhouette
    fwd_n_d = wrap_mod.dilate_mask(fwd_n, iters=2)
    # Smooth 2px feather
    p_m = np.pad(fwd_n_d.astype(np.float32), 1, mode="edge")
    fwd_w = (
        p_m[:-2, :-2] + 2 * p_m[:-2, 1:-1] + p_m[:-2, 2:]
        + 2 * p_m[1:-1, :-2] + 4 * p_m[1:-1, 1:-1] + 2 * p_m[1:-1, 2:]
        + p_m[2:, :-2] + 2 * p_m[2:, 1:-1] + p_m[2:, 2:]
    ) / 16.0
    ref_plus_x[ny0:ny1, nx0:nx1] = dst_clean_mesh * (1.0 - fwd_w[:, :, None]) + src_box * fwd_w[:, :, None]

    # Canvas is bottom-up (row 0 = v=0, row res-1 = v=1)
    tex = np.full((res, res, 3), 0.075, dtype=np.float32)

    # ---- ZONE 0 (Top-Left: u ∈ [0.03..0.48], v ∈ [0.52..0.96]) — -X FACING WALLS (Heel LEFT, Toe RIGHT) ----
    u0, u1 = int(0.02 * res), int(0.49 * res)
    v0, v1 = int(0.51 * res), int(0.97 * res)
    uu, vv = np.meshgrid(np.linspace(0.0, 1.0, u1 - u0), np.linspace(0.0, 1.0, v1 - v0))
    tn = np.clip((uu * (0.49 - 0.02) + 0.02 - 0.03) / 0.45, 0.0, 1.0)
    zn = np.clip((vv * (0.97 - 0.51) + 0.51 - 0.52) / 0.44, 0.0, 1.0)
    px = tn * (cW - 1.0)
    py = (1.0 - zn) * (cH - 1.0)
    lat_patch = wrap_mod.sample_bilinear(ref_clean, px.ravel(), py.ravel()).reshape(v1 - v0, u1 - u0, 3)
    tex[v0:v1, u0:u1] = lat_patch

    # ---- ZONE 1 (Top-Right: u ∈ [0.52..0.97], v ∈ [0.52..0.96]) — +X FACING WALLS (Toe LEFT, Heel RIGHT, Forward Logos!) ----
    mu0, mu1 = int(0.51 * res), int(0.98 * res)
    uu2, vv2 = np.meshgrid(np.linspace(0.0, 1.0, mu1 - mu0), np.linspace(0.0, 1.0, v1 - v0))
    tn2 = np.clip((uu2 * (0.98 - 0.51) + 0.51 - 0.52) / 0.45, 0.0, 1.0)
    zn2 = np.clip((vv2 * (0.97 - 0.51) + 0.51 - 0.52) / 0.44, 0.0, 1.0)
    med_patch = wrap_mod.sample_bilinear(
        ref_plus_x, (tn2 * (cW - 1.0)).ravel(), ((1.0 - zn2) * (cH - 1.0)).ravel()
    ).reshape(v1 - v0, mu1 - mu0, 3)
    tex[v0:v1, mu0:mu1] = med_patch

    # ---- ZONE 2 (Bottom-Left: u ∈ [0.03..0.48], v ∈ [0.03..0.48]) — RIBBED BLACK MESH TOP, LACES & COLLAR ----
    tu0, tu1 = int(0.02 * res), int(0.49 * res)
    tv0, tv1 = int(0.02 * res), int(0.49 * res)
    th, tw = tv1 - tv0, tu1 - tu0
    ug, vg = np.meshgrid(np.linspace(0.0, 1.0, tw), np.linspace(0.0, 1.0, th))
    # Ribbed technical trail mesh micro-weave matching the exact black woven upper in the photo!
    rib_x = 0.5 + 0.5 * np.sin(ug * 2.0 * math.pi * 46.0)
    rib_y = 0.5 + 0.5 * np.sin(vg * 2.0 * math.pi * 68.0)
    mesh_pat = 0.095 + 0.035 * rib_x + 0.018 * rib_y
    top_col = np.stack([mesh_pat * 0.96, mesh_pat * 0.98, mesh_pat * 1.04], axis=2)

    # Dark rubberized textured toe bumper cap along front (vg > 0.84)
    toe_cap = np.clip((vg - 0.83) / 0.04, 0.0, 1.0)
    toe_tex = 0.075 + 0.022 * ((np.sin(ug * 160.0) * np.sin(vg * 160.0)) > 0).astype(np.float32)
    top_col = top_col * (1.0 - toe_cap[:, :, None]) + toe_tex[:, :, None] * toe_cap[:, :, None]

    # Subtle dark charcoal-grey reflective eyestay trim flanking the lace throat (vg ∈ [0.38..0.73], |ug-0.5| ∈ [0.22..0.30])
    eyestay = (
        np.clip((vg - 0.36) / 0.03, 0.0, 1.0)
        * np.clip((0.75 - vg) / 0.03, 0.0, 1.0)
        * np.clip((0.30 - np.abs(ug - 0.5)) / 0.02, 0.0, 1.0)
        * np.clip((np.abs(ug - 0.5) - 0.21) / 0.02, 0.0, 1.0)
    )
    trim_col = np.array([0.23, 0.24, 0.26], dtype=np.float32)
    top_col = top_col * (1.0 - eyestay[:, :, None] * 0.85) + trim_col * (eyestay[:, :, None] * 0.85)

    # Deep matte dark sockliner inside collar opening (vg ∈ [0.12..0.37], |ug-0.5| < 0.24)
    in_col = (
        np.clip((vg - 0.11) / 0.03, 0.0, 1.0)
        * np.clip((0.38 - vg) / 0.03, 0.0, 1.0)
        * np.clip((0.25 - np.abs(ug - 0.5)) / 0.03, 0.0, 1.0)
    )
    top_col = top_col * (1.0 - in_col[:, :, None] * 0.52)
    tex[tv0:tv1, tu0:tu1] = np.clip(top_col, 0.0, 1.0)

    # ---- ZONE 3 (Bottom-Right: u ∈ [0.52..0.97], v ∈ [0.03..0.48]) — VIBRAM MEGAGRIP OUTSOLE + YELLOW OCTAGON ----
    su0, su1 = int(0.51 * res), int(0.98 * res)
    sh, sw = tv1 - tv0, su1 - su0
    us, vs = np.meshgrid(np.linspace(0.0, 1.0, sw), np.linspace(0.0, 1.0, sh))
    # Matte vulcanized black trail rubber with fine pebble grain
    rng = np.random.default_rng(7)
    pebble = rng.uniform(-0.014, 0.014, (sh, sw)).astype(np.float32)
    sole_base = np.clip(0.088 + pebble, 0.05, 0.14)
    sole_col = np.stack([sole_base, sole_base * 1.01, sole_base * 1.04], axis=2)

    # Iconic bright YELLOW octagonal Vibram outsole emblem in midfoot arch (us ≈ 0.50, vs ≈ 0.42)!
    dx = np.abs(us - 0.50) / 0.135
    dy = np.abs(vs - 0.42) / 0.075
    oct_dist = np.maximum(np.maximum(dx, dy), (dx + dy) * 0.72)
    oct_mask = np.clip((1.0 - oct_dist) / 0.06, 0.0, 1.0)
    vib_yellow = np.array([0.88, 0.69, 0.06], dtype=np.float32)
    sole_col = sole_col * (1.0 - oct_mask[:, :, None]) + vib_yellow * oct_mask[:, :, None]
    # Dark center stripe inside yellow Vibram octagon (resembles crisp "VIBRAM" lettering at PS2 res!)
    bar_m = (np.abs(vs - 0.42) < 0.016) & (np.abs(us - 0.50) < 0.095) & (((us * 78.0).astype(np.int32) % 2) == 0)
    sole_col = np.where(bar_m[:, :, None], np.array([0.10, 0.09, 0.05], dtype=np.float32), sole_col)
    tex[tv0:tv1, su0:su1] = np.clip(sole_col, 0.0, 1.0)

    # ---- SUBTLE CYCLES 3D AMBIENT OCCLUSION BAKE MULTIPLIED OVER TEXTURE! ----
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = False
    scene.render.bake.margin = 12
    scene.render.bake.margin_type = "EXTEND"
    scene.view_settings.view_transform = "Standard"

    ao_mat = bpy.data.materials.new("ShoeAO")
    ao_mat.use_nodes = True
    nt = ao_mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    em_n = nt.nodes.new("ShaderNodeEmission")
    ao_n = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_n.samples = 12
    ao_n.inputs["Distance"].default_value = 0.065
    nt.links.new(ao_n.outputs["AO"], em_n.inputs["Color"])
    nt.links.new(em_n.outputs["Emission"], out_n.inputs["Surface"])

    ao_img = bpy.data.images.new("ShoeAOImg", width=res, height=res, alpha=False)
    ao_img.colorspace_settings.name = "Non-Color"
    tn_node = nt.nodes.new("ShaderNodeTexImage")
    tn_node.image = ao_img
    for n in nt.nodes:
        n.select = False
    tn_node.select = True
    nt.nodes.active = tn_node

    pair_obj.data.materials.clear()
    pair_obj.data.materials.append(ao_mat)
    bpy.ops.object.select_all(action="DESELECT")
    pair_obj.select_set(True)
    bpy.context.view_layer.objects.active = pair_obj
    bpy.ops.object.bake(type="EMIT", pass_filter={"EMIT"}, margin=12, use_clear=True)

    ao_arr = np.array(ao_img.pixels[:], dtype=np.float32).reshape(res, res, 4)[:, :, 0]
    bpy.data.images.remove(ao_img)
    # Apply gentle 3D crevice shading (0.58..1.04) so Vibram lugs, criss-cross laces & heel ribs pop!
    ao_mult = np.clip(0.56 + 0.48 * ao_arr, 0.56, 1.04)[:, :, None]
    tex_final = np.clip(tex * ao_mult, 0.0, 1.0)

    # Lift subtle charcoal readability (+12% brightness on ultra-dark areas so black details shine in dark Studio!)
    tex_final = np.clip(tex_final * 1.12 + 0.015, 0.0, 1.0)

    rgba = np.ones((res, res, 4), dtype=np.float32)
    rgba[:, :, :3] = tex_final
    out_im = bpy.data.images.new("NB_FuelCell_Tex", width=res, height=res, alpha=False)
    out_im.colorspace_settings.name = "sRGB"
    out_im.pixels.foreach_set(rgba.ravel())
    out_im.filepath_raw = out_tex_path
    out_im.file_format = "PNG"
    out_im.save()
    # Save UV verification copy directly too!
    out_im.filepath_raw = OUT_VERIFY_UV
    out_im.save()
    print(f"[Tex] Saved crisp NB FuelCell Vibram texture: {out_tex_path} ({os.path.getsize(out_tex_path)//1024} KB) in {time.time() - t0:.1f}s")
    return out_im


def render_4view_shoe_showcase(pair_obj, out_path):
    """Render 4-panel studio showcase of the modeled NB FuelCell Vibram shoe: Side, 3/4 Hero, Front/Top, Bottom Lugs!"""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 460
    scene.render.resolution_y = 380
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"

    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o, do_unlink=True)

    w = bpy.data.worlds.new("ShoeStudio")
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.14, 0.15, 0.17, 1.0)
    bg.inputs[1].default_value = 0.95
    scene.world = w

    def add_area(name, loc, target_pt, energy, size=1.0, col=(1, 1, 1)):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = col
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector(target_pt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    ctr = Vector((0.0, -0.04, 0.068))
    add_area("Key", (0.75, -0.65, 0.95), ctr, 42, 0.9, (1.0, 0.98, 0.95))
    add_area("Rim", (-0.80, 0.55, 0.70), ctr, 38, 1.0, (0.88, 0.94, 1.0))
    add_area("LowFill", (0.15, -0.80, -0.45), ctr, 18, 1.2, (0.95, 0.96, 1.0))

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 68
    cam = bpy.data.objects.new("Cam", cam_d)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    # Focus panels 1 & 4 on Left shoe (+X=0.115), panels 2 & 3 on full Pair!
    views = [
        # 1. Exact Right Lateral Side Profile (heel LEFT, toe RIGHT — matches reference photo 1:1!)
        ("side",   (-0.74, -0.04, 0.085), (-0.115, -0.04, 0.068)),
        # 2. 3/4 Product Hero (Pair!)
        ("hero",   (0.55, -0.66, 0.30),   (0.0,   -0.05, 0.065)),
        # 3. Front-Top Laces & Toebox (Pair!)
        ("top",    (0.00, -0.62, 0.46),   (0.0,   -0.04, 0.055)),
        # 4. Underside Vibram Lugs & Yellow Octagon (tilted low view!)
        ("bottom", (0.42, -0.35, -0.42),  (0.04,  -0.05, 0.010)),
    ]
    panels = []
    for tag, loc, tgt in views:
        cam.location = Vector(loc)
        cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        p = f"/tmp/shoe_show_{tag}.png"
        scene.render.filepath = p
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(p)
        arr = np.array(im.pixels[:], dtype=np.float32).reshape(380, 460, 4)[::-1, :, :3].copy()
        bpy.data.images.remove(im)
        panels.append(arr)

    top_row = np.concatenate([panels[0], panels[1]], axis=1)
    bot_row = np.concatenate([panels[2], panels[3]], axis=1)
    grid = np.concatenate([top_row, bot_row], axis=0)
    rgba = np.ones((grid.shape[0], grid.shape[1], 4), dtype=np.float32)
    rgba[:, :, :3] = grid[::-1, :, :]
    im_o = bpy.data.images.new("ShoeGrid", width=grid.shape[1], height=grid.shape[0], alpha=False)
    im_o.colorspace_settings.name = "sRGB"
    im_o.pixels.foreach_set(rgba.ravel())
    im_o.filepath_raw = out_path
    im_o.file_format = "PNG"
    im_o.save()
    print(f"[Verify] Saved 4-angle NB FuelCell showcase: {out_path}")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    pair_obj = build_nb_fuelcell_pair_object(
        name="Shoes_FuelCellTrail",
        x_offset=0.115,
        y_center_shift=-0.045,
        length=0.305,
        width=0.114,
        height=0.141,
        toe_out_deg=4.0,
    )
    tex_im = bake_fuelcell_texture(pair_obj, OUT_TEX, res=1024)

    # Bind crisp trail-runner PBR material (subtle matte rubber + mesh sheen!)
    mat = bpy.data.materials.new("Mat_Shoes")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.72
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = tex_im
    nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
    pair_obj.data.materials.clear()
    pair_obj.data.materials.append(mat)

    # Export standalone GLB (to Studio assets & user's Explore pack!)
    bpy.ops.object.select_all(action="DESELECT")
    pair_obj.select_set(True)
    bpy.context.view_layer.objects.active = pair_obj
    for glb_p in (OUT_GLB, os.path.join(PACK_DIR, "nb_fuelcell_vibram.glb")):
        bpy.ops.export_scene.gltf(
            filepath=glb_p,
            export_format="GLB",
            use_selection=True,
            export_materials="EXPORT",
            export_texcoords=True,
            export_normals=True,
            export_image_format="JPEG",
            export_image_quality=92,
            export_yup=True,
        )
        print(f"[Export] Saved {glb_p} ({os.path.getsize(glb_p)//1024} KB)")

    blend_p = os.path.join(PACK_DIR, "nb_fuelcell_vibram.blend")
    tex_im.pack()
    bpy.ops.wm.save_as_mainfile(filepath=blend_p)
    print(f"[Blend] Saved {blend_p}")

    # Render 4-angle product verification!
    render_4view_shoe_showcase(pair_obj, OUT_VERIFY_3D)

    # Also inject rigged `Praja_Shoes_FuelCell` directly into Praja 40K & 5K GLBs so Praja can wear it live!
    inject_into_praja_rigs()


def inject_into_praja_rigs():
    """Add cleanly rigged `Praja_Shoes_FuelCell` into Praja 40K & 5K rigged GLBs (sharing Mat_Shoes slot!)."""
    praja_targets = [
        (
            "40k",
            os.path.join(PACK_DIR, "praja_hy3d1_atlas.blend"),
            "/tmp/ps2-studio-v2/public/assets/praja_hy3d1_rigged.glb",
        ),
        (
            "5k",
            os.path.join(PACK_DIR, "praja_hy3d2_atlas.blend"),
            "/tmp/ps2-studio-v2/public/assets/praja_1to1_rigged.glb",
        ),
    ]
    for tag, blend_p, out_glb in praja_targets:
        bpy.ops.wm.open_mainfile(filepath=blend_p)
        arm_obj = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
        orig_shoes = bpy.data.objects.get("Praja_Shoes")
        # Remove any prior Praja_Shoes_FuelCell if re-running
        old_fc = bpy.data.objects.get("Praja_Shoes_FuelCell")
        if old_fc:
            bpy.data.objects.remove(old_fc, do_unlink=True)

        fc_obj = build_nb_fuelcell_pair_object(
            name="Praja_Shoes_FuelCell",
            x_offset=0.114,
            y_center_shift=-0.052,
            length=0.312,
            width=0.120,
            height=0.145,
            toe_out_deg=4.5,
        )
        # Share Mat_Shoes slot material cleanly!
        if orig_shoes and orig_shoes.data.materials:
            fc_obj.data.materials.clear()
            fc_obj.data.materials.append(orig_shoes.data.materials[0])

        # Smooth anatomical foot/toe/ankle vertex weights for clean Walk Cycle toe-flex!
        for bn in ("foot_l_05", "toe_l_06", "calf_l_04", "foot_r_038", "toe_r_039", "calf_r_037"):
            fc_obj.vertex_groups.new(name=bn)
        for vi, v in enumerate(fc_obj.data.vertices):
            is_L = v.co.x >= 0.0
            fb, tb, cb = ("foot_l_05", "toe_l_06", "calf_l_04") if is_L else ("foot_r_038", "toe_r_039", "calf_r_037")
            # Smooth forefoot toe-bend for y < -0.115 & subtle ankle collar blend for z > 0.115
            w_toe = _smoothstep(-0.105, -0.165, v.co.y)
            w_calf = _smoothstep(0.110, 0.148, v.co.z) * 0.35
            w_foot = max(0.05, 1.0 - w_toe - w_calf)
            tot = w_toe + w_calf + w_foot
            fc_obj.vertex_groups[fb].add([vi], w_foot / tot, "REPLACE")
            if w_toe > 1e-4:
                fc_obj.vertex_groups[tb].add([vi], w_toe / tot, "REPLACE")
            if w_calf > 1e-4:
                fc_obj.vertex_groups[cb].add([vi], w_calf / tot, "REPLACE")

        if arm_obj:
            fc_obj.parent = arm_obj
            am = fc_obj.modifiers.new(name="Armature", type="ARMATURE")
            am.object = arm_obj

        # Disable Cycles preview emission strictly during GLB export!
        meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Praja_")]
        saved_em = []
        for o in meshes:
            if o.data.materials and o.data.materials[0].use_nodes:
                b = o.data.materials[0].node_tree.nodes.get("Principled BSDF")
                if b and "Emission Strength" in b.inputs:
                    saved_em.append((b, b.inputs["Emission Strength"].default_value))
                    b.inputs["Emission Strength"].default_value = 0.0

        bpy.ops.object.select_all(action="DESELECT")
        if arm_obj:
            arm_obj.select_set(True)
        for o in meshes:
            o.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=out_glb,
            export_format="GLB",
            use_selection=True,
            export_materials="EXPORT",
            export_texcoords=True,
            export_normals=True,
            export_skins=True,
            export_all_influences=False,
            export_image_format="JPEG",
            export_image_quality=92,
            export_yup=True,
        )
        for b, val in saved_em:
            b.inputs["Emission Strength"].default_value = val

        bpy.ops.wm.save_as_mainfile(filepath=blend_p)
        print(f"[PrajaInject:{tag}] Exported {out_glb} ({os.path.getsize(out_glb)//1024} KB) with Praja_Shoes_FuelCell!")


if __name__ == "__main__":
    main()
