export type GenderKey = "male" | "female" | "praja1to1" | "praja40k";
export type PrajaTexPack = "atlas" | "photo" | "clay" | "iron" | "blackmetal";
export type MaterialFinish = "default" | "clay" | "iron" | "blackmetal";

export function isCustomPrajaRig(g: GenderKey): boolean {
  return g === "praja1to1" || g === "praja40k";
}

export function detectMaterialFinish(srcUrl: string): MaterialFinish {
  const s = (srcUrl || "").toLowerCase();
  if (s.includes("_blackmetal_") || s.includes("black_metal")) return "blackmetal";
  if (s.includes("_iron_") || s.includes("forged_iron")) return "iron";
  if (s.includes("_clay_") || s.includes("sculpt_clay")) return "clay";
  return "default";
}

export const PRAJA_5K_ATLAS_TEXTURES: Partial<Record<MatSlotKey, string>> = {
  Top: "/assets/textures/praja_atlas_5k_top.png",
  Bottom: "/assets/textures/praja_atlas_5k_bottom.png",
  Shoes: "/assets/textures/praja_atlas_5k_shoes.png",
  Skin: "/assets/textures/praja_atlas_5k_skin.png",
};
export const PRAJA_40K_ATLAS_TEXTURES: Partial<Record<MatSlotKey, string>> = {
  Top: "/assets/textures/praja_atlas_40k_top.png",
  Bottom: "/assets/textures/praja_atlas_40k_bottom.png",
  Shoes: "/assets/textures/praja_atlas_40k_shoes.png",
  Skin: "/assets/textures/praja_atlas_40k_skin.png",
};
export const PRAJA_5K_PHOTO_TEXTURES: Partial<Record<MatSlotKey, string>> = {
  Top: "/assets/textures/praja_1to1_top.png",
  Bottom: "/assets/textures/praja_1to1_bottom.png",
  Shoes: "/assets/textures/praja_1to1_shoes.png",
  Skin: "/assets/textures/praja_1to1_skin.png",
};
export const PRAJA_40K_PHOTO_TEXTURES: Partial<Record<MatSlotKey, string>> = {
  Top: "/assets/textures/praja_hy3d1_top.png",
  Bottom: "/assets/textures/praja_hy3d1_bottom.png",
  Shoes: "/assets/textures/praja_hy3d1_shoes.png",
  Skin: "/assets/textures/praja_hy3d1_skin.png",
};
export const PRAJA_5K_CLAY_TEXTURES: Partial<Record<MatSlotKey, string>> = {
  Top: "/assets/textures/praja_clay_5k_top.png",
  Bottom: "/assets/textures/praja_clay_5k_bottom.png",
  Shoes: "/assets/textures/praja_clay_5k_shoes.png",
  Skin: "/assets/textures/praja_clay_5k_skin.png",
};
export const PRAJA_40K_CLAY_TEXTURES: Partial<Record<MatSlotKey, string>> = {
  Top: "/assets/textures/praja_clay_40k_top.png",
  Bottom: "/assets/textures/praja_clay_40k_bottom.png",
  Shoes: "/assets/textures/praja_clay_40k_shoes.png",
  Skin: "/assets/textures/praja_clay_40k_skin.png",
};
export const PRAJA_5K_IRON_TEXTURES: Partial<Record<MatSlotKey, string>> = {
  Top: "/assets/textures/praja_iron_5k_top.png",
  Bottom: "/assets/textures/praja_iron_5k_bottom.png",
  Shoes: "/assets/textures/praja_iron_5k_shoes.png",
  Skin: "/assets/textures/praja_iron_5k_skin.png",
};
export const PRAJA_40K_IRON_TEXTURES: Partial<Record<MatSlotKey, string>> = {
  Top: "/assets/textures/praja_iron_40k_top.png",
  Bottom: "/assets/textures/praja_iron_40k_bottom.png",
  Shoes: "/assets/textures/praja_iron_40k_shoes.png",
  Skin: "/assets/textures/praja_iron_40k_skin.png",
};
export const PRAJA_5K_BLACKMETAL_TEXTURES: Partial<Record<MatSlotKey, string>> = {
  Top: "/assets/textures/praja_blackmetal_5k_top.png",
  Bottom: "/assets/textures/praja_blackmetal_5k_bottom.png",
  Shoes: "/assets/textures/praja_blackmetal_5k_shoes.png",
  Skin: "/assets/textures/praja_blackmetal_5k_skin.png",
};
export const PRAJA_40K_BLACKMETAL_TEXTURES: Partial<Record<MatSlotKey, string>> = {
  Top: "/assets/textures/praja_blackmetal_40k_top.png",
  Bottom: "/assets/textures/praja_blackmetal_40k_bottom.png",
  Shoes: "/assets/textures/praja_blackmetal_40k_shoes.png",
  Skin: "/assets/textures/praja_blackmetal_40k_skin.png",
};
export function getPrajaTextureMap(g: GenderKey, pack: PrajaTexPack = "atlas"): Partial<Record<MatSlotKey, string>> {
  if (g === "praja40k") {
    if (pack === "clay") return PRAJA_40K_CLAY_TEXTURES;
    if (pack === "iron") return PRAJA_40K_IRON_TEXTURES;
    if (pack === "blackmetal") return PRAJA_40K_BLACKMETAL_TEXTURES;
    return pack === "photo" ? PRAJA_40K_PHOTO_TEXTURES : PRAJA_40K_ATLAS_TEXTURES;
  }
  if (pack === "clay") return PRAJA_5K_CLAY_TEXTURES;
  if (pack === "iron") return PRAJA_5K_IRON_TEXTURES;
  if (pack === "blackmetal") return PRAJA_5K_BLACKMETAL_TEXTURES;
  return pack === "photo" ? PRAJA_5K_PHOTO_TEXTURES : PRAJA_5K_ATLAS_TEXTURES;
}
export const PRAJA_1TO1_TEXTURES = PRAJA_5K_ATLAS_TEXTURES;
export const PRAJA_40K_TEXTURES = PRAJA_40K_ATLAS_TEXTURES;
export type MatSlotKey = "Top" | "Bottom" | "Shoes" | "Headwear" | "Shades" | "Bag" | "Skin";
export type CutCategoryKey = "top" | "bottom" | "shoes" | "headwear" | "shades" | "bag";
export type ShoulderStyleKey = "Squared" | "Drop" | "Raglan";
export type PoseMode = "stance" | "walk" | "apose" | "spin";

export interface CutsState {
  top: string;
  shoulder: ShoulderStyleKey;
  bottom: string;
  shoes: string;
  headwear: string;
  shades: string;
  bag: string;
}

export const SHOULDER_STYLES: { value: ShoulderStyleKey; label: string; hint: string }[] = [
  { value: "Squared", label: "Squared", hint: "Tailored PS2 Set-In" },
  { value: "Drop", label: "Drop-Boxy", hint: "90s Streetwear Tee" },
  { value: "Raglan", label: "Raglan", hint: "Sloped Shell" },
];

export function resolveTopMeshName(cuts: CutsState): string {
  return `${cuts.top}_${cuts.shoulder}`;
}

export interface DecalLayer {
  img: HTMLImageElement | null;
  name: string;
  x: number; // 0..1 normalized UV X
  y: number; // 0..1 normalized UV Y
  scale: number; // 0.08..0.9
  rotation: number; // -180..180 deg
  opacity: number; // 0..100
}

export interface SlotTexState {
  img: HTMLImageElement | null;
  srcUrl: string;
  scale: number;
  offX: number;
  offY: number;
  bright: number;
  contrast: number;
  tintColor: string;
  tintAmt: number;
  flipX: boolean;
  decal: DecalLayer;
}

export const CUT_CATEGORIES: {
  key: CutCategoryKey;
  label: string;
  mat: MatSlotKey;
  options: { value: string; label: string; tris: number }[];
}[] = [
  {
    key: "top",
    label: "Top Cuttingan",
    mat: "Top",
    options: [
      { value: "Top_Hardshell", label: "Hardshell", tris: 284 },
      { value: "Top_HoodUpShell", label: "Storm Hood", tris: 328 },
      { value: "Top_BoxyTee", label: "Boxy Tee", tris: 220 },
    ],
  },
  {
    key: "bottom",
    label: "Bottom Cuttingan",
    mat: "Bottom",
    options: [
      { value: "Bottom_StraightPants", label: "Straight", tris: 236 },
      { value: "Bottom_SlimTech", label: "Slim", tris: 236 },
      { value: "Bottom_HikingCargo", label: "3D Cargo", tris: 268 },
      { value: "Bottom_ParachutePants", label: "Parachute", tris: 236 },
    ],
  },
  {
    key: "shoes",
    label: "Footwear",
    mat: "Shoes",
    options: [
      { value: "Shoes_FuelCellTrail", label: "NB FuelCell", tris: 7756 },
      { value: "Shoes_NB990", label: "NB 990v5", tris: 1248 },
      { value: "Shoes_TrailRunner", label: "XT-6 Trail", tris: 448 },
      { value: "Shoes_HikingBoot", label: "Mid Boot", tris: 448 },
    ],
  },
  {
    key: "headwear",
    label: "Headwear / Hair",
    mat: "Headwear",
    options: [
      { value: "none", label: "None", tris: 0 },
      { value: "Acc_Beanie", label: "Beanie", tris: 84 },
      { value: "Acc_Cap", label: "5-Panel", tris: 86 },
      { value: "Acc_MessyHair", label: "Wavy Hair", tris: 70 },
    ],
  },
  {
    key: "shades",
    label: "Eyewear",
    mat: "Shades",
    options: [
      { value: "none", label: "None", tris: 0 },
      { value: "Acc_OvalShades", label: "90s Oval", tris: 76 },
      { value: "Acc_VisorShades", label: "Shield Visor", tris: 76 },
    ],
  },
  {
    key: "bag",
    label: "Pack / Carry",
    mat: "Bag",
    options: [
      { value: "none", label: "None", tris: 0 },
      { value: "Acc_Backpack", label: "Daypack", tris: 216 },
      { value: "Acc_SlingBag", label: "Sling Pouch", tris: 84 },
    ],
  },
];

export const STARTER_SWATCHES: Record<MatSlotKey, { label: string; url: string }[]> = {
  Top: [
    { label: "Stylized Atlas Jacket", url: "/assets/textures/praja_atlas_40k_top.png" },
    { label: "Photo Funnel Jacket", url: "/assets/textures/praja_hy3d1_top.png" },
    { label: "Sculpt Clay", url: "/assets/textures/mat_sculpt_clay.png" },
    { label: "Forged Iron (Besi)", url: "/assets/textures/mat_forged_iron.png" },
    { label: "Metal Item (Black)", url: "/assets/textures/mat_black_metal.png" },
    { label: "Asymmetric Shell", url: "/assets/textures/top_storm_asymmetric.png" },
    { label: "Carbon Gore-Tex", url: "/assets/textures/top_hardshell_black.png" },
    { label: "Washed Hiker Tee", url: "/assets/textures/top_hiker_tee_charcoal.png" },
    { label: "Woodland Camo", url: "/assets/textures/headwear_camo_beanie.png" },
  ],
  Bottom: [
    { label: "Stylized Atlas Cargo", url: "/assets/textures/praja_atlas_40k_bottom.png" },
    { label: "Photo Pango Cargo", url: "/assets/textures/praja_hy3d1_bottom.png" },
    { label: "Sculpt Clay", url: "/assets/textures/mat_sculpt_clay.png" },
    { label: "Forged Iron (Besi)", url: "/assets/textures/mat_forged_iron.png" },
    { label: "Metal Item (Black)", url: "/assets/textures/mat_black_metal.png" },
    { label: "Pango Olive Cargo", url: "/assets/textures/bottom_pango_olive.png" },
    { label: "Sage Parachute", url: "/assets/textures/bottom_parachute_olive.png" },
    { label: "Khaki Ripstop", url: "/assets/textures/bottom_cargo_khaki.png" },
    { label: "Carbon Nylon", url: "/assets/textures/bag_cordura_black.png" },
  ],
  Shoes: [
    { label: "NB FuelCell Vibram", url: "/assets/textures/shoes_nb_fuelcell_black.png" },
    { label: "Stylized NB 990v5", url: "/assets/textures/praja_atlas_40k_shoes.png" },
    { label: "Photo NB 990v5", url: "/assets/textures/praja_hy3d1_shoes.png" },
    { label: "Sculpt Clay", url: "/assets/textures/mat_sculpt_clay.png" },
    { label: "Forged Iron (Besi)", url: "/assets/textures/mat_forged_iron.png" },
    { label: "Metal Item (Black)", url: "/assets/textures/mat_black_metal.png" },
    { label: "NB 990v5 Grey", url: "/assets/textures/shoes_nb990_grey.png" },
    { label: "Salomon Tan/Olive", url: "/assets/textures/shoes_salomon_tan.png" },
    { label: "Triple Black", url: "/assets/textures/bag_cordura_black.png" },
  ],
  Headwear: [
    { label: "Black Curtain Hair", url: "/assets/textures/headwear_black_curtain.png" },
    { label: "Sculpt Clay", url: "/assets/textures/mat_sculpt_clay.png" },
    { label: "Forged Iron (Besi)", url: "/assets/textures/mat_forged_iron.png" },
    { label: "Metal Item (Black)", url: "/assets/textures/mat_black_metal.png" },
    { label: "Woodland Camo", url: "/assets/textures/headwear_camo_beanie.png" },
    { label: "Chestnut Wavy", url: "/assets/textures/headwear_messy_hair.png" },
    { label: "Stealth Nylon", url: "/assets/textures/bag_cordura_black.png" },
  ],
  Shades: [
    { label: "Obsidian Lens", url: "/assets/textures/shades_black_oval.png" },
    { label: "Forged Iron (Besi)", url: "/assets/textures/mat_forged_iron.png" },
    { label: "Metal Item (Black)", url: "/assets/textures/mat_black_metal.png" },
    { label: "Fire Iridium", url: "/assets/textures/shades_iridescent_visor.png" },
  ],
  Bag: [
    { label: "Cordura Black", url: "/assets/textures/bag_cordura_black.png" },
    { label: "Sculpt Clay", url: "/assets/textures/mat_sculpt_clay.png" },
    { label: "Forged Iron (Besi)", url: "/assets/textures/mat_forged_iron.png" },
    { label: "Metal Item (Black)", url: "/assets/textures/mat_black_metal.png" },
    { label: "Olive Pack", url: "/assets/textures/bottom_cargo_khaki.png" },
    { label: "Camo Pack", url: "/assets/textures/headwear_camo_beanie.png" },
  ],
  Skin: [
    { label: "Stylized Atlas Face", url: "/assets/textures/praja_atlas_40k_skin.png" },
    { label: "Photo Praja Face", url: "/assets/textures/praja_hy3d1_skin.png" },
    { label: "Sculpt Clay", url: "/assets/textures/mat_sculpt_clay.png" },
    { label: "Forged Iron (Besi)", url: "/assets/textures/mat_forged_iron.png" },
    { label: "Metal Item (Black)", url: "/assets/textures/mat_black_metal.png" },
    { label: "Praja Face UV", url: "/assets/textures/skin_face_praja.png" },
    { label: "PS2 Face 01", url: "/assets/textures/skin_face_01.png" },
  ],
};

export const DYE_SWATCHES = [
  { value: "none", color: "#ffffff", label: "Raw (No Dye)" },
  { value: "#2c313a", color: "#2c313a", label: "Alpine Slate" },
  { value: "#6c7a52", color: "#6c7a52", label: "Moss Olive" },
  { value: "#a99268", color: "#a99268", label: "Desert Sand" },
  { value: "#2d4a6e", color: "#2d4a6e", label: "Storm Cobalt" },
  { value: "#b55232", color: "#b55232", label: "Safety Rust" },
  { value: "#783f8e", color: "#783f8e", label: "ACG Violet" },
];

export const MAT_UV_STROKE: Record<MatSlotKey, string> = {
  Top: "#38bdf8",
  Bottom: "#d4ff33",
  Shoes: "#fb923c",
  Headwear: "#facc15",
  Shades: "#f472b6",
  Bag: "#c084fc",
  Skin: "#fdba74",
};

export const PRESETS: Record<
  string,
  {
    name: string;
    subtitle: string;
    customRig?: GenderKey;
    cuts: CutsState;
    textures: Record<MatSlotKey, string>;
  }
> = {
  alpine: {
    name: "Alpine Shell",
    subtitle: "Hardshell (Squared) · Parachute · Beanie",
    cuts: {
      top: "Top_Hardshell",
      shoulder: "Squared",
      bottom: "Bottom_ParachutePants",
      shoes: "Shoes_TrailRunner",
      headwear: "Acc_Beanie",
      shades: "Acc_OvalShades",
      bag: "none",
    },
    textures: {
      Top: "/assets/textures/top_hardshell_black.png",
      Bottom: "/assets/textures/bottom_parachute_olive.png",
      Shoes: "/assets/textures/shoes_salomon_tan.png",
      Headwear: "/assets/textures/headwear_camo_beanie.png",
      Shades: "/assets/textures/shades_black_oval.png",
      Bag: "/assets/textures/bag_cordura_black.png",
      Skin: "/assets/textures/skin_face_01.png",
    },
  },
  praja: {
    name: "Praja Signature · 5K",
    subtitle: "5K PS2 Custom Model · Stylized Atlas UV",
    customRig: "praja1to1",
    cuts: {
      top: "Top_Hardshell",
      shoulder: "Drop",
      bottom: "Bottom_HikingCargo",
      shoes: "Shoes_NB990",
      headwear: "Acc_MessyHair",
      shades: "none",
      bag: "none",
    },
    textures: {
      Top: "/assets/textures/praja_atlas_5k_top.png",
      Bottom: "/assets/textures/praja_atlas_5k_bottom.png",
      Shoes: "/assets/textures/praja_atlas_5k_shoes.png",
      Headwear: "/assets/textures/headwear_black_curtain.png",
      Shades: "/assets/textures/shades_black_oval.png",
      Bag: "/assets/textures/bag_cordura_black.png",
      Skin: "/assets/textures/praja_atlas_5k_skin.png",
    },
  },
  praja40k: {
    name: "Praja HD · 40K",
    subtitle: "40K Smooth Sculpt (hy3d-1) · Stylized Atlas UV",
    customRig: "praja40k",
    cuts: {
      top: "Top_Hardshell",
      shoulder: "Drop",
      bottom: "Bottom_HikingCargo",
      shoes: "Shoes_NB990",
      headwear: "Acc_MessyHair",
      shades: "none",
      bag: "none",
    },
    textures: {
      Top: "/assets/textures/praja_atlas_40k_top.png",
      Bottom: "/assets/textures/praja_atlas_40k_bottom.png",
      Shoes: "/assets/textures/praja_atlas_40k_shoes.png",
      Headwear: "/assets/textures/headwear_black_curtain.png",
      Shades: "/assets/textures/shades_black_oval.png",
      Bag: "/assets/textures/bag_cordura_black.png",
      Skin: "/assets/textures/praja_atlas_40k_skin.png",
    },
  },
  hiker: {
    name: "Trail Hiker",
    subtitle: "Boxy Tee (Drop-Boxy) · 3D Cargo · Daypack",
    cuts: {
      top: "Top_BoxyTee",
      shoulder: "Drop",
      bottom: "Bottom_HikingCargo",
      shoes: "Shoes_HikingBoot",
      headwear: "Acc_MessyHair",
      shades: "none",
      bag: "Acc_Backpack",
    },
    textures: {
      Top: "/assets/textures/top_hiker_tee_charcoal.png",
      Bottom: "/assets/textures/bottom_cargo_khaki.png",
      Shoes: "/assets/textures/shoes_salomon_tan.png",
      Headwear: "/assets/textures/headwear_messy_hair.png",
      Shades: "/assets/textures/shades_black_oval.png",
      Bag: "/assets/textures/bag_cordura_black.png",
      Skin: "/assets/textures/skin_face_01.png",
    },
  },
  storm: {
    name: "Storm Ridge",
    subtitle: "Hood-Up (Raglan) · Visor · Sling Pouch",
    cuts: {
      top: "Top_HoodUpShell",
      shoulder: "Raglan",
      bottom: "Bottom_HikingCargo",
      shoes: "Shoes_TrailRunner",
      headwear: "Acc_Cap",
      shades: "Acc_VisorShades",
      bag: "Acc_SlingBag",
    },
    textures: {
      Top: "/assets/textures/top_hardshell_black.png",
      Bottom: "/assets/textures/bottom_cargo_khaki.png",
      Shoes: "/assets/textures/shoes_salomon_tan.png",
      Headwear: "/assets/textures/bag_cordura_black.png",
      Shades: "/assets/textures/shades_iridescent_visor.png",
      Bag: "/assets/textures/bag_cordura_black.png",
      Skin: "/assets/textures/skin_face_01.png",
    },
  },
};
