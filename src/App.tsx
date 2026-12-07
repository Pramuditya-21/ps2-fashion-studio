import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import * as THREE from "three";
import {
  Camera,
  Check,
  Download,
  Film,
  Layers,
  RotateCcw,
  Shuffle,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
} from "lucide-react";

import { SoundProvider } from "@/lib/sound";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/motion/tabs";
import { Switch } from "@/components/motion/switch";
import { RangeSlider } from "@/components/motion/range-slider";
import {
  ColorSelector,
  ColorSelectorItem,
  ColorSelectorList,
} from "@/components/motion/color-selector";
import {
  ColorPicker,
  ColorPickerArea,
  ColorPickerContent,
  ColorPickerHexInput,
  ColorPickerHue,
  ColorPickerSwatch,
  ColorPickerTrigger,
} from "@/components/motion/color-picker";
import { DynamicIsland, DynamicIslandView } from "@/components/motion/dynamic-island";
import { StatefulButton, type ButtonState } from "@/components/motion/button/stateful";
import { MetallicButton } from "@/components/motion/button/metallic";
import { Button } from "@/components/motion/button/base";
import { FileUpload, type FileUploadItem } from "@/components/motion/file-upload";
import {
  AnimatedToastStack,
  useAnimatedToastStack,
} from "@/components/motion/animated-toast-stack";

import {
  CUT_CATEGORIES,
  DYE_SWATCHES,
  getPrajaTextureMap,
  isCustomPrajaRig,
  MAT_UV_STROKE,
  PRESETS,
  SHOULDER_STYLES,
  STARTER_SWATCHES,
  type CutCategoryKey,
  type CutsState,
  type GenderKey,
  type MatSlotKey,
  type PoseMode,
  type PrajaTexPack,
  type ShoulderStyleKey,
  type SlotTexState,
} from "./studio/config";
import { ViewportEngine } from "./studio/ViewportEngine";

const ALL_MAT_SLOTS: MatSlotKey[] = ["Top", "Bottom", "Shoes", "Headwear", "Shades", "Bag", "Skin"];
const PRAJA_1TO1_SLOTS: MatSlotKey[] = ["Top", "Bottom", "Shoes", "Skin"];

const imgMemo = new Map<string, Promise<HTMLImageElement>>();
function loadImgCached(url: string): Promise<HTMLImageElement> {
  if (!imgMemo.has(url)) {
    imgMemo.set(
      url,
      new Promise((resolve, reject) => {
        const im = new Image();
        im.crossOrigin = "anonymous";
        im.onload = () => resolve(im);
        im.onerror = (e) => reject(e);
        im.src = url;
      })
    );
  }
  return imgMemo.get(url)!;
}

function createInitialSlots(): Record<MatSlotKey, SlotTexState> {
  const out = {} as Record<MatSlotKey, SlotTexState>;
  for (const mk of ALL_MAT_SLOTS) {
    out[mk] = {
      img: null,
      srcUrl: PRESETS.alpine.textures[mk],
      scale: 1,
      offX: 0,
      offY: 0,
      bright: 100,
      contrast: 105,
      tintColor: "#ffffff",
      tintAmt: 0,
      flipX: false,
      decal: {
        img: null,
        name: "",
        x: 0.65,
        y: 0.28,
        scale: 0.22,
        rotation: 0,
        opacity: 100,
      },
    };
  }
  return out;
}

function drawMeshUVWireframe(
  ctx: CanvasRenderingContext2D,
  mesh: THREE.Mesh | null,
  size: number,
  strokeColor: string,
  lineWidth = 1.15
) {
  if (!mesh || !mesh.geometry || !mesh.geometry.attributes.uv) return;
  const uv = mesh.geometry.attributes.uv;
  const idx = mesh.geometry.index;
  const triCount = idx ? idx.count / 3 : uv.count / 3;
  const isDense = triCount > 2500;
  ctx.save();
  ctx.strokeStyle = strokeColor;
  ctx.globalAlpha = isDense ? 0.55 : 0.85;
  ctx.lineWidth = isDense ? 0.65 : lineWidth;
  ctx.beginPath();
  const tri = (a: number, b: number, c: number) => {
    const ax = uv.getX(a) * size,
      ay = uv.getY(a) * size;
    const bx = uv.getX(b) * size,
      by = uv.getY(b) * size;
    const cx = uv.getX(c) * size,
      cy = uv.getY(c) * size;
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.lineTo(cx, cy);
    ctx.lineTo(ax, ay);
  };
  const step = triCount > 10000 ? 2 : 1;
  if (idx) {
    for (let i = 0; i < idx.count; i += 3 * step) tri(idx.getX(i), idx.getX(i + 1), idx.getX(i + 2));
  } else {
    for (let i = 0; i < uv.count; i += 3 * step) tri(i, i + 1, i + 2);
  }
  ctx.stroke();
  ctx.restore();
}

export default function App() {
  const [soundEnabled, setSoundEnabled] = useState(true);
  return (
    <SoundProvider enabled={soundEnabled} volume={0.75}>
      <StudioWorkspace soundEnabled={soundEnabled} onToggleSound={() => setSoundEnabled((s) => !s)} />
    </SoundProvider>
  );
}

function StudioWorkspace({
  soundEnabled,
  onToggleSound,
}: {
  soundEnabled: boolean;
  onToggleSound: () => void;
}) {
  const vpRef = useRef<HTMLDivElement>(null);
  const uvCanvasRef = useRef<HTMLCanvasElement>(null);
  const engineRef = useRef<ViewportEngine | null>(null);
  const draggingDecalRef = useRef(false);

  const { toasts, showToast, dismissToast, pause, resume } = useAnimatedToastStack({
    defaultDuration: 3600,
    limit: 4,
  });

  const [loadingRig, setLoadingRig] = useState(true);
  const [gender, setGender] = useState<GenderKey>("male");
  const [prajaTexPack, setPrajaTexPack] = useState<PrajaTexPack>("atlas");
  const [activePreset, setActivePreset] = useState<string>("alpine");
  const [leftTab, setLeftTab] = useState<"wardrobe" | "engine">("wardrobe");
  const [cuts, setCuts] = useState<CutsState>({ ...PRESETS.alpine.cuts });

  const [activeMat, setActiveMat] = useState<MatSlotKey>("Top");
  const [composerLayer, setComposerLayer] = useState<"fabric" | "decal">("fabric");
  const [slots, setSlots] = useState<Record<MatSlotKey, SlotTexState>>(createInitialSlots);
  const [uploadQueue, setUploadQueue] = useState<FileUploadItem[]>([]);

  const [ps2Res, setPs2Res] = useState<"64" | "128" | "256" | "512" | "1024">("512");
  const [quantize, setQuantize] = useState(false);
  const [nearest, setNearest] = useState(false);
  const [unlit, setUnlit] = useState(false);
  const [wireframe, setWireframe] = useState(false);
  const [crtScanlines, setCrtScanlines] = useState(false);
  const [chromaGreen, setChromaGreen] = useState(false);
  const [pose, setPose] = useState<PoseMode>("stance");
  const [showUV, setShowUV] = useState(true);

  const [stats, setStats] = useState<{
    totalTris: number;
    partBreakdown: { name: string; tris: number }[];
  }>({ totalTris: 27752, partBreakdown: [] });

  const [exportBtnState, setExportBtnState] = useState<ButtonState>("idle");
  const [islandInspectOpen, setIslandInspectOpen] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);

  const islandView = useMemo(() => {
    if (isRecording) return "recording";
    if (exportBtnState === "loading") return "exporting";
    if (islandInspectOpen) return "inspector";
    return null;
  }, [isRecording, exportBtnState, islandInspectOpen]);

  const redrawUVStage = useCallback(
    (targetMat: MatSlotKey, currentSlots: Record<MatSlotKey, SlotTexState>, currentCuts: CutsState) => {
      const cvs = uvCanvasRef.current;
      const eng = engineRef.current;
      if (!cvs || !eng) return;
      const ctx = cvs.getContext("2d");
      if (!ctx) return;
      const W = cvs.width;
      ctx.clearRect(0, 0, W, W);
      ctx.imageSmoothingEnabled = !eng.nearest;
      const srcCvs = eng.canvasesByKey[targetMat];
      if (srcCvs && srcCvs.width > 0) {
        ctx.drawImage(srcCvs, 0, 0, W, W);
      }
      if (showUV) {
        const mesh = eng.getActiveMeshForMat(targetMat, currentCuts);
        drawMeshUVWireframe(ctx, mesh, W, MAT_UV_STROKE[targetMat], 1.2);
      }
      // Draw decal handle reticle when in Decal tab and decal exists
      const sl = currentSlots[targetMat];
      if (composerLayer === "decal" && sl.decal.img) {
        const dx = sl.decal.x * W;
        const dy = sl.decal.y * W;
        const r = (sl.decal.scale * W) / 2;
        ctx.save();
        ctx.strokeStyle = "#d4ff33";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(dx - r, dy - r, r * 2, r * 2);
        ctx.restore();
      }
    },
    [showUV, composerLayer]
  );

  // Mount Three.js Engine
  useEffect(() => {
    const el = vpRef.current;
    if (!el) return;
    const eng = new ViewportEngine(el);
    engineRef.current = eng;

    const ro = new ResizeObserver(() => eng.resize(el));
    ro.observe(el);

    (async () => {
      setLoadingRig(true);
      // Preload default modular Male 1.82m (Alpine Shell) textures
      const nextSlots = createInitialSlots();
      await Promise.all(
        ALL_MAT_SLOTS.map(async (mk) => {
          nextSlots[mk].img = await loadImgCached(nextSlots[mk].srcUrl);
          eng.renderSlotCanvas(mk, nextSlots[mk]);
        })
      );
      await eng.loadGenderRig("male");
      const st = eng.updateVisibility(PRESETS.alpine.cuts);
      setSlots(nextSlots);
      setStats(st);
      setLoadingRig(false);
    })();

    return () => {
      ro.disconnect();
      eng.dispose();
      engineRef.current = null;
    };
  }, []);

  // Re-sync UV stage whenever active slot, showUV, cuts, slots, or loaded rig/stats change
  useEffect(() => {
    redrawUVStage(activeMat, slots, cuts);
  }, [activeMat, slots, cuts, showUV, composerLayer, stats, gender, redrawUVStage]);

  // Recording timer
  useEffect(() => {
    if (!isRecording) {
      setRecSeconds(0);
      return;
    }
    const t0 = Date.now();
    const id = window.setInterval(() => {
      setRecSeconds((Date.now() - t0) / 1000);
    }, 100);
    return () => clearInterval(id);
  }, [isRecording]);

  const mutateSlot = useCallback(
    (matKey: MatSlotKey, updater: (prev: SlotTexState) => SlotTexState) => {
      setSlots((prev) => {
        const updated = updater(prev[matKey]);
        const next = { ...prev, [matKey]: updated };
        const eng = engineRef.current;
        if (eng) {
          eng.renderSlotCanvas(matKey, updated);
        }
        return next;
      });
    },
    []
  );

  const handleGenderChange = async (nextGender: GenderKey, silent = false) => {
    if (nextGender === gender || !engineRef.current) return;
    const prevGender = gender;
    setGender(nextGender);
    setLoadingRig(true);
    const eng = engineRef.current;

    // Auto-sync UV textures when switching between Modular 25-Mesh Wardrobe and Custom Praja 5K/40K rigs!
    const nextSlots = { ...slots };
    const nextIsCustom = isCustomPrajaRig(nextGender);
    const prevIsCustom = isCustomPrajaRig(prevGender);
    let nextActiveMat = activeMat;
    if (nextIsCustom) {
      if (!PRAJA_1TO1_SLOTS.includes(activeMat)) {
        nextActiveMat = "Top";
        setActiveMat("Top");
      }
      setActivePreset(nextGender === "praja40k" ? "praja40k" : "praja");
      const texMap = getPrajaTextureMap(nextGender, prajaTexPack);
      await Promise.all(
        PRAJA_1TO1_SLOTS.map(async (mk) => {
          let url = texMap[mk]!;
          if (mk === "Shoes" && cuts.shoes === "Shoes_FuelCellTrail") {
            url =
              prajaTexPack === "clay"
                ? "/assets/textures/mat_sculpt_clay.png"
                : prajaTexPack === "iron"
                ? "/assets/textures/mat_forged_iron.png"
                : prajaTexPack === "blackmetal"
                ? "/assets/textures/mat_black_metal.png"
                : "/assets/textures/shoes_nb_fuelcell_black.png";
          }
          const im = await loadImgCached(url);
          nextSlots[mk] = {
            ...nextSlots[mk],
            img: im,
            srcUrl: url,
            scale: 1,
            offX: 0,
            offY: 0,
            bright: 100,
            contrast: 102,
            tintAmt: 0,
            tintColor: "#ffffff",
            flipX: false,
          };
        })
      );
    } else if (prevIsCustom) {
      const p = PRESETS.alpine;
      setActivePreset("alpine");
      setCuts({ ...p.cuts });
      await Promise.all(
        ALL_MAT_SLOTS.map(async (mk) => {
          const im = await loadImgCached(p.textures[mk]);
          nextSlots[mk] = {
            ...nextSlots[mk],
            img: im,
            srcUrl: p.textures[mk],
            scale: 1,
            offX: 0,
            offY: 0,
            bright: 100,
            contrast: 105,
            tintAmt: 0,
            tintColor: "#ffffff",
            flipX: false,
          };
        })
      );
    }

    await eng.loadGenderRig(nextGender);
    ALL_MAT_SLOTS.forEach((mk) => eng.renderSlotCanvas(mk, nextSlots[mk]));
    const useCuts = !nextIsCustom && prevIsCustom ? PRESETS.alpine.cuts : cuts;
    const st = eng.updateVisibility(useCuts);
    setSlots(nextSlots);
    setStats(st);
    setLoadingRig(false);
    redrawUVStage(nextActiveMat, nextSlots, useCuts);

    if (!silent) {
      showToast({
        title:
          nextGender === "praja40k"
            ? "Praja HD · 40K Model Active"
            : nextGender === "praja1to1"
            ? "Praja Signature · 5K PS2 Active"
            : `Switched to ${nextGender === "female" ? "Female (1.71m)" : "Male (1.82m)"} Rig`,
        description:
          nextGender === "praja40k"
            ? "40K smooth hy3d-model (1) wrapped across 4 clean UV sections."
            : nextGender === "praja1to1"
            ? "5K PS2 hy3d-model (2) wrapped across 4 clean UV sections."
            : "All 25 modular Gorpcore cuttingans fitted to 48-bone armature.",
        status: "info",
      });
    }
  };

  const handlePrajaTexPackChange = async (pack: PrajaTexPack) => {
    if (pack === prajaTexPack || !isCustomPrajaRig(gender) || !engineRef.current) return;
    setPrajaTexPack(pack);
    const eng = engineRef.current;
    const texMap = getPrajaTextureMap(gender, pack);
    const nextSlots = { ...slots };
    await Promise.all(
      PRAJA_1TO1_SLOTS.map(async (mk) => {
        let url = texMap[mk]!;
        // Keep matching UV texture when Praja is wearing the modeled NB FuelCell Vibram shoe!
        if (mk === "Shoes" && cuts.shoes === "Shoes_FuelCellTrail") {
          url =
            pack === "clay"
              ? "/assets/textures/mat_sculpt_clay.png"
              : pack === "iron"
              ? "/assets/textures/mat_forged_iron.png"
              : pack === "blackmetal"
              ? "/assets/textures/mat_black_metal.png"
              : "/assets/textures/shoes_nb_fuelcell_black.png";
        }
        const im = await loadImgCached(url);
        nextSlots[mk] = {
          ...nextSlots[mk],
          img: im,
          srcUrl: url,
          scale: 1,
          offX: 0,
          offY: 0,
          bright: 100,
          contrast: 102,
          tintAmt: 0,
          tintColor: "#ffffff",
          flipX: false,
        };
        eng.renderSlotCanvas(mk, nextSlots[mk]);
      })
    );
    setSlots(nextSlots);
    redrawUVStage(activeMat, nextSlots, cuts);
    const packToast: Record<PrajaTexPack, { title: string; description: string }> = {
      atlas: {
        title: "Stylized Atlas Sheet Applied",
        description: "Hand-painted PS2 character sheet mapped cleanly across all 4 UV slots.",
      },
      photo: {
        title: "Photo Wrap Texture Applied",
        description: "Direct front/back/side photo wrap restored across all 4 UV slots.",
      },
      clay: {
        title: "Sculpt Clay UV Wrap Applied",
        description: "Cycles 3D Ambient Occlusion, ridge highlights & matte studio clay grain across all 4 slots.",
      },
      iron: {
        title: "Forged Iron (Besi) UV Wrap Applied",
        description: "Brushed dark steel with baked 3D edge wear & real-time metallic reflections across all 4 slots.",
      },
      blackmetal: {
        title: "Metal Item (Black Chrome) Applied",
        description: "Anodized obsidian titanium with deep 3D AO cavities & sleek dark-chrome reflections across all 4 slots.",
      },
    };
    showToast({ ...packToast[pack], status: "success" });
  };

  const handleApplyPreset = async (presetKey: string) => {
    const p = PRESETS[presetKey];
    const eng = engineRef.current;
    if (!p || !eng) return;

    const targetGender: GenderKey = p.customRig
      ? p.customRig
      : isCustomPrajaRig(gender)
      ? "male"
      : gender;

    let nextActiveMat = activeMat;
    if (isCustomPrajaRig(targetGender)) {
      setPrajaTexPack("atlas");
      if (!PRAJA_1TO1_SLOTS.includes(activeMat)) {
        nextActiveMat = "Top";
        setActiveMat("Top");
      }
    }

    setActivePreset(presetKey);
    setCuts({ ...p.cuts });
    if (targetGender !== gender) {
      setGender(targetGender);
      setLoadingRig(true);
      await eng.loadGenderRig(targetGender);
    }

    const nextSlots = { ...slots };
    await Promise.all(
      ALL_MAT_SLOTS.map(async (mk) => {
        const img = await loadImgCached(p.textures[mk]);
        nextSlots[mk] = {
          ...nextSlots[mk],
          img,
          srcUrl: p.textures[mk],
          scale: 1,
          offX: 0,
          offY: 0,
          bright: 100,
          contrast: isCustomPrajaRig(targetGender) ? 102 : 105,
          tintAmt: 0,
          tintColor: "#ffffff",
          flipX: false,
        };
        eng.renderSlotCanvas(mk, nextSlots[mk]);
      })
    );
    const st = eng.updateVisibility(p.cuts);
    setSlots(nextSlots);
    setStats(st);
    setLoadingRig(false);
    redrawUVStage(nextActiveMat, nextSlots, p.cuts);
    showToast({
      title: `${p.name} Loaded`,
      description: p.subtitle,
      status: "success",
    });
  };

  const handlePrajaShoeSwap = async (shoeVal: "Shoes_NB990" | "Shoes_FuelCellTrail") => {
    const eng = engineRef.current;
    if (!eng || !isCustomPrajaRig(gender)) return;
    const nextCuts: CutsState = { ...cuts, shoes: shoeVal };
    setCuts(nextCuts);
    const texMap = getPrajaTextureMap(gender, prajaTexPack);
    const shoeUrl =
      shoeVal === "Shoes_FuelCellTrail"
        ? prajaTexPack === "clay"
          ? "/assets/textures/mat_sculpt_clay.png"
          : prajaTexPack === "iron"
          ? "/assets/textures/mat_forged_iron.png"
          : prajaTexPack === "blackmetal"
          ? "/assets/textures/mat_black_metal.png"
          : "/assets/textures/shoes_nb_fuelcell_black.png"
        : texMap.Shoes!;
    const im = await loadImgCached(shoeUrl);
    const nextSlots = {
      ...slots,
      Shoes: {
        ...slots.Shoes,
        img: im,
        srcUrl: shoeUrl,
        scale: 1,
        offX: 0,
        offY: 0,
        bright: 100,
        contrast: 102,
        tintAmt: 0,
        tintColor: "#ffffff",
        flipX: false,
      },
    };
    eng.renderSlotCanvas("Shoes", nextSlots.Shoes);
    const st = eng.updateVisibility(nextCuts);
    setSlots(nextSlots);
    setStats(st);
    setActiveMat("Shoes");
    redrawUVStage("Shoes", nextSlots, nextCuts);
    showToast({
      title: shoeVal === "Shoes_FuelCellTrail" ? "NB FuelCell Vibram Equipped" : "NB 990v5 Restored",
      description:
        shoeVal === "Shoes_FuelCellTrail"
          ? "3D FuelCell trail midsole, Vibram outsole lugs, heel pull-tab & criss-cross laces active!"
          : "Original sculpted grey NB 990v5 restored on Praja.",
      status: "success",
    });
  };

  const handleCutChange = async (catKey: CutCategoryKey, val: string, matKey: MatSlotKey) => {
    if (isCustomPrajaRig(gender) && catKey === "shoes" && (val === "Shoes_NB990" || val === "Shoes_FuelCellTrail")) {
      await handlePrajaShoeSwap(val);
      return;
    }
    const nextCuts = { ...cuts, [catKey]: val };
    setCuts(nextCuts);
    setActivePreset("");
    if (isCustomPrajaRig(gender) && engineRef.current) {
      await handleGenderChange("male", true);
    }
    if (catKey === "shoes" && val === "Shoes_FuelCellTrail" && engineRef.current) {
      const shoeUrl = "/assets/textures/shoes_nb_fuelcell_black.png";
      const im = await loadImgCached(shoeUrl);
      mutateSlot("Shoes", (prev) => ({
        ...prev,
        img: im,
        srcUrl: shoeUrl,
        scale: 1,
        offX: 0,
        offY: 0,
        tintAmt: 0,
        tintColor: "#ffffff",
      }));
    }
    if (engineRef.current) {
      setStats(engineRef.current.updateVisibility(nextCuts));
    }
    if (val !== "none") {
      setActiveMat(matKey);
    }
  };

  const handleRandomize = async () => {
    const eng = engineRef.current;
    if (!eng) return;
    if (isCustomPrajaRig(gender)) {
      // Randomize garment dye tints across Jacket, Cargo, and Sneakers on 1:1 Praja!
      const pick = <T,>(arr: T[]): T => arr[Math.floor(Math.random() * arr.length)];
      const nextSlots = { ...slots };
      for (const mk of ["Top", "Bottom", "Shoes"] as MatSlotKey[]) {
        const dye = Math.random() > 0.25 ? pick(DYE_SWATCHES.slice(1)) : DYE_SWATCHES[0];
        nextSlots[mk] = {
          ...nextSlots[mk],
          tintColor: dye.color,
          tintAmt: dye.value === "none" ? 0 : 48,
        };
        eng.renderSlotCanvas(mk, nextSlots[mk]);
      }
      setSlots(nextSlots);
      showToast({
        title: "Randomized 1:1 Praja Colorway",
        description: "Garment dye applied to Jacket, Cargo & Sneakers",
        status: "info",
      });
      return;
    }
    const pick = <T,>(arr: T[]): T => arr[Math.floor(Math.random() * arr.length)];
    const nextCuts: CutsState = {
      top: pick(CUT_CATEGORIES[0].options).value,
      shoulder: pick(SHOULDER_STYLES).value,
      bottom: pick(CUT_CATEGORIES[1].options).value,
      shoes: pick(CUT_CATEGORIES[2].options).value,
      headwear: pick(CUT_CATEGORIES[3].options).value,
      shades: pick(CUT_CATEGORIES[4].options).value,
      bag: pick(CUT_CATEGORIES[5].options).value,
    };
    const nextSlots = { ...slots };
    await Promise.all(
      ALL_MAT_SLOTS.map(async (mk) => {
        const sw = pick(STARTER_SWATCHES[mk]);
        const img = await loadImgCached(sw.url);
        const dye = Math.random() > 0.55 ? pick(DYE_SWATCHES.slice(1)) : DYE_SWATCHES[0];
        nextSlots[mk] = {
          ...nextSlots[mk],
          img,
          srcUrl: sw.url,
          tintColor: dye.color,
          tintAmt: dye.value === "none" ? 0 : 42,
        };
        eng.renderSlotCanvas(mk, nextSlots[mk]);
      })
    );
    setCuts(nextCuts);
    setSlots(nextSlots);
    setActivePreset("");
    setStats(eng.updateVisibility(nextCuts));
    showToast({
      title: "Randomized Gorpcore Fit",
      description: `${nextCuts.top.replace("Top_", "")} + ${nextCuts.bottom.replace("Bottom_", "")}`,
      status: "info",
    });
  };

  // Engine global toggles sync
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.ps2Res = Number(ps2Res);
    eng.quantize = quantize;
    eng.nearest = nearest;
    eng.unlit = unlit;
    eng.wireframe = wireframe;
    ALL_MAT_SLOTS.forEach((mk) => eng.renderSlotCanvas(mk, slots[mk]));
    redrawUVStage(activeMat, slots, cuts);
  }, [ps2Res, quantize, nearest, unlit, wireframe]);

  useEffect(() => {
    if (engineRef.current) engineRef.current.poseMode = pose;
  }, [pose]);

  useEffect(() => {
    if (engineRef.current) engineRef.current.setChromaKey(chromaGreen);
  }, [chromaGreen]);

  // FileUpload handler -> feeds either Base Fabric OR Logo Decal!
  const handleFilesAdded = (items: FileUploadItem[], files: File[]) => {
    const file = files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const im = new Image();
      im.onload = () => {
        if (composerLayer === "decal") {
          mutateSlot(activeMat, (prev) => ({
            ...prev,
            decal: {
              ...prev.decal,
              img: im,
              name: file.name,
              opacity: 100,
            },
          }));
          showToast({
            title: `Decal "${file.name}" Added`,
            description: `Drag directly on the ${activeMat} UV canvas to position!`,
            status: "success",
          });
        } else {
          mutateSlot(activeMat, (prev) => ({
            ...prev,
            img: im,
            srcUrl: "custom:" + file.name,
            scale: 1,
            offX: 0,
            offY: 0,
          }));
          showToast({
            title: `Custom Texture Applied to ${activeMat}`,
            description: `${file.name} quantized to ${ps2Res}px PS2 format.`,
            status: "success",
          });
        }
        setUploadQueue(
          items.slice(-1).map((it) => ({ ...it, progress: 100, status: "success" as const }))
        );
      };
      im.src = String(ev.target?.result || "");
    };
    reader.readAsDataURL(file);
  };

  // Drag decal directly on the UV preview canvas!
  const updateDecalPosFromEvent = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const cvs = uvCanvasRef.current;
    if (!cvs) return;
    const rect = cvs.getBoundingClientRect();
    const nx = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0.05, Math.min(0.95, (e.clientY - rect.top) / rect.height));
    mutateSlot(activeMat, (prev) => ({
      ...prev,
      decal: { ...prev.decal, x: nx, y: ny },
    }));
  };

  const handleDownloadUVTemplate = () => {
    const eng = engineRef.current;
    if (!eng) return;
    const mesh = eng.getActiveMeshForMat(activeMat, cuts);
    const size = 1024;
    const out = document.createElement("canvas");
    out.width = size;
    out.height = size;
    const ctx = out.getContext("2d")!;
    ctx.fillStyle = "#0e1014";
    ctx.fillRect(0, 0, size, size);

    const srcCvs = eng.canvasesByKey[activeMat];
    if (srcCvs.width > 0) {
      ctx.save();
      ctx.globalAlpha = 0.36;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(srcCvs, 0, 0, size, size);
      ctx.restore();
    }
    drawMeshUVWireframe(ctx, mesh, size, MAT_UV_STROKE[activeMat], 2.0);
    ctx.fillStyle = "rgba(9,9,11,0.82)";
    ctx.fillRect(16, 16, 460, 38);
    ctx.fillStyle = MAT_UV_STROKE[activeMat];
    ctx.font = "bold 16px 'JetBrains Mono', monospace";
    const meshName = mesh?.name || activeMat;
    ctx.fillText(`PS2 UV TEMPLATE · ${meshName} (1024x1024)`, 28, 40);

    const a = document.createElement("a");
    a.href = out.toDataURL("image/png");
    a.download = `uv_template_${meshName.toLowerCase()}.png`;
    a.click();
    showToast({
      title: `UV Template Exported`,
      description: `uv_template_${meshName.toLowerCase()}.png (1024×1024)`,
      status: "success",
    });
  };

  const handleExportGLB = async () => {
    const eng = engineRef.current;
    if (!eng || exportBtnState === "loading") return;
    setExportBtnState("loading");
    try {
      await new Promise((r) => setTimeout(r, 320));
      const fname = isCustomPrajaRig(gender)
        ? `praja_${gender === "praja40k" ? "40k_hd" : "5k_ps2"}_rigged_${ps2Res}px.glb`
        : `ps2_${gender}_${cuts.top.replace("Top_", "").toLowerCase()}_${cuts.bottom
            .replace("Bottom_", "")
            .toLowerCase()}.glb`;
      const { sizeKB } = await eng.exportRiggedGLB(fname);
      setExportBtnState("success");
      showToast({
        title: `Rigged .GLB Exported (${sizeKB} KB)`,
        description: isCustomPrajaRig(gender)
          ? `${fname} · Custom Praja 22-bone Three.js/Blender ready`
          : `${fname} · 48-bone Mixamo/Three.js ready`,
        status: "success",
      });
      setTimeout(() => setExportBtnState("idle"), 2000);
    } catch (err) {
      setExportBtnState("error");
      showToast({
        title: "GLB Export Failed",
        description: err instanceof Error ? err.message : "Unknown error",
        status: "error",
      });
      setTimeout(() => setExportBtnState("idle"), 2200);
    }
  };

  const handleToggleRecordWebM = () => {
    const eng = engineRef.current;
    if (!eng) return;
    if (!isRecording) {
      if (pose === "stance" || pose === "apose") {
        setPose("spin");
      }
      setIsRecording(true);
      eng.startRecordingWebM((blob) => {
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `ps2_gorpcore_${gender}_clip.webm`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 4000);
        showToast({
          title: "Turntable Video Saved (.WebM)",
          description: `${(blob.size / 1024 / 1024).toFixed(2)} MB · Ready for video editing`,
          status: "success",
        });
      });
    } else {
      eng.stopRecordingWebM();
      setIsRecording(false);
    }
  };

  const curSlot = slots[activeMat];
  const activeDyeChoice = curSlot.tintAmt === 0 ? "none" : curSlot.tintColor;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-background text-foreground select-none">
      {/* TOP BAR */}
      <header className="z-20 flex h-14 shrink-0 items-center justify-between border-b border-border bg-card/85 px-4 backdrop-blur-xl">
        <div className="flex items-center gap-3">
          <div className="flex h-8 items-center gap-1.5 rounded-lg bg-primary px-2.5 font-mono text-[11px] font-bold tracking-wider text-primary-foreground shadow-sm">
            <span>PS2</span>
            <span className="opacity-50">//</span>
            <span>UV</span>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-tight">PS2 Fashion &amp; UV Studio</h1>
              <span className="rounded-md border border-border-strong bg-secondary px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
                v2.0 · beUI
              </span>
            </div>
            <p className="text-[11px] text-muted-foreground">
              Modular Gorpcore Cuttingan · Multi-Layer UV Composer · 48-Bone GLB &amp; Video Studio
            </p>
          </div>
        </div>

        {/* Model Switcher (beUI Tabs): Male Modular (default) · Female Modular · Praja HD 40K */}
        <div className="hidden md:flex items-center gap-2">
          <Tabs
            value={gender}
            onValueChange={(v) => handleGenderChange(v as GenderKey)}
            variant="segment"
            sound
          >
            <TabsList className="h-9 bg-secondary/90 p-1">
              <TabsTrigger value="male" className="px-3 py-1 text-xs">
                Male · 1.82m
              </TabsTrigger>
              <TabsTrigger value="female" className="px-3 py-1 text-xs">
                Female · 1.71m
              </TabsTrigger>
              <TabsTrigger value="praja40k" className="gap-1.5 px-3 py-1 text-xs">
                <span className="size-1.5 rounded-full bg-primary shadow-[0_0_6px_#d4ff33]" />
                <span>Praja HD · 40K</span>
              </TabsTrigger>
            </TabsList>
          </Tabs>
        </div>

        {/* Right Header Actions (beUI MetallicButton + StatefulButton) */}
        <div className="flex items-center gap-2">
          <Button
            variant="ghost"
            size="icon"
            aria-label={soundEnabled ? "Mute UI sounds" : "Unmute UI sounds"}
            onClick={onToggleSound}
            className="size-8 rounded-lg border border-border bg-secondary/60 text-muted-foreground hover:text-foreground"
          >
            {soundEnabled ? <Volume2 className="size-4" /> : <VolumeX className="size-4" />}
          </Button>

          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              const eng = engineRef.current;
              if (!eng) return;
              const a = document.createElement("a");
              a.href = eng.capturePNG();
              a.download = `ps2_${gender}_snapshot.png`;
              a.click();
              showToast({ title: "PNG Frame Captured", status: "neutral" });
            }}
            className="h-8 gap-1.5 rounded-lg border border-border bg-secondary/60 px-2.5 text-xs"
          >
            <Camera className="size-3.5" />
            <span className="hidden lg:inline">Frame</span>
          </Button>

          <MetallicButton
            size="sm"
            onClick={handleToggleRecordWebM}
            className="h-8 rounded-lg px-3 text-xs font-medium"
          >
            {isRecording ? (
              <>
                <Square className="size-3 fill-red-500 text-red-500" />
                <span>Stop ({recSeconds.toFixed(1)}s)</span>
              </>
            ) : (
              <>
                <Film className="size-3.5 text-lime-300" />
                <span>Rec .WebM</span>
              </>
            )}
          </MetallicButton>

          <StatefulButton
            size="sm"
            state={exportBtnState}
            loadingText="Baking GLB…"
            successText="Saved .GLB"
            errorText="Retry GLB"
            icon={<Download className="size-3.5" />}
            onClick={handleExportGLB}
            className="h-8 rounded-lg bg-primary px-3.5 text-xs font-semibold text-primary-foreground hover:bg-primary/90"
          >
            Export .GLB
          </StatefulButton>
        </div>
      </header>

      {/* MAIN 3-COLUMN STUDIO */}
      <div className="grid min-h-0 flex-1 grid-cols-1 md:grid-cols-[296px_1fr_352px] lg:grid-cols-[316px_1fr_368px]">
        {/* LEFT SIDEBAR: WARDROBE CUTTINGAN & PS2 ENGINE */}
        <aside className="scrollbar-hide flex flex-col gap-3 overflow-y-auto border-r border-border bg-card/60 p-3">
          <Tabs
            value={leftTab}
            onValueChange={(v) => setLeftTab(v as "wardrobe" | "engine")}
            variant="segment"
            sound
          >
            <TabsList className="w-full bg-secondary/90 p-1">
              <TabsTrigger value="wardrobe" className="flex-1 gap-1.5 py-1 text-xs">
                <Layers className="size-3.5" />
                <span>Cuttingan</span>
              </TabsTrigger>
              <TabsTrigger value="engine" className="flex-1 gap-1.5 py-1 text-xs">
                <Sliders className="size-3.5" />
                <span>PS2 &amp; Video</span>
              </TabsTrigger>
            </TabsList>

            {/* TAB 1: WARDROBE & PRESETS */}
            <TabsContent value="wardrobe" className="mt-3 flex flex-col gap-3">
              {isCustomPrajaRig(gender) && (
                <div className="flex flex-col gap-2.5 rounded-xl border border-primary/40 bg-primary/8 p-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-1.5">
                      <span className="size-2 rounded-full bg-primary shadow-[0_0_8px_#d4ff33]" />
                      <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-primary">
                        {gender === "praja40k" ? "Praja HD · 40K Model" : "Praja 5K PS2 Preset"}
                      </span>
                    </div>
                    <span className="font-mono text-[10px] text-muted-foreground">
                      {stats.totalTris.toLocaleString()} TRIS
                    </span>
                  </div>
                  <p className="text-[11px] leading-relaxed text-foreground/80">
                    {gender === "praja40k"
                      ? "Smooth 40K hy3d-model (1) wrapped per section across 4 clean UV slots."
                      : "Low-poly 5K hy3d-model (2) wrapped per section across 4 clean UV slots."}
                  </p>
                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      onClick={() => handleGenderChange("praja1to1")}
                      className={`press rounded-md border px-2 py-1 font-mono text-[10.5px] font-semibold transition-colors ${
                        gender === "praja1to1"
                          ? "border-primary bg-primary/20 text-primary"
                          : "border-border bg-background/70 text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      5K PS2 (hy3d-2)
                    </button>
                    <button
                      type="button"
                      onClick={() => handleGenderChange("praja40k")}
                      className={`press rounded-md border px-2 py-1 font-mono text-[10.5px] font-semibold transition-colors ${
                        gender === "praja40k"
                          ? "border-primary bg-primary/20 text-primary"
                          : "border-border bg-background/70 text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      40K HD (hy3d-1)
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        { id: "atlas" as PrajaTexPack, label: "Stylized Atlas", full: false },
                        { id: "photo" as PrajaTexPack, label: "Photo Wrap", full: false },
                        { id: "clay" as PrajaTexPack, label: "Sculpt Clay", full: false },
                        { id: "iron" as PrajaTexPack, label: "Besi / Iron", full: false },
                        { id: "blackmetal" as PrajaTexPack, label: "Metal Item · Black Chrome", full: true },
                      ] as const
                    ).map((tp) => (
                      <button
                        key={tp.id}
                        type="button"
                        onClick={() => handlePrajaTexPackChange(tp.id)}
                        className={`press rounded-md border px-2 py-1 font-mono text-[10px] font-semibold transition-colors ${
                          tp.full ? "col-span-2" : ""
                        } ${
                          prajaTexPack === tp.id
                            ? "border-lime-400/80 bg-lime-400/15 text-lime-300"
                            : "border-border bg-background/70 text-muted-foreground hover:text-foreground"
                        }`}
                      >
                        {tp.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      onClick={() => handlePrajaShoeSwap("Shoes_NB990")}
                      className={`press rounded-md border px-2 py-1 font-mono text-[10px] font-semibold transition-colors ${
                        cuts.shoes !== "Shoes_FuelCellTrail"
                          ? "border-orange-400/80 bg-orange-400/15 text-orange-200"
                          : "border-border bg-background/70 text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      Shoe · NB 990v5
                    </button>
                    <button
                      type="button"
                      onClick={() => handlePrajaShoeSwap("Shoes_FuelCellTrail")}
                      className={`press rounded-md border px-2 py-1 font-mono text-[10px] font-semibold transition-colors ${
                        cuts.shoes === "Shoes_FuelCellTrail"
                          ? "border-orange-400/80 bg-orange-400/15 text-orange-200"
                          : "border-border bg-background/70 text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      Shoe · NB FuelCell
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        { mk: "Top" as MatSlotKey, label: "Funnel Jacket" },
                        { mk: "Bottom" as MatSlotKey, label: "Pango Cargo" },
                        {
                          mk: "Shoes" as MatSlotKey,
                          label: cuts.shoes === "Shoes_FuelCellTrail" ? "NB FuelCell" : "NB 990v5",
                        },
                        { mk: "Skin" as MatSlotKey, label: "Face & Hair" },
                      ] as const
                    ).map((item) => (
                      <button
                        key={item.mk}
                        type="button"
                        onClick={() => setActiveMat(item.mk)}
                        className={`press flex items-center justify-between rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition-colors ${
                          activeMat === item.mk
                            ? "border-primary/70 bg-primary/15 text-foreground"
                            : "border-border bg-background/70 text-foreground/80 hover:border-border-strong"
                        }`}
                      >
                        <span>{item.label}</span>
                        <span
                          className="size-2 rounded-full"
                          style={{ backgroundColor: MAT_UV_STROKE[item.mk] }}
                        />
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => handleGenderChange("male")}
                    className="press mt-0.5 flex items-center justify-center gap-1.5 rounded-lg border border-border-strong bg-background/80 px-2.5 py-1.5 text-[11px] font-medium text-muted-foreground hover:border-primary/50 hover:text-foreground"
                  >
                    <Layers className="size-3 text-primary" />
                    <span>Swap 25 Modular Cuttingans (Male/Female) →</span>
                  </button>
                </div>
              )}

              {/* Presets + Shuffle */}
              <div className="rounded-xl border border-border bg-secondary/45 p-3">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Gorpcore Lookbooks
                  </span>
                  <button
                    type="button"
                    onClick={handleRandomize}
                    className="press inline-flex items-center gap-1 rounded-md border border-border-strong bg-accent px-2 py-0.5 text-[11px] font-medium text-foreground hover:border-primary/50"
                  >
                    <Shuffle className="size-3 text-primary" />
                    <span>Shuffle</span>
                  </button>
                </div>

                <div className="grid gap-1.5">
                  {Object.entries(PRESETS).map(([key, p]) => {
                    const active = activePreset === key;
                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => handleApplyPreset(key)}
                        className={`press flex items-center justify-between rounded-lg border px-3 py-2 text-left transition-colors ${
                          active
                            ? "border-primary/70 bg-primary/12 text-foreground"
                            : "border-border bg-background/60 text-foreground/85 hover:border-border-strong hover:bg-accent/50"
                        }`}
                      >
                        <div>
                          <div className="text-xs font-semibold">{p.name}</div>
                          <div className="text-[10.5px] text-muted-foreground">{p.subtitle}</div>
                        </div>
                        {active && <Check className="size-3.5 text-primary" />}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Modular Cuttingan Selectors */}
              <div className="flex flex-col gap-2.5 rounded-xl border border-border bg-secondary/45 p-3">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Modular Silhouette
                  </span>
                  <span className="font-mono text-[10px] text-primary">25 MESHES</span>
                </div>

                {CUT_CATEGORIES.map((cat) => (
                  <div key={cat.key} className="flex flex-col gap-1.5">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="font-medium text-foreground/85">{cat.label}</span>
                      <button
                        type="button"
                        onClick={() => setActiveMat(cat.mat)}
                        className="font-mono text-[10px] text-muted-foreground hover:text-primary"
                      >
                        Edit UV →
                      </button>
                    </div>
                    <Tabs
                      value={cuts[cat.key]}
                      onValueChange={(v) => handleCutChange(cat.key, v, cat.mat)}
                      variant="segment"
                      sound
                    >
                      <TabsList className="w-full bg-background/80 p-0.5">
                        {cat.options.map((opt) => (
                          <TabsTrigger
                            key={opt.value}
                            value={opt.value}
                            className="flex-1 px-2 py-1 text-[11px]"
                          >
                            {opt.label}
                          </TabsTrigger>
                        ))}
                      </TabsList>
                    </Tabs>

                    {cat.key === "top" && (
                      <div className="mt-0.5 rounded-lg border border-border/80 bg-background/45 p-2">
                        <div className="mb-1 flex items-center justify-between text-[10.5px]">
                          <span className="font-mono uppercase tracking-wider text-primary/90">
                            Shoulder Cut Variant
                          </span>
                          <span className="text-[10px] text-muted-foreground">
                            {SHOULDER_STYLES.find((s) => s.value === cuts.shoulder)?.hint}
                          </span>
                        </div>
                        <Tabs
                          value={cuts.shoulder}
                          onValueChange={(v) => {
                            const next = { ...cuts, shoulder: v as ShoulderStyleKey };
                            setCuts(next);
                            setActivePreset("");
                            if (engineRef.current) {
                              setStats(engineRef.current.updateVisibility(next));
                            }
                          }}
                          variant="segment"
                          sound
                        >
                          <TabsList className="w-full bg-background/90 p-0.5">
                            {SHOULDER_STYLES.map((sh) => (
                              <TabsTrigger
                                key={sh.value}
                                value={sh.value}
                                className="flex-1 px-2 py-1 text-[11px]"
                              >
                                {sh.label}
                              </TabsTrigger>
                            ))}
                          </TabsList>
                        </Tabs>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </TabsContent>

            {/* TAB 2: PS2 SHADER ENGINE & VIDEO CONTROLS */}
            <TabsContent value="engine" className="mt-3 flex flex-col gap-3">
              <div className="flex flex-col gap-3 rounded-xl border border-border bg-secondary/45 p-3">
                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <span className="text-xs font-medium">Texture Crunch Resolution</span>
                    <span className="font-mono text-[11px] text-primary">{ps2Res}×{ps2Res}</span>
                  </div>
                  <Tabs
                    value={ps2Res}
                    onValueChange={(v) => setPs2Res(v as "64" | "128" | "256" | "512" | "1024")}
                    variant="segment"
                    sound
                  >
                    <TabsList className="w-full bg-background/80 p-0.5">
                      <TabsTrigger value="64" className="flex-1 py-1 font-mono text-[10.5px]">64</TabsTrigger>
                      <TabsTrigger value="128" className="flex-1 py-1 font-mono text-[10.5px]">128</TabsTrigger>
                      <TabsTrigger value="256" className="flex-1 py-1 font-mono text-[10.5px]">256</TabsTrigger>
                      <TabsTrigger value="512" className="flex-1 py-1 font-mono text-[10.5px]">512</TabsTrigger>
                      <TabsTrigger value="1024" className="flex-1 py-1 font-mono text-[10.5px]">1K</TabsTrigger>
                    </TabsList>
                  </Tabs>
                </div>

                <div className="h-px bg-border" />

                <div className="flex flex-col gap-2.5">
                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-xs font-medium">5-Bit RGB Hardware Crunch</div>
                      <div className="text-[10.5px] text-muted-foreground">32 levels/channel PS1/PS2 color</div>
                    </div>
                    <Switch checked={quantize} onCheckedChange={setQuantize} sound ariaLabel="5-bit quantization" />
                  </div>

                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-xs font-medium">Nearest-Neighbor Texels</div>
                      <div className="text-[10.5px] text-muted-foreground">Sharp pixelated retro filtering</div>
                    </div>
                    <Switch checked={nearest} onCheckedChange={setNearest} sound ariaLabel="Nearest filter" />
                  </div>

                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-xs font-medium">Unlit Diffuse Shading</div>
                      <div className="text-[10.5px] text-muted-foreground">Pure flat GTA/THUG texture look</div>
                    </div>
                    <Switch checked={unlit} onCheckedChange={setUnlit} sound ariaLabel="Unlit shading" />
                  </div>

                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-xs font-medium">3D Topology Wireframe</div>
                      <div className="text-[10.5px] text-muted-foreground">Inspect low-poly quad/tri flow</div>
                    </div>
                    <Switch checked={wireframe} onCheckedChange={setWireframe} sound ariaLabel="3D wireframe" />
                  </div>
                </div>
              </div>

              {/* VIDEO PRODUCTION SUITE */}
              <div className="flex flex-col gap-2.5 rounded-xl border border-border bg-secondary/45 p-3">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Video Production Suite
                  </span>
                  <Sparkles className="size-3.5 text-primary" />
                </div>

                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-xs font-medium">CRT Scanline Overlay</div>
                    <div className="text-[10.5px] text-muted-foreground">Preview retro VHS/CRT monitor feel</div>
                  </div>
                  <Switch checked={crtScanlines} onCheckedChange={setCrtScanlines} sound ariaLabel="CRT scanlines" />
                </div>

                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-xs font-medium">Chroma Key Green Screen</div>
                    <div className="text-[10.5px] text-muted-foreground">#00B140 bg for Premiere / AE</div>
                  </div>
                  <Switch checked={chromaGreen} onCheckedChange={setChromaGreen} sound ariaLabel="Chroma green" />
                </div>
              </div>
            </TabsContent>
          </Tabs>
        </aside>

        {/* CENTER 3D VIEWPORT WITH FLOATING beUI DYNAMIC ISLAND & POSE DOCK */}
        <main className="relative min-h-0 min-w-0 overflow-hidden bg-[radial-gradient(circle_at_50%_38%,#1c2029_0%,#090a0d_78%)]">
          <div ref={vpRef} className="h-full w-full" />

          {crtScanlines && <div className="crt-overlay pointer-events-none absolute inset-0 z-10" />}

          {/* TOP FLOATING beUI DYNAMIC ISLAND */}
          <div className="pointer-events-none absolute inset-x-0 top-3.5 z-20 flex justify-center">
            <div className="pointer-events-auto">
              <DynamicIsland
                view={islandView}
                className="border border-white/12 bg-zinc-950/92 text-zinc-100 backdrop-blur-xl"
                compact={
                  <button
                    type="button"
                    onClick={() => setIslandInspectOpen(true)}
                    className="flex items-center gap-2 whitespace-nowrap font-mono text-[11px]"
                  >
                    <span className="size-2 shrink-0 rounded-full bg-primary shadow-[0_0_8px_#d4ff33]" />
                    <span className="uppercase text-zinc-300">
                      {gender === "praja40k" ? "PRAJA 40K" : gender === "praja1to1" ? "PRAJA 5K" : gender}
                    </span>
                    <span className="text-zinc-600">·</span>
                    <span className="font-semibold text-primary">{stats.totalTris.toLocaleString()} TRIS</span>
                    <span className="text-zinc-600">·</span>
                    <span className="text-zinc-400">{ps2Res}PX</span>
                  </button>
                }
              >
                <DynamicIslandView id="recording" className="px-5 py-3">
                  <div className="flex items-center gap-4">
                    <span className="flex items-center gap-2 font-mono text-xs font-semibold text-red-400">
                      <span className="size-2.5 animate-ping rounded-full bg-red-500" />
                      REC {recSeconds.toFixed(1)}s
                    </span>
                    <span className="text-xs text-zinc-400">30fps VP9 WebM</span>
                    <button
                      type="button"
                      onClick={handleToggleRecordWebM}
                      className="rounded-full bg-red-500 px-3 py-1 text-xs font-semibold text-white hover:bg-red-400"
                    >
                      Stop &amp; Save
                    </button>
                  </div>
                </DynamicIslandView>

                <DynamicIslandView id="exporting" className="px-5 py-3">
                  <div className="flex items-center gap-3 font-mono text-xs">
                    <span className="size-2 animate-pulse rounded-full bg-primary" />
                    <span>Packing 48-bone SkinnedMesh + {ps2Res}px PS2 textures…</span>
                  </div>
                </DynamicIslandView>

                <DynamicIslandView id="inspector" className="px-5 py-4">
                  <div className="flex w-64 flex-col gap-2">
                    <div className="flex items-center justify-between border-b border-white/10 pb-1.5">
                      <span className="font-mono text-[11px] font-semibold text-primary">
                        ACTIVE MESH BUDGET
                      </span>
                      <button
                        type="button"
                        onClick={() => setIslandInspectOpen(false)}
                        className="text-[11px] text-zinc-400 hover:text-white"
                      >
                        Close
                      </button>
                    </div>
                    <div className="flex max-h-36 flex-col gap-1 overflow-y-auto font-mono text-[11px]">
                      {stats.partBreakdown.map((p) => (
                        <div key={p.name} className="flex justify-between text-zinc-300">
                          <span>{p.name}</span>
                          <span className="text-zinc-400">{p.tris}t</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </DynamicIslandView>
              </DynamicIsland>
            </div>
          </div>

          {/* BOTTOM FLOATING MOTION & POSE DOCK (beUI Pill Tabs) */}
          <div className="pointer-events-none absolute inset-x-0 bottom-4 z-20 flex flex-col items-center gap-1.5">
            <div className="glass pointer-events-auto rounded-full px-1.5 py-1">
              <Tabs value={pose} onValueChange={(v) => setPose(v as PoseMode)} variant="pill" sound>
                <TabsList className="bg-transparent">
                  <TabsTrigger value="stance" className="px-3.5 py-1 text-xs">
                    Gorp Stance
                  </TabsTrigger>
                  <TabsTrigger value="walk" className="px-3.5 py-1 text-xs">
                    Walk Cycle
                  </TabsTrigger>
                  <TabsTrigger value="spin" className="px-3.5 py-1 text-xs">
                    Turntable
                  </TabsTrigger>
                  <TabsTrigger value="apose" className="px-3.5 py-1 text-xs">
                    Mixamo A-Pose
                  </TabsTrigger>
                </TabsList>
              </Tabs>
            </div>
            <span className="font-mono text-[10px] text-zinc-400/80">
              Drag to Orbit 360° · Scroll to Zoom · Right-Drag to Pan
            </span>
          </div>

          {loadingRig && (
            <div className="absolute inset-0 z-30 flex flex-col items-center justify-center gap-3 bg-zinc-950/80 backdrop-blur-sm">
              <div className="size-7 animate-spin rounded-full border-2 border-zinc-700 border-t-primary" />
              <span className="font-mono text-xs text-zinc-300">
                {gender === "praja40k"
                  ? "Loading Praja 40K HD Sculpt…"
                  : gender === "praja1to1"
                  ? "Loading Praja 5K PS2 Preset…"
                  : "Loading 48-bone PS2 Wardrobe…"}
              </span>
            </div>
          )}
        </main>

        {/* RIGHT SIDEBAR: MULTI-LAYER UV TEXTURE COMPOSER */}
        <aside className="scrollbar-hide flex flex-col gap-3 overflow-y-auto border-l border-border bg-card/60 p-3">
          {/* Active Material Slot Tabs */}
          <div className="rounded-xl border border-border bg-secondary/45 p-2.5">
            <div className="mb-2 flex items-center justify-between px-0.5">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                UV Material Slot
              </span>
              <span
                className="rounded px-1.5 py-0.5 font-mono text-[10px] font-bold"
                style={{
                  color: MAT_UV_STROKE[activeMat],
                  backgroundColor: `${MAT_UV_STROKE[activeMat]}1a`,
                }}
              >
                Mat_{activeMat}
              </span>
            </div>

            <Tabs
              value={activeMat}
              onValueChange={(v) => setActiveMat(v as MatSlotKey)}
              variant="segment"
              sound
            >
              <TabsList className="flex w-full bg-background/80 p-0.5">
                {(isCustomPrajaRig(gender) ? PRAJA_1TO1_SLOTS : ALL_MAT_SLOTS).map((mk) => {
                  const isCustom = isCustomPrajaRig(gender);
                  const shortLabel =
                    mk === "Bottom"
                      ? isCustom ? "Cargo" : "Btm"
                      : mk === "Shoes"
                      ? isCustom
                        ? cuts.shoes === "Shoes_FuelCellTrail"
                          ? "FuelCell"
                          : "NB 990"
                        : "Shoe"
                      : mk === "Top"
                      ? isCustom ? "Jacket" : "Top"
                      : mk === "Headwear"
                      ? "Head"
                      : mk === "Shades"
                      ? "Lens"
                      : mk === "Skin"
                      ? "Face"
                      : mk;
                  return (
                    <TabsTrigger key={mk} value={mk} className="flex-1 px-1.5 py-1 text-[11px]">
                      {shortLabel}
                    </TabsTrigger>
                  );
                })}
              </TabsList>
            </Tabs>
          </div>

          {/* LIVE INTERACTIVE UV STAGE */}
          <div className="flex flex-col gap-2 rounded-xl border border-border bg-secondary/45 p-3">
            <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-border-strong bg-zinc-950 shadow-inner">
              <canvas
                ref={uvCanvasRef}
                width={336}
                height={336}
                onPointerDown={(e) => {
                  if (composerLayer === "decal" && curSlot.decal.img) {
                    draggingDecalRef.current = true;
                    e.currentTarget.setPointerCapture(e.pointerId);
                    updateDecalPosFromEvent(e);
                  }
                }}
                onPointerMove={(e) => {
                  if (draggingDecalRef.current) updateDecalPosFromEvent(e);
                }}
                onPointerUp={() => {
                  draggingDecalRef.current = false;
                }}
                className={`h-full w-full [image-rendering:pixelated] ${
                  composerLayer === "decal" && curSlot.decal.img ? "cursor-crosshair" : "cursor-default"
                }`}
              />
              {composerLayer === "decal" && curSlot.decal.img && (
                <span className="pointer-events-none absolute bottom-2 left-2 rounded bg-black/75 px-2 py-0.5 font-mono text-[10px] text-primary">
                  Drag decal on UV
                </span>
              )}
            </div>

            <div className="flex items-center justify-between pt-0.5">
              <Switch
                checked={showUV}
                onCheckedChange={setShowUV}
                sound
                label="UV Wireframe"
                className="text-xs"
              />
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={handleDownloadUVTemplate}
                  className="press inline-flex items-center gap-1 rounded-md border border-border-strong bg-background/80 px-2.5 py-1 text-[11px] font-medium text-foreground hover:border-primary/60"
                >
                  <Download className="size-3 text-primary" />
                  <span>UV Guide PNG</span>
                </button>
              </div>
            </div>
          </div>

          {/* LAYER COMPOSER: BASE FABRIC vs LOGO DECAL */}
          <div className="flex flex-col gap-3 rounded-xl border border-border bg-secondary/45 p-3">
            <Tabs
              value={composerLayer}
              onValueChange={(v) => setComposerLayer(v as "fabric" | "decal")}
              variant="segment"
              sound
            >
              <TabsList className="w-full bg-background/80 p-0.5">
                <TabsTrigger value="fabric" className="flex-1 py-1 text-xs">
                  1. Base Fabric PNG
                </TabsTrigger>
                <TabsTrigger value="decal" className="flex-1 py-1 text-xs">
                  2. Logo / Decal Overlay
                </TabsTrigger>
              </TabsList>

              {/* LAYER 1: BASE FABRIC */}
              <TabsContent value="fabric" className="mt-3 flex flex-col gap-3">
                <FileUpload
                  value={uploadQueue}
                  onValueChange={setUploadQueue}
                  onFilesAdded={handleFilesAdded}
                  accept="image/png,image/jpeg,image/webp"
                  multiple={false}
                  title={`Drop ${activeMat} texture PNG`}
                  description="Auto-fitted & quantized to PS2 palette"
                  browseLabel="Upload"
                  classNames={{
                    dropzone: "py-2.5 px-3 rounded-lg bg-background/70 border-border-strong",
                    queue: "hidden",
                  }}
                />

                {/* Starter Fabric Swatches */}
                <div>
                  <span className="mb-1.5 block font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                    Starter {activeMat} Library
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    {STARTER_SWATCHES[activeMat].map((sw) => {
                      let resolvedUrl = sw.url;
                      if (isCustomPrajaRig(gender)) {
                        const isFuelCellActive = activeMat === "Shoes" && cuts.shoes === "Shoes_FuelCellTrail";
                        if (sw.url.includes("mat_sculpt_clay")) {
                          resolvedUrl = isFuelCellActive
                            ? sw.url
                            : getPrajaTextureMap(gender, "clay")[activeMat] || sw.url;
                        } else if (sw.url.includes("mat_forged_iron")) {
                          resolvedUrl = isFuelCellActive
                            ? sw.url
                            : getPrajaTextureMap(gender, "iron")[activeMat] || sw.url;
                        } else if (sw.url.includes("mat_black_metal")) {
                          resolvedUrl = isFuelCellActive
                            ? sw.url
                            : getPrajaTextureMap(gender, "blackmetal")[activeMat] || sw.url;
                        } else if (sw.url.includes("praja_atlas_40k_")) {
                          resolvedUrl = getPrajaTextureMap(gender, "atlas")[activeMat] || sw.url;
                        } else if (sw.url.includes("praja_hy3d1_")) {
                          resolvedUrl = getPrajaTextureMap(gender, "photo")[activeMat] || sw.url;
                        }
                      }
                      const selected = curSlot.srcUrl === resolvedUrl;
                      return (
                        <button
                          key={sw.label}
                          type="button"
                          title={sw.label}
                          onClick={async () => {
                            const im = await loadImgCached(resolvedUrl);
                            mutateSlot(activeMat, (prev) => ({
                              ...prev,
                              img: im,
                              srcUrl: resolvedUrl,
                            }));
                          }}
                          className={`press relative size-11 overflow-hidden rounded-lg border transition-all ${
                            selected
                              ? "border-primary ring-2 ring-primary/30"
                              : "border-border-strong opacity-80 hover:opacity-100"
                          }`}
                        >
                          <img
                            src={resolvedUrl}
                            alt={sw.label}
                            className="h-full w-full object-cover [image-rendering:pixelated]"
                          />
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Gorpcore Dye Swatches (beUI ColorSelector + Morphing ColorPicker!) */}
                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                      Garment Dye Tint
                    </span>
                    <ColorPicker
                      value={curSlot.tintColor}
                      onValueChange={(hex) =>
                        mutateSlot(activeMat, (p) => ({
                          ...p,
                          tintColor: hex,
                          tintAmt: p.tintAmt === 0 ? 48 : p.tintAmt,
                        }))
                      }
                    >
                      <ColorPickerTrigger className="inline-flex items-center gap-1.5 rounded-md border border-border-strong bg-background/80 px-2 py-0.5 text-[11px]">
                        <ColorPickerSwatch className="size-3.5 rounded-sm" />
                        <span className="font-mono text-[10px]">{curSlot.tintColor}</span>
                      </ColorPickerTrigger>
                      <ColorPickerContent align="end">
                        <ColorPickerArea />
                        <ColorPickerHue />
                        <ColorPickerHexInput />
                      </ColorPickerContent>
                    </ColorPicker>
                  </div>

                  <ColorSelector
                    value={activeDyeChoice}
                    onValueChange={(val) => {
                      if (val === "none") {
                        mutateSlot(activeMat, (p) => ({ ...p, tintAmt: 0 }));
                      } else {
                        mutateSlot(activeMat, (p) => ({
                          ...p,
                          tintColor: val,
                          tintAmt: p.tintAmt === 0 ? 48 : p.tintAmt,
                        }));
                      }
                    }}
                  >
                    <ColorSelectorList className="gap-2 p-0.5">
                      {DYE_SWATCHES.map((sw) => (
                        <ColorSelectorItem
                          key={sw.value}
                          value={sw.value}
                          color={sw.color}
                          label={sw.label}
                          style={{ backgroundColor: sw.color }}
                          className="size-7"
                        />
                      ))}
                    </ColorSelectorList>
                  </ColorSelector>
                </div>

                {/* Spring RangeSliders (beUI RangeSlider) */}
                <div className="flex flex-col gap-2.5 pt-1">
                  <SliderField
                    label="Zoom / Scale"
                    display={`${curSlot.scale.toFixed(2)}×`}
                    value={curSlot.scale}
                    min={0.4}
                    max={2.8}
                    step={0.02}
                    onChange={(v) => mutateSlot(activeMat, (p) => ({ ...p, scale: v }))}
                  />
                  <SliderField
                    label="Offset X"
                    display={`${Math.round(curSlot.offX * 100)}%`}
                    value={curSlot.offX}
                    min={-0.5}
                    max={0.5}
                    step={0.01}
                    onChange={(v) => mutateSlot(activeMat, (p) => ({ ...p, offX: v }))}
                  />
                  <SliderField
                    label="Offset Y"
                    display={`${Math.round(curSlot.offY * 100)}%`}
                    value={curSlot.offY}
                    min={-0.5}
                    max={0.5}
                    step={0.01}
                    onChange={(v) => mutateSlot(activeMat, (p) => ({ ...p, offY: v }))}
                  />
                  <SliderField
                    label="Dye Intensity"
                    display={`${curSlot.tintAmt}%`}
                    value={curSlot.tintAmt}
                    min={0}
                    max={100}
                    step={2}
                    onChange={(v) => mutateSlot(activeMat, (p) => ({ ...p, tintAmt: v }))}
                  />
                  <SliderField
                    label="Contrast"
                    display={`${curSlot.contrast}%`}
                    value={curSlot.contrast}
                    min={65}
                    max={165}
                    step={2}
                    onChange={(v) => mutateSlot(activeMat, (p) => ({ ...p, contrast: v }))}
                  />

                  <div className="flex items-center justify-between pt-1">
                    <Switch
                      checked={curSlot.flipX}
                      onCheckedChange={(c) => mutateSlot(activeMat, (p) => ({ ...p, flipX: c }))}
                      sound
                      label="Mirror Horizontal"
                    />
                    <button
                      type="button"
                      onClick={() =>
                        mutateSlot(activeMat, (p) => ({
                          ...p,
                          scale: 1,
                          offX: 0,
                          offY: 0,
                          bright: 100,
                          contrast: 105,
                          tintAmt: 0,
                          flipX: false,
                        }))
                      }
                      className="inline-flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground"
                    >
                      <RotateCcw className="size-3" />
                      <span>Reset</span>
                    </button>
                  </div>
                </div>
              </TabsContent>

              {/* LAYER 2: GRAPHIC / LOGO DECAL OVERLAY */}
              <TabsContent value="decal" className="mt-3 flex flex-col gap-3">
                <FileUpload
                  value={uploadQueue}
                  onValueChange={setUploadQueue}
                  onFilesAdded={handleFilesAdded}
                  accept="image/png,image/webp,image/svg+xml,image/jpeg"
                  multiple={false}
                  title="Drop transparent Logo / Graphic PNG"
                  description="Stamp brand logos on chest, thigh, or cap"
                  browseLabel="Add Logo"
                  classNames={{
                    dropzone: "py-2.5 px-3 rounded-lg bg-background/70 border-border-strong",
                    queue: "hidden",
                  }}
                />

                {curSlot.decal.img ? (
                  <div className="flex flex-col gap-2.5">
                    <div className="flex items-center justify-between rounded-lg border border-border bg-background/60 px-2.5 py-1.5 text-xs">
                      <span className="truncate font-mono text-[11px] text-primary">
                        {curSlot.decal.name || "Logo Decal"}
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          mutateSlot(activeMat, (p) => ({
                            ...p,
                            decal: { ...p.decal, img: null, name: "" },
                          }))
                        }
                        className="inline-flex items-center gap-1 text-[11px] text-red-400 hover:text-red-300"
                      >
                        <Trash2 className="size-3.5" />
                        <span>Remove</span>
                      </button>
                    </div>

                    <SliderField
                      label="Logo Size"
                      display={`${Math.round(curSlot.decal.scale * 100)}%`}
                      value={curSlot.decal.scale}
                      min={0.06}
                      max={0.85}
                      step={0.01}
                      onChange={(v) =>
                        mutateSlot(activeMat, (p) => ({ ...p, decal: { ...p.decal, scale: v } }))
                      }
                    />
                    <SliderField
                      label="Rotation"
                      display={`${curSlot.decal.rotation}°`}
                      value={curSlot.decal.rotation}
                      min={-180}
                      max={180}
                      step={2}
                      onChange={(v) =>
                        mutateSlot(activeMat, (p) => ({ ...p, decal: { ...p.decal, rotation: v } }))
                      }
                    />
                    <SliderField
                      label="Opacity"
                      display={`${curSlot.decal.opacity}%`}
                      value={curSlot.decal.opacity}
                      min={0}
                      max={100}
                      step={2}
                      onChange={(v) =>
                        mutateSlot(activeMat, (p) => ({ ...p, decal: { ...p.decal, opacity: v } }))
                      }
                    />
                  </div>
                ) : (
                  <div className="rounded-lg border border-dashed border-border-strong bg-background/40 p-4 text-center text-xs text-muted-foreground">
                    <Upload className="mx-auto mb-1.5 size-4 text-primary/80" />
                    Upload a transparent PNG badge/graphic above, then drag directly on the UV preview box to place it on your garment.
                  </div>
                )}
              </TabsContent>
            </Tabs>
          </div>
        </aside>
      </div>

      {/* OFFICIAL beUI MORPHING ANIMATED TOAST STACK */}
      <AnimatedToastStack
        toasts={toasts}
        onDismiss={dismissToast}
        onPause={pause}
        onResume={resume}
        position="bottom-right"
        fixed
        sound
      />
    </div>
  );
}

function SliderField({
  label,
  display,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  display: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-mono text-foreground/90">{display}</span>
      </div>
      <RangeSlider
        value={value}
        min={min}
        max={max}
        step={step}
        showTicks={false}
        sound
        aria-label={label}
        onValueChange={onChange}
        className="h-7 bg-background/85"
      />
    </div>
  );
}
