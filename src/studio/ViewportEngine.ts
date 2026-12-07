import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import {
  detectMaterialFinish,
  isCustomPrajaRig,
  resolveTopMeshName,
  type CutsState,
  type GenderKey,
  type MaterialFinish,
  type MatSlotKey,
  type PoseMode,
  type ShoulderStyleKey,
  type SlotTexState,
} from "./config";

export class ViewportEngine {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  controls: OrbitControls;
  grid: THREE.GridHelper;

  charRoot: THREE.Group | null = null;
  meshesByName: Record<string, THREE.Mesh> = {};
  bonesByName: Record<string, THREE.Bone> = {};
  restBoneQuats: Record<string, THREE.Quaternion> = {};
  restBonePos: Record<string, THREE.Vector3> = {};
  matsByKey: Partial<Record<MatSlotKey, THREE.Material>> = {};
  canvasesByKey: Record<MatSlotKey, HTMLCanvasElement>;
  texturesByKey: Partial<Record<MatSlotKey, THREE.CanvasTexture>> = {};

  currentGender: GenderKey = "male";
  poseMode: PoseMode = "stance";
  shoulderStyle: ShoulderStyleKey = "Squared";
  unlit = false;
  wireframe = false;
  nearest = false;
  quantize = false;
  ps2Res = 512;
  chromaGreen = false;

  private animId = 0;
  private clock = new THREE.Clock();
  private recorder: MediaRecorder | null = null;
  private recordedChunks: Blob[] = [];
  private disposed = false;
  private hemiLight: THREE.HemisphereLight;
  private keyLight: THREE.DirectionalLight;
  private fillLight: THREE.DirectionalLight;
  private metalEnvMap: THREE.Texture;
  private slotFinishByKey: Partial<Record<MatSlotKey, MaterialFinish>> = {};

  constructor(container: HTMLElement) {
    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(35, 1, 0.05, 50);
    this.camera.position.set(0.26, 0.96, 4.08);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;
    container.appendChild(this.renderer.domElement);

    // Dedicated studio reflection cubemap strictly for Forged Iron (Besi) PBR materials!
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.metalEnvMap = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0.93, 0);
    this.controls.minDistance = 0.8;
    this.controls.maxDistance = 6.5;
    this.controls.update();

    this.hemiLight = new THREE.HemisphereLight(0xf6f8ff, 0x2a3140, 0.85);
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(0xfff7ec, 0.72);
    this.keyLight.position.set(2.2, 3.8, 3.2);
    this.scene.add(this.keyLight);

    const rim = new THREE.DirectionalLight(0x9ecbff, 0.75);
    rim.position.set(-2.5, 2.4, -2.5);
    this.scene.add(rim);

    this.fillLight = new THREE.DirectionalLight(0xdce6ff, 0.25);
    this.fillLight.position.set(-2.2, 1.2, 2.0);
    this.scene.add(this.fillLight);

    // Soft radial ground contact shadow disc beneath footwear
    const shCvs = document.createElement("canvas");
    shCvs.width = 128;
    shCvs.height = 128;
    const sctx = shCvs.getContext("2d")!;
    const grad = sctx.createRadialGradient(64, 64, 6, 64, 64, 60);
    grad.addColorStop(0, "rgba(0,0,0,0.58)");
    grad.addColorStop(0.55, "rgba(0,0,0,0.22)");
    grad.addColorStop(1, "rgba(0,0,0,0)");
    sctx.fillStyle = grad;
    sctx.fillRect(0, 0, 128, 128);
    const shTex = new THREE.CanvasTexture(shCvs);
    const shMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(1.15, 1.15),
      new THREE.MeshBasicMaterial({ map: shTex, transparent: true, depthWrite: false })
    );
    shMesh.rotation.x = -Math.PI / 2;
    shMesh.position.y = 0.002;
    shMesh.name = "__StudioContactShadow";
    this.scene.add(shMesh);

    this.grid = new THREE.GridHelper(6, 24, 0x2f3744, 0x181c23);
    this.scene.add(this.grid);

    this.canvasesByKey = {
      Top: document.createElement("canvas"),
      Bottom: document.createElement("canvas"),
      Shoes: document.createElement("canvas"),
      Headwear: document.createElement("canvas"),
      Shades: document.createElement("canvas"),
      Bag: document.createElement("canvas"),
      Skin: document.createElement("canvas"),
    };

    this.resize(container);
    this.loop();
  }

  resize(container: HTMLElement) {
    const w = container.clientWidth || 800;
    const h = container.clientHeight || 600;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setChromaKey(enabled: boolean) {
    this.chromaGreen = enabled;
    this.grid.visible = !enabled;
    const sh = this.scene.getObjectByName("__StudioContactShadow");
    if (sh) sh.visible = !enabled;
    this.scene.background = enabled ? new THREE.Color(0x00b140) : null;
  }

  async loadGenderRig(gender: GenderKey): Promise<void> {
    this.currentGender = gender;
    // Balanced studio photo-wrap lighting for custom Praja sculpts so jet-black & face stay 1:1 crisp!
    const is1to1 = isCustomPrajaRig(gender);
    this.hemiLight.intensity = is1to1 ? 0.82 : 1.35;
    this.keyLight.intensity = is1to1 ? 0.72 : 1.25;
    this.fillLight.intensity = is1to1 ? 0.24 : 0.35;
    const url =
      gender === "praja40k"
        ? "/assets/praja_hy3d1_rigged.glb"
        : gender === "praja1to1"
        ? "/assets/praja_1to1_rigged.glb"
        : gender === "female"
        ? "/assets/gorpcore_wardrobe_female.glb"
        : "/assets/gorpcore_wardrobe_male.glb";
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync(url);

    if (this.charRoot) {
      this.scene.remove(this.charRoot);
    }
    this.meshesByName = {};
    this.bonesByName = {};
    this.restBoneQuats = {};
    this.restBonePos = {};

    const rawScene = gltf.scene;
    const root = new THREE.Group();
    root.name = `PS2_Gorpcore_${gender}`;
    root.add(rawScene);
    this.scene.add(root);
    this.charRoot = root;

    rawScene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        this.meshesByName[mesh.name] = mesh;
        const mat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
        mesh.userData.slotMat = mat?.name || "Mat_Top";
        mesh.frustumCulled = false;
      }
      if ((obj as THREE.Bone).isBone) {
        const bone = obj as THREE.Bone;
        this.bonesByName[bone.name] = bone;
        this.restBoneQuats[bone.name] = bone.quaternion.clone();
        this.restBonePos[bone.name] = bone.position.clone();
      }
    });

    // Ground character cleanly upright on Y=0 facing +Z camera!
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(rawScene);
    const size = new THREE.Vector3();
    box.getSize(size);
    if (size.z > size.y * 1.2) {
      rawScene.rotation.x = Math.PI / 2;
      root.updateMatrixWorld(true);
    }
    const uBox = new THREE.Box3().setFromObject(rawScene);
    const center = new THREE.Vector3();
    uBox.getCenter(center);
    rawScene.position.x -= center.x;
    rawScene.position.z -= center.z;
    rawScene.position.y -= uBox.min.y;
    root.updateMatrixWorld(true);

    const height = uBox.max.y - uBox.min.y;
    this.controls.target.set(0, height * 0.44, 0);
    this.controls.update();

    // Rebind active materials
    (["Top", "Bottom", "Shoes", "Headwear", "Shades", "Bag", "Skin"] as MatSlotKey[]).forEach((mk) => {
      this.applyMaterialToMeshes(mk);
    });
  }

  updateVisibility(cuts: CutsState): { totalTris: number; partBreakdown: { name: string; tris: number }[] } {
    this.shoulderStyle = cuts.shoulder;
    const isPraja1to1 = isCustomPrajaRig(this.currentGender);
    const prajaShoeMesh =
      cuts.shoes === "Shoes_FuelCellTrail" && this.meshesByName["Praja_Shoes_FuelCell"]
        ? "Praja_Shoes_FuelCell"
        : "Praja_Shoes";
    const activeSet = new Set<string>(
      isPraja1to1
        ? ["Praja_HeadHands", "Praja_Top", "Praja_Bottom", prajaShoeMesh]
        : ["Skin_HeadHands", resolveTopMeshName(cuts)]
    );
    if (!isPraja1to1) {
      if (cuts.top === "Top_BoxyTee") {
        activeSet.add("Skin_Forearms");
      }
      (["bottom", "shoes", "headwear", "shades", "bag"] as const).forEach((k) => {
        const v = cuts[k];
        if (v && v !== "none") activeSet.add(v);
      });
    }

    let totalTris = 0;
    const partBreakdown: { name: string; tris: number }[] = [];
    for (const [name, mesh] of Object.entries(this.meshesByName)) {
      const vis = activeSet.has(name);
      mesh.visible = vis;
      if (vis && mesh.geometry) {
        const idx = mesh.geometry.index;
        const t = Math.round(idx ? idx.count / 3 : mesh.geometry.attributes.position.count / 3);
        totalTris += t;
        partBreakdown.push({ name, tris: t });
      }
    }
    return { totalTris, partBreakdown };
  }

  renderSlotCanvas(matKey: MatSlotKey, slot: SlotTexState) {
    const is1to1 = isCustomPrajaRig(this.currentGender);
    const finish = detectMaterialFinish(slot.srcUrl);
    this.slotFinishByKey[matKey] = finish;
    // Preserve full 1024px clarity on Praja's Face/Skin, 3D-baked Clay/Iron/BlackMetal, and NB FuelCell Vibram!
    const isFuelCellTex = (slot.srcUrl || "").toLowerCase().includes("fuelcell");
    const want1024 =
      this.ps2Res >= 512 &&
      (isFuelCellTex ||
        (is1to1 &&
          (matKey === "Skin" || finish === "clay" || finish === "iron" || finish === "blackmetal")));
    const res = want1024 ? 1024 : this.ps2Res;
    const cvs = this.canvasesByKey[matKey];
    const resized = cvs.width !== res || cvs.height !== res;
    cvs.width = res;
    cvs.height = res;
    const ctx = cvs.getContext("2d", { willReadFrequently: true })!;

    ctx.imageSmoothingEnabled = !this.nearest;
    ctx.fillStyle = "#181a20";
    ctx.fillRect(0, 0, res, res);

    // Layer 1: Base Fabric Image
    if (slot.img) {
      ctx.save();
      ctx.translate(res / 2 + slot.offX * res, res / 2 + slot.offY * res);
      ctx.scale((slot.flipX ? -1 : 1) * slot.scale, slot.scale);
      const iw = slot.img.naturalWidth || slot.img.width;
      const ih = slot.img.naturalHeight || slot.img.height;
      const aspect = iw / Math.max(1, ih);
      let dw = res;
      let dh = res;
      if (aspect > 1) dw = res * aspect;
      else dh = res / aspect;
      ctx.drawImage(slot.img, -dw / 2, -dh / 2, dw, dh);
      ctx.restore();
    }

    // Dye Tint + Brightness + Contrast on fabric BEFORE or WITH decal
    const imgData = ctx.getImageData(0, 0, res, res);
    const d = imgData.data;
    const br = slot.bright / 100;
    const ct = slot.contrast / 100;
    const tintMix = slot.tintAmt / 100;
    const hexN = parseInt(slot.tintColor.replace("#", ""), 16) || 0xffffff;
    const tr = (hexN >> 16) & 255;
    const tg = (hexN >> 8) & 255;
    const tb = hexN & 255;

    for (let i = 0; i < d.length; i += 4) {
      let r = d[i];
      let g = d[i + 1];
      let b = d[i + 2];
      if (tintMix > 0) {
        r = r * (1 - tintMix) + ((r * tr) / 255) * tintMix;
        g = g * (1 - tintMix) + ((g * tg) / 255) * tintMix;
        b = b * (1 - tintMix) + ((b * tb) / 255) * tintMix;
      }
      r = Math.max(0, Math.min(255, (r * br - 128) * ct + 128));
      g = Math.max(0, Math.min(255, (g * br - 128) * ct + 128));
      b = Math.max(0, Math.min(255, (b * br - 128) * ct + 128));
      d[i] = r;
      d[i + 1] = g;
      d[i + 2] = b;
      d[i + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);

    // Layer 2: Custom Graphic / Logo Decal Overlay!
    if (slot.decal.img && slot.decal.opacity > 0) {
      ctx.save();
      ctx.globalAlpha = slot.decal.opacity / 100;
      ctx.translate(slot.decal.x * res, slot.decal.y * res);
      ctx.rotate((slot.decal.rotation * Math.PI) / 180);
      const dw = slot.decal.scale * res;
      const iw = slot.decal.img.naturalWidth || slot.decal.img.width;
      const ih = slot.decal.img.naturalHeight || slot.decal.img.height;
      const dh = dw * (ih / Math.max(1, iw));
      ctx.drawImage(slot.decal.img, -dw / 2, -dh / 2, dw, dh);
      ctx.restore();
    }

    // Final PS1/PS2 5-Bit RGB Hardware Color Quantization across composite!
    if (this.quantize) {
      const fin = ctx.getImageData(0, 0, res, res);
      const fd = fin.data;
      for (let i = 0; i < fd.length; i += 4) {
        fd[i] = Math.round((fd[i] / 255) * 31) * (255 / 31);
        fd[i + 1] = Math.round((fd[i + 1] / 255) * 31) * (255 / 31);
        fd[i + 2] = Math.round((fd[i + 2] / 255) * 31) * (255 / 31);
      }
      ctx.putImageData(fin, 0, 0);
    }

    let tex = this.texturesByKey[matKey];
    if (!tex || resized) {
      if (tex) tex.dispose();
      tex = new THREE.CanvasTexture(cvs);
      tex.flipY = false;
      tex.colorSpace = THREE.SRGBColorSpace;
      this.texturesByKey[matKey] = tex;
    }
    tex.minFilter = this.nearest ? THREE.NearestFilter : THREE.LinearMipmapLinearFilter;
    tex.magFilter = this.nearest ? THREE.NearestFilter : THREE.LinearFilter;
    tex.anisotropy = this.nearest ? 1 : 8;
    tex.generateMipmaps = !this.nearest;
    tex.needsUpdate = true;

    this.applyMaterialToMeshes(matKey);
  }

  applyMaterialToMeshes(matKey: MatSlotKey) {
    const tex = this.texturesByKey[matKey];
    if (!tex) return;
    const targetName = "Mat_" + matKey;
    const slotMeshes = Object.values(this.meshesByName).filter((m) => m.userData.slotMat === targetName);
    const useVC = slotMeshes.length > 0 && slotMeshes.every((m) => Boolean(m.geometry?.attributes?.color));

    const is1to1 = isCustomPrajaRig(this.currentGender);
    const finish: MaterialFinish = this.slotFinishByKey[matKey] || "default";
    const isIron = finish === "iron";
    const isBlackMetal = finish === "blackmetal";
    const isMetallic = isIron || isBlackMetal;
    const isClay = finish === "clay";
    const isPrajaFace = is1to1 && matKey === "Skin" && finish === "default";
    const wantSide = is1to1 ? THREE.DoubleSide : THREE.FrontSide;
    // Per-slot PBR finish tuning:
    //   - Black Metal (Item): anodized obsidian titanium (metalness 0.94, roughness 0.22, crisp 2.05 studio envMap!)
    //   - Forged Iron (Besi): bright brushed steel (metalness 0.88, roughness 0.27, 1.55 studio envMap!)
    //   - Sculpt Clay       : matte studio putty (roughness 0.88, metalness 0.0, subtle 0.14 wrap so 3D folds pop!)
    //   - Praja Face        : soft-lit stylized portrait shading (emissive 0.56, balanced diffuse)
    //   - Standard Fabric   : matte fabric (0.36 on Praja photo/atlas, 0.0 on modular wardrobe)
    const wantEmissive = isBlackMetal
      ? 0.0
      : isIron
      ? 0.08
      : isClay
      ? 0.14
      : is1to1
      ? isPrajaFace
        ? 0.56
        : 0.36
      : 0.0;
    const wantBaseHex = isBlackMetal ? 0x3a3f48 : isPrajaFace ? 0xb4b4b4 : 0xffffff;
    const wantMetalness = isBlackMetal ? 0.96 : isIron ? 0.88 : 0.0;
    const wantRoughness = isBlackMetal
      ? 0.19
      : isIron
      ? 0.27
      : isClay
      ? 0.88
      : isPrajaFace
      ? 0.98
      : is1to1
      ? 0.94
      : 0.88;
    const wantEnvMap = isMetallic ? this.metalEnvMap : null;
    const wantEnvIntensity = isBlackMetal ? 1.45 : isIron ? 1.55 : 0.0;

    let mat = this.matsByKey[matKey];
    const isBasic = Boolean(mat && (mat as THREE.MeshBasicMaterial).isMeshBasicMaterial);
    const stdMat = !isBasic ? (mat as THREE.MeshStandardMaterial | undefined) : undefined;
    const prevVC = Boolean(stdMat?.vertexColors);
    const prevSide = mat ? mat.side : wantSide;
    const prevEmissive = stdMat ? stdMat.emissiveIntensity : wantEmissive;
    const prevBaseHex = stdMat ? stdMat.color.getHex() : wantBaseHex;
    const prevMetal = stdMat ? stdMat.metalness : wantMetalness;
    const prevRough = stdMat ? stdMat.roughness : wantRoughness;
    const prevEnv = stdMat ? stdMat.envMap : wantEnvMap;
    const prevEnvInt = stdMat ? stdMat.envMapIntensity : wantEnvIntensity;
    if (
      !mat ||
      isBasic !== this.unlit ||
      prevVC !== useVC ||
      prevSide !== wantSide ||
      Math.abs(prevEmissive - wantEmissive) > 0.01 ||
      prevBaseHex !== wantBaseHex ||
      Math.abs(prevMetal - wantMetalness) > 0.01 ||
      Math.abs(prevRough - wantRoughness) > 0.01 ||
      prevEnv !== wantEnvMap ||
      Math.abs(prevEnvInt - wantEnvIntensity) > 0.01
    ) {
      mat = this.unlit
        ? new THREE.MeshBasicMaterial({
            name: "Mat_" + matKey,
            map: tex,
            vertexColors: useVC,
            wireframe: this.wireframe,
            side: wantSide,
          })
        : new THREE.MeshStandardMaterial({
            name: "Mat_" + matKey,
            color: new THREE.Color(wantBaseHex),
            map: tex,
            emissive: wantEmissive > 0 ? new THREE.Color(0xffffff) : new THREE.Color(0x000000),
            emissiveMap: wantEmissive > 0 ? tex : null,
            emissiveIntensity: wantEmissive,
            envMap: wantEnvMap,
            envMapIntensity: wantEnvIntensity,
            vertexColors: useVC,
            roughness: wantRoughness,
            metalness: wantMetalness,
            flatShading: false,
            wireframe: this.wireframe,
            side: wantSide,
          });
      this.matsByKey[matKey] = mat;
    } else {
      (mat as THREE.MeshStandardMaterial).map = tex;
      if (!isBasic && wantEmissive > 0) {
        (mat as THREE.MeshStandardMaterial).emissiveMap = tex;
      }
      (mat as THREE.MeshStandardMaterial).wireframe = this.wireframe;
      mat.needsUpdate = true;
    }

    for (const mesh of slotMeshes) {
      mesh.material = mat;
    }
  }

  getActiveMeshForMat(matKey: MatSlotKey, cuts: CutsState): THREE.Mesh | null {
    if (isCustomPrajaRig(this.currentGender)) {
      if (matKey === "Skin") return this.meshesByName["Praja_HeadHands"] || null;
      if (matKey === "Top") return this.meshesByName["Praja_Top"] || null;
      if (matKey === "Bottom") return this.meshesByName["Praja_Bottom"] || null;
      if (matKey === "Shoes") {
        return cuts.shoes === "Shoes_FuelCellTrail" && this.meshesByName["Praja_Shoes_FuelCell"]
          ? this.meshesByName["Praja_Shoes_FuelCell"]
          : this.meshesByName["Praja_Shoes"] || null;
      }
      return null;
    }
    if (matKey === "Skin") return this.meshesByName["Skin_HeadHands"] || null;
    if (matKey === "Top") return this.meshesByName[resolveTopMeshName(cuts)] || null;
    const map: Record<string, MatSlotKey> = {
      top: "Top",
      bottom: "Bottom",
      shoes: "Shoes",
      headwear: "Headwear",
      shades: "Shades",
      bag: "Bag",
    };
    for (const [ck, mk] of Object.entries(map)) {
      if (mk === matKey) {
        const mname = cuts[ck as keyof CutsState];
        if (mname && mname !== "none" && this.meshesByName[mname]) {
          return this.meshesByName[mname];
        }
      }
    }
    const targetName = "Mat_" + matKey;
    return Object.values(this.meshesByName).find((m) => m.userData.slotMat === targetName) || null;
  }

  resetPose() {
    for (const [name, b] of Object.entries(this.bonesByName)) {
      if (this.restBoneQuats[name]) b.quaternion.copy(this.restBoneQuats[name]);
      if (this.restBonePos[name]) b.position.copy(this.restBonePos[name]);
    }
  }

  private rotateBoneWorldAxis(name: string, worldAxis: THREE.Vector3, deg: number) {
    const b = this.bonesByName[name];
    if (!b || !b.parent) return;
    b.parent.updateWorldMatrix(true, false);
    const pq = new THREE.Quaternion();
    b.parent.getWorldQuaternion(pq);
    const localAxis = worldAxis.clone().normalize().applyQuaternion(pq.invert());
    const dq = new THREE.Quaternion().setFromAxisAngle(localAxis, THREE.MathUtils.degToRad(deg));
    b.quaternion.premultiply(dq);
  }

  private updatePoseFrame(t: number) {
    if (!this.charRoot) return;
    this.resetPose();
    this.charRoot.updateMatrixWorld(true);

    const zAxis = new THREE.Vector3(0, 0, 1);
    const xAxis = new THREE.Vector3(1, 0, 0);
    const yAxis = new THREE.Vector3(0, 1, 0);

    if (this.poseMode === "apose") {
      this.charRoot.rotation.y = 0;
      return;
    }

    const is1to1 = isCustomPrajaRig(this.currentGender);

    if (this.poseMode === "stance" || this.poseMode === "spin") {
      if (is1to1) {
        // 1:1 Praja already stands with straight vertical legs & relaxed A-pose arms!
        this.rotateBoneWorldAxis("arm_l_010", zAxis, -14);
        this.rotateBoneWorldAxis("arm_r_024", zAxis, +14);
        this.rotateBoneWorldAxis("forearm_l_011", zAxis, -4);
        this.rotateBoneWorldAxis("forearm_r_025", zAxis, +4);
        this.rotateBoneWorldAxis("forearm_l_011", xAxis, -6);
        this.rotateBoneWorldAxis("forearm_r_025", xAxis, -6);
        this.rotateBoneWorldAxis("head_022", yAxis, 3);
        this.rotateBoneWorldAxis("head_022", xAxis, -1.5);
      } else {
        // Natural straight standing legs matching 1:1 turnaround + level sneaker soles on ground!
        this.rotateBoneWorldAxis("thigh_l_03", zAxis, -4.6);
        this.rotateBoneWorldAxis("thigh_r_036", zAxis, +4.6);
        this.rotateBoneWorldAxis("foot_l_05", zAxis, +4.6);
        this.rotateBoneWorldAxis("foot_r_038", zAxis, -4.6);

        // Squared & Drop-Boxy keep clavicles horizontal (0deg); Raglan drops clavicles!
        const isRaglan = this.shoulderStyle === "Raglan";
        const clavDrop = isRaglan ? 8 : 0;
        const armDrop = isRaglan ? 16 : 20;
        if (clavDrop !== 0) {
          this.rotateBoneWorldAxis("clavicle_l_09", zAxis, -clavDrop);
          this.rotateBoneWorldAxis("clavicle_r_023", zAxis, +clavDrop);
        }
        this.rotateBoneWorldAxis("arm_l_010", zAxis, -armDrop);
        this.rotateBoneWorldAxis("arm_r_024", zAxis, +armDrop);
        this.rotateBoneWorldAxis("forearm_l_011", zAxis, -6);
        this.rotateBoneWorldAxis("forearm_r_025", zAxis, +6);
        this.rotateBoneWorldAxis("forearm_l_011", xAxis, -8);
        this.rotateBoneWorldAxis("forearm_r_025", xAxis, -8);
        this.rotateBoneWorldAxis("head_022", yAxis, 4);
        this.rotateBoneWorldAxis("head_022", xAxis, -2);
      }
      if (this.poseMode === "spin") {
        this.charRoot.rotation.y = t * 0.85;
      }
      return;
    }

    if (this.poseMode === "walk") {
      const w = t * 5.0;
      const swing = Math.sin(w);
      const opp = -swing;
      if (is1to1) {
        this.rotateBoneWorldAxis("arm_l_010", zAxis, -17);
        this.rotateBoneWorldAxis("arm_r_024", zAxis, +17);
        this.rotateBoneWorldAxis("arm_l_010", xAxis, opp * 18);
        this.rotateBoneWorldAxis("arm_r_024", xAxis, swing * 18);
        this.rotateBoneWorldAxis("forearm_l_011", xAxis, -14 + Math.max(0, opp) * 12);
        this.rotateBoneWorldAxis("forearm_r_025", xAxis, -14 + Math.max(0, swing) * 12);

        this.rotateBoneWorldAxis("thigh_l_03", xAxis, swing * 22);
        this.rotateBoneWorldAxis("thigh_r_036", xAxis, opp * 22);
        this.rotateBoneWorldAxis("calf_l_04", xAxis, Math.max(0, -swing) * 28 + 4);
        this.rotateBoneWorldAxis("calf_r_037", xAxis, Math.max(0, -opp) * 28 + 4);
        this.rotateBoneWorldAxis("spine_02_08", yAxis, opp * 4);
        this.rotateBoneWorldAxis("head_022", yAxis, swing * 2.5);
      } else {
        this.rotateBoneWorldAxis("thigh_l_03", zAxis, -4.2);
        this.rotateBoneWorldAxis("thigh_r_036", zAxis, +4.2);
        this.rotateBoneWorldAxis("foot_l_05", zAxis, +4.2);
        this.rotateBoneWorldAxis("foot_r_038", zAxis, -4.2);
        const isRaglan = this.shoulderStyle === "Raglan";
        if (isRaglan) {
          this.rotateBoneWorldAxis("clavicle_l_09", zAxis, -8);
          this.rotateBoneWorldAxis("clavicle_r_023", zAxis, +8);
        }
        const armBase = isRaglan ? 20 : 26;
        this.rotateBoneWorldAxis("arm_l_010", zAxis, -armBase);
        this.rotateBoneWorldAxis("arm_r_024", zAxis, +armBase);
        this.rotateBoneWorldAxis("arm_l_010", xAxis, opp * 22);
        this.rotateBoneWorldAxis("arm_r_024", xAxis, swing * 22);
        this.rotateBoneWorldAxis("forearm_l_011", xAxis, -18 + Math.max(0, opp) * 14);
        this.rotateBoneWorldAxis("forearm_r_025", xAxis, -18 + Math.max(0, swing) * 14);

        this.rotateBoneWorldAxis("thigh_l_03", xAxis, swing * 26);
        this.rotateBoneWorldAxis("thigh_r_036", xAxis, opp * 26);
        this.rotateBoneWorldAxis("calf_l_04", xAxis, Math.max(0, -swing) * 34 + 6);
        this.rotateBoneWorldAxis("calf_r_037", xAxis, Math.max(0, -opp) * 34 + 6);
        this.rotateBoneWorldAxis("spine_02_08", yAxis, opp * 5);
        this.rotateBoneWorldAxis("head_022", yAxis, swing * 3);
      }
    }
  }

  async exportRiggedGLB(filename: string): Promise<{ sizeKB: number }> {
    if (!this.charRoot) throw new Error("Character not loaded");
    const prevPose = this.poseMode;
    const prevWire = this.wireframe;
    const prevRotY = this.charRoot.rotation.y;

    this.poseMode = "apose";
    this.resetPose();
    this.charRoot.rotation.y = 0;
    if (prevWire) {
      this.wireframe = false;
      (["Top", "Bottom", "Shoes", "Headwear", "Shades", "Bag", "Skin"] as MatSlotKey[]).forEach((mk) =>
        this.applyMaterialToMeshes(mk)
      );
    }
    this.charRoot.updateMatrixWorld(true);

    try {
      const exporter = new GLTFExporter();
      const buffer = await new Promise<ArrayBuffer>((resolve, reject) => {
        exporter.parse(
          this.charRoot!,
          (res) => resolve(res as ArrayBuffer),
          (err) => reject(err),
          { binary: true, onlyVisible: true }
        );
      });
      const blob = new Blob([buffer], { type: "model/gltf-binary" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      return { sizeKB: Math.round(blob.size / 1024) };
    } finally {
      this.poseMode = prevPose;
      this.charRoot.rotation.y = prevRotY;
      if (prevWire) {
        this.wireframe = true;
        (["Top", "Bottom", "Shoes", "Headwear", "Shades", "Bag", "Skin"] as MatSlotKey[]).forEach((mk) =>
          this.applyMaterialToMeshes(mk)
        );
      }
    }
  }

  startRecordingWebM(onStop: (blob: Blob) => void) {
    const stream = this.renderer.domElement.captureStream(30);
    const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : "video/webm";
    this.recordedChunks = [];
    this.recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 6_000_000 });
    this.recorder.ondataavailable = (e) => {
      if (e.data.size > 0) this.recordedChunks.push(e.data);
    };
    this.recorder.onstop = () => {
      const blob = new Blob(this.recordedChunks, { type: "video/webm" });
      onStop(blob);
    };
    this.recorder.start();
  }

  stopRecordingWebM() {
    if (this.recorder && this.recorder.state !== "inactive") {
      this.recorder.stop();
    }
  }

  capturePNG(): string {
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement.toDataURL("image/png");
  }

  private loop = () => {
    if (this.disposed) return;
    this.animId = requestAnimationFrame(this.loop);
    const elapsed = this.clock.getElapsedTime();
    this.updatePoseFrame(elapsed);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.animId);
    this.metalEnvMap.dispose();
    this.renderer.dispose();
  }
}
