import { FilesetResolver, HandLandmarker } from "./vendor/mediapipe/vision_bundle.mjs";

// ============================================================================
// One-Euro Filter (tuned for buttery-smooth, low-jitter air drawing)
// ============================================================================
class LowPassFilter {
  constructor(alpha) {
    this.alpha = alpha;
    this.initialized = false;
    this.y = 0;
    this.s = 0;
  }
  filter(value, alpha = this.alpha) {
    if (!this.initialized) {
      this.initialized = true;
      this.s = value;
      this.y = value;
      return value;
    }
    this.s = alpha * value + (1 - alpha) * this.s;
    this.y = value;
    return this.s;
  }
  reset() {
    this.initialized = false;
  }
}

class OneEuroFilter {
  constructor({ minCutoff = 0.72, beta = 0.007, dCutoff = 1.0 } = {}) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xFilter = new LowPassFilter(1);
    this.dxFilter = new LowPassFilter(1);
    this.lastTime = null;
  }
  alpha(cutoff, dt) {
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / dt);
  }
  filter(value, timestampSec) {
    if (this.lastTime === null) {
      this.lastTime = timestampSec;
      return this.xFilter.filter(value, 1);
    }
    const dt = Math.max(1 / 120, Math.min(0.1, timestampSec - this.lastTime));
    this.lastTime = timestampSec;

    const prevX = this.xFilter.initialized ? this.xFilter.s : value;
    const dx = (value - prevX) / dt;
    const edx = this.dxFilter.filter(dx, this.alpha(this.dCutoff, dt));
    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    return this.xFilter.filter(value, this.alpha(cutoff, dt));
  }
  reset() {
    this.xFilter.reset();
    this.dxFilter.reset();
    this.lastTime = null;
  }
}

// ============================================================================
// DOM Elements & Three-Layer + Incremental Offscreen Canvases (60fps even with 100+ strokes)
// ============================================================================
const video = document.getElementById("webcam");
const drawCanvas = document.getElementById("drawCanvas");
const fxCanvas = document.getElementById("fxCanvas");
const drawCtx = drawCanvas.getContext("2d");
const fxCtx = fxCanvas.getContext("2d");

// Offscreen canvases for O(1) incremental rendering (eliminates slowdowns when strokes pile up!)
const committedCanvas = document.createElement("canvas");
const committedCtx = committedCanvas.getContext("2d");

const activeCanvas = document.createElement("canvas");
const activeCtx = activeCanvas.getContext("2d");

// Dedicated incremental mist layer for Magic Brush (O(1) per frame, zero overdraw!)
const magicMistCanvas = document.createElement("canvas");
const magicMistCtx = magicMistCanvas.getContext("2d");

// Tiny offscreen canvas (384x216) for ultra-fast MediaPipe inference (11x fewer pixels than 720p!)
const detectCanvas = document.createElement("canvas");
detectCanvas.width = 384;
detectCanvas.height = 216;
const detectCtx = detectCanvas.getContext("2d", { alpha: false });

const statusOverlay = document.getElementById("statusOverlay");
const statusSpinner = document.getElementById("statusSpinner");
const statusTitle = document.getElementById("statusTitle");
const statusDesc = document.getElementById("statusDesc");
const retryBtn = document.getElementById("retryBtn");

const toolbar = document.getElementById("toolbar");
const revealUiBtn = document.getElementById("revealUiBtn");
const hintBar = document.getElementById("hintBar");
const drawBadge = document.getElementById("drawBadge");
const drawBadgeText = document.getElementById("drawBadgeText");
const toastEl = document.getElementById("toast");

// ============================================================================
// Pre-rendered Glow, Bokeh & Diamond Flare Sprite Caches (zero per-frame allocations!)
// ============================================================================
const glowSpriteCache = new Map();
const bokehSpriteCache = new Map();
const flareSpriteCache = new Map();

function getGlowSprite(color) {
  if (glowSpriteCache.has(color)) return glowSpriteCache.get(color);

  const size = 64;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const g = c.getContext("2d");
  const half = size / 2;

  const grad = g.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0, "#FFFFFF");
  grad.addColorStop(0.22, color);
  grad.addColorStop(0.55, hexToRgba(color, 0.32));
  grad.addColorStop(1, hexToRgba(color, 0));

  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);

  if (glowSpriteCache.size > 60) {
    const firstKey = glowSpriteCache.keys().next().value;
    glowSpriteCache.delete(firstKey);
  }
  glowSpriteCache.set(color, c);
  return c;
}

// Ethereal soft out-of-focus bokeh / feathered airbrush mist (smoothly fades to 0 — ZERO hard edge!)
function getBokehSprite(color) {
  if (bokehSpriteCache.has(color)) return bokehSpriteCache.get(color);

  const size = 64;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const g = c.getContext("2d");
  const half = size / 2;

  // Smooth Gaussian-like bell falloff so overlapping stamps NEVER form a hard border
  const grad = g.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0, hexToRgba(color, 0.52));
  grad.addColorStop(0.25, hexToRgba(color, 0.34));
  grad.addColorStop(0.55, hexToRgba(color, 0.13));
  grad.addColorStop(0.82, hexToRgba(color, 0.03));
  grad.addColorStop(1, hexToRgba(color, 0));

  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);

  if (bokehSpriteCache.size > 90) {
    const firstKey = bokehSpriteCache.keys().next().value;
    bokehSpriteCache.delete(firstKey);
  }
  bokehSpriteCache.set(color, c);
  return c;
}

// Pre-rendered slender diamond cross-flare sprite (10x faster than per-frame vector paths!)
function getFlareSprite(color) {
  if (flareSpriteCache.has(color)) return flareSpriteCache.get(color);

  const size = 64;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const g = c.getContext("2d");
  const half = size / 2;
  const r = half * 0.92;
  const thin = r * 0.14;

  g.translate(half, half);
  g.fillStyle = color;
  g.beginPath();
  g.moveTo(0, -r);
  g.quadraticCurveTo(thin, -thin, r, 0);
  g.quadraticCurveTo(thin, thin, 0, r);
  g.quadraticCurveTo(-thin, thin, -r, 0);
  g.quadraticCurveTo(-thin, -thin, 0, -r);
  g.closePath();
  g.fill();

  g.fillStyle = "#FFFFFF";
  g.beginPath();
  g.arc(0, 0, r * 0.16, 0, Math.PI * 2);
  g.fill();

  if (flareSpriteCache.size > 90) {
    const firstKey = flareSpriteCache.keys().next().value;
    flareSpriteCache.delete(firstKey);
  }
  flareSpriteCache.set(color, c);
  return c;
}

// Compute iridescent sibling magic colors around the user's chosen brush color
function hexToHsl(hex) {
  if (!hex || hex[0] !== "#") return { h: 42, s: 95, l: 72 };
  let raw = hex.slice(1);
  if (raw.length === 3) raw = raw[0] + raw[0] + raw[1] + raw[1] + raw[2] + raw[2];
  const n = parseInt(raw, 16);
  const r = ((n >> 16) & 255) / 255;
  const g = ((n >> 8) & 255) / 255;
  const b = (n & 255) / 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  let h = 0;
  let s = 0;
  const l = (max + min) / 2;
  if (max !== min) {
    const d = max - min;
    s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
    else if (max === g) h = ((b - r) / d + 2) * 60;
    else h = ((r - g) / d + 4) * 60;
  }
  return { h, s: Math.round(s * 100), l: Math.round(l * 100) };
}

function getMagicPrismColor(baseHex, offsetDeg) {
  // Quantize to 15-degree hue buckets (max 24 cached sprites total -> ZERO canvas thrashing!)
  if (baseHex === "#FFFFFF" || baseHex === "#18181B") {
    const hue = Math.round((((offsetDeg % 360) + 360) % 360) / 15) * 15 % 360;
    return `hsl(${hue}, 95%, 72%)`;
  }
  const { h } = hexToHsl(baseHex);
  const shifted = Math.round(((((h + offsetDeg) % 360) + 360) % 360) / 15) * 15 % 360;
  return `hsl(${shifted}, 96%, 68%)`;
}

function hexToRgba(color, alpha) {
  if (!color || color[0] !== "#") {
    // Handle hsl(...) fallback gracefully
    if (color && color.startsWith("hsl(")) {
      return color.replace("hsl(", "hsla(").replace(")", `, ${alpha})`);
    }
    return `rgba(255, 245, 220, ${alpha})`;
  }
  let hex = color.slice(1);
  if (hex.length === 3) {
    hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
  }
  const n = parseInt(hex, 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// ============================================================================
// App State & Dreamy Crystal Christmas Palettes
// ============================================================================
const SIZES = [6, 12, 22, 36, 54];
const SIZE_LABELS = {
  6: "细",
  12: "中",
  22: "粗",
  36: "更大",
  54: "超大",
};

// 4 selectable smoothing presets (default 1 = slightly lighter & more responsive)
const SMOOTH_PRESETS = [
  { name: "无（极速跟手）", minCutoff: 2.4, beta: 0.045, springBase: 45, springBoost: 60, deadzone: 0.4 },
  { name: "轻（自然跟手）", minCutoff: 1.15, beta: 0.015, springBase: 22, springBoost: 36, deadzone: 0.9 },
  { name: "中（标准顺滑）", minCutoff: 0.72, beta: 0.008, springBase: 13, springBoost: 24, deadzone: 1.4 },
  { name: "强（丝滑稳笔）", minCutoff: 0.42, beta: 0.004, springBase: 7.5, springBoost: 15, deadzone: 2.0 },
];

const DREAMY_MAGIC_PASTELS = ["#FFF5E4", "#FFD1E6", "#E0C3FC", "#C4F1FF", "#FFE9A8"];

const BRUSH_NAMES = {
  marker: "实心马克笔",
  neon: "霓虹发光笔",
  rainbow: "彩虹渐变笔",
  magic: "动态魔法粒子笔",
  pine: "圣诞树毛茸茸松针笔",
  ornament: "梦幻水晶圣诞装饰笔",
  eraser: "橡皮擦",
};

// Dreamy translucent crystal-glass bauble palettes
const CRYSTAL_PALETTES = [
  { rim: "#FF4D79", mid: "#FF85A6", core: "#FFF0F5", caustic: "#FFE3EC", glow: "#FF5C8A" }, // Rose Quartz
  { rim: "#F5B731", mid: "#FFE082", core: "#FFFDF2", caustic: "#FFF7CC", glow: "#FFD15C" }, // Champagne Gold
  { rim: "#38BDF8", mid: "#93E2FF", core: "#F0FBFF", caustic: "#D6F4FF", glow: "#60D5FF" }, // Glacier Crystal
  { rim: "#C084FC", mid: "#E2B8FF", core: "#FAF5FF", caustic: "#F3E2FF", glow: "#D896FF" }, // Aurora Lavender
  { rim: "#34D399", mid: "#8BF2C8", core: "#F0FFF9", caustic: "#D1FAE5", glow: "#5EEAD4" }, // Mint Opal
  { rim: "#FB7185", mid: "#FDBA74", core: "#FFF7ED", caustic: "#FFEDD5", glow: "#FDA4AF" }, // Peach Sunset Crystal
];

const FAIRY_LIGHT_COLORS = ["#FFE787", "#FF8FB1", "#8BE9FD", "#FFD180", "#D8B4FE"];

const state = {
  brush: "marker",
  lastDrawBrush: "marker",
  color: "#FFFFFF",
  size: 12,
  smoothLevel: 1, // Default: 1 (轻度自然平滑)
  uiHidden: false,
  drawing: false, // Tap Space to toggle drawing on / off
  strokes: [],
  activeStroke: null,
  rainbowHue: 0,
  dpr: window.devicePixelRatio || 1,
  width: window.innerWidth,
  height: window.innerHeight,
};

function isDrawArmed() {
  return state.drawing;
}

// Cached layout rects so the 60fps loop makes ZERO getBoundingClientRect() calls!
let cachedToolbarRect = null;
let cachedRevealRect = null;
let cachedToolbarButtons = [];

function refreshLayoutCache() {
  cachedToolbarRect = toolbar.getBoundingClientRect();
  cachedRevealRect = revealUiBtn.getBoundingClientRect();
  cachedToolbarButtons = Array.from(toolbar.querySelectorAll("[data-action]")).map((el) => ({
    el,
    rect: el.getBoundingClientRect(),
  }));
}

function isPointInToolbarZone(x, y) {
  const pad = 12;
  const rect = state.uiHidden ? cachedRevealRect : cachedToolbarRect;
  if (!rect) return false;
  return (
    x >= rect.left - pad &&
    x <= rect.right + pad &&
    y >= rect.top - pad &&
    y <= rect.bottom + pad
  );
}

// Hand Tracking + Spring-Damped Nib Smoothing (adjustable via 4 smoothing levels!)
let handLandmarker = null;
let lastVideoTime = -1;
let lastDetectMs = 0;
const filterX = new OneEuroFilter({
  minCutoff: SMOOTH_PRESETS[1].minCutoff,
  beta: SMOOTH_PRESETS[1].beta,
  dCutoff: 1.0,
});
const filterY = new OneEuroFilter({
  minCutoff: SMOOTH_PRESETS[1].minCutoff,
  beta: SMOOTH_PRESETS[1].beta,
  dCutoff: 1.0,
});

const tracker = {
  rawX: 0,
  rawY: 0,
  x: 0,
  y: 0,
  initialized: false,
  visible: false,
  lastSeenMs: 0,
  lastFrameMs: 0,
};

// Air-Hover Button Dwell State
const dwell = {
  target: null,
  startMs: 0,
  progress: 0,
  triggered: false,
  cooldownUntil: 0,
};

// Live Animated Sparkle Particles (rendered with fast glow sprites on #fxCanvas)
const particles = [];
let toastTimer = null;

// ============================================================================
// Canvas Sizing (Retina-sharp + preserves drawings across resize)
// ============================================================================
function clearOffscreenCanvas(ctx, canvas) {
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.restore();
}

function resizeCanvases() {
  const prevW = state.width;
  const prevH = state.height;
  const w = window.innerWidth;
  const h = window.innerHeight;
  // Cap drawing DPR to 1.35 & FX layer to 1x -> cuts GPU full-screen blit load by ~65% while staying sharp!
  const drawDpr = Math.min(window.devicePixelRatio || 1, 1.35);

  state.width = w;
  state.height = h;
  state.dpr = drawDpr;

  for (const canvas of [drawCanvas, committedCanvas, activeCanvas, magicMistCanvas]) {
    canvas.width = Math.round(w * drawDpr);
    canvas.height = Math.round(h * drawDpr);
  }
  drawCtx.setTransform(drawDpr, 0, 0, drawDpr, 0, 0);
  committedCtx.setTransform(drawDpr, 0, 0, drawDpr, 0, 0);
  activeCtx.setTransform(drawDpr, 0, 0, drawDpr, 0, 0);
  magicMistCtx.setTransform(drawDpr, 0, 0, drawDpr, 0, 0);

  // Soft glows/particles/cursor on fxCanvas run at 1x CSS resolution (4x faster on Retina displays!)
  fxCanvas.width = Math.round(w);
  fxCanvas.height = Math.round(h);
  fxCtx.setTransform(1, 0, 0, 1, 0, 0);

  if (prevW > 0 && prevH > 0 && (prevW !== w || prevH !== h)) {
    const sx = w / prevW;
    const sy = h / prevH;
    for (const stroke of state.strokes) {
      remapStroke(stroke, sx, sy);
    }
    if (state.activeStroke) {
      remapStroke(state.activeStroke, sx, sy);
      state.activeStroke.renderedCount = 0;
    }
  }

  rebuildCommittedCanvas();
  if (state.activeStroke) {
    clearOffscreenCanvas(activeCtx, activeCanvas);
    clearOffscreenCanvas(magicMistCtx, magicMistCanvas);
    renderStrokeToContext(activeCtx, state.activeStroke);
    state.activeStroke.renderedCount = state.activeStroke.points.length;
  }
  compositeDrawLayer();
  refreshLayoutCache();
}

function remapStroke(stroke, sx, sy) {
  for (const pt of stroke.points) {
    pt.x *= sx;
    pt.y *= sy;
    if (pt.motes) {
      for (const m of pt.motes) {
        m.x *= sx;
        m.y *= sy;
      }
    }
    if (pt.needles) {
      for (const n of pt.needles) {
        n.x1 *= sx;
        n.y1 *= sy;
        n.x2 *= sx;
        n.y2 *= sy;
      }
    }
    if (pt.ornament) {
      pt.ornament.x *= sx;
      pt.ornament.y *= sy;
      if (pt.ornament.dust) {
        for (const d of pt.ornament.dust) {
          d.dx *= sx;
          d.dy *= sy;
        }
      }
    }
  }
}

window.addEventListener("resize", resizeCanvases);
resizeCanvases();

// ============================================================================
// Toast & Draw Badge Feedback
// ============================================================================
function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toastEl.classList.remove("show");
  }, 1350);
}

function syncDrawBadge() {
  const active = isDrawArmed();
  drawBadge.classList.toggle("drawing", active);
  drawBadgeText.textContent = active ? "落笔中（按 Space 停笔）" : "已停笔（按 Space 落笔）";
}

// ============================================================================
// Exact Mirrored `object-fit: cover` Landmark -> Screen Coordinate Mapping
// ============================================================================
function landmarkToScreen(lm) {
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;
  const cw = state.width;
  const ch = state.height;

  const scale = Math.max(cw / vw, ch / vh);
  const renderedW = vw * scale;
  const renderedH = vh * scale;
  const offsetX = (cw - renderedW) / 2;
  const offsetY = (ch - renderedH) / 2;

  return {
    x: offsetX + (1 - lm.x) * renderedW,
    y: offsetY + lm.y * renderedH,
  };
}

// ============================================================================
// Stroke Creation & Smooth Fast-Movement Interpolation
// ============================================================================
function isIncrementalBrush(brush) {
  return brush === "pine" || brush === "ornament" || brush === "rainbow" || brush === "magic";
}

function startStroke(x, y) {
  clearOffscreenCanvas(activeCtx, activeCanvas);
  clearOffscreenCanvas(magicMistCtx, magicMistCanvas);
  const stroke = {
    brush: state.brush,
    color: state.color,
    size: state.size,
    points: [],
    renderedCount: 0,
    ornamentDist: 9999,
  };
  state.activeStroke = stroke;
  appendStrokePoint(stroke, x, y);
}

function generatePineNeedles(x, y, size) {
  // Scales smoothly from size 6 up to huge size 54 while keeping needle count fast!
  const needles = [];
  const count = Math.min(28, Math.round(11 + size * 0.38));
  const baseRadius = size * 0.92 + 7;
  const strokeScale = 0.85 + size / 22;
  const palette = [
    { color: "#083B1E", width: 2.3 }, // deep shadow core
    { color: "#0E5A2F", width: 2.0 }, // dark forest pine
    { color: "#177E40", width: 1.75 }, // lush spruce green
    { color: "#26A454", width: 1.45 }, // bright pine needles
    { color: "#4ADE80", width: 1.1 }, // fresh tip highlight
  ];

  for (let i = 0; i < count; i++) {
    const angle = Math.random() * Math.PI * 2;
    const startOff = Math.random() * (size * 0.42);
    const len = baseRadius * (0.42 + Math.random() * 0.85);
    const tier = Math.min(palette.length - 1, Math.floor(Math.pow(Math.random(), 0.85) * palette.length));
    const frost = Math.random() < 0.05;
    const style = palette[tier];

    needles.push({
      x1: x + Math.cos(angle) * startOff,
      y1: y + Math.sin(angle) * startOff,
      x2: x + Math.cos(angle) * (startOff + len),
      y2: y + Math.sin(angle) * (startOff + len),
      color: frost ? "#E8FFF0" : style.color,
      width: (frost ? 1.35 : style.width) * strokeScale,
    });
  }
  return needles;
}

function generateOrnament(x, y, size) {
  const jitter = Math.min(34, size * 0.65);
  const ox = x + (Math.random() - 0.5) * jitter * 2;
  const oy = y + (Math.random() - 0.5) * jitter * 2;
  const roll = Math.random();
  // Smoothly scale ornaments across all 5 brush sizes (6 -> 54)
  const scale = 0.68 + Math.pow(size / 14, 0.72) * 0.52 + Math.random() * 0.22;
  const phase = Math.random() * Math.PI * 2;
  const speed = 1.6 + Math.random() * 2.2;

  if (roll < 0.48) {
    // Dreamy Translucent Crystal Glass Bauble!
    const pal = CRYSTAL_PALETTES[Math.floor(Math.random() * CRYSTAL_PALETTES.length)];
    const r = (10.5 + Math.random() * 4.5) * scale;
    // Tiny shimmering stardust flecks trapped inside the crystal orb
    const dust = [];
    const dustCount = 4 + Math.floor(Math.random() * 4);
    for (let i = 0; i < dustCount; i++) {
      const a = Math.random() * Math.PI * 2;
      const d = Math.random() * r * 0.62;
      dust.push({
        dx: Math.cos(a) * d,
        dy: Math.sin(a) * d,
        dr: 0.7 + Math.random() * 1.4,
      });
    }
    return {
      kind: "crystal",
      x: ox,
      y: oy,
      r,
      rim: pal.rim,
      mid: pal.mid,
      core: pal.core,
      caustic: pal.caustic,
      glow: pal.glow,
      dust,
      phase,
      speed,
    };
  } else if (roll < 0.74) {
    // Dreamy Golden / Pearl Starlight
    const isGold = Math.random() < 0.72;
    return {
      kind: "star",
      x: ox,
      y: oy,
      r: (10 + Math.random() * 4.5) * scale,
      points: Math.random() < 0.55 ? 5 : 4,
      rot: (Math.random() - 0.5) * 0.55,
      color: isGold ? "#FFE680" : "#FFF8F0",
      glow: isGold ? "#FFB830" : "#BAE6FD",
      phase,
      speed,
    };
  } else if (roll < 0.90) {
    // Romantic Warm Bokeh Fairy Light
    const col = FAIRY_LIGHT_COLORS[Math.floor(Math.random() * FAIRY_LIGHT_COLORS.length)];
    return {
      kind: "bulb",
      x: ox,
      y: oy,
      r: (5.8 + Math.random() * 2.6) * scale,
      color: col,
      glow: col,
      phase,
      speed: speed * 1.25,
    };
  } else {
    // Translucent Crystal Snowflake
    return {
      kind: "snowflake",
      x: ox,
      y: oy,
      r: (9 + Math.random() * 4) * scale,
      rot: Math.random() * Math.PI,
      color: "#F0FAFF",
      glow: "#93E2FF",
      phase,
      speed,
    };
  }
}

function pushSinglePoint(stroke, x, y, stepDist) {
  // Smooth, silky rainbow hue progression (no abrupt color jumps!)
  const hueRate = stroke.brush === "rainbow" ? 0.28 : 0.45;
  state.rainbowHue = (state.rainbowHue + stepDist * hueRate) % 360;

  const pt = {
    x,
    y,
    hue: state.rainbowHue,
    motes: null,
    needles: null,
    ornament: null,
  };

  if (stroke.brush === "magic") {
    pt.motes = [];
    const spread = Math.min(68, stroke.size * 1.45 + 14);
    // 1) Delicate shimmering micro-glitter fairy dust (tiny 1.5-3.2px diamond specks, dazzling & airy!)
    const glitterCount = Math.random() < 0.72 ? 2 : 1;
    for (let i = 0; i < glitterCount; i++) {
      const a = Math.random() * Math.PI * 2;
      const dist = Math.pow(Math.random(), 0.7) * spread;
      const shift = (Math.random() - 0.5) * 90 + (state.rainbowHue * 0.25);
      pt.motes.push({
        x: x + Math.cos(a) * dist,
        y: y + Math.sin(a) * dist,
        r: 1.5 + Math.random() * 2.2,
        kind: "dust",
        tint: getMagicPrismColor(stroke.color, shift),
        phase: Math.random() * Math.PI * 2,
        speed: 3.5 + Math.random() * 4.5,
      });
    }
    // 2) Occasional radiant prism cross-flare or soft dreamy bokeh halo
    if (Math.random() < 0.34) {
      const a = Math.random() * Math.PI * 2;
      const dist = Math.random() * spread * 1.15;
      const isFlare = Math.random() < 0.58;
      const shift = (Math.random() - 0.5) * 110;
      pt.motes.push({
        x: x + Math.cos(a) * dist,
        y: y + Math.sin(a) * dist,
        r: isFlare
          ? 5 + Math.random() * (6.5 + stroke.size * 0.14)
          : 6 + Math.random() * (9 + stroke.size * 0.18),
        kind: isFlare ? "flare" : "bokeh",
        tint: getMagicPrismColor(stroke.color, shift),
        phase: Math.random() * Math.PI * 2,
        speed: isFlare ? 1.8 + Math.random() * 2.4 : 1.0 + Math.random() * 1.4,
      });
    }
    // 3) Energetic swirling fairy-dust sparks while actively casting the wand
    if (Math.random() < 0.72) {
      spawnMagicParticle(x, y, stroke.color, stroke.size, true);
    }
  } else if (stroke.brush === "pine") {
    pt.needles = generatePineNeedles(x, y, stroke.size);
  } else if (stroke.brush === "ornament") {
    stroke.ornamentDist += stepDist;
    const minSpacing = Math.max(30, stroke.size * 2.1 + 16);
    if (stroke.ornamentDist >= minSpacing) {
      stroke.ornamentDist = 0;
      pt.ornament = generateOrnament(x, y, stroke.size);
      // Soft dreamy sparkle burst when placing a crystal ornament
      spawnMagicParticle(
        pt.ornament.x,
        pt.ornament.y,
        pt.ornament.glow || "#FFE787",
        stroke.size,
        true
      );
    }
  }

  stroke.points.push(pt);
}

function appendStrokePoint(stroke, x, y) {
  const pts = stroke.points;
  const last = pts[pts.length - 1];
  const prevCount = pts.length;

  if (!last) {
    pushSinglePoint(stroke, x, y, 0);
  } else {
    const dx = x - last.x;
    const dy = y - last.y;
    const dist = Math.hypot(dx, dy);
    // Slightly larger minimum spacing eliminates tiny jagged webcam wobbles!
    const minStep = stroke.brush === "pine" ? Math.max(5, stroke.size * 0.25) : 4.5;
    if (dist < minStep) return false;

    const maxStep =
      stroke.brush === "pine"
        ? Math.max(9, stroke.size * 0.42)
        : stroke.brush === "magic"
        ? Math.max(7, stroke.size * 0.36)
        : stroke.brush === "rainbow"
        ? 14
        : stroke.brush === "ornament"
        ? 14
        : 22;

    if (dist > maxStep) {
      const steps = Math.min(36, Math.ceil(dist / maxStep));
      const segStep = dist / steps;
      for (let i = 1; i <= steps; i++) {
        const t = i / steps;
        pushSinglePoint(stroke, last.x + dx * t, last.y + dy * t, segStep);
      }
    } else {
      pushSinglePoint(stroke, x, y, dist);
    }
  }

  // Render active stroke incrementally for O(1) blazing performance!
  if (isIncrementalBrush(stroke.brush)) {
    renderStrokeIncremental(activeCtx, stroke, prevCount);
    stroke.renderedCount = stroke.points.length;
  } else if (stroke.brush !== "eraser") {
    clearOffscreenCanvas(activeCtx, activeCanvas);
    renderStrokeToContext(activeCtx, stroke);
    stroke.renderedCount = stroke.points.length;
  }
  return true;
}

function finishStroke() {
  if (!state.activeStroke) return;
  const finished = state.activeStroke;
  state.activeStroke = null;

  if (finished.points.length > 0) {
    state.strokes.push(finished);
    if (finished.brush === "eraser") {
      renderStrokeToContext(committedCtx, finished);
    } else {
      // Cap the final smooth endcap for rainbow strokes before committing
      if (finished.brush === "rainbow" && finished.points.length > 1) {
        const last = finished.points[finished.points.length - 1];
        activeCtx.save();
        activeCtx.fillStyle = `hsl(${last.hue}, 98%, 58%)`;
        activeCtx.beginPath();
        activeCtx.arc(last.x, last.y, finished.size * 0.5, 0, Math.PI * 2);
        activeCtx.fill();
        activeCtx.restore();
      }
      // Instant GPU/2D blit from activeCanvas to committedCanvas (<0.1ms!)
      committedCtx.save();
      committedCtx.setTransform(1, 0, 0, 1, 0, 0);
      committedCtx.drawImage(activeCanvas, 0, 0);
      committedCtx.restore();
    }
  }

  clearOffscreenCanvas(activeCtx, activeCanvas);
  clearOffscreenCanvas(magicMistCtx, magicMistCanvas);
  compositeDrawLayer();
}

// ============================================================================
// Shape Helpers & Dreamy Crystal Christmas Ornament Renderer
// ============================================================================
function drawFourPointStar(ctx, x, y, r, color, alpha = 1, rot = 0) {
  ctx.save();
  ctx.translate(x, y);
  if (rot) ctx.rotate(rot);
  ctx.globalAlpha = alpha;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(0, -r);
  ctx.quadraticCurveTo(0, 0, r, 0);
  ctx.quadraticCurveTo(0, 0, 0, r);
  ctx.quadraticCurveTo(0, 0, -r, 0);
  ctx.quadraticCurveTo(0, 0, 0, -r);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

// Slender romantic diamond cross-flare starlight (for crystal glints!)
function drawDiamondFlare(ctx, x, y, r, color, alpha = 1) {
  ctx.save();
  ctx.translate(x, y);
  ctx.globalAlpha = alpha;
  ctx.fillStyle = color;
  const thin = r * 0.14;
  ctx.beginPath();
  ctx.moveTo(0, -r);
  ctx.quadraticCurveTo(thin, -thin, r, 0);
  ctx.quadraticCurveTo(thin, thin, 0, r);
  ctx.quadraticCurveTo(-thin, thin, -r, 0);
  ctx.quadraticCurveTo(-thin, -thin, 0, -r);
  ctx.closePath();
  ctx.fill();

  // Soft white diamond center
  ctx.fillStyle = "#FFFFFF";
  ctx.beginPath();
  ctx.arc(0, 0, r * 0.16, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawFivePointStar(ctx, x, y, r, color, glow, rot = 0) {
  ctx.save();
  // Soft radial bokeh glow behind star (fast, no heavy shadowBlur)
  const sprite = getGlowSprite(glow);
  ctx.globalAlpha = 0.65;
  ctx.drawImage(sprite, x - r * 2.1, y - r * 2.1, r * 4.2, r * 4.2);

  ctx.globalAlpha = 1;
  ctx.translate(x, y);
  ctx.rotate(rot - Math.PI / 2);

  const grad = ctx.createRadialGradient(0, 0, r * 0.08, 0, 0, r);
  grad.addColorStop(0, "#FFFFFF");
  grad.addColorStop(0.45, color);
  grad.addColorStop(1, glow);

  ctx.fillStyle = grad;
  ctx.beginPath();
  const inner = r * 0.42;
  for (let i = 0; i < 10; i++) {
    const rad = i % 2 === 0 ? r : inner;
    const a = (i * Math.PI) / 5;
    const px = Math.cos(a) * rad;
    const py = Math.sin(a) * rad;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawSnowflake(ctx, x, y, r, color, glow, rot = 0) {
  ctx.save();
  const sprite = getGlowSprite(glow);
  ctx.globalAlpha = 0.45;
  ctx.drawImage(sprite, x - r * 1.8, y - r * 1.8, r * 3.6, r * 3.6);

  ctx.globalAlpha = 0.94;
  ctx.translate(x, y);
  ctx.rotate(rot);
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1.3, r * 0.13);
  ctx.lineCap = "round";

  for (let i = 0; i < 6; i++) {
    ctx.rotate(Math.PI / 3);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(0, -r);
    ctx.moveTo(0, -r * 0.6);
    ctx.lineTo(-r * 0.25, -r * 0.8);
    ctx.moveTo(0, -r * 0.6);
    ctx.lineTo(r * 0.25, -r * 0.8);
    ctx.stroke();
  }
  ctx.restore();
}

function drawCrystalBauble(ctx, item) {
  const { x, y, r, rim, mid, core, caustic, glow, dust } = item;
  ctx.save();

  // 1) Dreamy romantic outer bokeh halo
  const sprite = getGlowSprite(glow);
  ctx.globalAlpha = 0.55;
  ctx.drawImage(sprite, x - r * 2.25, y - r * 2.25, r * 4.5, r * 4.5);
  ctx.globalAlpha = 1;

  // 2) Delicate champagne-gold filigree cap & hanging ring
  ctx.strokeStyle = "rgba(255, 236, 179, 0.92)";
  ctx.lineWidth = Math.max(1.2, r * 0.1);
  ctx.beginPath();
  ctx.arc(x, y - r - r * 0.28, r * 0.16, Math.PI, 0);
  ctx.stroke();

  const capGrad = ctx.createLinearGradient(x - r * 0.24, y - r, x + r * 0.24, y - r);
  capGrad.addColorStop(0, "#D4A13E");
  capGrad.addColorStop(0.5, "#FFF3C4");
  capGrad.addColorStop(1, "#B88425");
  ctx.fillStyle = capGrad;
  ctx.beginPath();
  ctx.roundRect(x - r * 0.23, y - r - r * 0.2, r * 0.46, r * 0.26, 2.5);
  ctx.fill();

  // 3) Translucent crystal-glass orb body (clear luminous center + rich jewel Fresnel rim!)
  const glassGrad = ctx.createRadialGradient(
    x - r * 0.25,
    y - r * 0.28,
    r * 0.08,
    x,
    y,
    r
  );
  glassGrad.addColorStop(0, hexToRgba(core, 0.52));
  glassGrad.addColorStop(0.45, hexToRgba(mid, 0.34));
  glassGrad.addColorStop(0.78, hexToRgba(rim, 0.62));
  glassGrad.addColorStop(0.95, hexToRgba(rim, 0.88));
  glassGrad.addColorStop(1, "rgba(255, 255, 255, 0.92)");

  ctx.fillStyle = glassGrad;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();

  // 4) Clipped crystal interior effects: caustic refraction crescent + trapped stardust
  ctx.save();
  ctx.beginPath();
  ctx.arc(x, y, r * 0.96, 0, Math.PI * 2);
  ctx.clip();

  // Bottom-right luminous caustic refraction (classic glass marble / crystal ball optics!)
  const causticGrad = ctx.createRadialGradient(
    x + r * 0.35,
    y + r * 0.42,
    r * 0.05,
    x + r * 0.3,
    y + r * 0.35,
    r * 0.68
  );
  causticGrad.addColorStop(0, "rgba(255, 255, 255, 0.86)");
  causticGrad.addColorStop(0.45, hexToRgba(caustic, 0.55));
  causticGrad.addColorStop(1, hexToRgba(caustic, 0));
  ctx.fillStyle = causticGrad;
  ctx.beginPath();
  ctx.arc(x + r * 0.28, y + r * 0.32, r * 0.68, 0, Math.PI * 2);
  ctx.fill();

  // Tiny floating stardust flecks sparkling inside the crystal sphere
  if (dust) {
    ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
    for (const d of dust) {
      ctx.beginPath();
      ctx.arc(x + d.dx, y + d.dy, d.dr, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Curved glass crescent window reflection at top-left
  ctx.strokeStyle = "rgba(255, 255, 255, 0.78)";
  ctx.lineWidth = Math.max(1.6, r * 0.14);
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.arc(x, y, r * 0.72, Math.PI * 1.08, Math.PI * 1.44);
  ctx.stroke();

  ctx.restore();

  // 5) Thin iridescent glass rim stroke
  ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
  ctx.lineWidth = Math.max(1, r * 0.075);
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.stroke();

  // 6) Crisp specular oval & pinpoint diamond glint
  ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
  ctx.beginPath();
  ctx.ellipse(x - r * 0.35, y - r * 0.36, r * 0.22, r * 0.11, -Math.PI / 4, 0, Math.PI * 2);
  ctx.fill();

  drawDiamondFlare(ctx, x - r * 0.36, y - r * 0.38, r * 0.36, "#FFFFFF", 0.92);

  ctx.restore();
}

function drawOrnamentItem(ctx, item) {
  if (item.kind === "crystal") {
    drawCrystalBauble(ctx, item);
  } else if (item.kind === "star") {
    if (item.points === 5) {
      drawFivePointStar(ctx, item.x, item.y, item.r, item.color, item.glow, item.rot);
    } else {
      const sprite = getGlowSprite(item.glow);
      ctx.save();
      ctx.globalAlpha = 0.65;
      ctx.drawImage(sprite, item.x - item.r * 2, item.y - item.r * 2, item.r * 4, item.r * 4);
      ctx.globalAlpha = 1;
      drawFourPointStar(ctx, item.x, item.y, item.r * 1.18, item.color, 0.96, item.rot);
      drawFourPointStar(ctx, item.x, item.y, item.r * 0.45, "#FFFFFF", 0.95, item.rot);
      ctx.restore();
    }
  } else if (item.kind === "bulb") {
    const sprite = getGlowSprite(item.color);
    ctx.save();
    ctx.globalAlpha = 0.85;
    ctx.drawImage(sprite, item.x - item.r * 2.8, item.y - item.r * 2.8, item.r * 5.6, item.r * 5.6);
    ctx.globalAlpha = 1;
    ctx.fillStyle = item.color;
    ctx.beginPath();
    ctx.arc(item.x, item.y, item.r * 0.72, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#FFFFFF";
    ctx.beginPath();
    ctx.arc(item.x, item.y, item.r * 0.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  } else if (item.kind === "snowflake") {
    drawSnowflake(ctx, item.x, item.y, item.r, item.color, item.glow, item.rot);
  }
}

function traceSmoothPath(ctx, pts) {
  ctx.beginPath();
  if (pts.length === 1) {
    ctx.moveTo(pts[0].x, pts[0].y);
    ctx.lineTo(pts[0].x + 0.01, pts[0].y + 0.01);
    return;
  }
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length - 1; i++) {
    const midX = (pts[i].x + pts[i + 1].x) * 0.5;
    const midY = (pts[i].y + pts[i + 1].y) * 0.5;
    ctx.quadraticCurveTo(pts[i].x, pts[i].y, midX, midY);
  }
  const last = pts[pts.length - 1];
  ctx.lineTo(last.x, last.y);
}

// Sample a single quadratic Bezier segment i (between mid(i-1,i) -> ctrl(i) -> mid(i,i+1))
function sampleBezierSegment(pts, i, stepPx = 6) {
  const p0 = i === 0 ? pts[0] : {
    x: (pts[i - 1].x + pts[i].x) * 0.5,
    y: (pts[i - 1].y + pts[i].y) * 0.5,
    hue: (pts[i - 1].hue + pts[i].hue) * 0.5,
  };
  const ctrl = pts[i];
  const p2 = i === pts.length - 2 ? pts[pts.length - 1] : {
    x: (pts[i].x + pts[i + 1].x) * 0.5,
    y: (pts[i].y + pts[i + 1].y) * 0.5,
    hue: (pts[i].hue + pts[i + 1].hue) * 0.5,
  };

  let dh = p2.hue - p0.hue;
  if (dh > 180) dh -= 360;
  if (dh < -180) dh += 360;

  const approxLen = Math.hypot(ctrl.x - p0.x, ctrl.y - p0.y) + Math.hypot(p2.x - ctrl.x, p2.y - ctrl.y);
  const steps = Math.min(18, Math.max(2, Math.ceil(approxLen / stepPx)));
  const out = [{ x: p0.x, y: p0.y, hue: p0.hue }];

  for (let s = 1; s <= steps; s++) {
    const t = s / steps;
    const omt = 1 - t;
    out.push({
      x: omt * omt * p0.x + 2 * omt * t * ctrl.x + t * t * p2.x,
      y: omt * omt * p0.y + 2 * omt * t * ctrl.y + t * t * p2.y,
      hue: (((p0.hue + dh * t) % 360) + 360) % 360,
    });
  }
  return out;
}

// Draw seamless non-overlapping gradient quad ribbon for a slice of Bezier samples (O(1) per frame!)
function drawRainbowQuadStrip(ctx, samples, size) {
  if (samples.length < 2) return;
  const halfW = size * 0.5;
  const normals = [];
  for (let i = 0; i < samples.length; i++) {
    const prev = samples[Math.max(0, i - 1)];
    const next = samples[Math.min(samples.length - 1, i + 1)];
    let tx = next.x - prev.x;
    let ty = next.y - prev.y;
    const len = Math.hypot(tx, ty) || 1;
    tx /= len;
    ty /= len;
    normals.push({ nx: -ty, ny: tx, tx, ty });
  }

  for (let i = 0; i < samples.length - 1; i++) {
    const a = samples[i];
    const b = samples[i + 1];
    const na = normals[i];
    const nb = normals[i + 1];

    const ax = a.x - na.tx * 0.6;
    const ay = a.y - na.ty * 0.6;
    const bx = b.x + nb.tx * 0.6;
    const by = b.y + nb.ty * 0.6;

    const grad = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
    grad.addColorStop(0, `hsl(${a.hue}, 98%, 58%)`);
    grad.addColorStop(1, `hsl(${b.hue}, 98%, 58%)`);

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(ax + na.nx * halfW, ay + na.ny * halfW);
    ctx.lineTo(bx + nb.nx * halfW, by + nb.ny * halfW);
    ctx.lineTo(bx - nb.nx * halfW, by - nb.ny * halfW);
    ctx.lineTo(ax - na.nx * halfW, ay - na.ny * halfW);
    ctx.closePath();
    ctx.fill();
  }
}

// Draw smooth continuous pearl & silk core for Magic Brush (2 fast vector passes, zero joint dots!)
function drawMagicCore(ctx, stroke) {
  const pts = stroke.points;
  if (!pts || pts.length === 0) return;

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  const coreTint = getMagicPrismColor(stroke.color, 15);
  ctx.globalAlpha = 0.44;
  ctx.strokeStyle = coreTint;
  ctx.lineWidth = stroke.size * 0.64;
  traceSmoothPath(ctx, pts);
  ctx.stroke();

  ctx.globalAlpha = 0.82;
  ctx.strokeStyle = "#FFFDF9";
  ctx.lineWidth = Math.max(2.4, stroke.size * 0.36);
  traceSmoothPath(ctx, pts);
  ctx.stroke();
  ctx.restore();
}

// Stamp feathered magic mist incrementally along a Bezier segment slice (O(1) per frame!)
function stampMagicMistSegment(ctx, stroke, fromSegIdx, toSegIdx) {
  const pts = stroke.points;
  const mistStep = Math.max(8, stroke.size * 0.42);
  const mistRadius = stroke.size * 1.3 + 8;

  ctx.save();
  ctx.globalAlpha = 0.24;
  if (pts.length === 1) {
    const mistColor = getMagicPrismColor(stroke.color, 0);
    const mist = getBokehSprite(mistColor);
    ctx.drawImage(mist, pts[0].x - mistRadius, pts[0].y - mistRadius, mistRadius * 2, mistRadius * 2);
  } else {
    for (let i = fromSegIdx; i < toSegIdx; i++) {
      const seg = sampleBezierSegment(pts, i, mistStep);
      for (let j = 1; j < seg.length; j++) {
        const pt = seg[j];
        const mistColor = getMagicPrismColor(stroke.color, Math.sin(pt.hue * 0.045) * 45);
        const mist = getBokehSprite(mistColor);
        ctx.drawImage(mist, pt.x - mistRadius, pt.y - mistRadius, mistRadius * 2, mistRadius * 2);
      }
    }
  }
  ctx.restore();
}

// O(1) incremental renderer for ALL heavy strokes (pine, ornament, rainbow, magic) while drawing!
function renderStrokeIncremental(ctx, stroke, fromIdx) {
  const pts = stroke.points;
  if (!pts || pts.length === 0) return;

  if (stroke.brush === "rainbow") {
    ctx.save();
    if (pts.length === 1) {
      ctx.fillStyle = `hsl(${pts[0].hue}, 98%, 58%)`;
      ctx.beginPath();
      ctx.arc(pts[0].x, pts[0].y, stroke.size * 0.5, 0, Math.PI * 2);
      ctx.fill();
    } else {
      // Only draw newly completed Bezier segments -> O(1) per frame & ZERO circular layering!
      const startSeg = Math.max(0, fromIdx - 2);
      const endSeg = pts.length - 1;
      const stepPx = Math.max(5, stroke.size * 0.24);
      for (let i = startSeg; i < endSeg; i++) {
        const seg = sampleBezierSegment(pts, i, stepPx);
        drawRainbowQuadStrip(ctx, seg, stroke.size);
      }
    }
    ctx.restore();
    return;
  }

  if (stroke.brush === "magic") {
    const targetMistCtx = ctx === activeCtx ? magicMistCtx : ctx;
    if (pts.length === 1) {
      stampMagicMistSegment(targetMistCtx, stroke, 0, 1);
    } else {
      const startSeg = Math.max(0, fromIdx - 2);
      const endSeg = pts.length - 1;
      stampMagicMistSegment(targetMistCtx, stroke, startSeg, endSeg);
    }

    if (ctx === activeCtx) {
      // Composite cached incremental mist + 1 smooth continuous Bezier pearl core (< 0.3ms!)
      clearOffscreenCanvas(activeCtx, activeCanvas);
      activeCtx.save();
      activeCtx.setTransform(1, 0, 0, 1, 0, 0);
      activeCtx.drawImage(magicMistCanvas, 0, 0);
      activeCtx.restore();
      drawMagicCore(activeCtx, stroke);
    } else {
      drawMagicCore(ctx, stroke);
    }
    return;
  }

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (stroke.brush === "pine") {
    const start = Math.max(0, fromIdx - 1);
    ctx.strokeStyle = "#0A4624";
    ctx.lineWidth = stroke.size * 1.05;
    ctx.beginPath();
    if (pts.length === 1) {
      ctx.moveTo(pts[0].x, pts[0].y);
      ctx.lineTo(pts[0].x + 0.01, pts[0].y + 0.01);
    } else {
      ctx.moveTo(pts[start].x, pts[start].y);
      for (let i = start + 1; i < pts.length; i++) {
        ctx.lineTo(pts[i].x, pts[i].y);
      }
    }
    ctx.stroke();

    for (let i = fromIdx; i < pts.length; i++) {
      const needles = pts[i].needles;
      if (!needles) continue;
      for (const n of needles) {
        ctx.strokeStyle = n.color;
        ctx.lineWidth = n.width;
        ctx.beginPath();
        ctx.moveTo(n.x1, n.y1);
        ctx.lineTo(n.x2, n.y2);
        ctx.stroke();
      }
    }
    ctx.restore();
    return;
  }

  if (stroke.brush === "ornament") {
    const start = Math.max(0, fromIdx - 1);
    if (pts.length > 1) {
      ctx.strokeStyle = "rgba(255, 232, 168, 0.36)";
      ctx.lineWidth = Math.max(1.3, Math.min(3.5, stroke.size * 0.1));
      ctx.beginPath();
      ctx.moveTo(pts[start].x, pts[start].y);
      for (let i = start + 1; i < pts.length; i++) {
        ctx.lineTo(pts[i].x, pts[i].y);
      }
      ctx.stroke();
    }

    for (let i = fromIdx; i < pts.length; i++) {
      if (pts[i].ornament) {
        drawOrnamentItem(ctx, pts[i].ornament);
      }
    }
    ctx.restore();
  }
}

// Full stroke renderer (used for non-incremental brushes + rebuild on undo/resize)
function renderStrokeToContext(ctx, stroke) {
  const pts = stroke.points;
  if (!pts || pts.length === 0) return;

  if (isIncrementalBrush(stroke.brush)) {
    renderStrokeIncremental(ctx, stroke, 0);
    if (stroke.brush === "rainbow" && pts.length > 1) {
      const last = pts[pts.length - 1];
      ctx.save();
      ctx.fillStyle = `hsl(${last.hue}, 98%, 58%)`;
      ctx.beginPath();
      ctx.arc(last.x, last.y, stroke.size * 0.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    return;
  }

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (stroke.brush === "eraser") {
    ctx.globalCompositeOperation = "destination-out";
    ctx.strokeStyle = "rgba(0,0,0,1)";
    ctx.lineWidth = stroke.size * 2.1;
    traceSmoothPath(ctx, pts);
    ctx.stroke();
    ctx.restore();
    return;
  }

  if (stroke.brush === "marker") {
    ctx.shadowColor = "rgba(0, 0, 0, 0.32)";
    ctx.shadowBlur = 4;
    ctx.shadowOffsetY = 1;
    ctx.strokeStyle = stroke.color;
    ctx.lineWidth = stroke.size;
    traceSmoothPath(ctx, pts);
    ctx.stroke();
    ctx.restore();
    return;
  }

  if (stroke.brush === "neon") {
    ctx.shadowColor = stroke.color;
    ctx.shadowBlur = Math.min(32, stroke.size * 1.7);
    ctx.strokeStyle = stroke.color;
    ctx.lineWidth = stroke.size * 1.06;
    traceSmoothPath(ctx, pts);
    ctx.stroke();

    ctx.shadowBlur = Math.min(12, stroke.size * 0.45);
    ctx.strokeStyle = stroke.color === "#18181B" ? "#A855F7" : "#FFFFFF";
    ctx.lineWidth = Math.max(2.2, stroke.size * 0.4);
    traceSmoothPath(ctx, pts);
    ctx.stroke();
    ctx.restore();
    return;
  }

  if (stroke.brush === "magic") {
    // Ethereal translucent gossamer mist ribbon (soft, luminous, romantic — never harsh solid!)
    const glowColor = stroke.color === "#18181B" ? "#FFE4A3" : stroke.color;

    // Pass 1: Wide dreamy aurora mist aura
    ctx.shadowColor = glowColor;
    ctx.shadowBlur = Math.min(36, stroke.size * 2.1);
    ctx.strokeStyle = glowColor;
    ctx.globalAlpha = 0.24;
    ctx.lineWidth = stroke.size * 1.28;
    traceSmoothPath(ctx, pts);
    ctx.stroke();

    // Pass 2: Soft translucent silk glow veil
    ctx.shadowBlur = Math.min(18, stroke.size * 1.0);
    ctx.strokeStyle = glowColor === "#FFFFFF" ? "#FFEAF6" : glowColor;
    ctx.globalAlpha = 0.36;
    ctx.lineWidth = stroke.size * 0.56;
    traceSmoothPath(ctx, pts);
    ctx.stroke();

    // Pass 3: Whisper-thin moonlit pearl filament
    ctx.shadowBlur = Math.min(10, stroke.size * 0.45);
    ctx.strokeStyle = "#FFFDF8";
    ctx.globalAlpha = 0.56;
    ctx.lineWidth = Math.max(1.4, stroke.size * 0.18);
    traceSmoothPath(ctx, pts);
    ctx.stroke();

    ctx.restore();
  }
}

function rebuildCommittedCanvas() {
  clearOffscreenCanvas(committedCtx, committedCanvas);
  for (const stroke of state.strokes) {
    renderStrokeToContext(committedCtx, stroke);
  }
}

function compositeDrawLayer() {
  drawCtx.save();
  drawCtx.setTransform(1, 0, 0, 1, 0, 0);
  drawCtx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  drawCtx.drawImage(committedCanvas, 0, 0);
  if (state.activeStroke && state.activeStroke.brush !== "eraser") {
    drawCtx.drawImage(activeCanvas, 0, 0);
  }
  drawCtx.restore();

  if (state.activeStroke && state.activeStroke.brush === "eraser") {
    renderStrokeToContext(drawCtx, state.activeStroke);
  }
}

// ============================================================================
// Live Animated Ethereal Magic Dust & Dreamy Crystal Bokeh FX (Zero shadowBlur -> 60fps!)
// ============================================================================
function spawnMagicParticle(x, y, color, size, energetic = false) {
  if (particles.length > 120) particles.shift();
  const angle = Math.random() * Math.PI * 2;
  const speed = energetic ? 0.45 + Math.random() * 1.6 : 0.14 + Math.random() * 0.48;
  const shift = (Math.random() - 0.5) * 120;
  const pickedColor = Math.random() < 0.35 ? "#FFFDF5" : getMagicPrismColor(color, shift);

  const roll = Math.random();
  const kind = roll < 0.45 ? "flare" : roll < 0.78 ? "dust" : "bokeh";
  const spread = Math.min(58, size * 1.35 + 10);
  particles.push({
    x: x + (Math.random() - 0.5) * spread,
    y: y + (Math.random() - 0.5) * spread,
    vx: Math.cos(angle) * speed,
    vy: Math.sin(angle) * speed - (energetic ? 0.35 : 0.52),
    swayAmp: 0.3 + Math.random() * 0.65,
    swayFreq: 2.2 + Math.random() * 3.0,
    phase: Math.random() * Math.PI * 2,
    life: 1.0,
    decay: energetic ? 0.014 + Math.random() * 0.012 : 0.011 + Math.random() * 0.01,
    r:
      kind === "flare"
        ? 4.0 + Math.random() * 6.5
        : kind === "dust"
        ? 1.5 + Math.random() * 2.2
        : 5.0 + Math.random() * 8.5,
    color: pickedColor,
    kind,
  });
}

function animateLivingStrokes(nowSec) {
  const allStrokes = state.activeStroke
    ? [...state.strokes, state.activeStroke]
    : state.strokes;

  fxCtx.save();
  fxCtx.globalCompositeOperation = "lighter";

  let emittedThisFrame = 0;
  let fxBudget = 110; // Hard cap per frame so 30+ strokes NEVER drop FPS!

  for (let sIdx = allStrokes.length - 1; sIdx >= 0 && fxBudget > 0; sIdx--) {
    const stroke = allStrokes[sIdx];
    if (stroke.brush === "magic") {
      const pts = stroke.points;
      const stride = pts.length > 55 ? Math.ceil(pts.length / 55) : 1;

      for (let i = 0; i < pts.length && fxBudget > 0; i += stride) {
        const pt = pts[i];
        if (!pt.motes) continue;
        for (const m of pt.motes) {
          if (fxBudget <= 0) break;
          const wave = 0.5 + 0.5 * Math.sin(nowSec * m.speed + m.phase);
          const col = m.tint || "#FFF5E4";

          if (m.kind === "dust") {
            const sparkle = Math.pow(wave, 2.6);
            if (sparkle > 0.14) {
              const halo = m.r * 3.4;
              const sprite = getBokehSprite(col);
              fxCtx.globalAlpha = sparkle * 0.58;
              fxCtx.drawImage(sprite, m.x - halo, m.y - halo, halo * 2, halo * 2);

              fxCtx.globalAlpha = sparkle * 0.95;
              fxCtx.fillStyle = "#FFFFFF";
              fxCtx.fillRect(m.x - m.r * 0.55, m.y - m.r * 0.55, m.r * 1.1, m.r * 1.1);
              fxBudget--;
            }
          } else if (m.kind === "flare") {
            const wink = Math.pow(wave, 2.4);
            if (wink > 0.12) {
              const flare = getFlareSprite(col);
              const rad = m.r * (0.6 + wink * 1.0);
              fxCtx.globalAlpha = wink * 0.92;
              fxCtx.drawImage(flare, m.x - rad, m.y - rad, rad * 2, rad * 2);
              fxBudget--;
            }
          } else {
            const bokeh = getBokehSprite(col);
            const radius = m.r * (0.85 + wave * 0.55);
            fxCtx.globalAlpha = 0.14 + wave * 0.34;
            fxCtx.drawImage(bokeh, m.x - radius, m.y - radius, radius * 2, radius * 2);
            fxBudget--;
          }
        }
      }

      if (pts.length > 0 && particles.length < 110 && emittedThisFrame < 3 && Math.random() < 0.34) {
        const p = pts[Math.floor(Math.random() * pts.length)];
        spawnMagicParticle(p.x, p.y, stroke.color, stroke.size, false);
        emittedThisFrame++;
      }
    } else if (stroke.brush === "ornament") {
      for (const pt of stroke.points) {
        if (fxBudget <= 0) break;
        const item = pt.ornament;
        if (!item) continue;
        const pulse = 0.5 + 0.5 * Math.sin(nowSec * item.speed + item.phase);
        const sprite = getGlowSprite(item.glow || item.color || "#FFE787");

        if (item.kind === "crystal") {
          const halo = item.r * (1.85 + pulse * 0.65);
          fxCtx.globalAlpha = 0.14 + pulse * 0.24;
          fxCtx.drawImage(sprite, item.x - halo, item.y - halo, halo * 2, halo * 2);

          const glint = Math.pow(pulse, 2.2);
          if (glint > 0.2) {
            const flare = getFlareSprite("#FFFFFF");
            const fr = item.r * (0.45 + glint * 0.65);
            fxCtx.globalAlpha = glint * 0.92;
            fxCtx.drawImage(
              flare,
              item.x - item.r * 0.36 - fr,
              item.y - item.r * 0.38 - fr,
              fr * 2,
              fr * 2
            );
          }
          fxBudget--;

          if (particles.length < 110 && emittedThisFrame < 2 && Math.random() < 0.008) {
            spawnMagicParticle(item.x, item.y, item.glow, item.r, false);
            emittedThisFrame++;
          }
        } else if (item.kind === "bulb" || item.kind === "star") {
          const halo = item.r * (2.2 + pulse * 1.1);
          fxCtx.globalAlpha = 0.24 + pulse * 0.42;
          fxCtx.drawImage(sprite, item.x - halo, item.y - halo, halo * 2, halo * 2);

          const flare = getFlareSprite("#FFFFFF");
          const fr = item.r * (0.65 + pulse * 0.85);
          fxCtx.globalAlpha = 0.25 + pulse * 0.72;
          fxCtx.drawImage(flare, item.x - fr, item.y - fr, fr * 2, fr * 2);
          fxBudget--;
        } else if (item.kind === "snowflake") {
          const halo = item.r * (1.4 + pulse * 0.5);
          fxCtx.globalAlpha = 0.16 + pulse * 0.25;
          fxCtx.drawImage(sprite, item.x - halo, item.y - halo, halo * 2, halo * 2);
          fxBudget--;
        }
      }
    }
  }

  fxCtx.restore();
}

function updateAndDrawParticles(nowSec) {
  fxCtx.save();
  fxCtx.globalCompositeOperation = "lighter";

  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    p.x += p.vx + Math.sin(nowSec * p.swayFreq + p.phase) * p.swayAmp;
    p.y += p.vy;
    p.vx *= 0.988;
    p.vy *= 0.988;
    p.life -= p.decay;
    if (p.life <= 0) {
      particles.splice(i, 1);
      continue;
    }

    const envelope = Math.sin(p.life * Math.PI);
    const shimmer = 0.65 + 0.35 * Math.sin(nowSec * 6 + p.phase);
    const alpha = Math.max(0, envelope * shimmer);

    if (p.kind === "flare") {
      const flare = getFlareSprite(p.color);
      const fr = p.r * (0.6 + envelope * 0.85);
      fxCtx.globalAlpha = alpha * 0.92;
      fxCtx.drawImage(flare, p.x - fr, p.y - fr, fr * 2, fr * 2);
    } else if (p.kind === "dust") {
      const bokeh = getBokehSprite(p.color);
      const halo = p.r * 3.0;
      fxCtx.globalAlpha = alpha * 0.58;
      fxCtx.drawImage(bokeh, p.x - halo, p.y - halo, halo * 2, halo * 2);

      fxCtx.globalAlpha = alpha * 0.95;
      fxCtx.fillStyle = "#FFFFFF";
      fxCtx.fillRect(p.x - p.r * 0.55, p.y - p.r * 0.55, p.r * 1.1, p.r * 1.1);
    } else {
      const bokeh = getBokehSprite(p.color);
      const radius = p.r * (0.75 + (1 - p.life) * 0.6);
      fxCtx.globalAlpha = alpha * 0.54;
      fxCtx.drawImage(bokeh, p.x - radius, p.y - radius, radius * 2, radius * 2);
    }
  }

  fxCtx.restore();
}

// ============================================================================
// Fingertip Cursor Ring (NO hand skeleton, clean minimalist ring)
// ============================================================================
function drawFingertipCursor(nowMs) {
  if (!tracker.visible) return;
  const age = nowMs - tracker.lastSeenMs;
  if (age > 450) {
    tracker.visible = false;
    return;
  }

  const fade = age < 220 ? 1 : 1 - (age - 220) / 230;
  const x = tracker.x;
  const y = tracker.y;
  const overTools = isPointInToolbarZone(x, y);

  fxCtx.save();
  fxCtx.globalAlpha = fade;

  if (isDrawArmed() && !overTools) {
    const isEraser = state.brush === "eraser";
    const isRainbow = state.brush === "rainbow";
    const ringColor = isRainbow
      ? `hsl(${(Math.round(state.rainbowHue / 15) * 15) % 360}, 98%, 60%)`
      : state.brush === "pine"
      ? "#22C55E"
      : state.brush === "ornament"
      ? "#FFD15C"
      : isEraser
      ? "#FFFFFF"
      : state.color;

    const r = isEraser
      ? Math.min(64, Math.max(12, state.size * 1.05))
      : Math.min(34, Math.max(7, state.size * 0.5 + 4));

    if (isEraser) {
      fxCtx.strokeStyle = "rgba(0, 0, 0, 0.55)";
      fxCtx.lineWidth = 4;
      fxCtx.setLineDash([5, 4]);
      fxCtx.beginPath();
      fxCtx.arc(x, y, r, 0, Math.PI * 2);
      fxCtx.stroke();

      fxCtx.strokeStyle = "#FFFFFF";
      fxCtx.lineWidth = 2;
      fxCtx.beginPath();
      fxCtx.arc(x, y, r, 0, Math.PI * 2);
      fxCtx.stroke();
    } else {
      const sprite = getGlowSprite(ringColor);
      fxCtx.globalAlpha = fade * 0.75;
      fxCtx.drawImage(sprite, x - r * 1.8, y - r * 1.8, r * 3.6, r * 3.6);
      fxCtx.globalAlpha = fade;

      fxCtx.fillStyle = ringColor;
      fxCtx.beginPath();
      fxCtx.arc(x, y, Math.min(12, Math.max(4.5, state.size * 0.28)), 0, Math.PI * 2);
      fxCtx.fill();

      fxCtx.strokeStyle = "rgba(255, 255, 255, 0.92)";
      fxCtx.lineWidth = 2;
      fxCtx.beginPath();
      fxCtx.arc(x, y, r, 0, Math.PI * 2);
      fxCtx.stroke();
    }
  } else {
    // Pause or hovering toolbar: clean hollow white selector ring
    const r = 13;
    fxCtx.strokeStyle = "rgba(0, 0, 0, 0.45)";
    fxCtx.lineWidth = 4.5;
    fxCtx.beginPath();
    fxCtx.arc(x, y, r, 0, Math.PI * 2);
    fxCtx.stroke();

    fxCtx.strokeStyle = "rgba(255, 255, 255, 0.92)";
    fxCtx.lineWidth = 2.2;
    fxCtx.beginPath();
    fxCtx.arc(x, y, r, 0, Math.PI * 2);
    fxCtx.stroke();

    fxCtx.fillStyle = "#FFFFFF";
    fxCtx.beginPath();
    fxCtx.arc(x, y, 2.2, 0, Math.PI * 2);
    fxCtx.fill();

    if (dwell.target && dwell.progress > 0) {
      const isDanger = dwell.target.dataset.action === "clear";
      const arcColor = isDanger ? "#FF3B5C" : "#38BDF8";
      const startAngle = -Math.PI / 2;
      const endAngle = startAngle + Math.PI * 2 * Math.min(1, dwell.progress);

      fxCtx.strokeStyle = arcColor;
      fxCtx.lineWidth = 3.8;
      fxCtx.lineCap = "round";
      fxCtx.beginPath();
      fxCtx.arc(x, y, r + 5, startAngle, endAngle);
      fxCtx.stroke();
    }
  }

  fxCtx.restore();
}

// ============================================================================
// Air-Hover Toolbar Selection (works in BOTH drawing & paused states!)
// ============================================================================
function clearAirHoverVisuals() {
  if (dwell.target) {
    dwell.target.classList.remove("air-hover");
  }
  dwell.target = null;
  dwell.progress = 0;
  dwell.triggered = false;
}

function updateAirHover(nowMs) {
  if (!tracker.visible || !isPointInToolbarZone(tracker.x, tracker.y)) {
    clearAirHoverVisuals();
    return;
  }

  const pad = 8;
  let hit = null;
  if (state.uiHidden) {
    const rect = cachedRevealRect;
    if (
      rect &&
      tracker.x >= rect.left - pad &&
      tracker.x <= rect.right + pad &&
      tracker.y >= rect.top - pad &&
      tracker.y <= rect.bottom + pad
    ) {
      hit = revealUiBtn;
    }
  } else {
    for (const item of cachedToolbarButtons) {
      const rect = item.rect;
      if (
        tracker.x >= rect.left - pad &&
        tracker.x <= rect.right + pad &&
        tracker.y >= rect.top - pad &&
        tracker.y <= rect.bottom + pad
      ) {
        hit = item.el;
        break;
      }
    }
  }

  if (!hit) {
    clearAirHoverVisuals();
    return;
  }

  if (hit !== dwell.target) {
    clearAirHoverVisuals();
    dwell.target = hit;
    dwell.startMs = nowMs;
    dwell.progress = 0;
    dwell.triggered = false;
    hit.classList.add("air-hover");
    return;
  }

  if (dwell.triggered || nowMs < dwell.cooldownUntil) {
    dwell.progress = 0;
    return;
  }

  const dwellDuration = Number(hit.dataset.dwell || 420);
  dwell.progress = Math.min(1, (nowMs - dwell.startMs) / dwellDuration);

  if (dwell.progress >= 1) {
    dwell.triggered = true;
    dwell.cooldownUntil = nowMs + 550;
    dwell.progress = 0;
    executeButtonAction(hit);
  }
}

// ============================================================================
// Actions, Toolbar Sync & Keyboard Controls
// ============================================================================
function syncToolbarUI() {
  toolbar.querySelectorAll('[data-action="brush"]').forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.value === state.brush);
  });
  toolbar.querySelectorAll('[data-action="color"]').forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.value.toUpperCase() === state.color.toUpperCase());
  });
  toolbar.querySelectorAll('[data-action="size"]').forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.value) === state.size);
  });
  toolbar.querySelectorAll('[data-action="smooth"]').forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.value) === state.smoothLevel);
  });

  toolbar.classList.toggle("ui-hidden", state.uiHidden);
  hintBar.classList.toggle("ui-hidden", state.uiHidden);
  drawBadge.classList.toggle("ui-hidden", state.uiHidden);
  revealUiBtn.classList.toggle("hidden", !state.uiHidden);
  syncDrawBadge();
}

function setBrush(brush) {
  if (!BRUSH_NAMES[brush]) return;
  if (state.activeStroke) finishStroke();
  state.brush = brush;
  if (brush !== "eraser") {
    state.lastDrawBrush = brush;
  }
  syncToolbarUI();
  showToast(BRUSH_NAMES[brush]);
}

function setColor(color) {
  if (state.activeStroke) finishStroke();
  state.color = color;
  if (
    state.brush === "eraser" ||
    state.brush === "rainbow" ||
    state.brush === "pine" ||
    state.brush === "ornament"
  ) {
    const colorBrushes = new Set(["marker", "neon", "magic"]);
    state.brush = colorBrushes.has(state.lastDrawBrush) ? state.lastDrawBrush : "marker";
  }
  syncToolbarUI();
}

function setSize(size) {
  if (state.activeStroke) finishStroke();
  state.size = Number(size);
  syncToolbarUI();
  if (SIZE_LABELS[state.size]) {
    showToast(`笔刷大小：${SIZE_LABELS[state.size]}`);
  }
}

function setSmooth(level) {
  const idx = Math.max(0, Math.min(SMOOTH_PRESETS.length - 1, Number(level)));
  state.smoothLevel = idx;
  const preset = SMOOTH_PRESETS[idx];
  filterX.minCutoff = preset.minCutoff;
  filterX.beta = preset.beta;
  filterY.minCutoff = preset.minCutoff;
  filterY.beta = preset.beta;
  syncToolbarUI();
  showToast(`平滑度：${preset.name}`);
}

function undoStroke() {
  if (state.activeStroke) {
    state.activeStroke = null;
    clearOffscreenCanvas(activeCtx, activeCanvas);
    clearOffscreenCanvas(magicMistCtx, magicMistCanvas);
  } else if (state.strokes.length > 0) {
    state.strokes.pop();
  } else {
    showToast("没有可撤销的笔画");
    return;
  }
  rebuildCommittedCanvas();
  compositeDrawLayer();
  showToast("已撤销上一笔");
}

function clearCanvas() {
  state.activeStroke = null;
  clearOffscreenCanvas(activeCtx, activeCanvas);
  clearOffscreenCanvas(magicMistCtx, magicMistCanvas);
  if (state.strokes.length === 0 && particles.length === 0) {
    showToast("画布已经是空的");
    return;
  }
  state.strokes = [];
  particles.length = 0;
  rebuildCommittedCanvas();
  compositeDrawLayer();
  showToast("已清空画布");
}

function toggleUi(forceHidden) {
  state.uiHidden = typeof forceHidden === "boolean" ? forceHidden : !state.uiHidden;
  clearAirHoverVisuals();
  syncToolbarUI();
  requestAnimationFrame(refreshLayoutCache);
  showToast(state.uiHidden ? "工具栏已隐藏（按 H 恢复）" : "工具栏已显示");
}

function executeButtonAction(btn) {
  const action = btn.dataset.action;
  const value = btn.dataset.value;

  if (action === "brush") setBrush(value);
  else if (action === "color") setColor(value);
  else if (action === "size") setSize(value);
  else if (action === "smooth") setSmooth(value);
  else if (action === "undo") undoStroke();
  else if (action === "clear") clearCanvas();
  else if (action === "hide-ui") toggleUi(true);
  else if (action === "show-ui") toggleUi(false);
}

// Mouse clicks (blur so Space never triggers a focused button!)
document.querySelectorAll("[data-action]").forEach((btn) => {
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    btn.blur();
    executeButtonAction(btn);
  });
});

// Keyboard Controls: Tap Space to toggle drawing on / off
window.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;

  if (e.code === "Space") {
    e.preventDefault();
    if (e.repeat) return;
    state.drawing = !state.drawing;
    if (state.drawing) {
      if (tracker.visible && !isPointInToolbarZone(tracker.x, tracker.y) && !state.activeStroke) {
        startStroke(tracker.x, tracker.y);
        compositeDrawLayer();
      }
      showToast("落笔开始");
    } else {
      finishStroke();
      showToast("已停笔");
    }
    syncDrawBadge();
    return;
  }

  if (e.repeat) return;
  const key = e.key.toLowerCase();

  if (key === "1") setBrush("marker");
  else if (key === "2") setBrush("neon");
  else if (key === "3") setBrush("rainbow");
  else if (key === "4") setBrush("magic");
  else if (key === "5") setBrush("pine");
  else if (key === "6") setBrush("ornament");
  else if (key === "7") setBrush("eraser");
  else if (key === "z") {
    e.preventDefault();
    undoStroke();
  } else if (key === "c") {
    clearCanvas();
  } else if (key === "s") {
    setSmooth((state.smoothLevel + 1) % SMOOTH_PRESETS.length);
  } else if (key === "h") {
    toggleUi();
  } else if (key === "[") {
    const idx = SIZES.indexOf(state.size);
    if (idx > 0) setSize(SIZES[idx - 1]);
  } else if (key === "]") {
    const idx = SIZES.indexOf(state.size);
    if (idx >= 0 && idx < SIZES.length - 1) setSize(SIZES[idx + 1]);
  }
});

// ============================================================================
// Main Real-Time Loop (Stabilized Nib + 60fps Incremental Draw + Dreamy FX)
// ============================================================================
function processHandResults(results, nowMs) {
  const hands = results?.landmarks;
  if (!hands || hands.length === 0) {
    // Only end stroke if hand completely leaves frame for > 1.4s (never breaks on brief hiccups!)
    if (state.activeStroke && nowMs - tracker.lastSeenMs > 1400) {
      finishStroke();
      filterX.reset();
      filterY.reset();
      tracker.initialized = false;
    }
    return;
  }

  const lms = hands[0];
  const indexTip = lms[8];
  const raw = landmarkToScreen(indexTip);

  const wasLongAbsent = nowMs - tracker.lastSeenMs > 1400;
  if (wasLongAbsent) {
    filterX.reset();
    filterY.reset();
    tracker.initialized = false;
  }

  const nowSec = nowMs / 1000;
  const fx = filterX.filter(raw.x, nowSec);
  const fy = filterY.filter(raw.y, nowSec);

  tracker.rawX = fx;
  tracker.rawY = fy;
  tracker.visible = true;
  tracker.lastSeenMs = nowMs;

  if (!tracker.initialized) {
    tracker.x = fx;
    tracker.y = fy;
    tracker.initialized = true;
  }
}

function advanceSmoothedNib(nowMs) {
  if (!tracker.visible || !tracker.initialized) return;

  const dt = Math.min(0.05, Math.max(0.004, (nowMs - (tracker.lastFrameMs || nowMs)) / 1000));
  tracker.lastFrameMs = nowMs;

  // Adaptive spring-damped brush stabilization driven by selected smoothing preset!
  const preset = SMOOTH_PRESETS[state.smoothLevel] || SMOOTH_PRESETS[1];
  const dx = tracker.rawX - tracker.x;
  const dy = tracker.rawY - tracker.y;
  const dist = Math.hypot(dx, dy);

  if (dist > preset.deadzone) {
    const speedBoost = Math.min(1, dist / 65);
    const rate = preset.springBase + speedBoost * preset.springBoost;
    const factor = 1 - Math.exp(-rate * dt);
    tracker.x += dx * factor;
    tracker.y += dy * factor;
  }

  const overTools = isPointInToolbarZone(tracker.x, tracker.y);

  if (isDrawArmed() && !overTools) {
    let dirty = false;
    if (!state.activeStroke) {
      startStroke(tracker.x, tracker.y);
      dirty = true;
    } else {
      dirty = appendStrokePoint(state.activeStroke, tracker.x, tracker.y);
    }
    if (dirty) {
      compositeDrawLayer();
    }
  } else if (state.activeStroke) {
    finishStroke();
  }
}

function tick(nowMs) {
  const nowSec = nowMs / 1000;

  // Feed tiny downsampled 384x216 frame to MediaPipe at ~30Hz (11x fewer pixels than 720p -> silky smooth!)
  if (
    handLandmarker &&
    video.readyState >= 2 &&
    video.currentTime !== lastVideoTime &&
    nowMs - lastDetectMs >= 30
  ) {
    lastVideoTime = video.currentTime;
    lastDetectMs = nowMs;
    try {
      detectCtx.drawImage(video, 0, 0, detectCanvas.width, detectCanvas.height);
      const results = handLandmarker.detectForVideo(detectCanvas, nowMs);
      processHandResults(results, nowMs);
    } catch (err) {
      console.error("Hand detection frame error:", err);
    }
  }

  // Smoothly advance virtual brush nib at full 60fps display refresh rate!
  advanceSmoothedNib(nowMs);
  updateAirHover(nowMs);

  // Render live FX layer at 1x resolution (4x faster on Retina displays!)
  fxCtx.clearRect(0, 0, fxCanvas.width, fxCanvas.height);

  animateLivingStrokes(nowSec);
  updateAndDrawParticles(nowSec);
  drawFingertipCursor(nowMs);

  requestAnimationFrame(tick);
}

// ============================================================================
// Bootstrap: Load Local MediaPipe Model + Start Webcam
// ============================================================================
async function initHandLandmarker() {
  const vision = await FilesetResolver.forVisionTasks("./vendor/mediapipe/wasm");
  const opts = {
    baseOptions: {
      modelAssetPath: "./models/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.4,
    minHandPresenceConfidence: 0.3,
    minTrackingConfidence: 0.2,
  };
  try {
    return await HandLandmarker.createFromOptions(vision, opts);
  } catch (gpuErr) {
    console.warn("GPU delegate unavailable, falling back to CPU:", gpuErr);
    opts.baseOptions.delegate = "CPU";
    return await HandLandmarker.createFromOptions(vision, opts);
  }
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: "user",
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, min: 24 },
    },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((resolve) => {
    video.onloadedmetadata = () => resolve();
  });
  await video.play();
}

async function bootstrap() {
  retryBtn.classList.add("hidden");
  statusSpinner.classList.remove("hidden");
  statusTitle.textContent = "正在启动隔空画板…";
  statusDesc.textContent = "正在加载本地手势识别模型并请求摄像头权限";
  statusOverlay.classList.remove("fade-out");

  try {
    const [landmarker] = await Promise.all([
      handLandmarker ? Promise.resolve(handLandmarker) : initHandLandmarker(),
      startCamera(),
    ]);
    handLandmarker = landmarker;

    syncToolbarUI();
    refreshLayoutCache();
    statusOverlay.classList.add("fade-out");
    requestAnimationFrame(tick);
  } catch (err) {
    console.error("Startup failed:", err);
    statusSpinner.classList.add("hidden");
    retryBtn.classList.remove("hidden");

    if (err?.name === "NotAllowedError" || err?.name === "PermissionDeniedError") {
      statusTitle.textContent = "需要摄像头权限";
      statusDesc.textContent = "请在浏览器地址栏允许访问摄像头，然后点击下方按钮重试。";
    } else if (err?.name === "NotFoundError") {
      statusTitle.textContent = "未检测到摄像头";
      statusDesc.textContent = "请检查电脑摄像头是否已连接或被其他应用独占。";
    } else {
      statusTitle.textContent = "启动遇到问题";
      statusDesc.textContent = `错误详情：${err?.message || err}`;
    }
  }
}

retryBtn.addEventListener("click", bootstrap);
syncToolbarUI();
bootstrap();
