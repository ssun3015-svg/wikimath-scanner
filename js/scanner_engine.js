/**
 * WikiMath / Patent KR 10-1211641 Ultra-Fast Smartphone Scanner Engine v3
 *
 * Key upgrades:
 * - Tier 1: Hardware-accelerated native BarcodeDetector API (Android Chrome / ML Kit, ~30ms)
 * - Tier 2: Self-hosted ZXing-C++ WebAssembly (zxing-wasm) single-pass multi-QR decoder (~70-180ms on full A4 page!)
 * - Smart Page-Count Early-Exit: stops immediately once all expected questions on the detected page are found
 * - Fast 2x2 contrast-normalized WASM rescue pass for shadowed/glared/partial-page photos (~100ms)
 * - Graceful jsQR fallback if WebAssembly is unavailable or 0 QRs found
 * - Exact 3x3 Perspective Homography + local W_ref/B_ref OMR tuned for HB pencil marks & checks
 */

const PATENT_GEOM = {
  QUIET_RATIO: 0.10,
  STRIP_HEIGHT_RATIO: 0.34,
};

let _zxingReadyPromise = null;

function preloadZXingWasm(wasmUrl = "./js/zxing/zxing_reader.wasm") {
  if (_zxingReadyPromise) return _zxingReadyPromise;
  if (typeof window === "undefined" || !window.ZXingWASM || typeof window.ZXingWASM.prepareZXingModule !== "function") {
    return Promise.resolve(false);
  }
  _zxingReadyPromise = window.ZXingWASM.prepareZXingModule({
    overrides: {
      locateFile: (path) => (path.endsWith(".wasm") ? wasmUrl : path),
    },
    fireImmediately: true,
  })
    .then(() => true)
    .catch((err) => {
      console.warn("[WikiMath] ZXing-WASM preload failed, will fallback to jsQR:", err);
      _zxingReadyPromise = null;
      return false;
    });
  return _zxingReadyPromise;
}

function solveLinear8(A, b) {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const pivot = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= pivot;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

function computeHomographyFromQR(loc) {
  const src = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ];
  const dst = [
    [loc.topLeftCorner.x, loc.topLeftCorner.y],
    [loc.topRightCorner.x, loc.topRightCorner.y],
    [loc.bottomRightCorner.x, loc.bottomRightCorner.y],
    [loc.bottomLeftCorner.x, loc.bottomLeftCorner.y],
  ];
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [u, v] = src[i];
    const [x, y] = dst[i];
    A.push([u, v, 1, 0, 0, 0, -u * x, -v * x]);
    b.push(x);
    A.push([0, 0, 0, u, v, 1, -u * y, -v * y]);
    b.push(y);
  }
  const h = solveLinear8(A, b);
  if (!h) return null;
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

function applyHomography(H, u, v) {
  const w = H[6] * u + H[7] * v + H[8];
  return {
    x: (H[0] * u + H[1] * v + H[2]) / w,
    y: (H[3] * u + H[4] * v + H[5]) / w,
  };
}

function sampleLumaBilinear(rgba, width, height, x, y) {
  if (x < 0 || y < 0 || x >= width - 1 || y >= height - 1) return 255;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const idx00 = (y0 * width + x0) * 4;
  const idx10 = idx00 + 4;
  const idx01 = idx00 + width * 4;
  const idx11 = idx01 + 4;

  const l00 = 0.299 * rgba[idx00] + 0.587 * rgba[idx00 + 1] + 0.114 * rgba[idx00 + 2];
  const l10 = 0.299 * rgba[idx10] + 0.587 * rgba[idx10 + 1] + 0.114 * rgba[idx10 + 2];
  const l01 = 0.299 * rgba[idx01] + 0.587 * rgba[idx01 + 1] + 0.114 * rgba[idx01 + 2];
  const l11 = 0.299 * rgba[idx11] + 0.587 * rgba[idx11 + 1] + 0.114 * rgba[idx11 + 2];

  const top = l00 + (l10 - l00) * fx;
  const bot = l01 + (l11 - l01) * fx;
  return top + (bot - top) * fy;
}

function percentile(arr, p) {
  if (!arr.length) return 0;
  const sorted = Float64Array.from(arr).sort();
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * p)));
  return sorted[idx];
}

function analyzeMarkingStrip(rgba, width, height, loc, boxes) {
  const H = computeHomographyFromQR(loc);
  if (!H) return null;

  const q = PATENT_GEOM.QUIET_RATIO;
  const sh = PATENT_GEOM.STRIP_HEIGHT_RATIO;

  // 1. Calibrate local paper white (quiet zone) and black ink (QR finder pattern cores)
  const whiteSamples = [];
  for (let i = 0; i < 16; i++) {
    const u = 0.05 + (0.90 * i) / 15;
    for (const v of [-0.055, 1.055]) {
      const pt = applyHomography(H, u, v);
      whiteSamples.push(sampleLumaBilinear(rgba, width, height, pt.x, pt.y));
    }
    for (const uSide of [-0.055, 1.055]) {
      const pt = applyHomography(H, uSide, u);
      whiteSamples.push(sampleLumaBilinear(rgba, width, height, pt.x, pt.y));
    }
  }

  const blackSamples = [];
  const finderCenters = [[0.14, 0.14], [0.86, 0.14], [0.14, 0.86]];
  for (const [cu, cv] of finderCenters) {
    for (let du = -0.02; du <= 0.02; du += 0.02) {
      for (let dv = -0.02; dv <= 0.02; dv += 0.02) {
        const pt = applyHomography(H, cu + du, cv + dv);
        blackSamples.push(sampleLumaBilinear(rgba, width, height, pt.x, pt.y));
      }
    }
  }

  // Allow dimly-lit photos (W_ref down to 70) while maintaining safe contrast range
  const W_ref = Math.max(70, percentile(whiteSamples, 0.82));
  const B_ref = Math.min(W_ref - 25, percentile(blackSamples, 0.25));
  const range = Math.max(25, W_ref - B_ref);

  // 2. Sample each marking box inside Region 2
  const totalU = 1 + 2 * q;
  const k = boxes.length;
  const cellW = totalU / k;
  const vStart = 1 + q;
  const vEnd = 1 + q + sh;

  const boxStats = [];
  const uInset = 0.18;
  const vInset = 0.19;
  const gridU = 14;
  const gridV = 10;

  for (let b = 0; b < k; b++) {
    const u0 = -q + b * cellW + cellW * uInset;
    const u1 = -q + (b + 1) * cellW - cellW * uInset;
    const v0 = vStart + sh * vInset;
    const v1 = vEnd - sh * vInset;

    let darkCount = 0;
    let darknessSum = 0;
    let samples = 0;
    for (let iy = 0; iy < gridV; iy++) {
      const v = v0 + ((v1 - v0) * (iy + 0.5)) / gridV;
      for (let ix = 0; ix < gridU; ix++) {
        const u = u0 + ((u1 - u0) * (ix + 0.5)) / gridU;
        const pt = applyHomography(H, u, v);
        const luma = sampleLumaBilinear(rgba, width, height, pt.x, pt.y);
        const d = Math.max(0, Math.min(1, (W_ref - luma) / range));
        darknessSum += d;
        // Tuned for HB pencil marks (light gray strokes score ~0.26..0.45)
        if (d > 0.25) darkCount++;
        samples++;
      }
    }
    const darkRatio = darkCount / samples;
    const meanDarkness = darknessSum / samples;
    const score = darkRatio * 0.65 + meanDarkness * 0.35;

    const quad = [
      applyHomography(H, -q + b * cellW, vStart),
      applyHomography(H, -q + (b + 1) * cellW, vStart),
      applyHomography(H, -q + (b + 1) * cellW, vEnd),
      applyHomography(H, -q + b * cellW, vEnd),
    ];

    boxStats.push({
      label: boxes[b],
      index: b,
      darkRatio,
      meanDarkness,
      score,
      quad,
    });
  }

  // 3. Adaptive baseline-relative mark detection
  const sortedRatios = boxStats.map((s) => s.darkRatio).sort((a, b) => a - b);
  const sortedScores = boxStats.map((s) => s.score).sort((a, b) => a - b);
  const baseIdx = Math.floor((sortedRatios.length - 1) / 2);
  const baselineRatio = Math.min(0.14, sortedRatios[baseIdx]);
  const baselineScore = Math.min(0.14, sortedScores[baseIdx]);

  const marked = [];
  const faint = [];
  for (const s of boxStats) {
    const excessRatio = s.darkRatio - baselineRatio;
    const excessScore = s.score - baselineScore;
    if ((excessRatio >= 0.095 && s.darkRatio >= 0.14) || (excessScore >= 0.115 && s.score >= 0.15)) {
      marked.push(s);
    } else if ((excessRatio >= 0.055 && s.darkRatio >= 0.095) || (excessScore >= 0.075 && s.score >= 0.105)) {
      faint.push(s);
    }
  }

  let isFaint = false;
  if (marked.length > 0) {
    const topScore = Math.max(...marked.map((m) => m.score - baselineScore));
    if (topScore < 0.16) isFaint = true;
  } else if (faint.length > 0) {
    faint.sort((a, b) => b.score - a.score);
    marked.push(faint[0]);
    isFaint = true;
  }

  const outerQuad = [
    applyHomography(H, -q, -q),
    applyHomography(H, 1 + q, -q),
    applyHomography(H, 1 + q, vEnd),
    applyHomography(H, -q, vEnd),
  ];
  const stripQuad = [
    applyHomography(H, -q, vStart),
    applyHomography(H, 1 + q, vStart),
    applyHomography(H, 1 + q, vEnd),
    applyHomography(H, -q, vEnd),
  ];

  return {
    H,
    W_ref,
    B_ref,
    boxStats,
    markedLabels: marked.map((m) => m.label),
    isFaint,
    outerQuad,
    stripQuad,
  };
}

function cropRGBA(rgba, srcW, ox, oy, tw, th) {
  const out = new Uint8ClampedArray(tw * th * 4);
  const rowBytes = tw * 4;
  for (let y = 0; y < th; y++) {
    const srcOff = ((oy + y) * srcW + ox) * 4;
    out.set(rgba.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
  }
  return out;
}

/**
 * Fast local contrast normalization (auto-levels) + optional unsharp mask for blurry/shadowed photos.
 */
function normalizeTileContrast(tileRgba, tw, th, sharpen = false) {
  const n = tw * th;
  const gray = new Uint8Array(n);
  const hist = new Uint32Array(256);

  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const y = (tileRgba[p] * 77 + tileRgba[p + 1] * 150 + tileRgba[p + 2] * 29) >> 8;
    gray[i] = y;
    hist[y]++;
  }

  let acc = 0;
  let pLow = 0;
  let pHigh = 255;
  const lowTarget = Math.max(1, Math.floor(n * 0.02));
  const highTarget = Math.floor(n * 0.96);

  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= lowTarget) {
      pLow = v;
      break;
    }
  }
  acc = 0;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= highTarget) {
      pHigh = v;
      break;
    }
  }

  const span = Math.max(24, pHigh - pLow);
  const scale = 255 / span;

  const stretched = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    let v = (gray[i] - pLow) * scale;
    if (v < 0) v = 0;
    else if (v > 255) v = 255;
    stretched[i] = v;
  }

  const out = new Uint8ClampedArray(n * 4);
  if (!sharpen) {
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const v = stretched[i];
      out[p] = v;
      out[p + 1] = v;
      out[p + 2] = v;
      out[p + 3] = 255;
    }
    return out;
  }

  // Light 3x3 sharpening kernel
  for (let y = 0; y < th; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y < th - 1 ? y + 1 : th - 1;
    for (let x = 0; x < tw; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x < tw - 1 ? x + 1 : tw - 1;
      const idx = y * tw + x;
      const c = stretched[idx];
      const neighbors =
        stretched[ym * tw + x] +
        stretched[yp * tw + x] +
        stretched[y * tw + xm] +
        stretched[y * tw + xp];
      let val = c * 2.2 - neighbors * 0.3;
      if (val < 0) val = 0;
      else if (val > 255) val = 255;
      const p = idx * 4;
      out[p] = val;
      out[p + 1] = val;
      out[p + 2] = val;
      out[p + 3] = 255;
    }
  }
  return out;
}

function tileHasContrast(rgba, srcW, ox, oy, tw, th) {
  let minL = 255;
  let maxL = 0;
  const step = Math.max(4, Math.floor(Math.min(tw, th) / 22));
  for (let y = 4; y < th - 4; y += step) {
    for (let x = 4; x < tw - 4; x += step) {
      const idx = ((oy + y) * srcW + (ox + x)) * 4;
      const l = (rgba[idx] * 77 + rgba[idx + 1] * 150 + rgba[idx + 2] * 29) >> 8;
      if (l < minL) minL = l;
      if (l > maxL) maxL = l;
      if (maxL - minL >= 26) return true;
    }
  }
  return maxL - minL >= 26;
}

function maskRectWhite(rgba, width, height, loc, pad = 6) {
  const xs = [loc.topLeftCorner.x, loc.topRightCorner.x, loc.bottomRightCorner.x, loc.bottomLeftCorner.x];
  const ys = [loc.topLeftCorner.y, loc.topRightCorner.y, loc.bottomRightCorner.y, loc.bottomLeftCorner.y];
  const x0 = Math.max(0, Math.floor(Math.min(...xs) - pad));
  const x1 = Math.min(width - 1, Math.ceil(Math.max(...xs) + pad));
  const y0 = Math.max(0, Math.floor(Math.min(...ys) - pad));
  const y1 = Math.min(height - 1, Math.ceil(Math.max(...ys) + pad));
  for (let y = y0; y <= y1; y++) {
    let off = (y * width + x0) * 4;
    for (let x = x0; x <= x1; x++) {
      rgba[off] = 255;
      rgba[off + 1] = 255;
      rgba[off + 2] = 255;
      off += 4;
    }
  }
}

function shiftLoc(loc, ox, oy) {
  const s = (p) => ({ x: p.x + ox, y: p.y + oy });
  return {
    topLeftCorner: s(loc.topLeftCorner),
    topRightCorner: s(loc.topRightCorner),
    bottomRightCorner: s(loc.bottomRightCorner),
    bottomLeftCorner: s(loc.bottomLeftCorner),
  };
}

function zxingPosToLoc(pos, ox = 0, oy = 0) {
  if (!pos || !pos.topLeft || !pos.topRight || !pos.bottomRight || !pos.bottomLeft) return null;
  return {
    topLeftCorner: { x: pos.topLeft.x + ox, y: pos.topLeft.y + oy },
    topRightCorner: { x: pos.topRight.x + ox, y: pos.topRight.y + oy },
    bottomRightCorner: { x: pos.bottomRight.x + ox, y: pos.bottomRight.y + oy },
    bottomLeftCorner: { x: pos.bottomLeft.x + ox, y: pos.bottomLeft.y + oy },
  };
}

function buildGridTiles(width, height, cols, rows, overlapRatio = 0.14) {
  const tiles = [];
  const stepX = width / cols;
  const stepY = height / rows;
  const padX = Math.round(stepX * overlapRatio);
  const padY = Math.round(stepY * overlapRatio);
  for (let r = 0; r < rows; r++) {
    const oy = Math.max(0, Math.floor(r * stepY - (r > 0 ? padY : 0)));
    const yEnd = Math.min(height, Math.ceil((r + 1) * stepY + (r < rows - 1 ? padY : 0)));
    for (let c = 0; c < cols; c++) {
      const ox = Math.max(0, Math.floor(c * stepX - (c > 0 ? padX : 0)));
      const xEnd = Math.min(width, Math.ceil((c + 1) * stepX + (c < cols - 1 ? padX : 0)));
      tiles.push({ ox, oy, tw: xEnd - ox, th: yEnd - oy });
    }
  }
  return tiles;
}

function buildJsQRTilePlan(width, height, enhanced = false) {
  const minDim = Math.min(width, height);
  const ratios = enhanced ? [0.19, 0.30, 0.50] : [0.24, 0.44];
  const tiles = [];

  for (const r of ratios) {
    const winSize = Math.max(200, Math.round(minDim * r));
    const tw = Math.min(width, winSize);
    const th = Math.min(height, winSize);
    const strideX = Math.max(90, Math.round(tw * 0.52));
    const strideY = Math.max(90, Math.round(th * 0.52));

    const xs = [];
    for (let x = 0; x < width - tw; x += strideX) xs.push(x);
    xs.push(Math.max(0, width - tw));

    const ys = [];
    for (let y = 0; y < height - th; y += strideY) ys.push(y);
    ys.push(Math.max(0, height - th));

    for (const oy of ys) {
      for (const ox of xs) {
        tiles.push({ ox, oy, tw, th });
      }
    }
  }
  return tiles;
}

/**
 * Ultra-fast multi-QR detector with cascading tiers and page-aware early exit:
 *  Tier 1: Native BarcodeDetector (~30ms on Android Chrome)
 *  Tier 2: ZXing-C++ WASM single-pass multi-QR (~70-180ms on iOS & Android)
 *  Tier 3: Fast 2x2 contrast-normalized ZXing-WASM rescue pass (~100ms, skipped on early-exit!)
 *  Tier 4: Graceful jsQR fallback ONLY if WASM is unavailable or finds 0 codes
 */
async function detectAllQRCodesAsync(jsQRFn, canvas, rgba, width, height, options = {}) {
  const onProgress = options.onProgress || (() => {});
  const forceSharpen = Boolean(options.sharpen);
  const getExpectedPageCount = typeof options.getExpectedPageCount === "function" ? options.getExpectedPageCount : null;
  const wasmUrl = options.wasmUrl || "./js/zxing/zxing_reader.wasm";

  const found = new Map();
  let engineTag = "jsQR";

  const record = (data, loc) => {
    if (!data || !loc) return;
    const size = Math.hypot(
      loc.topRightCorner.x - loc.topLeftCorner.x,
      loc.topRightCorner.y - loc.topLeftCorner.y
    );
    const prev = found.get(data);
    if (!prev || size > prev.size) {
      found.set(data, { data, location: loc, size });
    }
  };

  const isPageComplete = () => {
    if (!getExpectedPageCount || found.size === 0) return false;
    const info = getExpectedPageCount(Array.from(found.keys()));
    return Boolean(info && info.expectedCount > 0 && info.foundOnPage >= info.expectedCount);
  };

  const fullWork = new Uint8ClampedArray(rgba);

  // === TIER 1: Native BarcodeDetector API (~30ms on Android Chrome / macOS) ===
  if (typeof window !== "undefined" && "BarcodeDetector" in window && canvas) {
    try {
      const formats = await window.BarcodeDetector.getSupportedFormats();
      if (formats && formats.includes("qr_code")) {
        const detector = new window.BarcodeDetector({ formats: ["qr_code"] });
        const nativeCodes = await detector.detect(canvas);
        for (const nc of nativeCodes) {
          if (!nc.rawValue || !nc.cornerPoints || nc.cornerPoints.length < 4) continue;
          const pts = nc.cornerPoints;
          const loc = {
            topLeftCorner: { x: pts[0].x, y: pts[0].y },
            topRightCorner: { x: pts[1].x, y: pts[1].y },
            bottomRightCorner: { x: pts[2].x, y: pts[2].y },
            bottomLeftCorner: { x: pts[3].x, y: pts[3].y },
          };
          record(nc.rawValue, loc);
          maskRectWhite(fullWork, width, height, loc, 8);
        }
        if (found.size > 0) engineTag = "Native";
        onProgress(30, found.size);

        // Instant Early Exit if native hardware detector already caught every question on this page!
        if (!forceSharpen && isPageComplete()) {
          onProgress(100, found.size);
          const out = Array.from(found.values());
          out.engineTag = engineTag;
          return out;
        }
      }
    } catch (_) {
      // Continue cleanly to ZXing-WASM
    }
  }

  // === TIER 2: ZXing-C++ WebAssembly Single-Pass Multi-QR (~70-180ms!) ===
  let readBarcodesFn = options.zxingReadBarcodes || null;
  if (!readBarcodesFn && typeof window !== "undefined" && window.ZXingWASM && typeof window.ZXingWASM.readBarcodes === "function") {
    const ok = await preloadZXingWasm(wasmUrl);
    if (ok) readBarcodesFn = window.ZXingWASM.readBarcodes;
  }

  const zxingOpts = {
    formats: ["QRCode"],
    tryHarder: true,
    tryRotate: true,
    tryDownscale: true,
    maxNumberOfSymbols: 24,
  };

  const runZxingOnBuffer = async (bufRgba, bw, bh, ox = 0, oy = 0) => {
    const imgObj = typeof ImageData !== "undefined"
      ? new ImageData(bufRgba, bw, bh)
      : { data: bufRgba, width: bw, height: bh };
    const results = await readBarcodesFn(imgObj, zxingOpts);
    let added = 0;
    for (const r of results || []) {
      if (!r || !r.text || !r.position) continue;
      const loc = zxingPosToLoc(r.position, ox, oy);
      if (!loc) continue;
      const before = found.size;
      record(r.text, loc);
      maskRectWhite(fullWork, width, height, loc, 6);
      if (found.size > before) added++;
    }
    return added;
  };

  if (readBarcodesFn) {
    try {
      engineTag = found.size > 0 ? "Native+ZXing" : "ZXing-WASM";
      await runZxingOnBuffer(fullWork, width, height, 0, 0);
      onProgress(65, found.size);

      // Instant Early Exit if all questions on the page are already found!
      if (!forceSharpen && isPageComplete()) {
        onProgress(100, found.size);
        const out = Array.from(found.values());
        out.engineTag = engineTag;
        return out;
      }

      // === TIER 3: Fast 2x2 Contrast-Normalized WASM Rescue Pass (~100ms) ===
      // Catches shadowed/glared QRs or slightly missed QRs on partial-page photos
      const gridTiles = buildGridTiles(width, height, 2, 2, 0.14);
      for (let i = 0; i < gridTiles.length; i++) {
        const { ox, oy, tw, th } = gridTiles[i];
        if (tileHasContrast(fullWork, width, ox, oy, tw, th)) {
          const rawTile = cropRGBA(fullWork, width, ox, oy, tw, th);
          const normTile = normalizeTileContrast(rawTile, tw, th, forceSharpen);
          await runZxingOnBuffer(normTile, tw, th, ox, oy);
        }
        onProgress(65 + Math.round((25 * (i + 1)) / gridTiles.length), found.size);
        if (!forceSharpen && isPageComplete()) {
          onProgress(100, found.size);
          const out = Array.from(found.values());
          out.engineTag = engineTag;
          return out;
        }
      }

      // Extra sharpened 3x3 WASM pass ONLY if 0 QRs found or user explicitly clicked "정밀 재스캔"
      if (forceSharpen || found.size === 0) {
        const denseTiles = buildGridTiles(width, height, 3, 3, 0.18);
        for (let i = 0; i < denseTiles.length; i++) {
          const { ox, oy, tw, th } = denseTiles[i];
          if (tileHasContrast(fullWork, width, ox, oy, tw, th)) {
            const rawTile = cropRGBA(fullWork, width, ox, oy, tw, th);
            const sharpTile = normalizeTileContrast(rawTile, tw, th, true);
            await runZxingOnBuffer(sharpTile, tw, th, ox, oy);
          }
          onProgress(90 + Math.round((10 * (i + 1)) / denseTiles.length), found.size);
          if (isPageComplete()) break;
        }
      }

      // If ZXing-WASM succeeded in finding QRs, we are 100% DONE without ever running slow jsQR tiles!
      if (found.size > 0) {
        onProgress(100, found.size);
        const out = Array.from(found.values());
        out.engineTag = engineTag;
        return out;
      }
    } catch (err) {
      console.warn("[WikiMath] ZXing-WASM scan error, falling back to jsQR:", err);
    }
  }

  // === TIER 4: Safety-Net jsQR Fallback (only if WASM unavailable or found 0 QRs) ===
  if (typeof jsQRFn === "function") {
    engineTag = "jsQR-fallback";
    for (let iter = 0; iter < 3; iter++) {
      const code = jsQRFn(fullWork, width, height, { inversionAttempts: "dontInvert" });
      if (!code) break;
      record(code.data, code.location);
      maskRectWhite(fullWork, width, height, code.location, 8);
    }

    const tiles = buildJsQRTilePlan(width, height, forceSharpen || found.size === 0);
    const total = tiles.length;
    const chunkSize = 8;
    for (let i = 0; i < total; i++) {
      const { ox, oy, tw, th } = tiles[i];
      if (tileHasContrast(fullWork, width, ox, oy, tw, th)) {
        const rawTile = cropRGBA(fullWork, width, ox, oy, tw, th);
        const normTile = normalizeTileContrast(rawTile, tw, th, forceSharpen);
        for (let iter = 0; iter < 3; iter++) {
          let code = jsQRFn(normTile, tw, th, { inversionAttempts: "dontInvert" });
          if (!code && iter === 0 && !forceSharpen) {
            code = jsQRFn(rawTile, tw, th, { inversionAttempts: "dontInvert" });
          }
          if (!code) break;
          const shifted = shiftLoc(code.location, ox, oy);
          record(code.data, shifted);
          maskRectWhite(normTile, tw, th, code.location, 6);
          maskRectWhite(rawTile, tw, th, code.location, 6);
          maskRectWhite(fullWork, width, height, shifted, 6);
        }
      }
      if (isPageComplete()) break;
      if ((i + 1) % chunkSize === 0 || i === total - 1) {
        const pct = Math.round(50 + (50 * (i + 1)) / total);
        onProgress(pct, found.size);
        await new Promise((r) => setTimeout(r, 0));
      }
    }
  }

  onProgress(100, found.size);
  const out = Array.from(found.values());
  out.engineTag = engineTag;
  return out;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    PATENT_GEOM,
    preloadZXingWasm,
    computeHomographyFromQR,
    applyHomography,
    analyzeMarkingStrip,
    detectAllQRCodesAsync,
  };
}
