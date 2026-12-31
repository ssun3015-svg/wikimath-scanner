/**
 * WikiMath / Patent KR 10-1211641 Real-World Smartphone Scanner Engine v2
 *
 * Improvements for real handheld smartphone photos:
 * - Hybrid native BarcodeDetector (Android Chrome ML Kit) + multi-scale jsQR sliding window
 * - Per-tile local contrast normalization (auto-levels) for shadows, warm room lighting, overexposure & glare
 * - Optional unsharp-mask sharpening fallback pass for slightly out-of-focus / monitor photos
 * - Contrast-based tile skipping (never skips overexposed or dimly-lit QR tiles)
 * - Exact 3x3 Perspective Homography + local W_ref/B_ref OMR tuned for HB pencil checkmarks & shading
 * - Async chunked scanning with live progress callbacks so mobile UI never freezes
 */

const PATENT_GEOM = {
  QUIET_RATIO: 0.10,
  STRIP_HEIGHT_RATIO: 0.34,
};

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
  return M.map(row => row[n]);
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

  for (let i = 0; i < k; i++) {
    const cu0 = -q + i * cellW;
    const cu1 = -q + (i + 1) * cellW;
    const su0 = cu0 + cellW * uInset;
    const su1 = cu1 - cellW * uInset;
    const sv0 = vStart + sh * vInset;
    const sv1 = vEnd - sh * vInset;

    let sumDark = 0;
    let strongCount = 0;
    const totalSamples = gridU * gridV;

    for (let gy = 0; gy < gridV; gy++) {
      const v = sv0 + ((sv1 - sv0) * (gy + 0.5)) / gridV;
      for (let gx = 0; gx < gridU; gx++) {
        const u = su0 + ((su1 - su0) * (gx + 0.5)) / gridU;
        const pt = applyHomography(H, u, v);
        const lum = sampleLumaBilinear(rgba, width, height, pt.x, pt.y);
        const dark = Math.min(1, Math.max(0, (W_ref - lum) / range));
        sumDark += dark;
        // Printed light-gray label (~rgb 188,194,204) is ~0.24 normalized darkness;
        // 0.30 cleanly ignores printed labels while catching light HB pencil checkmarks & shading!
        if (dark >= 0.30) strongCount++;
      }
    }

    const meanDark = sumDark / totalSamples;
    const darkRatio = strongCount / totalSamples;

    boxStats.push({
      label: boxes[i],
      index: i,
      meanDark,
      darkRatio,
      score: darkRatio * 0.72 + meanDark * 0.28,
      quad: [
        applyHomography(H, cu0, vStart),
        applyHomography(H, cu1, vStart),
        applyHomography(H, cu1, vEnd),
        applyHomography(H, cu0, vEnd),
      ],
    });
  }

  // 3. Determine marked box(es) — supports single marks, multi-answer marks, and light pencil strokes
  const sortedRatios = boxStats.map(b => b.darkRatio).sort((a, b) => a - b);
  const baseline = Math.min(0.14, sortedRatios[Math.floor((sortedRatios.length - 1) / 2)]);
  const sortedMeans = boxStats.map(b => b.meanDark).sort((a, b) => a - b);
  const meanBase = Math.min(0.14, sortedMeans[Math.floor((sortedMeans.length - 1) / 2)]);

  const marked = boxStats
    .filter(b =>
      (b.darkRatio >= 0.075 && b.darkRatio >= baseline + 0.055) ||
      (b.meanDark >= meanBase + 0.095 && b.darkRatio >= 0.05)
    )
    .sort((a, b) => b.score - a.score);

  const topBox = marked.length > 0 ? marked[0] : null;
  const isFaint = Boolean(topBox && topBox.darkRatio < 0.17);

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
    W_ref,
    B_ref,
    boxStats,
    markedLabels: marked.map(m => m.label),
    selected: topBox ? topBox.label : null,
    isFaint,
    outerQuad,
    stripQuad,
  };
}

function cropRGBA(rgba, srcW, x0, y0, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let row = 0; row < h; row++) {
    const srcStart = ((y0 + row) * srcW + x0) * 4;
    const dstStart = row * w * 4;
    out.set(rgba.subarray(srcStart, srcStart + w * 4), dstStart);
  }
  return out;
}

/**
 * Per-tile fast local contrast normalization (auto-levels) + optional unsharp boost.
 * Makes dim, shadowed, warm-tinted, or overexposed smartphone photos razor-sharp for jsQR.
 */
function normalizeTileContrast(tile, w, h, sharpen = false) {
  const hist = new Int32Array(256);
  const nPix = w * h;
  const lumas = new Uint8Array(nPix);

  for (let i = 0, p = 0; i < nPix; i++, p += 4) {
    const y = (77 * tile[p] + 150 * tile[p + 1] + 29 * tile[p + 2]) >> 8;
    lumas[i] = y;
    hist[y]++;
  }

  // Find ~3rd percentile (lo) and ~92nd percentile (hi)
  const loTarget = Math.max(1, (nPix * 0.03) | 0);
  const hiTarget = Math.max(1, (nPix * 0.92) | 0);
  let acc = 0, lo = 0, hi = 255;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= loTarget) { lo = v; break; }
  }
  acc = 0;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= hiTarget) { hi = v; break; }
  }

  const span = Math.max(24, hi - lo);
  const lut = new Uint8Array(256);
  for (let v = 0; v < 256; v++) {
    const s = Math.round(((v - lo) * 255) / span);
    lut[v] = s < 0 ? 0 : s > 255 ? 255 : s;
  }

  const out = new Uint8ClampedArray(nPix * 4);
  if (!sharpen) {
    for (let i = 0, p = 0; i < nPix; i++, p += 4) {
      const g = lut[lumas[i]];
      out[p] = g;
      out[p + 1] = g;
      out[p + 2] = g;
      out[p + 3] = 255;
    }
    return out;
  }

  // Fast 3x3 cross unsharp mask on contrast-stretched luma (helps slightly blurred smartphone photos)
  const stretched = new Uint8Array(nPix);
  for (let i = 0; i < nPix; i++) stretched[i] = lut[lumas[i]];

  for (let y = 0; y < h; y++) {
    const yUp = y > 0 ? y - 1 : 0;
    const yDn = y < h - 1 ? y + 1 : h - 1;
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const xL = x > 0 ? x - 1 : 0;
      const xR = x < w - 1 ? x + 1 : w - 1;
      const c = stretched[idx];
      const avg = (stretched[yUp * w + x] + stretched[yDn * w + x] + stretched[y * w + xL] + stretched[y * w + xR]) >> 2;
      let sh = c + ((c - avg) * 1.15);
      sh = sh < 0 ? 0 : sh > 255 ? 255 : (sh | 0);
      const p = idx * 4;
      out[p] = sh;
      out[p + 1] = sh;
      out[p + 2] = sh;
      out[p + 3] = 255;
    }
  }
  return out;
}

function tileHasContrast(rgbaBuf, srcW, ox, oy, tw, th) {
  let minL = 255;
  let maxL = 0;
  let transitions = 0;
  const step = Math.max(6, Math.round(tw / 45));
  for (let y = oy; y < oy + th; y += step) {
    let prev = -1;
    for (let x = ox; x < ox + tw; x += step) {
      const idx = (y * srcW + x) * 4;
      const lum = (77 * rgbaBuf[idx] + 150 * rgbaBuf[idx + 1] + 29 * rgbaBuf[idx + 2]) >> 8;
      if (lum < minL) minL = lum;
      if (lum > maxL) maxL = lum;
      if (prev >= 0 && Math.abs(lum - prev) > 28) transitions++;
      prev = lum;
    }
  }
  return (maxL - minL) >= 34 && transitions >= 8;
}

function maskRectWhite(rgba, w, h, loc, pad = 6) {
  const xs = [loc.topLeftCorner.x, loc.topRightCorner.x, loc.bottomRightCorner.x, loc.bottomLeftCorner.x];
  const ys = [loc.topLeftCorner.y, loc.topRightCorner.y, loc.bottomRightCorner.y, loc.bottomLeftCorner.y];
  const x0 = Math.max(0, Math.floor(Math.min(...xs)) - pad);
  const y0 = Math.max(0, Math.floor(Math.min(...ys)) - pad);
  const x1 = Math.min(w - 1, Math.ceil(Math.max(...xs)) + pad);
  const y1 = Math.min(h - 1, Math.ceil(Math.max(...ys)) + pad);
  for (let y = y0; y <= y1; y++) {
    let idx = (y * w + x0) * 4;
    for (let x = x0; x <= x1; x++) {
      rgba[idx] = 255;
      rgba[idx + 1] = 255;
      rgba[idx + 2] = 255;
      rgba[idx + 3] = 255;
      idx += 4;
    }
  }
}

function shiftLoc(loc, ox, oy) {
  const shift = p => (p ? { x: p.x + ox, y: p.y + oy } : { x: ox, y: oy });
  return {
    topLeftCorner: shift(loc.topLeftCorner),
    topRightCorner: shift(loc.topRightCorner),
    bottomRightCorner: shift(loc.bottomRightCorner),
    bottomLeftCorner: shift(loc.bottomLeftCorner),
    topLeftFinderPattern: shift(loc.topLeftFinderPattern),
    topRightFinderPattern: shift(loc.topRightFinderPattern),
    bottomLeftFinderPattern: shift(loc.bottomLeftFinderPattern),
  };
}

function buildTilePlan(width, height, enhanced = false) {
  const minDim = Math.min(width, height);
  // Default pass: fast 2-scale grid (~1.8s on mobile); Enhanced/fallback pass: dense 3-scale grid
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

function detectAllQRCodesRGBA(jsQRFn, rgba, width, height, singleOnly = false, options = {}) {
  const sharpen = Boolean(options.sharpen);
  const found = new Map();

  const record = (code, ox, oy) => {
    if (!code || !code.data) return;
    const loc = ox || oy ? shiftLoc(code.location, ox, oy) : code.location;
    const size = Math.hypot(loc.topRightCorner.x - loc.topLeftCorner.x, loc.topRightCorner.y - loc.topLeftCorner.y);
    const prev = found.get(code.data);
    if (!prev || size > prev.size) {
      found.set(code.data, { data: code.data, location: loc, size });
    }
  };

  const fullWork = new Uint8ClampedArray(rgba);

  // Pass 1: Full-frame detection (fast for close-up single QR in live camera!)
  const maxFullIter = singleOnly ? 1 : 4;
  for (let iter = 0; iter < maxFullIter; iter++) {
    let code = jsQRFn(fullWork, width, height, { inversionAttempts: "dontInvert" });
    if (!code && singleOnly) {
      // Try contrast-normalized full frame on live camera single shot
      const normFull = normalizeTileContrast(fullWork, width, height, false);
      code = jsQRFn(normFull, width, height, { inversionAttempts: "dontInvert" });
    }
    if (!code) break;
    record(code, 0, 0);
    if (singleOnly) break;
    maskRectWhite(fullWork, width, height, code.location, 8);
  }
  if (singleOnly) return Array.from(found.values());

  // Pass 2: Multi-scale overlapping sliding window with per-tile local contrast normalization
  const tiles = buildTilePlan(width, height, sharpen);
  for (const { ox, oy, tw, th } of tiles) {
    if (!tileHasContrast(fullWork, width, ox, oy, tw, th)) continue;
    const rawTile = cropRGBA(fullWork, width, ox, oy, tw, th);
    const normTile = normalizeTileContrast(rawTile, tw, th, sharpen);

    for (let iter = 0; iter < 3; iter++) {
      let code = jsQRFn(normTile, tw, th, { inversionAttempts: "dontInvert" });
      if (!code && iter === 0) {
        code = jsQRFn(rawTile, tw, th, { inversionAttempts: "dontInvert" });
      }
      if (!code) break;
      record(code, ox, oy);
      maskRectWhite(normTile, tw, th, code.location, 6);
      maskRectWhite(rawTile, tw, th, code.location, 6);
      maskRectWhite(fullWork, width, height, shiftLoc(code.location, ox, oy), 6);
    }
  }

  return Array.from(found.values());
}

/**
 * Browser-friendly async detector:
 * 1) Uses hardware-accelerated BarcodeDetector API if available (Android Chrome / ML Kit — ~30ms!)
 * 2) Runs chunked multi-scale contrast-normalized jsQR scan with progress callbacks (never freezes mobile UI!)
 * 3) Auto-triggers sharpened fallback pass if 0 QRs found on normal pass
 */
async function detectAllQRCodesAsync(jsQRFn, canvas, rgba, width, height, options = {}) {
  const onProgress = options.onProgress || (() => {});
  const forceSharpen = Boolean(options.sharpen);
  const found = new Map();

  const record = (data, loc) => {
    if (!data || !loc) return;
    const size = Math.hypot(loc.topRightCorner.x - loc.topLeftCorner.x, loc.topRightCorner.y - loc.topLeftCorner.y);
    const prev = found.get(data);
    if (!prev || size > prev.size) {
      found.set(data, { data, location: loc, size });
    }
  };

  const fullWork = new Uint8ClampedArray(rgba);

  // Step A: Native BarcodeDetector API (when browser supports QR detection natively!)
  if (typeof window !== "undefined" && "BarcodeDetector" in window && canvas) {
    try {
      const formats = await window.BarcodeDetector.getSupportedFormats();
      if (formats && formats.includes("qr_code")) {
        const detector = new window.BarcodeDetector({ formats: ["qr_code"] });
        const nativeCodes = await detector.detect(canvas);
        for (const nc of nativeCodes) {
          if (!nc.rawValue || !nc.cornerPoints || nc.cornerPoints.length < 4) continue;
          // cornerPoints are ordered clockwise starting from top-left: TL, TR, BR, BL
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
        onProgress(15, found.size);
      }
    } catch (_) {
      // Fall through cleanly to jsQR
    }
  }

  // Step B: Full-frame jsQR pass
  for (let iter = 0; iter < 3; iter++) {
    const code = jsQRFn(fullWork, width, height, { inversionAttempts: "dontInvert" });
    if (!code) break;
    record(code.data, code.location);
    maskRectWhite(fullWork, width, height, code.location, 8);
  }
  onProgress(20, found.size);

  // Step C: Chunked multi-scale contrast-normalized jsQR tile scan
  const runTiles = async (sharpenFlag, pctStart, pctEnd) => {
    const tiles = buildTilePlan(width, height, sharpenFlag);
    const total = tiles.length;
    const chunkSize = 8;

    for (let i = 0; i < total; i++) {
      const { ox, oy, tw, th } = tiles[i];
      if (tileHasContrast(fullWork, width, ox, oy, tw, th)) {
        const rawTile = cropRGBA(fullWork, width, ox, oy, tw, th);
        const normTile = normalizeTileContrast(rawTile, tw, th, sharpenFlag);
        for (let iter = 0; iter < 3; iter++) {
          let code = jsQRFn(normTile, tw, th, { inversionAttempts: "dontInvert" });
          if (!code && iter === 0 && !sharpenFlag) {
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
      if ((i + 1) % chunkSize === 0 || i === total - 1) {
        const pct = Math.round(pctStart + ((pctEnd - pctStart) * (i + 1)) / total);
        onProgress(pct, found.size);
        await new Promise(r => setTimeout(r, 0));
      }
    }
  };

  await runTiles(forceSharpen, 20, forceSharpen ? 100 : 85);

  // Step D: Automatic sharpened fallback if 0 codes found on first pass!
  if (!forceSharpen && found.size === 0) {
    await runTiles(true, 85, 100);
  } else {
    onProgress(100, found.size);
  }

  return Array.from(found.values());
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    PATENT_GEOM,
    computeHomographyFromQR,
    applyHomography,
    analyzeMarkingStrip,
    detectAllQRCodesRGBA,
    detectAllQRCodesAsync,
  };
}
