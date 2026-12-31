/**
 * Patent KR 10-1211641 Integrated Image Code Scanner Engine
 * - Multi-QR detection (single close-up + full-page overlapping tile scan with iterative masking)
 * - Exact 3x3 Perspective Homography from QR matrix corners (0,0)-(1,1)
 * - Local paper-white / black-ink illumination calibration using QR quiet zone & finder patterns
 * - Region 2 (attached bottom marking strip) OMR box darkness & fill-ratio extraction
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
  // Maps normalized QR coordinates (u, v) in [0,1]^2 -> image pixel (x, y)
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
  // Centers of the three 3x3 finder cores (around 3.5/25 = 0.14 from edges)
  const finderCenters = [[0.14, 0.14], [0.86, 0.14], [0.14, 0.86]];
  for (const [cu, cv] of finderCenters) {
    for (let du = -0.02; du <= 0.02; du += 0.02) {
      for (let dv = -0.02; dv <= 0.02; dv += 0.02) {
        const pt = applyHomography(H, cu + du, cv + dv);
        blackSamples.push(sampleLumaBilinear(rgba, width, height, pt.x, pt.y));
      }
    }
  }

  const W_ref = Math.max(120, percentile(whiteSamples, 0.82));
  const B_ref = Math.min(W_ref - 40, percentile(blackSamples, 0.25));
  const range = Math.max(40, W_ref - B_ref);

  // 2. Sample each marking box inside Region 2: u in [-q, 1+q], v in [1+q, 1+q+sh]
  const totalU = 1 + 2 * q;
  const k = boxes.length;
  const cellW = totalU / k;
  const vStart = 1 + q;
  const vEnd = 1 + q + sh;

  const boxStats = [];
  const uInset = 0.17; // avoid cell divider strokes
  const vInset = 0.18; // avoid top/bottom border strokes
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
        // Printed light-gray label (~rgb 188,194,204) has dark ~0.24, so 0.34 cleanly ignores labels!
        if (dark >= 0.34) strongCount++;
      }
    }

    const meanDark = sumDark / totalSamples;
    const darkRatio = strongCount / totalSamples;

    boxStats.push({
      label: boxes[i],
      index: i,
      meanDark,
      darkRatio,
      score: darkRatio * 0.7 + meanDark * 0.3,
      quad: [
        applyHomography(H, cu0, vStart),
        applyHomography(H, cu1, vStart),
        applyHomography(H, cu1, vEnd),
        applyHomography(H, cu0, vEnd),
      ],
    });
  }

  // 3. Determine marked box(es)
  // Baseline is lower-median of boxes (min for k=2, median for k=3 or k=5), capped so multi-mark still works
  const sortedRatios = boxStats.map(b => b.darkRatio).sort((a, b) => a - b);
  const baseline = Math.min(0.15, sortedRatios[Math.floor((sortedRatios.length - 1) / 2)]);

  const marked = boxStats
    .filter(b => b.darkRatio >= 0.085 && b.darkRatio >= baseline + 0.065)
    .sort((a, b) => b.score - a.score);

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
    selected: marked.length > 0 ? marked[0].label : null,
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
  const shift = p => ({ x: p.x + ox, y: p.y + oy });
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

function detectAllQRCodesRGBA(jsQRFn, rgba, width, height, singleOnly = false) {
  const found = new Map();

  const record = (code, ox, oy) => {
    if (!code || !code.data) return;
    const loc = ox || oy ? shiftLoc(code.location, ox, oy) : code.location;
    const dx = loc.topRightCorner.x - loc.topLeftCorner.x;
    const dy = loc.topRightCorner.y - loc.topLeftCorner.y;
    const size = Math.hypot(dx, dy);
    const prev = found.get(code.data);
    if (!prev || size > prev.size) {
      found.set(code.data, { data: code.data, location: loc, size });
    }
  };

  // Pass 1: Full-frame detection (fast for single close-up QR in live camera)
  const fullWork = new Uint8ClampedArray(rgba);
  const maxFullIter = singleOnly ? 1 : 4;
  for (let iter = 0; iter < maxFullIter; iter++) {
    const code = jsQRFn(fullWork, width, height, { inversionAttempts: "dontInvert" });
    if (!code) break;
    record(code, 0, 0);
    if (singleOnly) break;
    maskRectWhite(fullWork, width, height, code.location, 8);
  }
  if (singleOnly) return Array.from(found.values());

  // Pass 2: Fast overlapping sliding-window tiles (guarantees every small QR on a full A4 page
  // sits completely intact inside a clean tile without being cut by tile edges or drowned by text)
  const minDim = Math.min(width, height);
  const windowSizes = [
    Math.max(200, Math.round(minDim * 0.28)), // ~330px on 1190px page -> ideal for A4 full-page batch scan
    Math.max(320, Math.round(minDim * 0.52)), // ~620px -> ideal for half-page / 2-4 question photos
  ];

  // Helper: quickly skip nearly-empty white tiles (huge speed boost!)
  function hasDarkContent(rgbaBuf, srcW, ox, oy, tw, th) {
    let darkCount = 0;
    const step = 8;
    for (let y = oy; y < oy + th; y += step) {
      for (let x = ox; x < ox + tw; x += step) {
        const idx = (y * srcW + x) * 4;
        const lum = 0.299 * rgbaBuf[idx] + 0.587 * rgbaBuf[idx + 1] + 0.114 * rgbaBuf[idx + 2];
        if (lum < 140) {
          darkCount++;
          if (darkCount >= 18) return true;
        }
      }
    }
    return false;
  }

  for (const winSize of windowSizes) {
    const tw = Math.min(width, winSize);
    const th = Math.min(height, winSize);
    const strideX = Math.max(80, Math.round(tw * 0.52));
    const strideY = Math.max(80, Math.round(th * 0.52));

    const xs = [];
    for (let x = 0; x < width - tw; x += strideX) xs.push(x);
    xs.push(Math.max(0, width - tw));

    const ys = [];
    for (let y = 0; y < height - th; y += strideY) ys.push(y);
    ys.push(Math.max(0, height - th));

    for (const oy of ys) {
      for (const ox of xs) {
        if (!hasDarkContent(fullWork, width, ox, oy, tw, th)) continue;
        const tile = cropRGBA(fullWork, width, ox, oy, tw, th);
        for (let iter = 0; iter < 3; iter++) {
          const code = jsQRFn(tile, tw, th, { inversionAttempts: "dontInvert" });
          if (!code) break;
          record(code, ox, oy);
          maskRectWhite(tile, tw, th, code.location, 6);
          // Also mask on fullWork so subsequent overlapping windows don't re-decode the same QR!
          maskRectWhite(fullWork, width, height, shiftLoc(code.location, ox, oy), 6);
        }
      }
    }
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
  };
}
