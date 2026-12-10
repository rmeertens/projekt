// Ground-line detection: per-camera bird's-eye rasters, edge (light/dark transition)
// extraction, straight-segment detection, refinement in the original image,
// cross-camera matching and snapping of rough lines.
import { projectCam, pixelToGround } from './camera.js';

// ---------------------------------------------------------------- pixels
const rgbaCache = new WeakMap();
export function imageRGBA(source) {
  let r = rgbaCache.get(source);
  if (r) return r;
  const w = source.naturalWidth || source.width, h = source.naturalHeight || source.height;
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0);
  r = { w, h, data: ctx.getImageData(0, 0, w, h).data };
  rgbaCache.set(source, r);
  return r;
}

const lumCache = new WeakMap();
export function luminance(source) {
  let L = lumCache.get(source);
  if (L) return L;
  const { w, h, data } = imageRGBA(source);
  const out = new Float32Array(w * h);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) out[i] = (0.299 * data[j] + 0.587 * data[j + 1] + 0.114 * data[j + 2]) / 255;
  L = { w, h, data: out };
  lumCache.set(source, L);
  return L;
}

function bilinear(L, u, v) {
  const x = Math.floor(u), y = Math.floor(v), fx = u - x, fy = v - y, i = y * L.w + x, d = L.data;
  return (d[i] * (1 - fx) + d[i + 1] * fx) * (1 - fy) + (d[i + L.w] * (1 - fx) + d[i + L.w + 1] * fx) * fy;
}

// ---------------------------------------------------------------- per-camera ground raster
// Cells where the image has less than minPx pixels per cell are left empty: too blurry
// for centimetre-level line positions.
export function groundRaster(cam, L, { range = 10, cell = 0.05, groundZ = 0, minPx = 0.5 } = {}) {
  const n = Math.ceil((2 * range) / cell);
  const x0 = cam.C[0] - range, y0 = cam.C[1] - range;
  const val = new Float32Array(n * n).fill(NaN);
  const R = cam.R, C = cam.C;
  const sx = L.w / cam.width, sy = L.h / cam.height;
  const p = [0, 0, 0];
  const dz = groundZ - C[2];
  let prevU = new Float32Array(n).fill(NaN), prevV = new Float32Array(n).fill(NaN);
  let curU = new Float32Array(n), curV = new Float32Array(n);
  const mp2 = minPx * minPx;
  for (let j = 0; j < n; j++) {
    const dy = y0 + (j + 0.5) * cell - C[1];
    curU.fill(NaN); curV.fill(NaN);
    for (let i = 0; i < n; i++) {
      const dx = x0 + (i + 0.5) * cell - C[0];
      if (dx * dx + dy * dy > range * range) continue;
      p[0] = R[0] * dx + R[3] * dy + R[6] * dz;
      p[1] = R[1] * dx + R[4] * dy + R[7] * dz;
      p[2] = R[2] * dx + R[5] * dy + R[8] * dz;
      const q = projectCam(cam, p);
      if (!q) continue;
      const u = q[0] * sx - 0.5, v = q[1] * sy - 0.5;
      curU[i] = u; curV[i] = v;
      if (u < 1 || v < 1 || u > L.w - 2 || v > L.h - 2) continue;
      // image resolution on the ground here: pixel distance to the neighbouring cells
      const du = i > 0 ? (u - curU[i - 1]) ** 2 + (v - curV[i - 1]) ** 2 : NaN;
      const dv = (u - prevU[i]) ** 2 + (v - prevV[i]) ** 2;
      if (!(du >= mp2 || dv >= mp2) && (du === du || dv === dv)) continue;
      val[j * n + i] = bilinear(L, u, v);
    }
    [prevU, curU] = [curU, prevU]; [prevV, curV] = [curV, prevV];
  }
  return { x0, y0, n, cell, val };
}

// Edges: transitions between light and dark ground (both sides of a painted line, the
// border of a crosswalk block, a checkerboard square). Sobel gradient on the raster,
// non-maximum suppression across the edge with sub-cell position. Each point keeps its
// normal (nx, ny), pointing from dark to light, so the two sides of a line stay apart.
export function edgePoints(r, { minThr = 0.02, k = 6 } = {}) {
  const { n, val, cell, x0, y0 } = r;
  const gx = new Float32Array(n * n).fill(NaN), gy = new Float32Array(n * n), mag = new Float32Array(n * n);
  const sample = [];
  for (let j = 1; j < n - 1; j++) {
    for (let i = 1; i < n - 1; i++) {
      const o = j * n + i;
      const a = val[o - n - 1], b = val[o - n], c = val[o - n + 1], d = val[o - 1], f = val[o + 1], g = val[o + n - 1], h = val[o + n], q = val[o + n + 1];
      const sx = (c + 2 * f + q - a - 2 * d - g) / 8, sy = (g + 2 * h + q - a - 2 * b - c) / 8;
      if (sx !== sx || sy !== sy) continue; // a neighbour is outside the usable area
      gx[o] = sx; gy[o] = sy; mag[o] = Math.hypot(sx, sy);
      if (((i + j) & 3) === 0) sample.push(mag[o]);
    }
  }
  const empty = { xs: new Float32Array(0), ys: new Float32Array(0), ws: new Float32Array(0), nx: new Float32Array(0), ny: new Float32Array(0), thr: 0, cell, raster: r };
  if (!sample.length) return empty;
  sample.sort((p, q) => p - q);
  const med = sample[sample.length >> 1];
  const dev = sample.map((v) => Math.abs(v - med)).sort((p, q) => p - q);
  const thr = Math.max(minThr, med + k * 1.4826 * dev[dev.length >> 1]);
  const xs = [], ys = [], ws = [], nxs = [], nys = [];
  const M = (i, j) => (i < 0 || j < 0 || i >= n || j >= n || gx[j * n + i] !== gx[j * n + i] ? 0 : mag[j * n + i]);
  for (let j = 1; j < n - 1; j++) {
    for (let i = 1; i < n - 1; i++) {
      const o = j * n + i, m0 = mag[o];
      if (!(m0 > thr)) continue;
      const ux = gx[o] / m0, uy = gy[o] / m0;
      // neighbours along the gradient (nearest of the 8 directions)
      const si = Math.round(ux * 1.2), sj = Math.round(uy * 1.2);
      const mp = M(i + si, j + sj), mm = M(i - si, j - sj);
      if (m0 < mp || m0 <= mm) continue;
      const den = mp - 2 * m0 + mm;
      const off = den < 0 ? Math.max(-0.5, Math.min(0.5, (0.5 * (mm - mp)) / den)) : 0;
      // sub-cell position of the gradient maximum
      xs.push(x0 + (i + 0.5 + off * si) * cell);
      ys.push(y0 + (j + 0.5 + off * sj) * cell);
      ws.push(m0); nxs.push(ux); nys.push(uy);
    }
  }
  return { xs: Float32Array.from(xs), ys: Float32Array.from(ys), ws: Float32Array.from(ws), nx: Float32Array.from(nxs), ny: Float32Array.from(nys), thr, cell, raster: r };
}

// ---------------------------------------------------------------- line fitting
// weighted PCA on the given point indices -> {cx, cy, dx, dy, rms}; with edge normals the
// direction is chosen so that (-dy, dx) is the dark -> light normal.
function fitLine(P, idx) {
  let sw = 0, mx = 0, my = 0, snx = 0, sny = 0;
  for (const i of idx) { const w = P.ws[i]; sw += w; mx += w * P.xs[i]; my += w * P.ys[i]; if (P.nx) { snx += w * P.nx[i]; sny += w * P.ny[i]; } }
  if (sw <= 0) return null;
  mx /= sw; my /= sw;
  let sxx = 0, syy = 0, sxy = 0;
  for (const i of idx) {
    const w = P.ws[i], dx = P.xs[i] - mx, dy = P.ys[i] - my;
    sxx += w * dx * dx; syy += w * dy * dy; sxy += w * dx * dy;
  }
  const ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  let dx = Math.cos(ang), dy = Math.sin(ang);
  if (-dy * snx + dx * sny < 0) { dx = -dx; dy = -dy; }
  let e = 0;
  for (const i of idx) { const d = -(P.xs[i] - mx) * dy + (P.ys[i] - my) * dx; e += P.ws[i] * d * d; }
  return { cx: mx, cy: my, dx, dy, rms: Math.sqrt(e / sw) };
}

// points within `band` of line L (and within [tmin, tmax] along it) whose edge normal
// agrees with the line's normal (-dy, dx) within maxAng degrees
function select(P, L, band, tmin = -Infinity, tmax = Infinity, active = null, maxAng = 25) {
  const out = [];
  const cosMin = Math.cos((maxAng * Math.PI) / 180);
  for (let i = 0; i < P.xs.length; i++) {
    if (active && !active[i]) continue;
    const rx = P.xs[i] - L.cx, ry = P.ys[i] - L.cy;
    const t = rx * L.dx + ry * L.dy;
    if (t < tmin || t > tmax) continue;
    if (Math.abs(-rx * L.dy + ry * L.dx) > band) continue;
    if (P.nx && -L.dy * P.nx[i] + L.dx * P.ny[i] < cosMin) continue;
    out.push(i);
  }
  return out;
}

function extent(P, L, idx) {
  let a = Infinity, b = -Infinity;
  for (const i of idx) { const t = (P.xs[i] - L.cx) * L.dx + (P.ys[i] - L.cy) * L.dy; if (t < a) a = t; if (t > b) b = t; }
  return [a, b];
}

// Sequential Hough transform on edge points (each votes only near its own normal
// direction, over the full circle so that the two edges of a line are separate),
// with least-squares refinement. Segments: {a, b, len, rms, n: [nx, ny] dark -> light}.
export function detectSegments(P, { minLen = 1.0, maxGap = 0.3, maxLines = 80, maxRms = 0.04, spread = 10 } = {}) {
  const np = P.xs.length, cell = P.cell || 0.05;
  if (np < 10) return [];
  const K = 720, KS = Math.round((spread / 360) * K);
  const cs = new Float32Array(K), sn = new Float32Array(K);
  for (let k = 0; k < K; k++) { cs[k] = Math.cos((2 * k * Math.PI) / K); sn[k] = Math.sin((2 * k * Math.PI) / K); }
  let cx = 0, cy = 0;
  for (let i = 0; i < np; i++) { cx += P.xs[i]; cy += P.ys[i]; }
  cx /= np; cy /= np;
  let rmax = 0;
  for (let i = 0; i < np; i++) rmax = Math.max(rmax, Math.hypot(P.xs[i] - cx, P.ys[i] - cy));
  const nr = Math.ceil((2 * rmax) / cell) + 3;
  const acc = new Int32Array(K * nr);
  const active = new Uint8Array(np).fill(1);
  const kOf = new Int32Array(np);
  for (let i = 0; i < np; i++) kOf[i] = Math.round((((Math.atan2(P.ny[i], P.nx[i]) / (2 * Math.PI)) * K) % K + K) % K);
  const vote = (i, s) => {
    const x = P.xs[i] - cx, y = P.ys[i] - cy;
    for (let d = -KS; d <= KS; d++) {
      const k = (kOf[i] + d + K) % K;
      acc[k * nr + Math.round((x * cs[k] + y * sn[k] + rmax) / cell) + 1] += s;
    }
  };
  for (let i = 0; i < np; i++) vote(i, 1);
  const erase = (idx) => { for (const i of idx) if (active[i]) { active[i] = 0; vote(i, -1); } };
  const minVotes = Math.max(8, Math.round((0.7 * minLen) / cell));
  const segs = [];
  for (let iter = 0; iter < 600 && segs.length < maxLines; iter++) {
    let best = 0, bi = -1;
    for (let i = 0; i < acc.length; i++) if (acc[i] > best) { best = acc[i]; bi = i; }
    if (best < minVotes) break;
    const k = Math.floor(bi / nr), rho = ((bi % nr) - 1) * cell - rmax;
    // Hough line in absolute coordinates; its normal (cs, sn) = (-dy, dx)
    const L0 = { cx: cx + rho * cs[k], cy: cy + rho * sn[k], dx: sn[k], dy: -cs[k] };
    const band = select(P, L0, 1.5 * cell, -Infinity, Infinity, active);
    if (!band.length) { acc[bi] = 0; continue; }
    // longest run along the line with gaps <= maxGap
    const ts = band.map((i) => [(P.xs[i] - L0.cx) * L0.dx + (P.ys[i] - L0.cy) * L0.dy, i]).sort((p, q) => p[0] - q[0]);
    let bestRun = null, start = 0;
    for (let j = 1; j <= ts.length; j++) {
      if (j === ts.length || ts[j][0] - ts[j - 1][0] > maxGap) {
        if (!bestRun || ts[j - 1][0] - ts[start][0] > bestRun[1] - bestRun[0]) bestRun = [ts[start][0], ts[j - 1][0], start, j];
        start = j;
      }
    }
    const runIdx = ts.slice(bestRun[2], bestRun[3]).map((x) => x[1]);
    let L = fitLine(P, runIdx);
    let support = runIdx;
    if (L) {
      const [ta, tb] = extent(P, L, runIdx);
      support = select(P, L, 1.5 * cell, ta - maxGap, tb + maxGap, active);
      L = (support.length >= 3 && fitLine(P, support)) || L;
    }
    const [ta, tb] = L ? extent(P, L, support) : [0, 0];
    if (L && tb - ta >= minLen && L.rms <= maxRms) {
      segs.push({ a: [L.cx + ta * L.dx, L.cy + ta * L.dy], b: [L.cx + tb * L.dx, L.cy + tb * L.dy], len: tb - ta, rms: L.rms, count: support.length, n: [-L.dy, L.dx] });
      erase(select(P, L, 2 * cell, ta - 0.1, tb + 0.1, active));
    } else if (L) {
      erase([...runIdx, ...select(P, L, cell, ta - 0.1, tb + 0.1, active)]);
    } else {
      erase(runIdx);
    }
  }
  return segs;
}

// ---------------------------------------------------------------- snapping a rough line
// Straight edges near the rough ground segment A-B: a small Hough search around the drawn
// direction, for both polarities. Returns [{off, score, pol, L}] (off: signed distance
// from A-B, pol: +1 if the edge gets lighter towards the left of A->B, -1 otherwise).
export function edgeCandidates(P, A, B, { corridor = 0.4 } = {}) {
  const len = Math.hypot(B[0] - A[0], B[1] - A[1]);
  if (len < 0.05 || !P.xs.length) return [];
  const ux = (B[0] - A[0]) / len, uy = (B[1] - A[1]) / len;
  const mx = (A[0] + B[0]) / 2, my = (A[1] + B[1]) / 2;
  const near = [];
  for (let i = 0; i < P.xs.length; i++) {
    const rx = P.xs[i] - mx, ry = P.ys[i] - my;
    if (Math.abs(rx * ux + ry * uy) > len / 2 + 0.1 || Math.abs(-rx * uy + ry * ux) > corridor + 0.1) continue;
    if (Math.abs(-uy * P.nx[i] + ux * P.ny[i]) < 0.8) continue; // edge must run roughly along A-B
    near.push(i);
  }
  if (near.length < 6) return [];
  const bin = 0.02, nb = Math.ceil((2 * corridor + 0.6) / bin);
  const maxAng = Math.min(10, Math.max(3, (Math.atan2(corridor, len / 2) * 180) / Math.PI + 1));
  const out = [];
  for (const pol of [1, -1]) {
    let best = null;
    const hs = [];
    for (let ang = -maxAng; ang <= maxAng + 1e-9; ang += 0.5) {
      const r = (ang * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r);
      const dx = ux * c - uy * s, dy = ux * s + uy * c;
      const h = new Float64Array(nb);
      for (const i of near) {
        if (pol * (-dy * P.nx[i] + dx * P.ny[i]) < 0.9) continue;
        const off = -(P.xs[i] - mx) * dy + (P.ys[i] - my) * dx;
        const kk = Math.floor((off + corridor + 0.3) / bin);
        if (kk >= 0 && kk < nb) h[kk] += P.ws[i];
      }
      const sm = new Float64Array(nb);
      for (let kk = 1; kk < nb - 1; kk++) sm[kk] = h[kk - 1] + h[kk] + h[kk + 1];
      hs.push({ sm, dx, dy });
      for (let kk = 1; kk < nb - 1; kk++) if (!best || sm[kk] > best.v) best = { v: sm[kk] };
    }
    if (!best || best.v <= 0) continue;
    // local maxima over (angle, offset) with at least 25 % of the strongest
    for (let a = 0; a < hs.length; a++) {
      const { sm, dx, dy } = hs[a];
      for (let kk = 1; kk < nb - 1; kk++) {
        const v = sm[kk];
        if (v < 0.25 * best.v) continue;
        let isMax = true;
        for (let da = -2; da <= 2 && isMax; da++) for (let dk = -3; dk <= 3; dk++) {
          const h2 = hs[a + da];
          if (!h2 || (da === 0 && dk === 0)) continue;
          const w = h2.sm[kk + dk];
          if (w > v || (w === v && (da < 0 || (da === 0 && dk < 0)))) { isMax = false; break; }
        }
        if (!isMax) continue;
        const off = (kk + 0.5) * bin - corridor - 0.3;
        if (Math.abs(off) > corridor) continue;
        const sdx = pol * dx, sdy = pol * dy; // line direction with (-dy, dx) = dark -> light
        out.push({ off, score: v, pol, L: { cx: mx - off * dy, cy: my + off * dx, dx: sdx, dy: sdy } });
      }
    }
  }
  return out;
}

// Least-squares edge line near candidate c. Its extent is that of A-B projected onto the
// fitted line (keepExtent, the default: snapping fixes position and angle, not length), or
// only the part of A-B where the edge was detected.
export function fitCandidate(P, A, B, c, { minCover = 0.4, keepExtent = false } = {}) {
  const len = Math.hypot(B[0] - A[0], B[1] - A[1]);
  const ux = (B[0] - A[0]) / len, uy = (B[1] - A[1]) / len;
  const inRange = (i) => { const t = (P.xs[i] - A[0]) * ux + (P.ys[i] - A[1]) * uy; return t >= -0.2 && t <= len + 0.2; };
  let L = c.L;
  for (const band of [0.08, 0.05]) {
    const idx = select(P, L, band).filter(inRange);
    if (idx.length < 6) return null;
    L = fitLine(P, idx) || L;
  }
  const support = select(P, L, 0.06).filter(inRange);
  if (support.length < 6) return null;
  const proj = (Q) => (Q[0] - L.cx) * L.dx + (Q[1] - L.cy) * L.dy;
  let [ta, tb] = extent(P, L, support);
  const pa = proj(A), pb = proj(B);
  ta = Math.max(ta, Math.min(pa, pb)); tb = Math.min(tb, Math.max(pa, pb));
  if (!(tb - ta >= Math.min(minCover, 0.5 * len))) return null;
  if (keepExtent) { ta = Math.min(pa, pb); tb = Math.max(pa, pb); }
  let a = [L.cx + ta * L.dx, L.cy + ta * L.dy], b = [L.cx + tb * L.dx, L.cy + tb * L.dy];
  if ((b[0] - a[0]) * ux + (b[1] - a[1]) * uy < 0) [a, b] = [b, a];
  return { a, b, len: tb - ta, n: [-L.dy, L.dx] };
}

// Snap the rough ground segment A-B to edge candidate `cand` as camera `cam` sees it:
// fit where the edge was detected, refine that in the image, then stretch it to the full
// drawn extent and refine again along all of it (the image often shows the edge further
// out than the detection raster reaches). Returns {a, b, n} or null.
export function snapToEdge(cam, lum, P, A, B, cand, groundZ = 0, { searchM = 0.08 } = {}) {
  const part = fitCandidate(P, A, B, cand, { keepExtent: false });
  if (!part) return null;
  const r1 = refineInImage(cam, lum, part, groundZ, { searchM });
  const dx = r1.b[0] - r1.a[0], dy = r1.b[1] - r1.a[1], L = Math.hypot(dx, dy);
  const ux = dx / L, uy = dy / L;
  const pr = (Q) => (Q[0] - r1.a[0]) * ux + (Q[1] - r1.a[1]) * uy;
  let ta = pr(A), tb = pr(B);
  const full = { ...r1, a: [r1.a[0] + ux * ta, r1.a[1] + uy * ta], b: [r1.a[0] + ux * tb, r1.a[1] + uy * tb] };
  const stretched = Math.max(Math.abs(ta), Math.abs(tb - L)) > 0.05;
  return stretched ? refineInImage(cam, lum, full, groundZ, { searchM: Math.max(0.12, searchM * 1.5) }) : full;
}

// ---------------------------------------------------------------- refinement in the image
// Moves a ground edge segment onto the strongest dark -> light transition in the camera's
// own image (sub-pixel), then refits it on the ground. Much finer than the 5 cm raster.
// lum: luminance(image); seg: {a, b, n}; returns a new segment or the input if unsure.
export function refineInImage(cam, lum, seg, groundZ = 0, { searchM = 0.08, maxSamples = 60 } = {}) {
  const sx = lum.w / cam.width, sy = lum.h / cam.height;
  const R = cam.R, C = cam.C;
  const toPx = (x, y) => {
    const dx = x - C[0], dy = y - C[1], dz = groundZ - C[2];
    const q = projectCam(cam, [R[0] * dx + R[3] * dy + R[6] * dz, R[1] * dx + R[4] * dy + R[7] * dz, R[2] * dx + R[5] * dy + R[8] * dz]);
    return q ? [q[0] * sx - 0.5, q[1] * sy - 0.5] : null;
  };
  const toGround = (u, v) => pixelToGround(cam, (u + 0.5) / sx, (v + 0.5) / sy, groundZ);
  const at = (u, v) => (u < 0 || v < 0 || u > lum.w - 2 || v > lum.h - 2 ? NaN : bilinear(lum, u, v));
  const len = Math.hypot(seg.b[0] - seg.a[0], seg.b[1] - seg.a[1]);
  const N = Math.max(5, Math.min(maxSamples, Math.round(len / 0.05)));
  const [nx, ny] = seg.n;
  const pts = [];
  for (let s = 0; s < N; s++) {
    const t = (s + 0.5) / N;
    const gx = seg.a[0] + (seg.b[0] - seg.a[0]) * t, gy = seg.a[1] + (seg.b[1] - seg.a[1]) * t;
    const p0 = toPx(gx, gy), p1 = toPx(gx + nx * searchM, gy + ny * searchM);
    if (!p0 || !p1) continue;
    let du = p1[0] - p0[0], dv = p1[1] - p0[1];
    const span = Math.hypot(du, dv); // pixels for searchM metres across the edge
    if (span < 0.5) continue;
    du /= span; dv /= span;
    const S = Math.min(12, Math.max(2, span)), step = 0.25;
    let bestD = -Infinity, bestK = 0;
    const D = [];
    for (let k = 0, o = -S; o <= S + 1e-9; o += step, k++) {
      // derivative across the edge, dark -> light along +n
      const d = at(p0[0] + du * (o + 0.75), p0[1] + dv * (o + 0.75)) - at(p0[0] + du * (o - 0.75), p0[1] + dv * (o - 0.75));
      D.push(d);
      if (d > bestD) { bestD = d; bestK = k; }
    }
    if (!(bestD > 0.03) || bestK === 0 || bestK === D.length - 1) continue;
    const den = D[bestK - 1] - 2 * D[bestK] + D[bestK + 1];
    const sub = den < 0 ? (0.5 * (D[bestK - 1] - D[bestK + 1])) / den : 0;
    const o = -S + (bestK + sub) * step;
    const g = toGround(p0[0] + du * o, p0[1] + dv * o);
    if (g) pts.push([g[0], g[1], bestD]);
  }
  if (pts.length < Math.max(4, 0.4 * N)) return seg;
  // robust line fit: drop points far from the first fit, refit
  const fit = (ps) => {
    const P = { xs: ps.map((p) => p[0]), ys: ps.map((p) => p[1]), ws: ps.map((p) => p[2]), nx: ps.map(() => nx), ny: ps.map(() => ny) };
    return fitLine(P, ps.map((_, i) => i));
  };
  let L = fit(pts);
  for (let it = 0; it < 2 && L; it++) {
    const r = pts.map((p) => Math.abs(-(p[0] - L.cx) * L.dy + (p[1] - L.cy) * L.dx));
    const med = [...r].sort((p, q) => p - q)[r.length >> 1];
    const keep = pts.filter((_, i) => r[i] <= Math.max(0.01, 3 * med));
    if (keep.length < 4) break;
    L = fit(keep);
  }
  if (!L) return seg;
  // keep the segment's extent, projected onto the refined line; reject big jumps
  const pr = (Q) => (Q[0] - L.cx) * L.dx + (Q[1] - L.cy) * L.dy;
  const a = [L.cx + pr(seg.a) * L.dx, L.cy + pr(seg.a) * L.dy], b = [L.cx + pr(seg.b) * L.dx, L.cy + pr(seg.b) * L.dy];
  if (Math.hypot(a[0] - seg.a[0], a[1] - seg.a[1]) > 2 * searchM + 0.05 || Math.hypot(b[0] - seg.b[0], b[1] - seg.b[1]) > 2 * searchM + 0.05) return seg;
  return { ...seg, a, b, n: [-L.dy, L.dx], refined: true };
}

// ---------------------------------------------------------------- cross-camera matching
function relation(s, o) {
  const dx = s.b[0] - s.a[0], dy = s.b[1] - s.a[1], L = Math.hypot(dx, dy);
  const ux = dx / L, uy = dy / L;
  const ox = o.b[0] - o.a[0], oy = o.b[1] - o.a[1], Lo = Math.hypot(ox, oy);
  const angle = (Math.acos(Math.min(1, Math.abs((ux * ox + uy * oy) / Lo))) * 180) / Math.PI;
  const t = (p) => (p[0] - s.a[0]) * ux + (p[1] - s.a[1]) * uy;
  const perp = (p) => Math.abs(-(p[0] - s.a[0]) * uy + (p[1] - s.a[1]) * ux);
  const t0 = Math.min(t(o.a), t(o.b)), t1 = Math.max(t(o.a), t(o.b));
  const gap = Math.max(t0 - L, -t1, 0);
  // perpendicular distance at the middle of the overlapping part (or of o)
  const lo = Math.max(0, t0), hi = Math.min(L, t1);
  const tm = lo <= hi ? (lo + hi) / 2 : (t0 + t1) / 2;
  const f = (tm - t(o.a)) / ((t(o.b) - t(o.a)) || 1);
  const pm = [o.a[0] + (o.b[0] - o.a[0]) * f, o.a[1] + (o.b[1] - o.a[1]) * f];
  // edges: the light side must be on the same side in both cameras
  const samePol = !s.n || !o.n || s.n[0] * o.n[0] + s.n[1] * o.n[1] > 0;
  return { angle, dist: perp(pm), gap, samePol };
}

// segsPerCam: array (per camera index) of segments {a, b, len}. Returns groups: Map camIdx -> seg
export function matchSegments(segsPerCam, { angTol = 4, distTol = 0.4, gapTol = 1.0, ratio = 0.6 } = {}) {
  const all = [];
  segsPerCam.forEach((segs, c) => segs.forEach((s) => all.push({ ...s, cam: c, used: false })));
  all.sort((p, q) => q.len - p.len);
  const groups = [];
  for (const s of all) {
    if (s.used) continue;
    const g = new Map([[s.cam, s]]);
    for (let c = 0; c < segsPerCam.length; c++) {
      if (c === s.cam) continue;
      const ok = (r) => r.angle <= angTol && r.dist <= distTol && r.gap <= gapTol && r.samePol;
      const cands = all.filter((o) => o.cam === c && !o.used)
        .map((o) => ({ o, r: relation(s, o) }))
        // must agree with the seed and with every camera already in the group
        .filter(({ o, r }) => ok(r) && [...g.values()].every((m) => m === s || ok(relation(m, o))))
        .map((x) => ({ ...x, score: x.r.dist / distTol + x.r.angle / angTol }))
        .sort((p, q) => p.score - q.score);
      if (!cands.length) continue;
      // ambiguous (e.g. parallel stripes close together): skip this camera
      if (cands.length > 1 && cands[0].score > ratio * cands[1].score && cands[1].r.dist > 0.05) continue;
      g.set(c, cands[0].o);
    }
    if (g.size >= 2) { for (const o of g.values()) o.used = true; groups.push(g); }
  }
  return groups;
}
