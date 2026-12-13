// Ground-line detection: per-camera bird's-eye rasters, edge (light/dark transition)
// extraction, straight-segment detection, refinement in the original image,
// cross-camera matching and snapping of rough lines.
import { projectCam, pixelToGround, groundOf } from './camera.js';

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
  const gz = groundOf(cam, groundZ).z; // the camera's ground in its frame (see camera.js)
  let prevU = new Float32Array(n).fill(NaN), prevV = new Float32Array(n).fill(NaN);
  let curU = new Float32Array(n), curV = new Float32Array(n);
  const mp2 = minPx * minPx;
  for (let j = 0; j < n; j++) {
    const dy = y0 + (j + 0.5) * cell - C[1];
    curU.fill(NaN); curV.fill(NaN);
    for (let i = 0; i < n; i++) {
      const dx = x0 + (i + 0.5) * cell - C[0];
      if (dx * dx + dy * dy > range * range) continue;
      const dz = gz(dx + C[0], dy + C[1]) - C[2];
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
// Sobel gradient of a raster (gx NaN where a neighbour is outside the usable area)
export function sobel(r, sample = null) {
  const { n, val } = r;
  const gx = new Float32Array(n * n).fill(NaN), gy = new Float32Array(n * n), mag = new Float32Array(n * n);
  for (let j = 1; j < n - 1; j++) {
    for (let i = 1; i < n - 1; i++) {
      const o = j * n + i;
      const a = val[o - n - 1], b = val[o - n], c = val[o - n + 1], d = val[o - 1], f = val[o + 1], g = val[o + n - 1], h = val[o + n], q = val[o + n + 1];
      const sx = (c + 2 * f + q - a - 2 * d - g) / 8, sy = (g + 2 * h + q - a - 2 * b - c) / 8;
      if (sx !== sx || sy !== sy) continue; // a neighbour is outside the usable area
      gx[o] = sx; gy[o] = sy; mag[o] = Math.hypot(sx, sy);
      if (sample && ((i + j) & 3) === 0) sample.push(mag[o]);
    }
  }
  return { gx, gy, mag };
}

export function edgePoints(r, { minThr = 0.02, k = 6 } = {}) {
  const { n, cell, x0, y0 } = r;
  const sample = [];
  const { gx, gy, mag } = sobel(r, sample);
  const empty = { xs: new Float32Array(0), ys: new Float32Array(0), ws: new Float32Array(0), nx: new Float32Array(0), ny: new Float32Array(0), ci: new Int32Array(0), thr: 0, cell, raster: r };
  if (!sample.length) return empty;
  sample.sort((p, q) => p - q);
  const med = sample[sample.length >> 1];
  const dev = sample.map((v) => Math.abs(v - med)).sort((p, q) => p - q);
  const thr = Math.max(minThr, med + k * 1.4826 * dev[dev.length >> 1]);
  const xs = [], ys = [], ws = [], nxs = [], nys = [], cis = [];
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
      ws.push(m0); nxs.push(ux); nys.push(uy); cis.push(o);
    }
  }
  // (ci: raster cell of each point, for the chaining and RANSAC detectors)
  return { xs: Float32Array.from(xs), ys: Float32Array.from(ys), ws: Float32Array.from(ws), nx: Float32Array.from(nxs), ny: Float32Array.from(nys), ci: Int32Array.from(cis), thr, cell, raster: r };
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

// ---------------------------------------------------------------- other detectors
// All detectors take the edge points P and return segments {a, b, len, rms, count, n}
// (n: dark -> light normal), so refinement, matching and snapping work the same.
//   hough   sequential oriented Hough transform (detectSegments above): global votes, good
//           at long faint lines, can bridge gaps directly
//   lsd     region growing on the gradient field (as in LSD, the Line Segment Detector):
//           connected pixels with the same gradient direction form a rectangle, accepted if
//           it is densely filled; local, few false lines from texture
//   chains  edge linking + incremental line fitting (as in EDLines): edge points are
//           chained to their neighbours and the chains split into straight pieces; fast,
//           follows each edge exactly
//   ransac  random sample consensus: lines through pairs of nearby edge points with the
//           same normal, best supported first; robust to clutter
// The local detectors find pieces; collinear pieces with the same polarity are then merged
// across gaps up to maxGap.
export const DETECTORS = ['hough', 'lsd', 'chains', 'ransac'];
export function detectLines(P, opts = {}) {
  const m = opts.method || 'hough';
  const segs = m === 'lsd' ? detectSegmentsLSD(P, opts) : m === 'chains' ? detectSegmentsChains(P, opts)
    : m === 'ransac' ? detectSegmentsRansac(P, opts) : detectSegments(P, opts);
  return opts.stripes ? paintStripes(segs, { maxW: opts.stripeMax }) : segs;
}

// A straight segment from a rough line L0 and the active edge points near it (same polarity),
// within [tmin, tmax] along L0: the longest run with gaps <= maxGap, fitted, then refitted on
// everything along it. Returns {L, ta, tb, support} or null.
function segmentAlong(P, L0, active, { maxGap, band, tmin = -Infinity, tmax = Infinity, maxAng = 25 }) {
  const near = select(P, L0, band, tmin, tmax, active, maxAng);
  if (near.length < 3) return null;
  const ts = near.map((i) => [(P.xs[i] - L0.cx) * L0.dx + (P.ys[i] - L0.cy) * L0.dy, i]).sort((p, q) => p[0] - q[0]);
  let bestRun = null, start = 0;
  for (let j = 1; j <= ts.length; j++) {
    if (j === ts.length || ts[j][0] - ts[j - 1][0] > maxGap) {
      if (!bestRun || ts[j - 1][0] - ts[start][0] > bestRun[1] - bestRun[0]) bestRun = [ts[start][0], ts[j - 1][0], start, j];
      start = j;
    }
  }
  const runIdx = ts.slice(bestRun[2], bestRun[3]).map((x) => x[1]);
  if (runIdx.length < 3) return null;
  let L = fitLine(P, runIdx);
  if (!L) return null;
  let [ta, tb] = extent(P, L, runIdx);
  let support = select(P, L, band, Math.max(ta - maxGap, tmin === -Infinity ? -Infinity : ta - band), Math.min(tb + maxGap, tmax === Infinity ? Infinity : tb + band), active, maxAng);
  if (support.length >= 3) { L = fitLine(P, support) || L; [ta, tb] = extent(P, L, support); } else support = runIdx;
  return { L, ta, tb, support };
}
const toSeg = ({ L, ta, tb, support }) => ({ a: [L.cx + ta * L.dx, L.cy + ta * L.dy], b: [L.cx + tb * L.dx, L.cy + tb * L.dy], len: tb - ta, rms: L.rms, count: support.length, n: [-L.dy, L.dx], idx: support });

// Merge collinear pieces (same polarity, within angTol degrees, the same line within
// `band`, apart by at most maxGap) by refitting their points together.
function mergeCollinear(P, segs, { maxGap, maxRms, band, angTol = 3 }) {
  const cosT = Math.cos((angTol * Math.PI) / 180);
  let list = segs.slice().sort((p, q) => q.len - p.len);
  for (let changed = true; changed;) {
    changed = false;
    outer: for (let i = 0; i < list.length; i++) {
      const s = list[i], ux = (s.b[0] - s.a[0]) / s.len, uy = (s.b[1] - s.a[1]) / s.len;
      for (let j = i + 1; j < list.length; j++) {
        const o = list[j];
        if (s.n[0] * o.n[0] + s.n[1] * o.n[1] < cosT) continue;
        const perp = (q) => Math.abs(-(q[0] - s.a[0]) * uy + (q[1] - s.a[1]) * ux);
        if (perp(o.a) > band || perp(o.b) > band) continue;
        const t = (q) => (q[0] - s.a[0]) * ux + (q[1] - s.a[1]) * uy;
        const t0 = Math.min(t(o.a), t(o.b)), t1 = Math.max(t(o.a), t(o.b));
        if (Math.max(t0 - s.len, -t1) > maxGap) continue;
        const idx = [...new Set([...s.idx, ...o.idx])];
        const L = fitLine(P, idx);
        if (!L || L.rms > maxRms) continue;
        const [ta, tb] = extent(P, L, idx);
        list[i] = toSeg({ L, ta, tb, support: idx });
        list.splice(j, 1);
        changed = true;
        break outer;
      }
    }
  }
  return list;
}

// common end: merge, keep long and straight enough, strongest first
function finish(P, pieces, { minLen, maxGap, maxRms, maxLines }) {
  const cell = P.cell || 0.05;
  const merged = mergeCollinear(P, pieces, { maxGap, maxRms, band: Math.max(1.5 * cell, 2 * maxRms) });
  // final fit like the Hough detector's: every same-polarity edge point along the merged line
  const refit = merged.map((s) => {
    const L0 = { cx: s.a[0], cy: s.a[1], dx: (s.b[0] - s.a[0]) / s.len, dy: (s.b[1] - s.a[1]) / s.len };
    const f = segmentAlong(P, L0, null, { maxGap, band: 1.5 * cell, tmin: -maxGap, tmax: s.len + maxGap });
    return f && f.tb - f.ta >= 0.8 * s.len ? toSeg(f) : s;
  });
  return refit.filter((s) => s.len >= minLen && s.rms <= maxRms)
    .sort((p, q) => q.count - p.count)
    .slice(0, maxLines)
    .map(({ idx, ...s }) => s);
}

const DEF = { minLen: 1.0, maxGap: 0.3, maxLines: 80, maxRms: 0.04 };

// LSD-style: grow regions of gradient pixels whose direction (full circle, so the two edges
// of a stripe stay apart) is within `tau` degrees of the region's, then accept regions that
// fill at least `density` of their bounding rectangle.
export function detectSegmentsLSD(P, opts = {}) {
  const o = { ...DEF, ...opts }, cell = P.cell || 0.05, r = P.raster;
  if (!r || !P.xs.length) return [];
  const G = sobel(r); // (recomputed rather than kept: 3 full rasters per camera and frame)
  const n = r.n, { gx, gy, mag } = G, thr = 0.6 * P.thr;
  const tau = ((opts.tau ?? 22.5) * Math.PI) / 180, minDensity = opts.density ?? 0.7;
  const cand = [];
  for (let k = 0; k < n * n; k++) if (mag[k] > thr && gx[k] === gx[k]) cand.push(k);
  cand.sort((p, q) => mag[q] - mag[p]);
  const used = new Uint8Array(n * n);
  const minPts = Math.max(6, Math.round((0.4 * Math.min(o.minLen, 1)) / cell));
  const pieces = [];
  const cx0 = (k) => r.x0 + ((k % n) + 0.5) * cell, cy0 = (k) => r.y0 + (((k / n) | 0) + 0.5) * cell;
  for (const seed of cand) {
    if (used[seed]) continue;
    let th = Math.atan2(gy[seed], gx[seed]), sc = Math.cos(th), ss = Math.sin(th);
    const reg = [seed], stack = [seed];
    used[seed] = 1;
    while (stack.length) {
      const k = stack.pop(), i = k % n, j = (k / n) | 0;
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        const ii = i + di, jj = j + dj;
        if ((!di && !dj) || ii < 0 || jj < 0 || ii >= n || jj >= n) continue;
        const q = jj * n + ii;
        if (used[q] || !(mag[q] > thr)) continue;
        const a = Math.atan2(gy[q], gx[q]);
        let d = Math.abs(a - th); if (d > Math.PI) d = 2 * Math.PI - d;
        if (d > tau) continue;
        used[q] = 1; reg.push(q); stack.push(q);
        sc += Math.cos(a); ss += Math.sin(a); th = Math.atan2(ss, sc);
      }
    }
    if (reg.length < minPts) continue;
    // rectangle: weighted PCA of the region's cells; direction with (-dy, dx) along the gradient
    let sw = 0, mx = 0, my = 0;
    for (const k of reg) { const w = mag[k]; sw += w; mx += w * cx0(k); my += w * cy0(k); }
    mx /= sw; my /= sw;
    let sxx = 0, syy = 0, sxy = 0;
    for (const k of reg) { const w = mag[k], dx = cx0(k) - mx, dy = cy0(k) - my; sxx += w * dx * dx; syy += w * dy * dy; sxy += w * dx * dy; }
    const ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    let dx = Math.cos(ang), dy = Math.sin(ang);
    if (-dy * sc + dx * ss < 0) { dx = -dx; dy = -dy; }
    let t0 = Infinity, t1 = -Infinity, w0 = Infinity, w1 = -Infinity;
    for (const k of reg) {
      const rx = cx0(k) - mx, ry = cy0(k) - my, t = rx * dx + ry * dy, w = -rx * dy + ry * dx;
      t0 = Math.min(t0, t); t1 = Math.max(t1, t); w0 = Math.min(w0, w); w1 = Math.max(w1, w);
    }
    const len = t1 - t0 + cell, wid = w1 - w0 + cell;
    if (len < 0.3) continue;
    // too sparse for one straight edge (a curve, a corner, texture): keep only its core
    let density = reg.length / ((len * wid) / (cell * cell));
    let band = Math.max(1.5 * cell, wid / 2 + 0.5 * cell);
    if (density < minDensity) {
      let inCore = 0;
      for (const k of reg) if (Math.abs(-(cx0(k) - mx) * dy + (cy0(k) - my) * dx) <= 1.5 * cell) inCore++;
      density = inCore / ((len * 3 * cell) / (cell * cell));
      band = 1.5 * cell;
      if (density < minDensity) continue;
    }
    // the exact edge: the sub-cell edge points inside the rectangle
    const L0 = { cx: mx, cy: my, dx, dy };
    const fit = segmentAlong(P, L0, null, { maxGap: 2 * cell, band, tmin: t0 - cell, tmax: t1 + cell });
    if (fit && fit.tb - fit.ta >= 0.3 && fit.L.rms <= o.maxRms) pieces.push(toSeg(fit));
  }
  return finish(P, pieces, o);
}

// EDLines-style: link each edge point to the next one along its edge (same polarity, the step
// roughly along the edge direction, at most 2 cells away), then walk each chain fitting a line
// incrementally and cut it where a point leaves the line.
export function detectSegmentsChains(P, opts = {}) {
  const o = { ...DEF, ...opts }, cell = P.cell || 0.05, np = P.xs.length;
  if (np < 10 || !P.ci) return [];
  const n = P.raster.n;
  const grid = new Int32Array(n * n).fill(-1);
  for (let i = 0; i < np; i++) grid[P.ci[i]] = i;
  const order = Array.from({ length: np }, (_, i) => i).sort((p, q) => P.ws[q] - P.ws[p]);
  const visited = new Uint8Array(np);
  const cosN = Math.cos((30 * Math.PI) / 180);
  const next = (cur, tx, ty) => {
    const ci = P.ci[cur], i0 = ci % n, j0 = (ci / n) | 0;
    let best = -1, bestS = -Infinity;
    for (const R of [1, 2]) {
      for (let dj = -R; dj <= R; dj++) for (let di = -R; di <= R; di++) {
        if (Math.max(Math.abs(di), Math.abs(dj)) !== R) continue;
        const ii = i0 + di, jj = j0 + dj;
        if (ii < 0 || jj < 0 || ii >= n || jj >= n) continue;
        const q = grid[jj * n + ii];
        if (q < 0 || visited[q]) continue;
        if (P.nx[cur] * P.nx[q] + P.ny[cur] * P.ny[q] < cosN) continue;
        const sx = P.xs[q] - P.xs[cur], sy = P.ys[q] - P.ys[cur], d = Math.hypot(sx, sy);
        const c = (sx * tx + sy * ty) / (d || 1);
        if (c < 0.5) continue;
        const score = c - 0.1 * d / cell;
        if (score > bestS) { bestS = score; best = q; }
      }
      if (best >= 0) return best;
    }
    return -1;
  };
  const minPts = Math.max(4, Math.round(0.3 / cell));
  const tol = Math.max(0.5 * cell, 1.5 * o.maxRms);
  const pieces = [];
  for (const seed of order) {
    if (visited[seed]) continue;
    visited[seed] = 1;
    const chain = [seed];
    for (const sgn of [1, -1]) {
      let cur = seed, tx = sgn * P.ny[seed], ty = -sgn * P.nx[seed];
      for (;;) {
        const q = next(cur, tx, ty);
        if (q < 0) break;
        visited[q] = 1;
        if (sgn > 0) chain.push(q); else chain.unshift(q);
        // follow the edge: tangent of the new point, oriented like the walk
        let qx = P.ny[q], qy = -P.nx[q];
        if (qx * tx + qy * ty < 0) { qx = -qx; qy = -qy; }
        tx = 0.6 * tx + 0.4 * qx; ty = 0.6 * ty + 0.4 * qy;
        const l = Math.hypot(tx, ty); tx /= l; ty /= l;
        cur = q;
      }
    }
    if (chain.length < minPts) continue;
    // split the chain into straight pieces (incremental weighted least squares)
    let i = 0;
    while (i + minPts <= chain.length) {
      let sw = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
      const add = (k) => { const w = P.ws[k], x = P.xs[k], y = P.ys[k]; sw += w; sx += w * x; sy += w * y; sxx += w * x * x; syy += w * y * y; sxy += w * x * y; };
      const line = () => {
        const mx = sx / sw, my = sy / sw, cxx = sxx / sw - mx * mx, cyy = syy / sw - my * my, cxy = sxy / sw - mx * my;
        const a = 0.5 * Math.atan2(2 * cxy, cxx - cyy), tr = (cxx + cyy) / 2, det = Math.sqrt(((cxx - cyy) / 2) ** 2 + cxy * cxy);
        return { mx, my, dx: Math.cos(a), dy: Math.sin(a), rms: Math.sqrt(Math.max(0, tr - det)) };
      };
      for (let k = i; k < i + minPts; k++) add(chain[k]);
      let L = line();
      if (L.rms > o.maxRms) { i++; continue; }
      let k = i + minPts;
      for (; k < chain.length; k++) {
        const q = chain[k];
        if (Math.abs(-(P.xs[q] - L.mx) * L.dy + (P.ys[q] - L.my) * L.dx) > tol) break;
        add(q); L = line();
      }
      const idx = chain.slice(i, k);
      const F = fitLine(P, idx);
      if (F) { const [ta, tb] = extent(P, F, idx); if (tb - ta >= 0.2) pieces.push(toSeg({ L: F, ta, tb, support: idx })); }
      i = k;
    }
  }
  return finish(P, pieces, o);
}

// RANSAC: hypotheses through two nearby edge points with the same normal; the best supported
// one (weights of the same-polarity points within 1.5 cells) becomes a segment, its points are
// removed, repeat. Seeded, so the result is the same every time.
export function detectSegmentsRansac(P, opts = {}) {
  const o = { ...DEF, ...opts }, cell = P.cell || 0.05, np = P.xs.length;
  if (np < 10 || !P.ci) return [];
  const n = P.raster.n;
  let seed = 12345;
  const rand = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const grid = new Int32Array(n * n).fill(-1);
  for (let i = 0; i < np; i++) grid[P.ci[i]] = i;
  const NB = 36, binOf = new Int32Array(np), bins = Array.from({ length: NB }, () => []);
  for (let i = 0; i < np; i++) { const b = Math.floor(((Math.atan2(P.ny[i], P.nx[i]) + Math.PI) / (2 * Math.PI)) * NB) % NB; binOf[i] = b; bins[b].push(i); }
  const active = new Uint8Array(np).fill(1);
  let nActive = np;
  const band = 1.5 * cell, cosA = Math.cos((15 * Math.PI) / 180);
  const minVotes = Math.max(8, Math.round((0.7 * o.minLen) / cell));
  const R = Math.max(4, Math.round(1.5 / cell));
  const segs = [];
  const H = 250;
  const erase = (idx) => { for (const i of idx) if (active[i]) { active[i] = 0; nActive--; } };
  for (let iter = 0; iter < 4 * o.maxLines && segs.length < o.maxLines && nActive >= minVotes; iter++) {
    const act = [];
    for (let i = 0; i < np; i++) if (active[i]) act.push(i);
    let best = null;
    for (let h = 0; h < H; h++) {
      const i = act[Math.floor(rand() * act.length)];
      const ci = P.ci[i], i0 = ci % n, j0 = (ci / n) | 0;
      let j = -1;
      for (let tries = 0; tries < 16 && j < 0; tries++) {
        const ii = i0 + Math.round((rand() * 2 - 1) * R), jj = j0 + Math.round((rand() * 2 - 1) * R);
        if (ii < 0 || jj < 0 || ii >= n || jj >= n) continue;
        const q = grid[jj * n + ii];
        if (q < 0 || q === i || !active[q] || P.nx[i] * P.nx[q] + P.ny[i] * P.ny[q] < 0.95) continue;
        if (Math.hypot(P.xs[q] - P.xs[i], P.ys[q] - P.ys[i]) < 0.3) continue;
        j = q;
      }
      if (j < 0) continue;
      let dx = P.xs[j] - P.xs[i], dy = P.ys[j] - P.ys[i];
      const l = Math.hypot(dx, dy); dx /= l; dy /= l;
      let c = -dy * P.nx[i] + dx * P.ny[i];
      if (c < 0) { dx = -dx; dy = -dy; c = -c; }
      if (c < cosA) continue;
      let score = 0;
      for (let db = -1; db <= 1; db++) {
        for (const k of bins[(binOf[i] + db + NB) % NB]) {
          if (!active[k]) continue;
          if (Math.abs(-(P.xs[k] - P.xs[i]) * dy + (P.ys[k] - P.ys[i]) * dx) > band) continue;
          if (-dy * P.nx[k] + dx * P.ny[k] < cosA) continue;
          score += 1;
        }
      }
      if (!best || score > best.score) best = { score, L: { cx: P.xs[i], cy: P.ys[i], dx, dy } };
    }
    if (!best || best.score < minVotes) break;
    const fit = segmentAlong(P, best.L, active, { maxGap: o.maxGap, band });
    if (!fit) { erase(select(P, best.L, cell, -Infinity, Infinity, active)); continue; }
    if (fit.tb - fit.ta >= o.minLen && fit.L.rms <= o.maxRms) {
      segs.push(toSeg(fit));
      erase(select(P, fit.L, 2 * cell, fit.ta - 0.1, fit.tb + 0.1, active));
    } else erase([...fit.support, ...select(P, fit.L, cell, fit.ta - 0.1, fit.tb + 0.1, active)]);
  }
  return segs.map(({ idx, ...s }) => s);
}

// Paint stripes only: keep an edge if, on its light side, an opposite edge (light -> dark)
// runs parallel to it between minW and maxW away, overlapping at least half of the shorter
// one: the two sides of a painted line, a dash, a crosswalk bar. Drops shadow edges, kerbs,
// car outlines and patches.
export function paintStripes(segs, { minW = 0.04, maxW = 0.6, angTol = 4 } = {}) {
  const cosT = Math.cos((angTol * Math.PI) / 180);
  const partner = (s, o) => {
    if (s.n[0] * o.n[0] + s.n[1] * o.n[1] > -cosT) return false;
    const ux = (s.b[0] - s.a[0]) / s.len, uy = (s.b[1] - s.a[1]) / s.len;
    const mid = [(o.a[0] + o.b[0]) / 2, (o.a[1] + o.b[1]) / 2];
    const w = (mid[0] - (s.a[0] + s.b[0]) / 2) * s.n[0] + (mid[1] - (s.a[1] + s.b[1]) / 2) * s.n[1];
    if (w < minW || w > maxW) return false;
    const t = (q) => (q[0] - s.a[0]) * ux + (q[1] - s.a[1]) * uy;
    const lo = Math.max(0, Math.min(t(o.a), t(o.b))), hi = Math.min(s.len, Math.max(t(o.a), t(o.b)));
    return hi - lo >= 0.5 * Math.min(s.len, o.len);
  };
  return segs.filter((s) => segs.some((o) => o !== s && partner(s, o)));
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
  const gz = groundOf(cam, groundZ).z;
  const toPx = (x, y) => {
    const dx = x - C[0], dy = y - C[1], dz = gz(x, y) - C[2];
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

// An upright edge (a pole, a wall corner, the side of a car) lands on the ground as a ray pointing
// straight away from the spot under the camera. Cameras standing at one place (a surround rig in
// one frame) see it on the same ray, and from a little further (the next frame) on a ray that is
// only slightly turned, so it would be paired like paint although it is not on the road.
// True when every copy in the group is such a ray of its own camera, unless they prove to be one
// line on the ground: a copy that also points at another camera standing at least `base` away
// (a line the vehicle drives along does; an upright edge does so only when dead ahead).
export function uprightGroup(group, centres, { deg = 2.5, base = 1 } = {}) {
  const sin = Math.sin((deg * Math.PI) / 180), M = [...group];
  const aims = (s, C) => { // does the line of s pass through the spot under C?
    const dx = s.b[0] - s.a[0], dy = s.b[1] - s.a[1], mx = (s.a[0] + s.b[0]) / 2 - C[0], my = (s.a[1] + s.b[1]) / 2 - C[1];
    return Math.abs(mx * dy - my * dx) <= sin * Math.hypot(dx, dy) * Math.hypot(mx, my);
  };
  for (const [c, s] of M) if (!centres[c] || !aims(s, centres[c])) return false;
  for (const [c, s] of M) for (const [d] of M) {
    const A = centres[c], B = centres[d];
    if (d !== c && Math.hypot(A[0] - B[0], A[1] - B[1]) >= base && aims(s, B)) return false;
  }
  return true;
}

// segsPerCam: array (per camera index) of segments {a, b, len}. Returns groups: Map camIdx -> seg.
// centres (optional): per camera index its position [x, y, …]; groups that are an upright edge
// rather than paint (uprightGroup) are then left out. The groups come most useful first (rankGroups),
// at most maxGroups of them.
// Do s and o lie on the same edge of the paint? A stripe has two edges, and next to it there may
// be another stripe (a double line, a stop line before a crosswalk): an edge of the same polarity a
// stripe further would pair just as well. So the brightness across the line (mean along the part
// both see, from -H to H across) is compared between the two rasters: shifted by the offset
// between the two edges it must match about as well as at its best shift. False only when
// another shift clearly matches better; too little to compare counts as fine.
export function sameEdge(s, o, rs, ro, { reach = 0.4, minNcc = 0.5, gain = 0.15 } = {}) {
  if (!rs || !ro) return true;
  const dx = s.b[0] - s.a[0], dy = s.b[1] - s.a[1], L = Math.hypot(dx, dy), ux = dx / L, uy = dy / L;
  const t = (p) => (p[0] - s.a[0]) * ux + (p[1] - s.a[1]) * uy, off = (p) => -(p[0] - s.a[0]) * uy + (p[1] - s.a[1]) * ux;
  const ta = t(o.a), tb = t(o.b), lo = Math.max(0, Math.min(ta, tb)), hi = Math.min(L, Math.max(ta, tb));
  if (hi - lo < 0.3) return true;
  const f = ((lo + hi) / 2 - ta) / (tb - ta || 1), e = off(o.a) + (off(o.b) - off(o.a)) * f; // o's offset from s
  const step = Math.max(rs.cell, ro.cell), nS = Math.round(reach / step), H = nS + Math.ceil(0.5 / step), n = 2 * H + 1;
  const K = Math.max(4, Math.min(24, Math.round((hi - lo) / (2 * step))));
  const at = (r, x, y) => {
    const i = Math.floor((x - r.x0) / r.cell), j = Math.floor((y - r.y0) / r.cell);
    return i < 0 || j < 0 || i >= r.n || j >= r.n ? NaN : r.val[j * r.n + i];
  };
  const prof = (r) => {
    const out = new Float64Array(n);
    for (let q = 0; q < n; q++) {
      let sum = 0, c = 0;
      for (let k = 0; k < K; k++) {
        const tt = lo + ((k + 0.5) / K) * (hi - lo), u = (q - H) * step;
        const v = at(r, s.a[0] + ux * tt - uy * u, s.a[1] + uy * tt + ux * u);
        if (v === v) { sum += v; c++; }
      }
      out[q] = c >= K / 2 ? sum / c : NaN;
    }
    return out;
  };
  const ps = prof(rs), po = prof(ro);
  const ncc = (d) => { // ps[q] against po[q + d]
    let m = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (let q = 0; q < n; q++) {
      const a = ps[q], b = po[q + d];
      if (a !== a || b !== b) continue;
      m++; sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b;
    }
    if (m < Math.max(8, 0.6 * n)) return NaN;
    const va = saa - sa * sa / m, vb = sbb - sb * sb / m;
    return va < 1e-6 || vb < 1e-6 ? NaN : (sab - sa * sb / m) / Math.sqrt(va * vb);
  };
  const de = Math.round(e / step);
  let here = -Infinity;
  for (const d of [de - 1, de, de + 1]) { const v = ncc(d); if (v > here) here = v; }
  if (here === -Infinity) return true;
  let best = -Infinity, bd = de;
  for (let d = -nS; d <= nS; d++) { const v = ncc(d); if (v > best) { best = v; bd = d; } }
  return !(best >= minNcc && best - here > gain && Math.abs(bd - de) * step > Math.max(0.06, 2 * step));
}

export function matchSegments(segsPerCam, { angTol = 4, distTol = 0.4, gapTol = 1.0, ratio = 0.6, centres = null, camOf = null, maxGroups = Infinity, rasters = null } = {}) {
  const all = [];
  segsPerCam.forEach((segs, c) => segs.forEach((s) => all.push({ ...s, cam: c, used: false })));
  for (let c = 0; c < segsPerCam.length; c++) { const mine = all.filter((s) => s.cam === c); if (mine.length && mine[0].n) for (const s of paintStripes(mine)) s.painted = true; }
  all.sort((p, q) => q.len - p.len);
  // Spatial index: per camera a ground grid of the segments' bounding boxes. A segment that can
  // pair with s (angle, distance and gap within tolerance) has its box within `pad` of s's box:
  // its point nearest to s is at most distTol aside and gapTol along, plus what half its length
  // can swing at angTol.
  let maxLen = 0;
  for (const s of all) maxLen = Math.max(maxLen, Math.hypot(s.b[0] - s.a[0], s.b[1] - s.a[1]));
  const pad = distTol + gapTol + (maxLen / 2) * Math.tan((angTol * Math.PI) / 180) + 1e-6, G = Math.max(1, pad);
  const cellsOf = (s, m, f) => {
    const x0 = Math.floor((Math.min(s.a[0], s.b[0]) - m) / G), x1 = Math.floor((Math.max(s.a[0], s.b[0]) + m) / G);
    const y0 = Math.floor((Math.min(s.a[1], s.b[1]) - m) / G), y1 = Math.floor((Math.max(s.a[1], s.b[1]) + m) / G);
    for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) f(x * 73856093 ^ y * 19349663);
  };
  const grids = segsPerCam.map(() => new Map());
  all.forEach((s, i) => { s.idx = i; cellsOf(s, 0, (k) => { const g = grids[s.cam]; let l = g.get(k); if (!l) g.set(k, (l = [])); l.push(s); }); });
  const seen = new Uint32Array(all.length);
  let stamp = 0;
  const near = (s, c) => { // unused segments of camera c that may pair with s, in the order of `all`
    const out = [], g = grids[c];
    stamp++;
    cellsOf(s, pad, (k) => { for (const o of g.get(k) || []) if (!o.used && seen[o.idx] !== stamp) { seen[o.idx] = stamp; out.push(o); } });
    return out.sort((p, q) => p.idx - q.idx);
  };
  const groups = [];
  for (const s of all) {
    if (s.used) continue;
    const g = new Map([[s.cam, s]]);
    for (let c = 0; c < segsPerCam.length; c++) {
      if (c === s.cam || !grids[c].size) continue;
      const ok = (r) => r.angle <= angTol && r.dist <= distTol && r.gap <= gapTol && r.samePol;
      const cands = near(s, c)
        .map((o) => ({ o, r: relation(s, o) }))
        // must agree with the seed and with every camera already in the group, on the same edge of the paint
        .filter(({ o, r }) => ok(r) && [...g.values()].every((m) => m === s || ok(relation(m, o)))
          && (!rasters || [...g.values()].every((m) => sameEdge(m, o, rasters[m.cam], rasters[c], { reach: distTol }))))
        .map((x) => ({ ...x, score: x.r.dist / distTol + x.r.angle / angTol }))
        .sort((p, q) => p.score - q.score);
      if (!cands.length) continue;
      // ambiguous (e.g. parallel stripes close together): skip this camera
      if (cands.length > 1 && cands[0].score > ratio * cands[1].score && cands[1].r.dist > 0.05) continue;
      g.set(c, cands[0].o);
    }
    if (g.size >= 2) { for (const o of g.values()) o.used = true; groups.push(g); }
  }
  return rankGroups(centres ? groups.filter((g) => !uprightGroup(g, centres)) : groups, camOf).slice(0, maxGroups);
}

// Most useful groups first, picked one at a time, each time the one that adds most. A group counts
// for every pair of different cameras it links (that ties the cameras to each other; camOf: camera
// of each index, so frames of one camera are told apart from other cameras) and a little for
// linking one camera to itself in another frame. Each link counts less the more lines of about
// that direction the pair already has, and the group counts less the more lines of that direction
// were taken around it (3 m cells): every overlap gets lines in every direction it has, spread
// over its area. Edges of painted stripes (`painted`) and long lines count more than lone
// edges (shadows, kerbs, patches) and short ones.
export function rankGroups(groups, camOf = null, { cellM = 3 } = {}) {
  const cam = (c) => (camOf ? camOf[c] : c);
  const items = groups.map((g) => {
    const M = [...g], s0 = M[0][1];
    const cams = [...new Set(M.map(([c]) => cam(c)))].sort((a, b) => a - b), links = [];
    const ang = Math.atan2(s0.b[1] - s0.a[1], s0.b[0] - s0.a[0]), dir = Math.floor((((ang / Math.PI) % 1) + 1) % 1 * 4);
    for (let i = 0; i < cams.length; i++) for (let j = i + 1; j < cams.length; j++) links.push([`${cams[i]}|${cams[j]}|${dir}`, 1]);
    for (const c of cams) if (M.filter(([d]) => cam(d) === c).length > 1) links.push([`${c}|${c}|${dir}`, 0.25]);
    const painted = M.filter(([, s]) => s.painted).length / M.length;
    const len = M.reduce((t, [, s]) => t + Math.hypot(s.b[0] - s.a[0], s.b[1] - s.a[1]), 0) / M.length;
    return { g, links, q: (0.4 + 0.6 * painted) * (0.4 + 0.6 * Math.min(1, len / 3)),
      cell: `${Math.floor((s0.a[0] + s0.b[0]) / 2 / cellM)},${Math.floor((s0.a[1] + s0.b[1]) / 2 / cellM)},${dir}`, taken: false };
  });
  const nLink = new Map(), nCell = new Map(), out = [];
  for (;;) {
    let best = null, bv = -1;
    for (const it of items) {
      if (it.taken) continue;
      let v = 0;
      for (const [k, w] of it.links) v += w / (1 + (nLink.get(k) || 0));
      v *= it.q / (1 + (nCell.get(it.cell) || 0));
      if (v > bv) { bv = v; best = it; } // ties: the earlier (longer) group
    }
    if (!best) break;
    best.taken = true; out.push(best.g);
    for (const [k] of best.links) nLink.set(k, (nLink.get(k) || 0) + 1);
    nCell.set(best.cell, (nCell.get(best.cell) || 0) + 1);
  }
  return out;
}
