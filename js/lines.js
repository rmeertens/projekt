// Ground-line detection: per-camera bird's-eye rasters, paint (ridge) extraction,
// straight-segment detection, cross-camera matching and snapping of rough lines.
import { projectCam } from './camera.js';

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

// Bright, narrow features (paint): brighter than the ground 0.2-0.3 m away on BOTH sides,
// in at least one of four directions. Wide bright areas (crosswalk blocks, the white
// squares of a checkerboard) and edges between bright and dark areas do not qualify.
export function ridgePoints(r, { width = 0.2, minThr = 0.05, k = 5 } = {}) {
  const { n, val, cell, x0, y0 } = r;
  const d1 = Math.max(2, Math.round(width / cell)), d2 = Math.max(d1 + 1, Math.round(1.5 * width / cell));
  const e1 = Math.max(1, Math.round(d1 / Math.SQRT2)), e2 = Math.max(e1 + 1, Math.round(d2 / Math.SQRT2));
  const dirs = [[d1, 0, d2, 0], [0, d1, 0, d2], [e1, e1, e2, e2], [e1, -e1, e2, -e2]];
  const at = (i, j) => (i < 0 || j < 0 || i >= n || j >= n ? NaN : val[j * n + i]);
  const ridge = new Float32Array(n * n).fill(NaN);
  const sample = [];
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const v = val[j * n + i];
      if (v !== v) continue;
      let best = -Infinity;
      for (const [a1, b1, a2, b2] of dirs) {
        const s = Math.max(at(i + a1, j + b1), at(i + a2, j + b2), at(i - a1, j - b1), at(i - a2, j - b2));
        if (s === s && v - s > best) best = v - s;
      }
      if (best === -Infinity) continue; // too close to the edge of the visible area
      ridge[j * n + i] = best;
      if (((i + j) & 3) === 0) sample.push(best);
    }
  }
  if (!sample.length) return { xs: new Float32Array(0), ys: new Float32Array(0), ws: new Float32Array(0), thr: 0 };
  sample.sort((a, b) => a - b);
  const med = sample[sample.length >> 1];
  const dev = sample.map((v) => Math.abs(v - med)).sort((a, b) => a - b);
  const mad = 1.4826 * dev[dev.length >> 1];
  const thr = Math.max(minThr, med + k * mad);
  const xs = [], ys = [], ws = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const rd = ridge[j * n + i];
    if (rd > thr) { xs.push(x0 + (i + 0.5) * cell); ys.push(y0 + (j + 0.5) * cell); ws.push(rd); }
  }
  return { xs: Float32Array.from(xs), ys: Float32Array.from(ys), ws: Float32Array.from(ws), thr, cell, raster: r };
}

function sampleRaster(r, x, y) {
  const i = Math.floor((x - r.x0) / r.cell), j = Math.floor((y - r.y0) / r.cell);
  if (i < 0 || j < 0 || i >= r.n || j >= r.n) return NaN;
  return r.val[j * r.n + i];
}

// Paint line, not the edge of a large bright area: brighter than BOTH sides.
function isPaintLine(P, a, b) {
  const r = P.raster;
  if (!r) return true;
  const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
  const nx = -dy / L, ny = dx / L;
  let ok = 0, tot = 0;
  for (const t of [0.1, 0.3, 0.5, 0.7, 0.9]) {
    const cx = a[0] + dx * t, cy = a[1] + dy * t;
    const c = Math.max(sampleRaster(r, cx, cy), sampleRaster(r, cx + nx * r.cell, cy + ny * r.cell), sampleRaster(r, cx - nx * r.cell, cy - ny * r.cell));
    const side = (sg) => (sampleRaster(r, cx + sg * nx * 0.3, cy + sg * ny * 0.3) + sampleRaster(r, cx + sg * nx * 0.45, cy + sg * ny * 0.45)) / 2;
    const s1 = side(1), s2 = side(-1);
    if (c !== c || s1 !== s1 || s2 !== s2) continue;
    tot++;
    if (c - s1 > 0.6 * P.thr && c - s2 > 0.6 * P.thr) ok++;
  }
  return tot >= 3 && ok >= Math.ceil(0.6 * tot);
}

// ---------------------------------------------------------------- line fitting
// weighted PCA on the given point indices -> {cx, cy, dx, dy, rms}
function fitLine(P, idx) {
  let sw = 0, mx = 0, my = 0;
  for (const i of idx) { const w = P.ws[i]; sw += w; mx += w * P.xs[i]; my += w * P.ys[i]; }
  if (sw <= 0) return null;
  mx /= sw; my /= sw;
  let sxx = 0, syy = 0, sxy = 0;
  for (const i of idx) {
    const w = P.ws[i], dx = P.xs[i] - mx, dy = P.ys[i] - my;
    sxx += w * dx * dx; syy += w * dy * dy; sxy += w * dx * dy;
  }
  const ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const dx = Math.cos(ang), dy = Math.sin(ang);
  let e = 0;
  for (const i of idx) { const d = -(P.xs[i] - mx) * dy + (P.ys[i] - my) * dx; e += P.ws[i] * d * d; }
  return { cx: mx, cy: my, dx, dy, rms: Math.sqrt(e / sw) };
}

function select(P, L, band, tmin = -Infinity, tmax = Infinity, active = null) {
  const out = [];
  for (let i = 0; i < P.xs.length; i++) {
    if (active && !active[i]) continue;
    const rx = P.xs[i] - L.cx, ry = P.ys[i] - L.cy;
    const t = rx * L.dx + ry * L.dy;
    if (t < tmin || t > tmax) continue;
    if (Math.abs(-rx * L.dy + ry * L.dx) <= band) out.push(i);
  }
  return out;
}

function extent(P, L, idx) {
  let a = Infinity, b = -Infinity;
  for (const i of idx) { const t = (P.xs[i] - L.cx) * L.dx + (P.ys[i] - L.cy) * L.dy; if (t < a) a = t; if (t > b) b = t; }
  return [a, b];
}

// Sequential Hough transform with least-squares refinement.
export function detectSegments(P, { minLen = 1.0, maxGap = 0.3, maxLines = 40, maxWidth = 0.2 } = {}) {
  const np = P.xs.length, cell = P.cell || 0.05;
  if (np < 10) return [];
  const K = 360;
  const cs = new Float32Array(K), sn = new Float32Array(K);
  for (let k = 0; k < K; k++) { cs[k] = Math.cos((k * Math.PI) / K); sn[k] = Math.sin((k * Math.PI) / K); }
  let cx = 0, cy = 0;
  for (let i = 0; i < np; i++) { cx += P.xs[i]; cy += P.ys[i]; }
  cx /= np; cy /= np;
  let rmax = 0;
  for (let i = 0; i < np; i++) rmax = Math.max(rmax, Math.hypot(P.xs[i] - cx, P.ys[i] - cy));
  const nr = Math.ceil((2 * rmax) / cell) + 2;
  const acc = new Int32Array(K * nr);
  const active = new Uint8Array(np).fill(1);
  const vote = (i, s) => {
    const x = P.xs[i] - cx, y = P.ys[i] - cy;
    for (let k = 0; k < K; k++) acc[k * nr + Math.round((x * cs[k] + y * sn[k] + rmax) / cell)] += s;
  };
  for (let i = 0; i < np; i++) vote(i, 1);
  const erase = (idx) => { for (const i of idx) if (active[i]) { active[i] = 0; vote(i, -1); } };
  const minVotes = Math.max(8, Math.round((0.7 * minLen) / cell));
  const segs = [];
  for (let iter = 0; iter < 400 && segs.length < maxLines; iter++) {
    let best = 0, bi = -1;
    for (let i = 0; i < acc.length; i++) if (acc[i] > best) { best = acc[i]; bi = i; }
    if (best < minVotes) break;
    const k = Math.floor(bi / nr), rho = (bi % nr) * cell - rmax;
    // Hough line in absolute coordinates
    const L0 = { cx: cx + rho * cs[k], cy: cy + rho * sn[k], dx: -sn[k], dy: cs[k] };
    const band = select(P, L0, 1.5 * cell, -Infinity, Infinity, active);
    if (!band.length) { acc[bi] = 0; continue; }
    // longest run along the line with gaps <= maxGap
    const ts = band.map((i) => [(P.xs[i] - L0.cx) * L0.dx + (P.ys[i] - L0.cy) * L0.dy, i]).sort((a, b) => a[0] - b[0]);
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
      // refit on the points close to the refined line within the run
      const [ta, tb] = extent(P, L, runIdx);
      support = select(P, L, 2 * cell, ta - maxGap, tb + maxGap, active);
      L = fitLine(P, support) || L;
    }
    const [ta, tb] = L ? extent(P, L, support) : [0, 0];
    const sa = L && [L.cx + ta * L.dx, L.cy + ta * L.dy], sb = L && [L.cx + tb * L.dx, L.cy + tb * L.dy];
    if (L && tb - ta >= minLen && L.rms <= maxWidth / 2 && isPaintLine(P, sa, sb)) {
      segs.push({ a: sa, b: sb, len: tb - ta, rms: L.rms, n: support.length });
      erase(select(P, L, Math.max(0.2, 2 * cell), ta - 0.1, tb + 0.1, active));
    } else if (L) {
      erase([...runIdx, ...select(P, L, 2 * cell, ta - 0.1, tb + 0.1, active)]);
    } else {
      erase(runIdx);
    }
  }
  return segs;
}

// Refine a rough ground segment [A, B] against the paint points nearby.
export function snapSegment(P, A, B, { corridor = 0.5, minCover = 0.4 } = {}) {
  const len = Math.hypot(B[0] - A[0], B[1] - A[1]);
  if (len < 0.05 || !P.xs.length) return null;
  const seed = { cx: A[0], cy: A[1], dx: (B[0] - A[0]) / len, dy: (B[1] - A[1]) / len };
  // t range always relative to the seed, so the snapped segment keeps the drawn extent
  const inRange = (i) => {
    const t = (P.xs[i] - seed.cx) * seed.dx + (P.ys[i] - seed.cy) * seed.dy;
    return t >= -0.2 && t <= len + 0.2;
  };
  const near = select(P, seed, corridor).filter(inRange);
  if (near.length < 6) return null;
  // strongest straight line in the corridor (small Hough search around the drawn
  // direction), so other paint nearby (a checkerboard, a parallel line) does not pull it
  const mx = (A[0] + B[0]) / 2, my = (A[1] + B[1]) / 2, bin = 0.04, nb = Math.ceil((2 * corridor + 0.5) / bin);
  const maxAng = Math.min(10, Math.max(3, (Math.atan2(corridor, len / 2) * 180) / Math.PI + 1));
  let best = null;
  for (let ang = -maxAng; ang <= maxAng + 1e-9; ang += 0.5) {
    const r = (ang * Math.PI) / 180, c = Math.cos(r), sn = Math.sin(r);
    const dx = seed.dx * c - seed.dy * sn, dy = seed.dx * sn + seed.dy * c;
    const h = new Float64Array(nb);
    for (const i of near) {
      const off = -(P.xs[i] - mx) * dy + (P.ys[i] - my) * dx;
      const k = Math.floor((off + corridor + 0.25) / bin);
      if (k >= 0 && k < nb) h[k] += P.ws[i];
    }
    for (let k = 1; k < nb - 1; k++) {
      const v = h[k - 1] + h[k] + h[k + 1];
      if (!best || v > best.v) best = { v, dx, dy, off: (k + 0.5) * bin - corridor - 0.25 };
    }
  }
  let L = { cx: mx - best.off * best.dy, cy: my + best.off * best.dx, dx: best.dx, dy: best.dy };
  for (const band of [0.12, 0.08]) {
    const idx = select(P, L, band).filter(inRange);
    if (idx.length < 6) return null;
    const F = fitLine(P, idx);
    if (!F) return null;
    if (F.dx * seed.dx + F.dy * seed.dy < 0) { F.dx = -F.dx; F.dy = -F.dy; }
    L = F;
  }
  const support = select(P, L, 0.12);
  const proj = (Q) => (Q[0] - L.cx) * L.dx + (Q[1] - L.cy) * L.dy;
  let [ta, tb] = extent(P, L, support.filter((i) => {
    const t = (P.xs[i] - seed.cx) * seed.dx + (P.ys[i] - seed.cy) * seed.dy;
    return t >= -0.2 && t <= len + 0.2;
  }));
  ta = Math.max(ta, proj(A)); tb = Math.min(tb, proj(B));
  if (!(tb - ta >= Math.min(minCover, 0.5 * len))) return null;
  return [[L.cx + ta * L.dx, L.cy + ta * L.dy], [L.cx + tb * L.dx, L.cy + tb * L.dy]];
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
  return { angle, dist: perp(pm), gap };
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
      const ok = (r) => r.angle <= angTol && r.dist <= distTol && r.gap <= gapTol;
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
