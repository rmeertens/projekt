// Dense ground alignment: turn one camera until the ground it sees looks like the ground the other
// cameras see there. Works on the per-camera ground rasters (js/lines.js): each is band-passed
// (so exposure and shading drop out), the other cameras' are averaged into one reference map,
// and the camera's own cells are re-projected with a candidate pose and compared with the map
// (normalised cross-correlation). No lines or points needed, and it reaches much further than
// line pairing (degrees instead of tenths of a degree), so Auto-align uses it as its first step
// and as a check that a later step did not make a camera worse. No DOM; runs in Node.
import { nudgedPose, poseInFrame, rayToGround } from './camera.js';

// box blur of val (NaN = unknown) normalised by the known cells; twice ≈ a triangle filter
function boxBlur(val, n, rad) {
  let v = new Float32Array(n * n), w = new Float32Array(n * n);
  for (let i = 0; i < n * n; i++) if (val[i] === val[i]) { v[i] = val[i]; w[i] = 1; }
  const tv = new Float32Array(n * n), tw = new Float32Array(n * n);
  for (let pass = 0; pass < 2; pass++) {
    for (let j = 0; j < n; j++) { // rows
      let sv = 0, sw = 0; const o = j * n;
      for (let i = -rad; i < n; i++) {
        const a = i + rad, b = i - rad - 1;
        if (a < n) { sv += v[o + a]; sw += w[o + a]; }
        if (b >= 0) { sv -= v[o + b]; sw -= w[o + b]; }
        if (i >= 0) { tv[o + i] = sv; tw[o + i] = sw; }
      }
    }
    const k = 1 / ((2 * rad + 1) * (2 * rad + 1));
    for (let i = 0; i < n; i++) { // columns
      let sv = 0, sw = 0;
      for (let j = -rad; j < n; j++) {
        const a = j + rad, b = j - rad - 1;
        if (a < n) { sv += tv[a * n + i]; sw += tw[a * n + i]; }
        if (b >= 0) { sv -= tv[b * n + i]; sw -= tw[b * n + i]; }
        if (j >= 0) { v[j * n + i] = sv * k; w[j * n + i] = sw * k; }
      }
    }
  }
  return { v, w };
}

// raster -> coarser raster (factor ds; a cell is known when at least half of it is)
function shrink(r, ds) {
  if (ds <= 1) return r;
  const n = Math.floor(r.n / ds), val = new Float32Array(n * n).fill(NaN);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    let s = 0, c = 0;
    for (let b = 0; b < ds; b++) for (let a = 0; a < ds; a++) { const x = r.val[(j * ds + b) * r.n + i * ds + a]; if (x === x) { s += x; c++; } }
    if (c * 2 >= ds * ds) val[j * n + i] = s / c;
  }
  return { x0: r.x0, y0: r.y0, n, cell: r.cell * ds, val };
}

// band-pass: blur(rad) - blur(3 rad); NaN where the surroundings are mostly unknown
function bandPass(r, rad) {
  const a = boxBlur(r.val, r.n, rad), b = boxBlur(r.val, r.n, rad * 3 + 1);
  const val = new Float32Array(r.n * r.n).fill(NaN);
  for (let i = 0; i < val.length; i++) if (r.val[i] === r.val[i] && a.w[i] > 0.7 && b.w[i] > 0.3) val[i] = a.v[i] / a.w[i] - b.v[i] / b.w[i];
  return { ...r, val };
}
// a raster's band-passed, shrunk copy, kept with the raster: every camera is the reference of every
// other one, so the same copies are asked for again and again
const bandCache = new WeakMap();
function bandOf(r, cellM, rad) {
  let m = bandCache.get(r);
  if (!m) bandCache.set(r, (m = new Map()));
  const k = `${cellM}|${rad}`;
  if (!m.has(k)) m.set(k, bandPass(shrink(r, Math.max(1, Math.round(cellM / r.cell))), rad));
  return m.get(k);
}

function bilin(r, x, y) {
  const fx = (x - r.x0) / r.cell - 0.5, fy = (y - r.y0) / r.cell - 0.5;
  const i = Math.floor(fx), j = Math.floor(fy);
  if (i < 0 || j < 0 || i >= r.n - 1 || j >= r.n - 1) return NaN;
  const o = j * r.n + i, a = fx - i, b = fy - j;
  return (r.val[o] * (1 - a) + r.val[o + 1] * a) * (1 - b) + (r.val[o + r.n] * (1 - a) + r.val[o + r.n + 1] * a) * b;
}

// is (x, y) inside one of the polygons [[x, y], …] (even-odd)
const inPolys = (polys, x, y) => {
    for (const p of polys) {
      let inside = false;
      for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
        if ((p[i][1] > y) !== (p[j][1] > y) && x < ((p[j][0] - p[i][0]) * (y - p[i][1])) / (p[j][1] - p[i][1]) + p[i][0]) inside = !inside;
      }
      if (inside) return true;
    }
    return false;
};
// polys: [{ pts: [[x, y], …], cut }]: inside an outline and in none of the cut-outs
export function polyMask(polys) {
  const add = polys.filter((p) => !p.cut).map((p) => p.pts), cut = polys.filter((p) => p.cut).map((p) => p.pts);
  return (x, y) => inPolys(add, x, y) && !inPolys(cut, x, y);
}

const ROT = ['yaw', 'pitch', 'roll'];

/**
 * target: { cam (baseR, baseC, nudge), slots: [{ raster, R, C, F, ground }] }: the camera to move, one
 *         slot per frame: its ground raster, the pose (R, C) the raster was made with, the frame
 *         pose F (or null) and the frame's ground ({ z(x, y), mode, plane }, see groundFor)
 * refs:   [raster]: ground rasters of the other cameras (all frames), in the same world
 * free:   { yaw, pitch, roll, x, y, z }: which nudges may change
 * mask:   (x, y) => bool, or null: only the ground where it is true is compared (the road, not cars)
 * span:   how far (deg) the rotation may be searched from the start
 * returns null without enough overlap, else { nudge, before, after, samples, score(nudge) }
 * (before / after: correlation −1…1 of the camera's ground with the others', fine scale)
 */
export function directAlign({ target, refs, free = { yaw: true, pitch: true, roll: true }, span = 3, cellM = 0.1, maxSamples = 4000, minSamples = 150, search = true, mask = null }) {
  const cam = target.cam;
  const levels = [3, 1].map((rad) => {
    // reference map: mean of the other cameras' band-passed ground
    const bands = refs.map((r) => bandOf(r, cellM, rad));
    if (!bands.length) return null;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const b of bands) { x0 = Math.min(x0, b.x0); y0 = Math.min(y0, b.y0); x1 = Math.max(x1, b.x0 + b.n * b.cell); y1 = Math.max(y1, b.y0 + b.n * b.cell); }
    const cell = bands[0].cell, n = Math.ceil(Math.max(x1 - x0, y1 - y0) / cell);
    const sum = new Float32Array(n * n), cnt = new Float32Array(n * n);
    for (const b of bands) {
      const i0 = Math.max(0, Math.floor((b.x0 - x0) / cell)), i1 = Math.min(n, Math.ceil((b.x0 + b.n * b.cell - x0) / cell));
      const j0 = Math.max(0, Math.floor((b.y0 - y0) / cell)), j1 = Math.min(n, Math.ceil((b.y0 + b.n * b.cell - y0) / cell));
      for (let j = j0; j < j1; j++) for (let i = i0; i < i1; i++) {
        const v = bilin(b, x0 + (i + 0.5) * cell, y0 + (j + 0.5) * cell);
        if (v === v) { sum[j * n + i] += v; cnt[j * n + i]++; }
      }
    }
    const val = new Float32Array(n * n).fill(NaN);
    for (let i = 0; i < val.length; i++) if (cnt[i] && (!mask || mask(x0 + (i % n + 0.5) * cell, y0 + (Math.floor(i / n) + 0.5) * cell))) val[i] = sum[i] / cnt[i];
    const ref = { x0, y0, n, cell, val };
    // where a reference is at most `reach` away (the camera's cells there can come into overlap)
    const reach = Math.ceil((mask ? 0.5 : 1.5) / cell), near = boxBlur(val, n, reach).w;
    // the camera's own cells as rays with their band-passed brightness
    const cand = [];
    target.slots.forEach((s, si) => {
      const b = bandOf(s.raster, cellM, rad);
      for (let j = 0; j < b.n; j++) for (let i = 0; i < b.n; i++) {
        const v = b.val[j * b.n + i];
        if (v !== v) continue;
        const x = b.x0 + (i + 0.5) * b.cell, y = b.y0 + (j + 0.5) * b.cell;
        const ri = Math.floor((x - x0) / cell), rj = Math.floor((y - y0) / cell);
        if (ri < 0 || rj < 0 || ri >= n || rj >= n || !(near[rj * n + ri] > 0)) continue;
        cand.push(si, x, y, v);
      }
    });
    const total = cand.length / 4, step = Math.max(1, Math.ceil(total / maxSamples));
    const S = [];
    for (let q = 0; q < total; q += step) {
      const s = target.slots[cand[q * 4]], x = cand[q * 4 + 1], y = cand[q * 4 + 2];
      const d = [x - s.C[0], y - s.C[1], s.ground.z(x, y) - s.C[2]], R = s.R;
      S.push({ s, ray: [R[0] * d[0] + R[3] * d[1] + R[6] * d[2], R[1] * d[0] + R[4] * d[1] + R[7] * d[2], R[2] * d[0] + R[5] * d[1] + R[8] * d[2]], v: cand[q * 4 + 3] });
    }
    return { ref, S };
  });
  if (levels.some((l) => !l)) return null;

  const start = { ...cam.nudge };
  const scoreAt = (lv, n) => {
    const { ref, S } = levels[lv];
    const rig = nudgedPose(cam.baseR, cam.baseC, n), poses = new Map();
    let num = 0, sa = 0, sb = 0, cnt = 0;
    for (const { s, ray, v } of S) {
      let p = poses.get(s);
      if (!p) poses.set(s, (p = poseInFrame(rig.R, rig.C, s.F)));
      const R = p.R, C = p.C;
      const d = [R[0] * ray[0] + R[1] * ray[1] + R[2] * ray[2], R[3] * ray[0] + R[4] * ray[1] + R[5] * ray[2], R[6] * ray[0] + R[7] * ray[1] + R[8] * ray[2]];
      let x, y;
      if (s.ground.mode === 0) { // a plane: n · X = d
        const pl = s.ground.plane, den = pl[0] * d[0] + pl[1] * d[1] + pl[2] * d[2];
        const t = (pl[3] - pl[0] * C[0] - pl[1] * C[1] - pl[2] * C[2]) / den;
        if (!(t > 0) || !isFinite(t)) continue;
        x = C[0] + t * d[0]; y = C[1] + t * d[1];
      } else {
        const P = rayToGround(C, d, s.ground.z);
        if (!P) continue;
        x = P[0]; y = P[1];
      }
      const r = bilin(ref, x, y);
      if (r !== r) continue;
      num += v * r; sa += v * v; sb += r * r; cnt++;
    }
    return { cnt, ncc: cnt && sa > 0 && sb > 0 ? num / Math.sqrt(sa * sb) : 0 };
  };
  const n0 = levels.map((l, lv) => scoreAt(lv, start).cnt);
  if (n0[0] < minSamples) return null;
  // a pose that pushes the camera out of the overlap scores less
  const score = (lv, n) => { const r = scoreAt(lv, n); return r.cnt < minSamples ? -1 : r.ncc * Math.sqrt(Math.min(1, r.cnt / n0[lv])); };
  const fine = levels.length - 1;
  const before = score(fine, start);
  const out = { nudge: start, before, after: before, samples: n0[fine], score: (n) => score(fine, n) };
  if (!search) return out;

  const rot = ROT.filter((k) => free[k]), lin = ['x', 'y', 'z'].filter((k) => free[k]);
  if (!rot.length && !lin.length) return out;
  // staying put wins a tie: a far-off pose has to be clearly better
  const pen = (n) => 0.02 * Math.max(...ROT.map((k) => Math.abs(n[k] - start[k]))) / span;
  let best = { ...start }, bs = score(0, best);
  // coarse scale: every rotation within the span on a grid
  const g = 1, m = Math.round(span / g), idx = rot.map(() => -m);
  for (let more = rot.length > 0; more;) {
    const n = { ...start };
    rot.forEach((k, i) => { n[k] = start[k] + idx[i] * g; });
    const s = score(0, n) - pen(n);
    if (s > bs) { bs = s; best = n; }
    let i = 0;
    for (; i < idx.length; i++) { if (++idx[i] <= m) break; idx[i] = -m; }
    more = i < idx.length;
  }
  // then one parameter at a time with shrinking steps, coarse scale first
  for (let lv = 0; lv < levels.length; lv++) {
    bs = score(lv, best) - pen(best);
    for (let st = lv === 0 ? 0.5 : 0.1; st >= 0.02; st /= 2) {
      for (let moved = true, it = 0; moved && it < 20; it++) {
        moved = false;
        for (const k of [...rot, ...lin]) for (const sgn of [1, -1]) {
          const n = { ...best }, d = sgn * st * (ROT.includes(k) ? 1 : 0.2);
          n[k] += d;
          if (Math.abs(n[k] - start[k]) > (ROT.includes(k) ? span : 0.3)) continue;
          const s = score(lv, n) - pen(n);
          if (s > bs + 1e-6) { bs = s; best = n; moved = true; }
        }
      }
    }
  }
  for (const k of Object.keys(best)) best[k] = Math.round(best[k] * 1e4) / 1e4;
  out.nudge = best; out.after = score(fine, best);
  return out;
}
