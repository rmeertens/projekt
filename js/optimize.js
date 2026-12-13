// Auto-calibration: adjust the nudges of unlocked cameras so that lines with the
// same label project onto the same ground line. Levenberg-Marquardt with a Huber
// loss and a weak prior that keeps weakly constrained parameters near their start.
import { nudgedPose, unprojectCam, poseInFrame, groundFor, rayToGround, pairScale } from './camera.js';

export const PARAMS = ['yaw', 'pitch', 'roll', 'x', 'y', 'z'];
const SIGMA = { yaw: 2, pitch: 2, roll: 2, x: 0.2, y: 0.2, z: 0.2, fx: 0.1, fy: 0.1, fyaw: 0.5 }; // prior scale (deg / m)
const STEP = { yaw: 1e-3, pitch: 1e-3, roll: 1e-3, x: 1e-4, y: 1e-4, z: 1e-4, fx: 1e-4, fy: 1e-4, fyaw: 1e-3 };
const FRAME_KEYS = ['fx', 'fy', 'fyaw']; // a frame's rig pose: shift (m) and heading (deg) about the world's up axis
const PRIOR_W = 0.01; // a parameter one sigma away costs as much as 1 cm of misalignment

// ray (camera frame) -> the ground z(x, y) of its frame (see groundFor in camera.js), as (x, y)
function groundPoint(ray, R, C, z) {
  const d = [R[0] * ray[0] + R[1] * ray[1] + R[2] * ray[2], R[3] * ray[0] + R[4] * ray[1] + R[5] * ray[2], R[6] * ray[0] + R[7] * ray[1] + R[8] * ray[2]];
  const P = rayToGround(C, d, z);
  return P && [P[0], P[1]];
}

// signed distance of p to the infinite line through a, b
function sdist(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1;
  return (dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / L;
}

function solve(A, b) {
  // Gaussian elimination with partial pivoting (A is small and symmetric positive definite)
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c];
    if (Math.abs(d) < 1e-18) return null;
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / d;
      if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

// a rig pose { R, t } shifted by (dx, dy) and turned by yaw (rad) about the world's up axis through pivot
export function movePose(F, pivot, dx, dy, yaw) {
  const c = Math.cos(yaw), s = Math.sin(yaw), R = F.R, d = [F.t[0] - pivot[0], F.t[1] - pivot[1]];
  return {
    R: [c * R[0] - s * R[3], c * R[1] - s * R[4], c * R[2] - s * R[5], s * R[0] + c * R[3], s * R[1] + c * R[4], s * R[2] + c * R[5], R[6], R[7], R[8]],
    t: [pivot[0] + c * d[0] - s * d[1] + dx, pivot[1] + s * d[0] + c * d[1] + dy, F.t[2]],
  };
}

/**
 * cams:  [{ cam, locked }]  (cam has baseR, baseC, nudge, intrinsics)
 * lines: [{ camera, label, a:[u,v], b:[u,v], frame?, pt? }]  (pt: a ground point, a = b)
 * free:  { yaw: true, pitch: true, ... } which nudges may change
 * frameOf: line -> rig->world pose {R, t} of the line's frame (sequences), or null
 *          (a line whose frame is unknown is skipped: return undefined)
 * heights: Map(label -> metres above the ground) from estimateHeights, or null
 * rig: { frames: [{ R, t }], indexOf: line -> frame index } to also fit where the rig is in every frame
 *      (shift in x, y and heading about its own position; the first frame with lines stays), or null.
 *      free may then be empty: the cameras keep their place on the rig and no camera needs a lock.
 * returns { …, frameMoves: Map(frame index -> { x, y, yaw }) with rig, ok, message, nudges: Map(index -> nudge), before, after, pairs, iterations, unconnected }
 */
// farD: distance (m) at which a point's residual counts half (its tolerance doubles; see
// rangeScale in camera.js), so far lines act as softer priors; 0 = every point the same
export function autoCalibrate({ cams, lines, groundZ = 0, free, huber = 0.1, maxIter = 60, frameOf = () => null, farD = 0, heights = null, rig = null }) {
  const freeKeys = PARAMS.filter((k) => free[k]);
  if (!freeKeys.length && !rig) return { ok: false, message: 'Select at least one parameter to optimise.' };
  const idxOf = new Map(cams.map((c, i) => [c.cam.name, i]));
  // observations: rays are independent of the extrinsics, so compute them once
  const obs = [];
  for (const l of lines) {
    const i = idxOf.get(l.camera);
    const F = frameOf(l);
    if (i == null || F === undefined) continue;
    const ra = unprojectCam(cams[i].cam, l.a[0], l.a[1]), rb = l.pt ? ra : unprojectCam(cams[i].cam, l.b[0], l.b[1]);
    if (ra && rb) {
      const z0 = groundFor(F, groundZ).z, h = heights?.get(l.label) || 0;
      obs.push({ cam: i, label: l.label, ra, rb, F, k: rig && F ? rig.indexOf(l) : -1, gz: h ? (x, y) => z0(x, y) + h : z0, pt: !!l.pt }); // the frame's ground (see camera.js), raised to the label's height
    }
  }
  const byLabel = new Map();
  for (const o of obs) { if (!byLabel.has(o.label)) byLabel.set(o.label, []); byLabel.get(o.label).push(o); }
  const pairs = [];
  for (const list of byLabel.values()) {
    for (let p = 0; p < list.length; p++) for (let q = p + 1; q < list.length; q++) {
      const A = list[p], B = list[q];
      if (A.cam === B.cam && A.F === B.F) continue; // the same camera in two frames is a valid pair
      if ((!freeKeys.length || (cams[A.cam].locked && cams[B.cam].locked)) && (!rig || A.k === B.k)) continue;
      pairs.push([A, B]);
    }
  }
  if (freeKeys.length && !cams.some((c) => c.locked)) return { ok: false, message: 'Lock at least one camera you trust (🔒) to act as the reference.' };
  // which unlocked cameras are connected (through lines) to a locked one?
  const adj = cams.map(() => new Set());
  for (const list of byLabel.values()) for (const A of list) for (const B of list) if (A.cam !== B.cam) adj[A.cam].add(B.cam);
  const reach = new Set(cams.map((c, i) => (c.locked ? i : -1)).filter((i) => i >= 0));
  const stack = [...reach];
  while (stack.length) { const i = stack.pop(); for (const j of adj[i]) if (!reach.has(j)) { reach.add(j); stack.push(j); } }
  const movable = freeKeys.length ? cams.map((c, i) => i).filter((i) => !cams[i].locked && reach.has(i)) : [];
  const unconnected = freeKeys.length ? cams.map((c, i) => i).filter((i) => !cams[i].locked && !reach.has(i)).map((i) => cams[i].cam.name) : [];
  // frames whose rig pose is fitted: those with a pair to another frame, except the first
  const fset = new Set();
  if (rig) for (const [A, B] of pairs) if (A.k !== B.k) { if (A.k >= 0) fset.add(A.k); if (B.k >= 0) fset.add(B.k); }
  const fmov = [...fset].sort((a, b) => a - b).slice(1);
  if (!movable.length && !fmov.length) return rig ? { ok: false, message: freeKeys.length ? 'No unlocked camera shares a line label with a locked camera, and no label is seen in two frames.' : 'No line or point label is seen in two frames.', unconnected } :
  { ok: false, message: 'No unlocked camera shares a line label with a locked camera.', unconnected };

  // parameter vector
  const slots = [];
  for (const i of movable) for (const k of freeKeys) slots.push({ i, k });
  for (const f of fmov) for (const k of FRAME_KEYS) slots.push({ f, k });
  const x0 = slots.map(({ i, k }) => (i == null ? 0 : cams[i].cam.nudge[k]));
  const fslot = new Map(fmov.map((f) => [f, slots.findIndex((s) => s.f === f)]));
  // the pose o.F after its frame's rig moved by (fx, fy, fyaw)
  const movedFrame = (o, x) => {
    const j = fslot.get(o.k);
    if (j == null) return o.F;
    const [dx, dy, yaw] = [x[j], x[j + 1], (x[j + 2] * Math.PI) / 180];
    return movePose(o.F, rig.frames[o.k].t, dx, dy, yaw);
  };
  const poseCache = new Map();
  // pose of camera i on the rig
  const rigPose = (i, x) => {
    const cam = cams[i].cam;
    if (cams[i].locked || !movable.includes(i)) {
      if (!poseCache.has(i)) poseCache.set(i, { R: cam.rigR ?? cam.R, C: cam.rigC ?? cam.C });
      return poseCache.get(i);
    }
    const n = { ...cam.nudge };
    slots.forEach((s, j) => { if (s.i === i) n[s.k] = x[j]; });
    return nudgedPose(cam.baseR, cam.baseC, n);
  };
  // raw: plain distances (m) for reporting; otherwise each divided by its range scale
  const residuals = (x, raw = false) => {
    const P = new Map(), W = new Map();
    const get = (o) => {
      if (!P.has(o.cam)) P.set(o.cam, rigPose(o.cam, x));
      if (!o.F) return P.get(o.cam);
      let m = W.get(o.F);
      if (!m) W.set(o.F, (m = new Map()));
      if (!m.has(o.cam)) { const p = P.get(o.cam); m.set(o.cam, poseInFrame(p.R, p.C, movedFrame(o, x))); }
      return m.get(o.cam);
    };
    const r = [];
    for (const [A, B] of pairs) {
      const pa = get(A), pb = get(B);
      const a0 = groundPoint(A.ra, pa.R, pa.C, A.gz), a1 = groundPoint(A.rb, pa.R, pa.C, A.gz);
      const b0 = groundPoint(B.ra, pb.R, pb.C, B.gz), b1 = groundPoint(B.rb, pb.R, pb.C, B.gz);
      const nr = A.pt && B.pt ? 2 : A.pt || B.pt ? 1 : 4; // residuals of this pair (a fixed count)
      if (!a0 || !a1 || !b0 || !b1) { for (let k = 0; k < nr; k++) r.push(1); continue; } // pushed far off: strongly penalised
      const w = (p) => (raw ? 1 : 1 / pairScale(Math.hypot(p[0] - pa.C[0], p[1] - pa.C[1]), Math.hypot(p[0] - pb.C[0], p[1] - pb.C[1]), farD));
      if (A.pt && B.pt) { const s = w(a0); r.push((b0[0] - a0[0]) * s, (b0[1] - a0[1]) * s); } // two copies of a ground point: both axes
      else if (A.pt) r.push(sdist(a0, b0, b1) * w(a0)); // a point against a line: its distance to the line
      else if (B.pt) r.push(sdist(b0, a0, a1) * w(b0));
      else r.push(sdist(b0, a0, a1) * w(b0), sdist(b1, a0, a1) * w(b1), sdist(a0, b0, b1) * w(a0), sdist(a1, b0, b1) * w(a1));
    }
    return r;
  };
  const nData = pairs.reduce((s, [A, B]) => s + (A.pt && B.pt ? 2 : A.pt || B.pt ? 1 : 4), 0);
  // A frame's rig is held to its odometry as firmly as it has data: moving it one sigma costs as
  // much as 1 cm on every residual it is in, so a direction the lines leave open (sliding along
  // lane lines) stays put.
  const fcount = new Map();
  for (const [A, B] of pairs) if (A.k !== B.k) for (const o of [A, B]) fcount.set(o.k, (fcount.get(o.k) || 0) + (A.pt && B.pt ? 2 : A.pt || B.pt ? 1 : 4));
  const pw = slots.map(({ f }) => (f == null ? PRIOR_W : PRIOR_W * Math.sqrt(fcount.get(f) || 1)));
  const priorRes = (x) => slots.map(({ k }, j) => (pw[j] * (x[j] - x0[j])) / SIGMA[k]);
  const robustW = (r) => r.map((v) => (Math.abs(v) <= huber ? 1 : huber / Math.abs(v)));
  const cost = (r, w) => r.reduce((s, v, i) => s + w[i] * v * v, 0);
  const rms = (r) => Math.sqrt(r.reduce((s, v) => s + v * v, 0) / Math.max(1, r.length));

  let x = x0.slice();
  let r = residuals(x);
  const before = rms(residuals(x, true));
  let lambda = 1e-3, it = 0, converged = false;
  for (; it < maxIter && !converged; it++) {
    const w = robustW(r);
    const full = [...r, ...priorRes(x)];
    const W = [...w, ...priorRes(x).map(() => 1)];
    const c0 = cost(full, W);
    // numeric Jacobian (forward differences)
    const J = slots.map(({ k }, j) => {
      const xp = x.slice(); xp[j] += STEP[k];
      const rp = [...residuals(xp), ...priorRes(xp)];
      return rp.map((v, m) => (v - full[m]) / STEP[k]);
    }); // J[j][m]
    const n = slots.length;
    const H = Array.from({ length: n }, () => new Array(n).fill(0));
    const g = new Array(n).fill(0);
    for (let a = 0; a < n; a++) {
      for (let m = 0; m < full.length; m++) g[a] += J[a][m] * W[m] * full[m];
      for (let b = a; b < n; b++) {
        let s = 0;
        for (let m = 0; m < full.length; m++) s += J[a][m] * W[m] * J[b][m];
        H[a][b] = H[b][a] = s;
      }
    }
    let improved = false;
    for (let tries = 0; tries < 10; tries++) {
      const A = H.map((row, a) => row.map((v, b) => (a === b ? v * (1 + lambda) + 1e-12 : v)));
      const d = solve(A, g.map((v) => -v));
      if (!d) { lambda *= 10; continue; }
      const xn = x.map((v, j) => v + d[j]);
      const rn = residuals(xn);
      const cn = cost([...rn, ...priorRes(xn)], W);
      if (cn < c0) {
        const small = Math.max(...d.map((v, j) => Math.abs(v) / STEP[slots[j].k])) < 1;
        x = xn; r = rn; lambda = Math.max(1e-7, lambda / 3); improved = true;
        if (small || (c0 - cn) / c0 < 1e-10) converged = true;
        break;
      }
      lambda *= 10;
    }
    if (!improved) break;
  }
  const nudges = new Map();
  for (const i of movable) {
    const n = { ...cams[i].cam.nudge };
    slots.forEach((s, j) => { if (s.i === i) n[s.k] = Math.round(x[j] * 1e6) / 1e6; });
    nudges.set(i, n);
  }
  const frameMoves = new Map(fmov.map((f) => { const j = fslot.get(f); return [f, { x: x[j], y: x[j + 1], yaw: x[j + 2] }]; }));
  return { ok: true, nudges, frameMoves, before, after: rms(residuals(x, true)), pairs: pairs.length, residuals: nData, iterations: it, unconnected, moved: movable.map((i) => cams[i].cam.name) };
}

// ---------------------------------------------------------------- heights by triangulation
// A label seen from several positions (other cameras, other frames) gives its own height:
// projected onto the ground, something above the road lands further from each camera, at a
// different spot per view; at its true height the views meet. Per label a 1D robust fit of the
// height h above the ground (the same residuals as autoCalibrate) with a prior at h = 0:
// it stays on the road unless at least `minViews` views agree on another height, the fit
// pins it to `maxSigma` m and the views then meet (`maxRms` m, and under `minDrop` of what h = 0 leaves).
// poseOf(line) -> { R, C } world pose of the line's camera in its frame; groundOf(line) -> z(x, y)
// returns Map(label -> { h, sigma, views })   (only labels that are off the ground)
export function estimateHeights({ lines, cams, poseOf, groundOf, farD = 0, noise = 0.03, prior = 0.3, huber = 0.1, minViews = 3, minBase = 0.5, maxSigma = 0.05, minGain = 9, maxRms = 0.06, minDrop = 0.6, range = [-0.5, 3] }) {
  const idxOf = new Map(cams.map((c, i) => [c.cam.name, i]));
  const by = new Map();
  for (const l of lines) {
    const i = idxOf.get(l.camera);
    if (i == null) continue;
    const p = poseOf(l), z = p && groundOf(l);
    if (!p || !z) continue;
    const ra = unprojectCam(cams[i].cam, l.a[0], l.a[1]), rb = l.pt ? ra : unprojectCam(cams[i].cam, l.b[0], l.b[1]);
    if (!ra || !rb) continue;
    if (!by.has(l.label)) by.set(l.label, []);
    by.get(l.label).push({ p, z, ra, rb, pt: !!l.pt });
  }
  let ss = 0, nn = 0; // squared residuals of the last cost() call
  const hub0 = (v) => { const a = Math.abs(v); return a <= huber ? v * v : 2 * huber * a - huber * huber; };
  const out = new Map();
  for (const [label, L] of by) {
    if (L.length < minViews) continue;
    let base = 0;
    for (const A of L) for (const B of L) base = Math.max(base, Math.hypot(A.p.C[0] - B.p.C[0], A.p.C[1] - B.p.C[1], A.p.C[2] - B.p.C[2]));
    if (base < minBase) continue;
    const cost = (h) => {
      const G = L.map((o) => { const z = h ? (x, y) => o.z(x, y) + h : o.z; const a = groundPoint(o.ra, o.p.R, o.p.C, z); return [a, o.pt ? a : groundPoint(o.rb, o.p.R, o.p.C, z)]; });
      let s = 0;
      ss = 0; nn = 0;
      const hub = (v) => { ss += v * v; nn++; return hub0(v); };
      for (let p = 0; p < L.length; p++) for (let q = p + 1; q < L.length; q++) {
        const [a0, a1] = G[p], [b0, b1] = G[q], A = L[p], B = L[q];
        if (!a0 || !a1 || !b0 || !b1) { s += 4 * hub(1); continue; }
        const w = (pt) => 1 / pairScale(Math.hypot(pt[0] - A.p.C[0], pt[1] - A.p.C[1]), Math.hypot(pt[0] - B.p.C[0], pt[1] - B.p.C[1]), farD);
        if (A.pt && B.pt) { const k = w(a0); s += hub((b0[0] - a0[0]) * k) + hub((b0[1] - a0[1]) * k); }
        else if (A.pt) s += hub(sdist(a0, b0, b1) * w(a0));
        else if (B.pt) s += hub(sdist(b0, a0, a1) * w(b0));
        else s += hub(sdist(b0, a0, a1) * w(b0)) + hub(sdist(b1, a0, a1) * w(b1)) + hub(sdist(a0, b0, b1) * w(a0)) + hub(sdist(a1, b0, b1) * w(a1));
      }
      // every view is in views - 1 pairs: scale so the sum counts each view once
      return (s * 2) / (L.length * noise * noise) + (h * h) / (prior * prior);
    };
    const c0 = cost(0), rms0 = Math.sqrt(ss / Math.max(1, nn));
    let bh = 0, bc = c0;
    for (let h = range[0]; h <= range[1] + 1e-9; h += 0.05) { const c = cost(h); if (c < bc) { bc = c; bh = h; } }
    if (bh === 0) continue;
    for (let st = 0.025; st > 0.002; st /= 2) for (const h of [bh - st, bh + st]) { const c = cost(h); if (c < bc) { bc = c; bh = h; } }
    cost(bh);
    const rms = Math.sqrt(ss / Math.max(1, nn));
    // the views have to meet at that height, and clearly better than on the road: a wrong
    // camera pose also looks like height, but then they do not meet anywhere
    if (rms > maxRms || rms > minDrop * rms0) continue;
    const curv = (cost(bh + 0.05) + cost(bh - 0.05) - 2 * bc) / 0.0025;
    const sigma = curv > 0 ? Math.sqrt(2 / curv) : Infinity;
    if (sigma > maxSigma || c0 - bc < minGain || Math.abs(bh) < 2 * sigma) continue;
    out.set(label, { h: Math.round(bh * 1000) / 1000, sigma, views: L.length });
  }
  return out;
}
