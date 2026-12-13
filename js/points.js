// Ground points seen by several cameras: corners in each camera's ground raster (the camera
// image projected onto the ground, see groundRaster in lines.js), matched between rasters by
// normalised cross-correlation of the ground patch around them. With a roughly right
// calibration the same piece of road looks the same from every camera in its ground raster, so
// no rotation or scale invariance is needed; things that stick out of the ground look different
// from each camera and do not match. No DOM.

// Keypoint detectors on a ground raster. All give [{x, y, s}] (ground position, strength),
// strongest first, at most `max`, only where the whole patch is on the ground; they differ in
// what they respond to:
//   shi        Shi-Tomasi: smallest eigenvalue of the structure tensor (box window): corners
//   harris     Harris: det − 0.05·trace² of the same tensor: corners, weaker on faint texture
//   foerstner  Shi-Tomasi corners, then moved to the point the edges around them meet in
//              (Förstner: least squares over the gradients in a window): sub-cell corner position
//   fast       FAST-9: 9 contiguous cells on a 16-cell circle all lighter or all darker than the
//              centre: corners and ends of thin marks
//   dog        difference of Gaussians (σ 1.5 and 3 cells) extrema: blobs (studs, manholes, dash ends)
//   sift       SIFT's detector: extrema of the difference of Gaussians over space and scale
//              (σ 1 … 4 cells), without those on edges (curvature ratio > 10)
//   hessian    determinant of the Hessian of the smoothed raster (σ 2 cells), the blob measure
//              SURF approximates: blobs and saddle-free corners
export const KEYPOINTS = ['shi', 'harris', 'foerstner', 'fast', 'dog', 'sift', 'hessian'];
const CIRCLE = [[0, -3], [1, -3], [2, -2], [3, -1], [3, 0], [3, 1], [2, 2], [1, 3], [0, 3], [-1, 3], [-2, 2], [-3, 1], [-3, 0], [-3, -1], [-2, -2], [-1, -3]];
export function groundCorners(r, { method = 'shi', win = 2, nms = 4, patch = 6, max = 400, rel = 0.02, minResp = 2e-4, fastT = 0.04 } = {}) {
  const { n, val, cell, x0, y0 } = r;
  const gx = new Float32Array(n * n), gy = new Float32Array(n * n), ok = new Uint8Array(n * n);
  for (let j = 1; j < n - 1; j++) for (let i = 1; i < n - 1; i++) {
    const o = j * n + i;
    const a = val[o - 1], b = val[o + 1], c = val[o - n], d = val[o + n];
    if (a !== a || b !== b || c !== c || d !== d || val[o] !== val[o]) continue;
    gx[o] = (b - a) / 2; gy[o] = (d - c) / 2; ok[o] = 1;
  }
  // window sums of gx², gy², gx·gy (integral images)
  const W = n + 1, ibad = new Int32Array(W * W);
  const tensor = method === 'shi' || method === 'harris' || method === 'foerstner';
  const ixx = tensor ? new Float64Array(W * W) : null, iyy = tensor ? new Float64Array(W * W) : null, ixy = tensor ? new Float64Array(W * W) : null;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const o = j * n + i, q = (j + 1) * W + i + 1;
    if (tensor) {
      ixx[q] = gx[o] * gx[o] + ixx[q - 1] + ixx[q - W] - ixx[q - W - 1];
      iyy[q] = gy[o] * gy[o] + iyy[q - 1] + iyy[q - W] - iyy[q - W - 1];
      ixy[q] = gx[o] * gy[o] + ixy[q - 1] + ixy[q - W] - ixy[q - W - 1];
    }
    ibad[q] = (ok[o] ? 0 : 1) + ibad[q - 1] + ibad[q - W] - ibad[q - W - 1];
  }
  const box = (I, i0, j0, i1, j1) => I[(j1 + 1) * W + i1 + 1] - I[j0 * W + i1 + 1] - I[(j1 + 1) * W + i0] + I[j0 * W + i0];
  const resp = new Float32Array(n * n);
  const m = Math.max(win, patch, 3) + 1;
  let dog = null;
  if (method === 'dog' || method === 'sift' || method === 'hessian') {
    // Gaussian blur that ignores cells off the ground (normalised convolution)
    const v0 = new Float32Array(n * n), w0 = new Float32Array(n * n);
    for (let o = 0; o < n * n; o++) if (val[o] === val[o]) { v0[o] = val[o]; w0[o] = 1; }
    const blur = (sig) => {
      const R = Math.ceil(2.5 * sig), k = []; for (let i = -R; i <= R; i++) k.push(Math.exp(-(i * i) / (2 * sig * sig)));
      const pass = (src, wgt, across) => {
        const out = new Float32Array(n * n), ow = new Float32Array(n * n);
        for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
          let a = 0, w = 0;
          for (let t = -R; t <= R; t++) {
            const ii = across ? i + t : i, jj = across ? j : j + t;
            if (ii < 0 || jj < 0 || ii >= n || jj >= n) continue;
            const o = jj * n + ii; a += k[t + R] * src[o]; w += k[t + R] * wgt[o];
          }
          out[j * n + i] = a; ow[j * n + i] = w;
        }
        return [out, ow];
      };
      const [a, wa] = pass(v0, w0, true), [b2, wb] = pass(a, wa, false);
      for (let o = 0; o < n * n; o++) b2[o] = wb[o] > 1e-6 ? b2[o] / wb[o] : 0;
      return b2;
    };
    dog = new Float32Array(n * n);
    // not an edge: principal curvatures of D within a ratio of 10 (SIFT's test)
    const corner = (D, o) => {
      const dxx = D[o - 1] + D[o + 1] - 2 * D[o], dyy = D[o - n] + D[o + n] - 2 * D[o], dxy = (D[o + n + 1] + D[o - n - 1] - D[o + n - 1] - D[o - n + 1]) / 4;
      const det = dxx * dyy - dxy * dxy, tr = dxx + dyy;
      return det > 0 && tr * tr / det < 12.1;
    };
    if (method === 'dog') {
      const g1 = blur(1.5), g2 = blur(3);
      for (let o = 0; o < n * n; o++) dog[o] = Math.abs(g1[o] - g2[o]);
    } else if (method === 'sift') {
      const G = [1, Math.SQRT2, 2, 2 * Math.SQRT2, 4].map(blur), D = [0, 1, 2, 3].map((l) => { const d = new Float32Array(n * n); for (let o = 0; o < n * n; o++) d[o] = G[l + 1][o] - G[l][o]; return d; });
      for (let j = 1; j < n - 1; j++) for (let i = 1; i < n - 1; i++) {
        const o = j * n + i;
        for (const l of [1, 2]) {
          const v = Math.abs(D[l][o]);
          if (v > dog[o] && v >= Math.abs(D[l - 1][o]) && v >= Math.abs(D[l + 1][o]) && corner(D[l], o)) dog[o] = v;
        }
      }
    } else {
      const g = blur(2);
      for (let j = 1; j < n - 1; j++) for (let i = 1; i < n - 1; i++) {
        const o = j * n + i;
        const dxx = g[o - 1] + g[o + 1] - 2 * g[o], dyy = g[o - n] + g[o + n] - 2 * g[o], dxy = (g[o + n + 1] + g[o - n - 1] - g[o + n - 1] - g[o - n + 1]) / 4;
        dog[o] = Math.max(0, dxx * dyy - dxy * dxy);
      }
    }
  }
  let top = 0;
  for (let j = m; j < n - m; j++) for (let i = m; i < n - m; i++) {
    if (box(ibad, i - patch - 1, j - patch - 1, i + patch + 1, j + patch + 1)) continue; // patch off the ground
    const o = j * n + i;
    let v = 0;
    if (method === 'fast') {
      const c = val[o];
      let run = 0, bestRun = 0, sign = 0, sum = 0;
      for (let t = 0; t < 25; t++) { // once and a half round, so runs across the start count
        const [di, dj] = CIRCLE[t % 16], d = val[o + dj * n + di] - c, sg = d > fastT ? 1 : d < -fastT ? -1 : 0;
        if (sg !== 0 && sg === sign) run++; else { sign = sg; run = sg ? 1 : 0; }
        if (run > bestRun) bestRun = run;
        if (t < 16) sum += Math.max(0, Math.abs(d) - fastT);
      }
      if (bestRun >= 9) v = sum;
    } else if (dog) v = dog[o];
    else {
      const sxx = box(ixx, i - win, j - win, i + win, j + win), syy = box(iyy, i - win, j - win, i + win, j + win), sxy = box(ixy, i - win, j - win, i + win, j + win);
      v = method === 'harris' ? sxx * syy - sxy * sxy - 0.05 * (sxx + syy) ** 2 : (sxx + syy) / 2 - Math.sqrt(((sxx - syy) / 2) ** 2 + sxy * sxy);
    }
    if (v > 0) resp[o] = v;
    if (v > top) top = v;
  }
  const floor = { shi: minResp, foerstner: minResp, harris: minResp * minResp, fast: 0, dog: 0.01, sift: 0.005, hessian: 1e-7 }[method] ?? minResp;
  const thr = Math.max(floor, rel * top, 1e-12), out = [];
  for (let j = m; j < n - m; j++) for (let i = m; i < n - m; i++) {
    const v = resp[j * n + i];
    if (v < thr) continue;
    let best = true;
    for (let dj = -nms; dj <= nms && best; dj++) for (let di = -nms; di <= nms; di++) {
      const w = resp[(j + dj) * n + i + di];
      if (w > v || (w === v && (dj < 0 || (dj === 0 && di < 0)))) { best = false; break; }
    }
    if (!best) continue;
    const L = resp[j * n + i - 1], R = resp[j * n + i + 1], U = resp[(j - 1) * n + i], D = resp[(j + 1) * n + i];
    let fx = L - 2 * v + R < 0 ? Math.max(-0.5, Math.min(0.5, (L - R) / (2 * (L - 2 * v + R)))) : 0;
    let fy = U - 2 * v + D < 0 ? Math.max(-0.5, Math.min(0.5, (U - D) / (2 * (U - 2 * v + D)))) : 0;
    if (method === 'foerstner') {
      // the point p with the least Σ (g·(p − q))² over the cells q around: where the edges meet
      let a = 0, b = 0, d = 0, e = 0, f = 0;
      const wr = win + 1;
      for (let dj = -wr; dj <= wr; dj++) for (let di = -wr; di <= wr; di++) {
        const q = (j + dj) * n + i + di, X = gx[q], Y = gy[q];
        a += X * X; b += X * Y; d += Y * Y; e += (X * X) * di + (X * Y) * dj; f += (X * Y) * di + (Y * Y) * dj;
      }
      const det = a * d - b * b;
      if (det > 1e-12 * (a + d) ** 2) {
        const px = (d * e - b * f) / det, py = (a * f - b * e) / det;
        if (Math.abs(px) <= 1.5 && Math.abs(py) <= 1.5) { fx = px; fy = py; }
      }
    }
    out.push({ x: x0 + (i + 0.5 + fx) * cell, y: y0 + (j + 0.5 + fy) * cell, s: v });
  }
  out.sort((a, b) => b.s - a.s);
  return out.slice(0, max);
}

// raster value at a ground position (bilinear; NaN off the ground)
function sample(r, X, Y) {
  const u = (X - r.x0) / r.cell - 0.5, v = (Y - r.y0) / r.cell - 0.5;
  const i = Math.floor(u), j = Math.floor(v);
  if (i < 0 || j < 0 || i >= r.n - 1 || j >= r.n - 1) return NaN;
  const fu = u - i, fv = v - j, o = j * r.n + i, d = r.val;
  return (d[o] * (1 - fu) + d[o + 1] * fu) * (1 - fv) + (d[o + r.n] * (1 - fu) + d[o + r.n + 1] * fu) * fv;
}
// zero-mean, unit-norm patch around (X, Y) on a ground grid with spacing `step`; null if
// it leaves the ground or is flat
function patchAt(r, X, Y, rad, step) {
  const n = 2 * rad + 1, p = new Float32Array(n * n);
  let k = 0, s = 0;
  for (let j = -rad; j <= rad; j++) for (let i = -rad; i <= rad; i++) {
    const v = sample(r, X + i * step, Y + j * step);
    if (v !== v) return null;
    p[k++] = v; s += v;
  }
  const mean = s / p.length;
  let q = 0;
  for (let i = 0; i < p.length; i++) { p[i] -= mean; q += p[i] * p[i]; }
  if (q < 1e-4 * p.length * 0.01) return null; // flat (std < 1 % of white)
  const inv = 1 / Math.sqrt(q);
  for (let i = 0; i < p.length; i++) p[i] *= inv;
  return p;
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

// where in raster rb does the patch pa (centred near X, Y) fit best? NCC over a small search
// grid, then a parabola through the best score per axis
function refineMatch(pa, rb, X, Y, rad, step, reach) {
  let best = -2, bx = X, by = Y;
  const h = step / 4;
  for (let dy = -reach; dy <= reach + 1e-9; dy += h) for (let dx = -reach; dx <= reach + 1e-9; dx += h) {
    const pb = patchAt(rb, X + dx, Y + dy, rad, step);
    if (!pb) continue;
    const s = dot(pa, pb);
    if (s > best) { best = s; bx = X + dx; by = Y + dy; }
  }
  if (best < -1) return null;
  const sc = (x, y) => { const pb = patchAt(rb, x, y, rad, step); return pb ? dot(pa, pb) : best; };
  const par = (m, c0, p) => { const den = m - 2 * c0 + p; return den < 0 ? Math.max(-0.5, Math.min(0.5, (m - p) / (2 * den))) * h : 0; };
  const ox = par(sc(bx - h, by), best, sc(bx + h, by)), oy = par(sc(bx, by - h), best, sc(bx, by + h));
  return { x: bx + ox, y: by + oy, ncc: best };
}

/**
 * rasters: per node (a camera in a frame) its ground raster, or null.
 * Returns groups of the same ground point in two or more nodes: [{ pts: [[node, x, y], …], ncc }],
 * best first. tol: how far apart (m) the copies may be with the current calibration.
 * lists (optional): per node its candidate points [{ x, y, s }] from another detector (js/xfeat.js).
 * camOf (optional): per node its camera's index; the maxGroups kept are then chosen to cover every
 * pair of cameras and the area (see spread) instead of the biggest groups first.
 */
export function matchGroundPoints(rasters, { tol = 0.4, minNcc = 0.8, margin = 0.05, patchM = 0.3, maxGroups = 150, minAgree = 3, agree = 0.08, maxTurn = 0.05, corners = {}, lists = null, camOf = null, spreadM = 2 } = {}) {
  const nodes = rasters.map((r, ri) => {
    if (!r) return null;
    const step = r.cell, rad = Math.max(3, Math.round(patchM / step));
    const cs = (lists?.[ri] || groundCorners(r, { patch: rad + 2, ...corners })).map((c) => ({ ...c, p: patchAt(r, c.x, c.y, rad, step) })).filter((c) => c.p);
    // spatial hash for candidate lookup
    const hash = new Map(), key = (x, y) => `${Math.floor(x / tol)},${Math.floor(y / tol)}`;
    cs.forEach((c, i) => { const k = key(c.x, c.y); if (!hash.has(k)) hash.set(k, []); hash.get(k).push(i); });
    const near = (x, y) => {
      const out = [], gx = Math.floor(x / tol), gy = Math.floor(y / tol);
      for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const i of hash.get(`${gx + a},${gy + b}`) || []) if (Math.hypot(cs[i].x - x, cs[i].y - y) <= tol) out.push(i);
      return out;
    };
    return { r, cs, near, step, rad };
  });
  // pairwise: mutual best NCC among the corners within tol, distinctly better than the runner-up
  const links = [];
  const bestIn = (A, B, c) => {
    let b1 = -2, b2 = -2, bi = -1;
    for (const j of B.near(c.x, c.y)) { const s = dot(c.p, B.cs[j].p); if (s > b1) { b2 = b1; b1 = s; bi = j; } else if (s > b2) b2 = s; }
    return { bi, b1, b2 };
  };
  for (let a = 0; a < nodes.length; a++) for (let b = a + 1; b < nodes.length; b++) {
    const A = nodes[a], B = nodes[b];
    if (!A || !B || !A.cs.length || !B.cs.length) continue;
    const rA = A.r.n * A.r.cell / 2, rB = B.r.n * B.r.cell / 2;
    if (Math.hypot(A.r.x0 + rA - B.r.x0 - rB, A.r.y0 + rA - B.r.y0 - rB) > rA + rB) continue; // no overlap
    A.cs.forEach((c, i) => {
      const f = bestIn(A, B, c);
      if (f.bi < 0 || f.b1 < minNcc || f.b1 - f.b2 < margin) return;
      const back = bestIn(B, A, B.cs[f.bi]);
      if (back.bi !== i || back.b1 - back.b2 < margin) return;
      links.push([a, i, b, f.bi, f.b1]);
    });
  }
  // geometric check per pair of nodes: a calibration error moves a whole overlap together (a
  // small turn and shift on the ground), so the right matches agree on one rigid motion; keep
  // those (RANSAC, at least minAgree of them), drop the rest
  const byPair = new Map();
  for (const L of links) { const k = `${L[0]}|${L[2]}`; if (!byPair.has(k)) byPair.set(k, []); byPair.get(k).push(L); }
  const kept = [];
  for (const list of byPair.values()) {
    if (list.length < minAgree) continue;
    const P = list.map(([a, i, b, j]) => [nodes[a].cs[i], nodes[b].cs[j]]);
    let bestIn = [];
    const tryFit = (p, q) => {
      const [a1, b1] = P[p], [a2, b2] = P[q];
      const va = [a2.x - a1.x, a2.y - a1.y], vb = [b2.x - b1.x, b2.y - b1.y];
      if (Math.hypot(...va) < 0.3) return; // too close together to fix a rotation
      const th = Math.atan2(vb[1], vb[0]) - Math.atan2(va[1], va[0]), ang = Math.atan2(Math.sin(th), Math.cos(th));
      if (Math.abs(ang) > maxTurn) return;
      const c = Math.cos(ang), sn = Math.sin(ang), tx = b1.x - (c * a1.x - sn * a1.y), ty = b1.y - (sn * a1.x + c * a1.y);
      const inl = [];
      P.forEach(([A, B], k) => { if (Math.hypot(c * A.x - sn * A.y + tx - B.x, sn * A.x + c * A.y + ty - B.y) <= agree) inl.push(k); });
      if (inl.length > bestIn.length) bestIn = inl;
    };
    const n = P.length;
    if (n * (n - 1) / 2 <= 400) { for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) tryFit(p, q); }
    else for (let t = 0; t < 400; t++) { const p = (Math.random() * n) | 0, q = (Math.random() * n) | 0; if (p !== q) tryFit(p, q); }
    if (bestIn.length >= minAgree) for (const k of bestIn) kept.push(list[k]);
  }
  links.length = 0; links.push(...kept);
  // groups: connected corners, at most one per node
  const id = (n, i) => `${n}:${i}`, parent = new Map();
  const find = (x) => { while (parent.get(x) !== x) { parent.set(x, parent.get(parent.get(x))); x = parent.get(x); } return x; };
  for (const [a, i, b, j] of links) {
    for (const k of [id(a, i), id(b, j)]) if (!parent.has(k)) parent.set(k, k);
    parent.set(find(id(a, i)), find(id(b, j)));
  }
  const comp = new Map();
  for (const k of parent.keys()) { const r = find(k); if (!comp.has(r)) comp.set(r, []); comp.get(r).push(k.split(':').map(Number)); }
  const groups = [];
  for (const members of comp.values()) {
    const perNode = new Map();
    for (const [n, i] of members) { if (perNode.has(n)) { perNode.set(n, null); } else perNode.set(n, i); }
    if ([...perNode.values()].includes(null) || perNode.size < 2) continue; // ambiguous: two corners of one node
    // anchor: the strongest corner; every other copy is placed where the anchor's patch fits best
    const list = [...perNode].map(([n, i]) => ({ n, c: nodes[n].cs[i] })).sort((x, y) => y.c.s - x.c.s);
    const anc = list[0], pts = [[anc.n, anc.c.x, anc.c.y]];
    let score = 0, bad = false;
    for (const m of list.slice(1)) {
      const N = nodes[m.n];
      const pa = patchAt(nodes[anc.n].r, anc.c.x, anc.c.y, N.rad, N.step);
      const f = pa && refineMatch(pa, N.r, m.c.x, m.c.y, N.rad, N.step, N.step);
      if (!f || f.ncc < minNcc) { bad = true; break; }
      pts.push([m.n, f.x, f.y]); score += f.ncc;
    }
    if (!bad) groups.push({ pts, ncc: score / (pts.length - 1), s: anc.c.s });
  }
  groups.sort((a, b) => b.pts.length - a.pts.length || b.ncc - a.ncc);
  return camOf ? spread(groups, maxGroups, camOf, spreadM) : groups.slice(0, maxGroups);
}

// The maxGroups most useful groups rather than the biggest: picked one at a time, each time the
// one that adds most. A group counts for every pair of different cameras it links (that is what
// ties cameras to each other) and a little for linking one camera to itself in another frame;
// each of those counts less the more points that pair already has, and the whole group counts
// less the more points were already taken around it (cells of spreadM). So every overlap gets
// points, spread over its area, instead of one textured patch taking them all. Strong corners
// (paint corners, dash ends) count up to 2.5 times the faintest ones (road texture).
function spread(groups, max, camOf, cellM) {
  const byS = [...groups].sort((a, b) => a.s - b.s); // weakest corner first
  const items = groups.map((g) => {
    const cams = [...new Set(g.pts.map((p) => camOf[p[0]]))].sort((a, b) => a - b), pairs = [];
    for (let i = 0; i < cams.length; i++) for (let j = i + 1; j < cams.length; j++) pairs.push(`${cams[i]}|${cams[j]}`);
    const same = cams.filter((c) => g.pts.filter((p) => camOf[p[0]] === c).length > 1).map((c) => `${c}|${c}`);
    return { g, pairs, same, q: 0.4 + 0.6 * (byS.indexOf(g) / Math.max(1, groups.length - 1)), cell: `${Math.floor(g.pts[0][1] / cellM)},${Math.floor(g.pts[0][2] / cellM)}`, taken: false };
  });
  const nPair = new Map(), nCell = new Map(), out = [];
  const gain = (it) => {
    let v = 0;
    for (const k of it.pairs) v += 1 / (1 + (nPair.get(k) || 0));
    for (const k of it.same) v += 0.25 / (1 + (nPair.get(k) || 0));
    return v * it.q / (1 + (nCell.get(it.cell) || 0));
  };
  while (out.length < max) {
    let best = null, bv = 0;
    for (const it of items) { if (it.taken) continue; const v = gain(it); if (v > bv) { bv = v; best = it; } } // ties: the earlier (bigger, better matching) group
    if (!best) break;
    best.taken = true; out.push(best.g);
    for (const k of [...best.pairs, ...best.same]) nPair.set(k, (nPair.get(k) || 0) + 1);
    nCell.set(best.cell, (nCell.get(best.cell) || 0) + 1);
  }
  return out;
}
