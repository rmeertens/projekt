// Ground points seen by several cameras: corners in each camera's ground raster (the camera
// image projected onto the ground, see groundRaster in lines.js), matched between rasters by
// normalised cross-correlation of the ground patch around them. With a roughly right
// calibration the same piece of road looks the same from every camera in its ground raster, so
// no rotation or scale invariance is needed; things that stick out of the ground look different
// from each camera and do not match. No DOM.

// Shi-Tomasi corners: smallest eigenvalue of the structure tensor (box window), non-maximum
// suppression, sub-cell position from a quadratic fit. Only where the whole patch is on the ground.
export function groundCorners(r, { win = 2, nms = 4, patch = 6, max = 400, rel = 0.02, minResp = 2e-4 } = {}) {
  const { n, val, cell, x0, y0 } = r;
  const gx = new Float32Array(n * n), gy = new Float32Array(n * n), ok = new Uint8Array(n * n);
  for (let j = 1; j < n - 1; j++) for (let i = 1; i < n - 1; i++) {
    const o = j * n + i;
    const a = val[o - 1], b = val[o + 1], c = val[o - n], d = val[o + n];
    if (a !== a || b !== b || c !== c || d !== d || val[o] !== val[o]) continue;
    gx[o] = (b - a) / 2; gy[o] = (d - c) / 2; ok[o] = 1;
  }
  // window sums of gx², gy², gx·gy (integral images)
  const W = n + 1, ixx = new Float64Array(W * W), iyy = new Float64Array(W * W), ixy = new Float64Array(W * W), ibad = new Int32Array(W * W);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const o = j * n + i, q = (j + 1) * W + i + 1;
    ixx[q] = gx[o] * gx[o] + ixx[q - 1] + ixx[q - W] - ixx[q - W - 1];
    iyy[q] = gy[o] * gy[o] + iyy[q - 1] + iyy[q - W] - iyy[q - W - 1];
    ixy[q] = gx[o] * gy[o] + ixy[q - 1] + ixy[q - W] - ixy[q - W - 1];
    ibad[q] = (ok[o] ? 0 : 1) + ibad[q - 1] + ibad[q - W] - ibad[q - W - 1];
  }
  const box = (I, i0, j0, i1, j1) => I[(j1 + 1) * W + i1 + 1] - I[j0 * W + i1 + 1] - I[(j1 + 1) * W + i0] + I[j0 * W + i0];
  const resp = new Float32Array(n * n);
  const m = Math.max(win, patch) + 1;
  let top = 0;
  for (let j = m; j < n - m; j++) for (let i = m; i < n - m; i++) {
    if (box(ibad, i - patch - 1, j - patch - 1, i + patch + 1, j + patch + 1)) continue; // patch off the ground
    const sxx = box(ixx, i - win, j - win, i + win, j + win), syy = box(iyy, i - win, j - win, i + win, j + win), sxy = box(ixy, i - win, j - win, i + win, j + win);
    const v = (sxx + syy) / 2 - Math.sqrt(((sxx - syy) / 2) ** 2 + sxy * sxy);
    resp[j * n + i] = v;
    if (v > top) top = v;
  }
  const thr = Math.max(minResp, rel * top), out = [];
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
    const fx = L - 2 * v + R < 0 ? Math.max(-0.5, Math.min(0.5, (L - R) / (2 * (L - 2 * v + R)))) : 0;
    const fy = U - 2 * v + D < 0 ? Math.max(-0.5, Math.min(0.5, (U - D) / (2 * (U - 2 * v + D)))) : 0;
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
 * camOf (optional): per node its camera's index; the maxGroups kept are then chosen to cover every
 * pair of cameras and the area (see spread) instead of the biggest groups first.
 */
export function matchGroundPoints(rasters, { tol = 0.4, minNcc = 0.8, margin = 0.05, patchM = 0.3, maxGroups = 150, minAgree = 3, agree = 0.08, maxTurn = 0.05, corners = {}, camOf = null, spreadM = 2 } = {}) {
  const nodes = rasters.map((r) => {
    if (!r) return null;
    const step = r.cell, rad = Math.max(3, Math.round(patchM / step));
    const cs = groundCorners(r, { patch: rad + 2, ...corners }).map((c) => ({ ...c, p: patchAt(r, c.x, c.y, rad, step) })).filter((c) => c.p);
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
