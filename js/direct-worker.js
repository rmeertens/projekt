// Heavy work off the main thread (see workerCall in app.js): keeps the images' brightness and the
// cameras' ground rasters, edges and segments, and answers one job per message:
//   (no op)    dense ground alignment of one camera (directAlign)
//   lines      detect paint in every slot, pair it across slots -> auto lines
//   points     ground points matched across slots
//   calibrate  heights + autoCalibrate on the given lines
import { groundRaster, edgePoints, detectLines, matchSegments, refineInImage } from './lines.js';
import { directAlign, polyMask } from './direct.js';
import { matchGroundPoints } from './points.js';
import { pointLists } from './xfeat.js';
import { autoCalibrate, estimateHeights } from './optimize.js';
import { groundOpts, groundOf, groundFor, onGround, worldToPixel, inImage, poseInFrame } from './camera.js';

const lum = new Map(), rasters = new Map();

function toLum(bitmap) {
  const w = bitmap.width, h = bitmap.height;
  const ctx = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close?.();
  const d = ctx.getImageData(0, 0, w, h).data, out = new Float32Array(w * h);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) out[i] = (0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2]) / 255;
  return { w, h, data: out };
}

// a slot's cached ground raster / edge points / segments
function slotOf(s, ro) {
  let hit = rasters.get(s.slot);
  if (!hit || hit.key !== s.key) {
    hit = { key: s.key, raster: groundRaster(s.cam, lum.get(s.image), ro) };
    rasters.set(s.slot, hit);
  }
  return hit;
}
function edgesOf(s, ro, minThr) {
  const hit = slotOf(s, ro);
  if (hit.thr !== minThr) { hit.P = edgePoints(hit.raster, { minThr }); hit.thr = minThr; hit.segKey = null; }
  return hit;
}
const px2 = (q) => q.map((v) => +v.toFixed(2));

function jobLines(m) {
  const g = m.raster.groundZ, d = m.det;
  const segsPer = m.slots.map((s) => {
    const hit = edgesOf(s, m.raster, d.minThr), key = JSON.stringify(d.seg);
    if (hit.segKey !== key) { hit.segs = detectLines(hit.P, d.seg); hit.segKey = key; }
    return hit.segs;
  });
  const groups = matchSegments(segsPer, { ...m.match, centres: m.slots.map((sl) => sl.cam.C), rasters: m.slots.map((s) => slotOf(s, m.raster).raster) });
  const lines = [];
  let n = 1;
  for (const group of groups) {
    const label = `${m.prefix}${n}`, made = [];
    for (const [ci, seg] of group) {
      const sl = m.slots[ci], cam = sl.cam;
      const s = d.refine ? refineInImage(cam, lum.get(sl.image), seg, g, { searchM: d.searchM }) : seg;
      const a = worldToPixel(cam, onGround(cam, g, s.a[0], s.a[1])), b = worldToPixel(cam, onGround(cam, g, s.b[0], s.b[1]));
      if (a && b && inImage(cam, a, 1) && inImage(cam, b, 1)) made.push({ camera: cam.name, label, a: px2(a), b: px2(b), ...(sl.frame ? { frame: sl.frame } : {}) });
    }
    if (made.length >= 2) { lines.push(...made); n++; }
  }
  return { segments: segsPer.reduce((t, x) => t + x.length, 0), groups: n - 1, lines };
}

async function jobPoints(m) {
  const g = m.raster.groundZ, rs = m.slots.map((s) => slotOf(s, m.raster).raster);
  const groups = matchGroundPoints(rs, { ...m.match, lists: await pointLists(rs, m.match.corners) });
  const lines = [];
  let n = 1;
  for (const grp of groups) {
    const label = `${m.prefix}${n}`, made = [];
    for (const [ni, x, y] of grp.pts) {
      const sl = m.slots[ni], cam = sl.cam, a = worldToPixel(cam, onGround(cam, g, x, y));
      if (!a || !inImage(cam, a, 1)) continue;
      const q = px2(a);
      made.push({ camera: cam.name, label, a: q, b: q.slice(), pt: true, ...(sl.frame ? { frame: sl.frame } : {}) });
    }
    if (made.length >= 2) { lines.push(...made); n++; }
  }
  return { groups: n - 1, lines };
}

function jobCalibrate(m) {
  const fi = new Map(m.frames.map((f, k) => [f.name, k])), byName = new Map(m.cams.map((c) => [c.cam.name, c.cam]));
  const frameOf = (l) => {
    const k = l.frame == null || l.frame === '' ? 0 : fi.get(l.frame) ?? -1, f = m.frames[k];
    return k < 0 ? undefined : f.implicit ? null : f.cams?.[l.camera] || f;
  };
  let heights = null;
  if (m.heights) {
    const posed = new Map();
    const at = (l) => {
      const F = frameOf(l), key = `${l.camera}|${l.frame}`;
      if (!posed.has(key)) { const c = byName.get(l.camera); posed.set(key, c && F !== undefined ? poseInFrame(c.rigR ?? c.R, c.rigC ?? c.C, F) : null); }
      return posed.get(key);
    };
    const H = estimateHeights({ lines: m.lines, cams: m.cams, poseOf: at, groundOf: (l) => groundFor(frameOf(l), m.groundZ).z, farD: m.farD });
    heights = new Map([...H].map(([k, v]) => [k, v.h]));
  }
  const res = autoCalibrate({ cams: m.cams, lines: m.lines, groundZ: m.groundZ, free: m.free, frameOf, farD: m.farD, heights,
    rig: m.rig ? { frames: m.frames, indexOf: (l) => (l.frame == null || l.frame === '' ? 0 : fi.get(l.frame) ?? -1) } : null });
  return { ...res, nudges: res.nudges ? [...res.nudges] : undefined, frameMoves: res.frameMoves ? [...res.frameMoves] : undefined };
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.forget?.length) { for (const k of m.forget) lum.delete(k); rasters.clear(); }
    for (const [k, bmp] of m.images || []) lum.set(k, toLum(bmp));
    if (m.id == null) return;
    if (m.ground) Object.assign(groundOpts, m.ground);
    if (m.op) return self.postMessage({ id: m.id, r: m.op === 'lines' ? jobLines(m) : m.op === 'points' ? await jobPoints(m) : jobCalibrate(m) });
    const slots = [], refs = [];
    for (const s of m.slots) {
      const hit = slotOf(s, m.raster);
      if (s.target) slots.push({ raster: hit.raster, R: s.cam.R, C: s.cam.C, F: s.F, ground: groundOf(s.cam, m.raster.groundZ) });
      else refs.push(hit.raster);
    }
    const d = slots.length && refs.length ? directAlign({ target: { cam: m.base, slots }, refs, ...m.opts, mask: m.road?.length ? polyMask(m.road) : null }) : null;
    self.postMessage({ id: m.id, r: d && { nudge: d.nudge, before: d.before, after: d.after, samples: d.samples } });
  } catch (err) {
    self.postMessage({ id: m.id, error: String(err?.message || err) });
  }
};
