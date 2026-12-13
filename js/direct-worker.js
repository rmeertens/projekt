// Dense ground alignment off the main thread (see directForAsync in app.js): keeps the images'
// brightness and the cameras' ground rasters, and answers one directAlign job per message.
import { groundRaster } from './lines.js';
import { directAlign, polyMask } from './direct.js';
import { groundOpts, groundOf } from './camera.js';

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

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.forget?.length) { for (const k of m.forget) lum.delete(k); rasters.clear(); }
    for (const [k, bmp] of m.images || []) lum.set(k, toLum(bmp));
    if (m.id == null) return;
    Object.assign(groundOpts, m.ground);
    const slots = [], refs = [];
    for (const s of m.slots) {
      let hit = rasters.get(s.slot);
      if (!hit || hit.key !== s.key) {
        hit = { key: s.key, raster: groundRaster(s.cam, lum.get(s.image), m.raster) };
        rasters.set(s.slot, hit);
      }
      if (s.target) slots.push({ raster: hit.raster, R: s.cam.R, C: s.cam.C, F: s.F, ground: groundOf(s.cam, m.raster.groundZ) });
      else refs.push(hit.raster);
    }
    const d = slots.length && refs.length ? directAlign({ target: { cam: m.base, slots }, refs, ...m.opts, mask: m.road?.length ? polyMask(m.road) : null }) : null;
    self.postMessage({ id: m.id, r: d && { nudge: d.nudge, before: d.before, after: d.after, samples: d.samples } });
  } catch (err) {
    self.postMessage({ id: m.id, error: String(err?.message || err) });
  }
};
