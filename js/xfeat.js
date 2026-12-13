// Neural ground keypoints: XFeat (Potje et al., CVPR 2024, Apache-2.0; github.com/verlab/accelerated_features).
// models/xfeat-detect.onnx is its keypoint head times its reliability map (tools/export_xfeat.py),
// run with ONNX Runtime Web (vendor/ort, MIT) on WebAssembly. Both are loaded on first use only.
// No DOM; runs in the worker and on the page.
let ready = null;
function load() {
  return ready ??= (async () => {
    const ort = await import('../vendor/ort/ort.wasm.min.mjs');
    ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
    ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which a static host lacks
    const session = await ort.InferenceSession.create(new URL('../models/xfeat-detect.onnx', import.meta.url).href);
    return { ort, session };
  })();
}

// keypoints of one ground raster, as groundCorners returns them: [{ x, y, s }], strongest first
export async function xfeatCorners(r, { nms = 4, patch = 6, max = 400, minScore = 0.05 } = {}) {
  const { ort, session } = await load();
  const { n, val, cell, x0, y0 } = r, N = Math.ceil(n / 32) * 32;
  let sum = 0, cnt = 0;
  for (let o = 0; o < n * n; o++) if (val[o] === val[o]) { sum += val[o]; cnt++; }
  if (!cnt) return [];
  const mean = sum / cnt, img = new Float32Array(N * N).fill(mean);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const v = val[j * n + i]; if (v === v) img[j * N + i] = v; }
  const res = await session.run({ image: new ort.Tensor('float32', img, [1, 1, N, N]) });
  const sc = res.score.data, m = Math.max(patch, nms) + 1, out = [];
  const bad = (i, j) => { const v = val[j * n + i]; return v !== v; };
  for (let j = m; j < n - m; j++) for (let i = m; i < n - m; i++) {
    const o = j * N + i, v = sc[o];
    if (v < minScore) continue;
    if (bad(i, j) || bad(i - patch, j - patch) || bad(i + patch, j - patch) || bad(i - patch, j + patch) || bad(i + patch, j + patch)) continue;
    let top = true;
    for (let b = -nms; b <= nms && top; b++) for (let a = -nms; a <= nms; a++) {
      const w = sc[o + b * N + a];
      if (w > v || (w === v && (b < 0 || (b === 0 && a < 0)))) { top = false; break; }
    }
    if (!top) continue;
    const par = (lo, hi) => { const den = lo - 2 * v + hi; return den < 0 ? Math.max(-0.5, Math.min(0.5, (lo - hi) / (2 * den))) : 0; };
    out.push({ x: x0 + (i + 0.5 + par(sc[o - 1], sc[o + 1])) * cell, y: y0 + (j + 0.5 + par(sc[o - N], sc[o + N])) * cell, s: v });
  }
  out.sort((a, b) => b.s - a.s);
  return out.slice(0, max);
}

// candidates per raster for detectors that cannot run inside matchGroundPoints (async); null otherwise
export async function pointLists(rasters, corners = {}, patchM = 0.3) {
  if (corners.method !== 'xfeat') return null;
  const lists = [];
  for (const r of rasters) lists.push(r ? await xfeatCorners(r, { patch: Math.max(3, Math.round(patchM / r.cell)) + 2 }) : null);
  return lists;
}
