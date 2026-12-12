// Synthetic surround-view scene: a car with four fisheye cameras and one narrow
// pinhole camera on a road with lane lines, parking slots, a crosswalk and
// calibration checkerboards. Images are rendered from the TRUE calibration; the
// calibration handed to the tool has a small error in the left camera.
// buildDemo({ sequence: true }) drives the car along the road: six frames with
// odometry (rig -> world poses) and a full set of images each.

import { parseCalibration, unprojectCam, worldToPixel, inImage, poseInFrame, M3, DEG } from './camera.js';

// the sequence: the car drives 10 m along the road, over the stop line and the crosswalk,
// changing lane a little to the left (y = 0.45 (1 - cos(pi x / 10)), heading along the path)
export const DEMO_FRAMES = [
  { name: 't0', pose: { position: [0.0, 0.000, 0], yaw_deg: 0.00 } },
  { name: 't1', pose: { position: [2.0, 0.086, 0], yaw_deg: 4.75 } },
  { name: 't2', pose: { position: [4.0, 0.311, 0], yaw_deg: 7.66 } },
  { name: 't3', pose: { position: [6.0, 0.589, 0], yaw_deg: 7.66 } },
  { name: 't4', pose: { position: [8.0, 0.814, 0], yaw_deg: 4.75 } },
  { name: 't5', pose: { position: [10.0, 0.900, 0], yaw_deg: 0.00 } },
];

const FISHEYE = (name, t, rpy) => ({
  name, image: `${name}.png`, width: 960, height: 640,
  intrinsics: { model: 'fisheye', fx: 268, fy: 268, cx: 481.5, cy: 318.2, distortion: [0.052, -0.011, 0.0021, -0.0002] },
  extrinsics: { type: 'camera_to_world', camera_frame: 'ros', translation: t, rpy_deg: rpy },
});

const TRUE_CAMS = [
  FISHEYE('front', [2.45, 0.0, 0.72], [0, 24, 0]),
  FISHEYE('rear', [-2.35, 0.0, 0.95], [0, 28, 180]),
  FISHEYE('left', [0.95, 1.02, 1.05], [0, 48, 90]),
  FISHEYE('right', [0.95, -1.02, 1.05], [0, 48, -90]),
  {
    name: 'front_narrow', image: 'front_narrow.png', width: 960, height: 540,
    intrinsics: { model: 'pinhole', fx: 720, fy: 720, cx: 478.4, cy: 271.6, distortion: [-0.115, 0.034, 0.0004, -0.0003, 0.0] },
    extrinsics: { type: 'camera_to_world', camera_frame: 'ros', translation: [1.25, 0.0, 1.42], rpy_deg: [0, 7, 0] },
  },
];

// ground painting ------------------------------------------------------------
const LINE_W = 0.15;
const LANE_Y = 1.8;

// straight ground segments also used to create demo annotations
export const DEMO_SEGMENTS = [
  { label: 'lane L', a: [-15, LANE_Y], b: [15, LANE_Y] },
  { label: 'lane R', a: [-15, -LANE_Y], b: [15, -LANE_Y] },
  { label: 'stop', a: [7, -LANE_Y], b: [7, LANE_Y] },
  ...[-5, -2.5, 0, 2.5, 5].map((x, i) => ({ label: `slot ${i + 1}`, a: [x, 4.4], b: [x, 9.4] })),
  { label: 'slot front', a: [-7.5, 4.4], b: [7.5, 4.4] },
  { label: 'dash R', a: [-15, -5.4], b: [15, -5.4] },
];

function hash(x, y) {
  let h = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return h - Math.floor(h);
}
function vnoise(x, y) {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  const a = hash(xi, yi), b = hash(xi + 1, yi), c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
// coverage of the band |d| < hw with an anti-aliasing footprint a (pixel size on the
// ground across the band); boxes get separate footprints along x (ax) and y (ay), so
// edges are as sharp as the pixel grid allows, like a real camera.
const band = (d, hw, a) => clamp01((hw - Math.abs(d)) / a + 0.5);
const box = (x, y, x0, x1, y0, y1, ax, ay) => Math.min(clamp01((x - x0) / ax + 0.5), clamp01((x1 - x) / ax + 0.5), clamp01((y - y0) / ay + 0.5), clamp01((y1 - y) / ay + 0.5));

// the car's footprint (in the frame's rig coordinates) is drawn where the car is
let carPose = { c: 1, s: 0, x: 0, y: 0 };
function ground(x, y, ax, ay) {
  // asphalt
  const n = 0.045 * vnoise(x * 2.3, y * 2.3) + 0.03 * vnoise(x * 11, y * 11) + 0.02 * hash(Math.floor(x * 40), Math.floor(y * 40));
  let r = 0.27 + n, g = 0.275 + n, b = 0.29 + n;
  const paint = (cov, pr, pg, pb) => {
    if (cov <= 0) return;
    r += (pr - r) * cov; g += (pg - g) * cov; b += (pb - b) * cov;
  };
  const W = 0.9;
  // lane boundaries
  if (Math.abs(x) < 15) {
    paint(band(y - LANE_Y, LINE_W / 2, ay), W, W, W * 0.98);
    paint(band(y + LANE_Y, LINE_W / 2, ay), W, W, W * 0.98);
    // dashed yellow line on the right
    const ph = ((x + 15) % 6 + 6) % 6;
    paint(band(y + 5.4, LINE_W / 2, ay) * box(ph, 0, 0, 3, -1, 1, ax, ax), 0.92, 0.78, 0.2);
  }
  // stop line + crosswalk in front
  paint(box(x, y, 7 - 0.15, 7 + 0.15, -LANE_Y, LANE_Y, ax, ay), W, W, W);
  if (x > 8.5 - ax && x < 11.5 + ax) {
    for (let k = -5; k <= 5; k++) paint(box(x, y, 8.5, 11.5, k - 0.25, k + 0.25, ax, ay), W, W, W);
  }
  // forward arrow
  paint(Math.max(box(x, y, 3.6, 5.0, -0.12, 0.12, ax, ay), x > 5 && x < 6 ? band(y, (6 - x) * 0.45, Math.max(ax, ay)) : 0), W, W, W);
  // parking slots on the left
  for (const px of [-5, -2.5, 0, 2.5, 5]) paint(box(x, y, px - LINE_W / 2, px + LINE_W / 2, 4.4, 9.4, ax, ay), W, W, W);
  paint(box(x, y, -7.5, 7.5, 4.4 - LINE_W / 2, 4.4 + LINE_W / 2, ax, ay), W, W, W);
  // calibration checkerboards (4x4 squares of 0.4 m) in the four corners
  for (const [bx, by] of [[3.8, 3.0], [3.8, -3.0], [-3.8, 3.0], [-3.8, -3.0]]) {
    const lx = x - (bx - 0.9), ly = y - (by - 0.9);
    if (lx > -ax && ly > -ay && lx < 1.8 + ax && ly < 1.8 + ay) {
      const frame = box(lx, ly, 0, 1.8, 0, 1.8, ax, ay);
      paint(frame, 0.95, 0.95, 0.95);
      const ix = Math.floor((lx - 0.1) / 0.4), iy = Math.floor((ly - 0.1) / 0.4);
      if (ix >= 0 && iy >= 0 && ix < 4 && iy < 4 && (ix + iy) % 2 === 0) {
        paint(box(lx, ly, 0.1 + ix * 0.4, 0.5 + ix * 0.4, 0.1 + iy * 0.4, 0.5 + iy * 0.4, ax, ay), 0.05, 0.05, 0.05);
      }
    }
  }
  // the car itself (seen as a dark shape at the image borders)
  {
    const dx = x - carPose.x, dy = y - carPose.y;
    paint(box(carPose.c * dx + carPose.s * dy, -carPose.s * dx + carPose.c * dy, -2.45, 2.5, -1.0, 1.0, ax, ay), 0.1, 0.12, 0.16);
  }
  return [r, g, b];
}

// camera-frame rays through the pixel corners (u + 0.5, v + 0.5), u = 0..W, v = 0..H; the
// same for every frame of a sequence, so they are computed once per camera (NaN: no ray)
const rayCache = new Map();
function rayTable(cam) {
  const key = [cam.name, cam.model, cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy, cam.dist.join()].join('|');
  let t = rayCache.get(key);
  if (t) return t;
  const W = cam.width, H = cam.height;
  t = new Float32Array((W + 1) * (H + 1) * 3);
  for (let v = 0, k = 0; v <= H; v++) {
    for (let u = 0; u <= W; u++, k += 3) {
      const r = unprojectCam(cam, u + 0.5, v + 0.5);
      if (r) { t[k] = r[0]; t[k + 1] = r[1]; t[k + 2] = r[2]; } else t[k] = NaN;
    }
  }
  rayCache.set(key, t);
  return t;
}

// RGBA pixels of one camera's image, with the car at `car` (no DOM: also runs in a worker)
export function renderPixels(cam, car = { c: 1, s: 0, x: 0, y: 0 }) {
  carPose = car;
  const { width: W, height: H } = cam;
  const img = { data: new Uint8ClampedArray(W * H * 4) };
  const R = cam.R, C = cam.C;
  let hits = new Float64Array((W + 1) * 3); // x, y, valid  (or elevation, -, 0 for sky)
  let hitsBelow = new Float64Array((W + 1) * 3);
  const rays = rayTable(cam);
  const castRow = (v, out) => {
    for (let u = 0; u <= W; u++) {
      const k = (v * (W + 1) + u) * 3, r = [rays[k], rays[k + 1], rays[k + 2]];
      if (r[0] !== r[0]) { out[u * 3] = 0; out[u * 3 + 2] = 0; continue; }
      const dx = R[0] * r[0] + R[1] * r[1] + R[2] * r[2];
      const dy = R[3] * r[0] + R[4] * r[1] + R[5] * r[2];
      const dz = R[6] * r[0] + R[7] * r[1] + R[8] * r[2];
      if (dz < -1e-6) {
        const s = -C[2] / dz;
        out[u * 3] = C[0] + dx * s; out[u * 3 + 1] = C[1] + dy * s; out[u * 3 + 2] = 1;
      } else { out[u * 3] = dz; out[u * 3 + 2] = 0; }
    }
  };
  castRow(0, hits);
  for (let v = 0; v < H; v++) {
    castRow(v + 1, hitsBelow);
    for (let u = 0; u < W; u++) {
      const o = (v * W + u) * 4;
      let col;
      if (hits[u * 3 + 2]) {
        const x = hits[u * 3], y = hits[u * 3 + 1];
        // pixel footprint on the ground, along x and along y
        let ax = 0.005, ay = 0.005;
        if (hits[u * 3 + 5]) { ax = Math.max(ax, Math.abs(hits[u * 3 + 3] - x)); ay = Math.max(ay, Math.abs(hits[u * 3 + 4] - y)); }
        if (hitsBelow[u * 3 + 2]) { ax = Math.max(ax, Math.abs(hitsBelow[u * 3] - x)); ay = Math.max(ay, Math.abs(hitsBelow[u * 3 + 1] - y)); }
        col = ground(x, y, Math.min(ax, 3), Math.min(ay, 3));
        // distance haze
        const dist = Math.hypot(x - C[0], y - C[1]);
        const f = clamp01((dist - 25) / 40);
        col = col.map((c, i) => c + ([0.62, 0.7, 0.8][i] - c) * f);
      } else {
        const t = clamp01(hits[u * 3] * 1.5);
        col = [0.75 - 0.4 * t, 0.82 - 0.3 * t, 0.92 - 0.1 * t];
      }
      // mild vignette
      const nx = (u - cam.cx) / W, ny = (v - cam.cy) / H;
      const vig = 1 - 0.35 * (nx * nx + ny * ny);
      img.data[o] = Math.round(255 * Math.pow(clamp01(col[0] * vig), 1 / 1.6));
      img.data[o + 1] = Math.round(255 * Math.pow(clamp01(col[1] * vig), 1 / 1.6));
      img.data[o + 2] = Math.round(255 * Math.pow(clamp01(col[2] * vig), 1 / 1.6));
      img.data[o + 3] = 255;
    }
    [hits, hitsBelow] = [hitsBelow, hits];
  }
  carPose = { c: 1, s: 0, x: 0, y: 0 };
  return img.data;
}

function toCanvas(px, W, H) {
  const canvas = document.createElement('canvas');
  canvas.width = W; canvas.height = H;
  canvas.getContext('2d').putImageData(new ImageData(px, W, H), 0, 0);
  return canvas;
}

// Render every job ({cam, car}) -> pixel arrays, in parallel workers when the browser has
// them (the images are independent), else one after the other here.
async function renderAll(jobs) {
  const n = Math.min(jobs.length, Math.max(1, Math.min(8, (globalThis.navigator?.hardwareConcurrency || 2) - 1)));
  const plain = (cam) => ({ name: cam.name, model: cam.model, width: cam.width, height: cam.height, fx: cam.fx, fy: cam.fy, cx: cam.cx, cy: cam.cy,
    skew: cam.skew, dist: [...cam.dist], maxFov: cam.maxFov, R: [...cam.R], C: [...cam.C] });
  if (typeof Worker !== 'undefined' && n > 1) {
    const pool = [];
    try {
      for (let i = 0; i < n; i++) pool.push(new Worker(new URL('./demo-worker.js', import.meta.url), { type: 'module' }));
      const out = new Array(jobs.length);
      let next = 0;
      await Promise.all(pool.map((w) => new Promise((resolve, reject) => {
        const give = () => {
          if (next >= jobs.length) return resolve();
          const id = next++;
          w.postMessage({ id, cam: plain(jobs[id].cam), car: jobs[id].car });
        };
        w.onmessage = (e) => { out[e.data.id] = e.data.px; give(); };
        w.onerror = (e) => reject(e);
        give();
      })));
      return out;
    } catch (e) {
      console.warn('demo: rendering in workers failed, rendering here instead', e);
    } finally {
      for (const w of pool) w.terminate();
    }
  }
  return jobs.map((j) => renderPixels(j.cam, j.car));
}

// Visible part (longest run) of a ground segment in a camera image
function visibleRun(cam, a, b, maxRange, car = { c: 1, s: 0, x: 0, y: 0 }) {
  const N = 200;
  let best = null, cur = null;
  for (let i = 0; i <= N; i++) {
    const t = i / N;
    const P = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0];
    const px = worldToPixel(cam, P);
    const ok = px && inImage(cam, px, -25) && Math.hypot(P[0] - cam.C[0], P[1] - cam.C[1]) < maxRange &&
      !(Math.abs(car.c * (P[0] - car.x) + car.s * (P[1] - car.y)) < 2.6 && Math.abs(-car.s * (P[0] - car.x) + car.c * (P[1] - car.y)) < 1.1);
    if (ok) {
      if (!cur) cur = { t0: t, t1: t, p0: px, p1: px };
      cur.t1 = t; cur.p1 = px;
      if (!best || cur.t1 - cur.t0 > best.t1 - best.t0) best = { ...cur };
    } else cur = null;
  }
  if (!best) return null;
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]) * (best.t1 - best.t0);
  return len > 1.2 ? best : null;
}

export async function buildDemo({ sequence = false } = {}) {
  const truth = parseCalibration({ cameras: TRUE_CAMS, ...(sequence ? { frames: DEMO_FRAMES } : {}) });
  const frames = sequence ? truth.frames : [{ name: '', R: M3.I(), t: [0, 0, 0] }];
  const images = {};
  const lines = [];
  const jobs = [];
  for (const f of frames) {
    // the cameras where they are in this frame
    const cams = truth.cameras.map((cam) => ({ ...cam, ...poseInFrame(cam.rigR, cam.rigC, f) }));
    const car = { c: f.R[0], s: f.R[3], x: f.t[0], y: f.t[1] };
    const file = (cam) => (sequence ? `${f.name}/${cam.image}` : cam.image);
    for (const cam of cams) jobs.push({ file: file(cam), cam, car });
    // annotations from the true calibration (shrunk a bit so endpoints sit inside the paint)
    for (const seg of DEMO_SEGMENTS) {
      const found = [];
      for (const cam of cams) {
        const run = visibleRun(cam, seg.a, seg.b, cam.model === 'pinhole' ? 22 : 9, car);
        if (!run) continue;
        const shrink = (t0, t1, k) => t0 + (t1 - t0) * k;
        const ta = shrink(run.t0, run.t1, 0.06), tb = shrink(run.t0, run.t1, 0.94);
        const P = (t) => [seg.a[0] + (seg.b[0] - seg.a[0]) * t, seg.a[1] + (seg.b[1] - seg.a[1]) * t, 0];
        found.push({ camera: cam.name, label: seg.label, a: worldToPixel(cam, P(ta)), b: worldToPixel(cam, P(tb)), ...(sequence ? { frame: f.name } : {}) });
      }
      if (found.length >= 2 || sequence) lines.push(...found);
    }
  }
  const pixels = await renderAll(jobs);
  jobs.forEach((j, i) => { images[j.file] = toCanvas(pixels[i], j.cam.width, j.cam.height); });
  rayCache.clear();
  // a single camera's line pairs with nothing: drop labels seen only once
  const count = new Map();
  for (const l of lines) count.set(l.label, (count.get(l.label) || 0) + 1);
  const kept = lines.filter((l) => count.get(l.label) >= 2);
  // (the sequence keeps 0.01 px: far-apart frames compare copies of a line that do not overlap,
  // where 0.1 px of rounding at 9 m from a fisheye would already tilt them by ~0.2°)
  const q = sequence ? 100 : 10;
  for (const l of kept) { l.a = l.a.map((v) => Math.round(v * q) / q); l.b = l.b.map((v) => Math.round(v * q) / q); }

  // calibration handed to the user: left camera is off by 1.5 deg yaw and 1 deg pitch
  const calib = JSON.parse(JSON.stringify({ world_up: 'z', ground_height: 0, cameras: TRUE_CAMS }));
  const left = calib.cameras.find((c) => c.name === 'left');
  left.extrinsics.rpy_deg = [0, 47, 91.5];
  if (sequence) {
    for (const c of calib.cameras) c.image = `t0/${c.image}`;
    calib.frames = DEMO_FRAMES.map((f) => ({ ...f, images: Object.fromEntries(TRUE_CAMS.map((c) => [c.name, `${f.name}/${c.image}`])) }));
  }
  return { calib, images, lines: kept };
}

export { M3, DEG };
