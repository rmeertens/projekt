// Camera models, calibration parsing and geometry helpers.
// Internal conventions:
//   * World frame is right-handed with +Z up; the ground is the plane z = groundHeight.
//   * Camera frame is the OpenCV optical frame: +X right, +Y down, +Z forward.
//   * cam.R is the 3x3 rotation (row-major, 9 numbers) taking camera vectors to world vectors.
//   * cam.C is the camera centre in world coordinates.

const DEG = Math.PI / 180;

// ---------- small linear algebra (row-major 3x3 as flat arrays) ----------
export const M3 = {
  I: () => [1, 0, 0, 0, 1, 0, 0, 0, 1],
  mul(A, B) {
    const o = new Array(9);
    for (let r = 0; r < 3; r++)
      for (let c = 0; c < 3; c++)
        o[r * 3 + c] = A[r * 3] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c];
    return o;
  },
  T(A) {
    return [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];
  },
  mv(A, v) {
    return [
      A[0] * v[0] + A[1] * v[1] + A[2] * v[2],
      A[3] * v[0] + A[4] * v[1] + A[5] * v[2],
      A[6] * v[0] + A[7] * v[1] + A[8] * v[2],
    ];
  },
  rx(a) { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, c, -s, 0, s, c]; },
  ry(a) { const c = Math.cos(a), s = Math.sin(a); return [c, 0, s, 0, 1, 0, -s, 0, c]; },
  rz(a) { const c = Math.cos(a), s = Math.sin(a); return [c, -s, 0, s, c, 0, 0, 0, 1]; },
  fromQuat(w, x, y, z) {
    const n = Math.hypot(w, x, y, z) || 1;
    w /= n; x /= n; y /= n; z /= n;
    return [
      1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ];
  },
  fromRotvec(v) {
    const th = Math.hypot(v[0], v[1], v[2]);
    if (th < 1e-12) return M3.I();
    const [x, y, z] = v.map((a) => a / th);
    const c = Math.cos(th), s = Math.sin(th), C = 1 - c;
    return [
      c + x * x * C, x * y * C - z * s, x * z * C + y * s,
      y * x * C + z * s, c + y * y * C, y * z * C - x * s,
      z * x * C - y * s, z * y * C + x * s, c + z * z * C,
    ];
  },
  // R = Rz(yaw) * Ry(pitch) * Rx(roll)
  fromRPY(r, p, y) {
    return M3.mul(M3.rz(y), M3.mul(M3.ry(p), M3.rx(r)));
  },
  toRPY(R) {
    const pitch = Math.asin(Math.max(-1, Math.min(1, -R[6])));
    const roll = Math.atan2(R[7], R[8]);
    const yaw = Math.atan2(R[3], R[0]);
    return [roll, pitch, yaw];
  },
};

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
const normalize = (a) => scale(a, 1 / (norm(a) || 1));

// Body (x forward, y left, z up) <- optical (x right, y down, z forward)
const R_BODY_FROM_OPTICAL = [0, 0, 1, -1, 0, 0, 0, -1, 0];

// internal world (z up) <- user world
const WORLD_UP = {
  z: M3.I(),
  y: [1, 0, 0, 0, 0, -1, 0, 1, 0],
  '-y': [1, 0, 0, 0, 0, 1, 0, -1, 0],
};

// ---------- parsing helpers ----------
function flat(m, n) {
  if (m == null) return null;
  const f = Array.isArray(m[0]) ? m.flat() : m.slice();
  if (f.length !== n || f.some((x) => typeof x !== 'number' || !isFinite(x))) return null;
  return f;
}

function normModel(s) {
  s = String(s || 'pinhole').toLowerCase().replace(/[\s-]/g, '_');
  if (['fisheye', 'equidistant', 'kannala_brandt', 'kb', 'kb4', 'opencv_fisheye'].includes(s)) return 'fisheye';
  return 'pinhole'; // pinhole, plumb_bob, radtan, opencv, rational_polynomial, brown
}

function parseIntrinsics(cam, warn) {
  const I = cam.intrinsics || cam;
  const model = normModel(I.model || I.distortion_model || I.camera_model);
  let fx, fy, cx, cy, skew = 0;
  const K = flat(I.K || I.k || I.camera_matrix || I.matrix, 9);
  if (K) {
    [fx, skew, cx] = [K[0], K[1], K[2]];
    [fy, cy] = [K[4], K[5]];
  } else if (Array.isArray(I.intrinsics) && I.intrinsics.length >= 4) {
    [fx, fy, cx, cy] = I.intrinsics; // Kalibr style
  } else {
    fx = I.fx ?? I.f ?? I.focal_length;
    fy = I.fy ?? I.f ?? I.focal_length ?? fx;
    cx = I.cx; cy = I.cy;
    skew = I.skew ?? I.s ?? 0;
  }
  if (![fx, fy, cx, cy].every((v) => typeof v === 'number' && isFinite(v)))
    throw new Error('intrinsics need fx, fy, cx, cy (or a 3x3 "K")');
  let D = I.distortion ?? I.D ?? I.dist ?? I.dist_coeffs ?? I.distortion_coeffs ?? I.distortion_coefficients ?? [];
  if (!Array.isArray(D)) D = Object.values(D);
  D = D.flat().map(Number);
  const d = new Array(8).fill(0);
  if (model === 'pinhole') {
    // OpenCV order: k1 k2 p1 p2 [k3 [k4 k5 k6]]
    for (let i = 0; i < Math.min(8, D.length); i++) d[i] = D[i];
    if (D.length > 8) warn('only the first 8 distortion coefficients are used (k1 k2 p1 p2 k3 k4 k5 k6)');
  } else {
    for (let i = 0; i < Math.min(4, D.length); i++) d[i] = D[i];
  }
  const maxFov = (I.max_fov_deg ?? cam.max_fov_deg ?? (model === 'fisheye' ? 100 : 85)) * DEG;
  return { model, fx, fy, cx, cy, skew, dist: d, maxFov };
}

function parseRotation(E) {
  let R = flat(E.rotation_matrix || E.R || (E.rotation && (E.rotation.matrix || (Array.isArray(E.rotation) && E.rotation.length === 9 ? E.rotation : Array.isArray(E.rotation?.[0]) ? E.rotation : null))), 9);
  if (R) return R;
  const rot = E.rotation && !Array.isArray(E.rotation) ? E.rotation : E;
  if (rot.quaternion_wxyz || rot.qwxyz) {
    const [w, x, y, z] = rot.quaternion_wxyz || rot.qwxyz;
    return M3.fromQuat(w, x, y, z);
  }
  if (rot.quaternion_xyzw || rot.qxyzw) {
    const [x, y, z, w] = rot.quaternion_xyzw || rot.qxyzw;
    return M3.fromQuat(w, x, y, z);
  }
  if (rot.quaternion && typeof rot.quaternion === 'object' && !Array.isArray(rot.quaternion)) {
    const q = rot.quaternion;
    return M3.fromQuat(q.w, q.x, q.y, q.z);
  }
  if (rot.quaternion) throw new Error('ambiguous "quaternion" array: use "quaternion_wxyz" or "quaternion_xyzw" (or an object {w,x,y,z})');
  if (rot.rpy_deg) { const [r, p, y] = rot.rpy_deg; return M3.fromRPY(r * DEG, p * DEG, y * DEG); }
  if (rot.rpy_rad || rot.rpy) { const [r, p, y] = rot.rpy_rad || rot.rpy; return M3.fromRPY(r, p, y); }
  if (rot.ypr_deg) { const [y, p, r] = rot.ypr_deg; return M3.fromRPY(r * DEG, p * DEG, y * DEG); }
  if (rot.rotation_vector || rot.rvec) return M3.fromRotvec(rot.rotation_vector || rot.rvec);
  return null;
}

function parseExtrinsics(cam, defaults) {
  const E = cam.extrinsics || cam.pose || cam;
  const type = String(E.type || E.direction || defaults.extrinsics_type || 'camera_to_world').toLowerCase();
  const isW2C = /world_to_cam|w2c|world2cam|cam_from_world|camera_from_world|extrinsic$/.test(type);
  const frame = String(E.camera_frame || cam.camera_frame || defaults.camera_frame || 'opencv').toLowerCase();
  let R, t;
  const M = flat(E.matrix || E.T || E.transform || E.T_cam_world || E.T_world_cam, 16) || flat(E.matrix, 12);
  if (M) {
    R = [M[0], M[1], M[2], M[4], M[5], M[6], M[8], M[9], M[10]];
    t = [M[3], M[7], M[11]];
  } else {
    R = parseRotation(E);
    t = E.translation || E.t || E.position || E.tvec || [0, 0, 0];
    if (!Array.isArray(t)) t = [t.x, t.y, t.z];
    if (!R) throw new Error('extrinsics need a 4x4 "matrix" or a "translation" plus a rotation (rotation_matrix, quaternion_wxyz, quaternion_xyzw, rpy_deg, rotation_vector)');
  }
  // R,t map points between the user's camera frame and the user's world.
  let Rwc, C;
  if (isW2C) {
    Rwc = M3.T(R);
    C = scale(M3.mv(Rwc, t), -1);
  } else {
    Rwc = R;
    C = t;
  }
  const F = /ros|body|flu|vehicle/.test(frame) ? R_BODY_FROM_OPTICAL : M3.I();
  const W = WORLD_UP[defaults.world_up || 'z'] || M3.I();
  return {
    R: M3.mul(W, M3.mul(Rwc, F)),
    C: M3.mv(W, C),
    meta: { isW2C, frame, F, W, type: isW2C ? 'world_to_camera' : 'camera_to_world' },
  };
}

export function parseCalibration(json) {
  const warnings = [];
  const root = typeof json === 'string' ? JSON.parse(json) : json;
  let list = root.cameras ?? root;
  if (!Array.isArray(list)) {
    // object keyed by camera name
    list = Object.entries(list).filter(([, v]) => v && typeof v === 'object').map(([k, v]) => ({ name: k, ...v }));
  }
  const worldUp = String(root.world_up || 'z');
  if (!WORLD_UP[worldUp]) warnings.push(`unknown world_up "${worldUp}", using z`);
  const defaults = {
    world_up: WORLD_UP[worldUp] ? worldUp : 'z',
    camera_frame: root.camera_frame,
    extrinsics_type: root.extrinsics_type,
  };
  const cameras = list.map((c, i) => {
    const name = String(c.name ?? c.id ?? c.camera ?? `cam${i}`);
    const w = [];
    const intr = parseIntrinsics(c, (m) => w.push(m));
    let ext;
    try { ext = parseExtrinsics(c, defaults); } catch (e) { throw new Error(`${name}: ${e.message}`); }
    const width = c.width ?? c.image_width ?? c.intrinsics?.width ?? c.resolution?.[0] ?? null;
    const height = c.height ?? c.image_height ?? c.intrinsics?.height ?? c.resolution?.[1] ?? null;
    return {
      name,
      image: c.image ?? c.image_file ?? c.file ?? null,
      calibWidth: width, calibHeight: height,
      width: width ?? Math.round(intr.cx * 2), height: height ?? Math.round(intr.cy * 2),
      ...intr,
      baseIntr: { ...intr, dist: intr.dist.slice() },
      baseR: ext.R, baseC: ext.C, extMeta: ext.meta,
      R: ext.R, C: ext.C,
      nudge: { yaw: 0, pitch: 0, roll: 0, x: 0, y: 0, z: 0 },
      warnings: w,
      raw: c,
    };
  });
  const groundHeight = Number(root.ground_height ?? root.ground_z ?? 0) || 0;
  return { cameras, warnings, groundHeight, root };
}

// Re-derive intrinsics for an image of a different resolution than the calibration.
export function fitToImage(cam, w, h) {
  const b = cam.baseIntr;
  cam.width = w; cam.height = h;
  if (cam.calibWidth && cam.calibHeight && (cam.calibWidth !== w || cam.calibHeight !== h)) {
    const sx = w / cam.calibWidth, sy = h / cam.calibHeight;
    cam.fx = b.fx * sx; cam.fy = b.fy * sy; cam.cx = b.cx * sx; cam.cy = b.cy * sy; cam.skew = b.skew * sx;
    return `image is ${w}×${h} but calibration is ${cam.calibWidth}×${cam.calibHeight}; intrinsics scaled`;
  }
  Object.assign(cam, { fx: b.fx, fy: b.fy, cx: b.cx, cy: b.cy, skew: b.skew });
  return null;
}

// Apply the user's nudge: yaw about world Z (through the camera centre),
// pitch about the camera's optical X axis, roll about its optical axis; offsets in world metres.
export function applyNudge(cam) {
  const n = cam.nudge;
  cam.R = M3.mul(M3.rz(n.yaw * DEG), M3.mul(cam.baseR, M3.mul(M3.rx(-n.pitch * DEG), M3.rz(n.roll * DEG))));
  cam.C = add(cam.baseC, [n.x, n.y, n.z]);
}

export function isNudged(cam) {
  return Object.values(cam.nudge).some((v) => Math.abs(v) > 1e-12);
}

// 4x4 (row-major nested) extrinsics in the user's original conventions
export function exportExtrinsics(cam) {
  const { W, F, isW2C } = cam.extMeta;
  const Ru = M3.mul(M3.T(W), M3.mul(cam.R, M3.T(F)));
  const Cu = M3.mv(M3.T(W), cam.C);
  let R = Ru, t = Cu;
  if (isW2C) { R = M3.T(Ru); t = scale(M3.mv(R, Cu), -1); }
  const r = (v) => Math.round(v * 1e9) / 1e9;
  return [
    [r(R[0]), r(R[1]), r(R[2]), r(t[0])],
    [r(R[3]), r(R[4]), r(R[5]), r(t[1])],
    [r(R[6]), r(R[7]), r(R[8]), r(t[2])],
    [0, 0, 0, 1],
  ];
}

// ---------- projection ----------
function radialPinhole(d, r2) {
  const num = 1 + r2 * (d[0] + r2 * (d[1] + r2 * d[4]));
  const den = 1 + r2 * (d[5] + r2 * (d[6] + r2 * d[7]));
  return num / den;
}
function thetaD(d, th) {
  const t2 = th * th;
  return th * (1 + t2 * (d[0] + t2 * (d[1] + t2 * (d[2] + t2 * d[3]))));
}

// camera-frame point (or direction) -> pixel [u, v], or null if not imageable
export function projectCam(cam, p) {
  const d = cam.dist;
  let xd, yd;
  if (cam.model === 'pinhole') {
    if (p[2] <= 1e-9) return null;
    const x = p[0] / p[2], y = p[1] / p[2];
    const r2 = x * x + y * y, r = Math.sqrt(r2);
    if (Math.atan(r) > cam.maxFov) return null;
    const rad = radialPinhole(d, r2);
    // reject the region where the radial polynomial folds back
    const r1 = r * 1.002 + 1e-4;
    if (r1 * radialPinhole(d, r1 * r1) <= r * rad) return null;
    xd = x * rad + 2 * d[2] * x * y + d[3] * (r2 + 2 * x * x);
    yd = y * rad + d[2] * (r2 + 2 * y * y) + 2 * d[3] * x * y;
  } else {
    const r = Math.hypot(p[0], p[1]);
    const th = Math.atan2(r, p[2]);
    if (th > cam.maxFov) return null;
    const td = thetaD(d, th);
    if (thetaD(d, th * 1.002 + 1e-4) <= td) return null;
    const s = r > 1e-12 ? td / r : 1 / p[2];
    xd = p[0] * s; yd = p[1] * s;
  }
  return [cam.fx * xd + cam.skew * yd + cam.cx, cam.fy * yd + cam.cy];
}

// pixel -> unit ray in the camera frame (or null)
export function unprojectCam(cam, u, v) {
  const d = cam.dist;
  const yd = (v - cam.cy) / cam.fy;
  const xd = (u - cam.cx - cam.skew * yd) / cam.fx;
  if (cam.model === 'pinhole') {
    let x = xd, y = yd;
    for (let i = 0; i < 30; i++) {
      const r2 = x * x + y * y;
      const rad = radialPinhole(d, r2);
      const dx = 2 * d[2] * x * y + d[3] * (r2 + 2 * x * x);
      const dy = d[2] * (r2 + 2 * y * y) + 2 * d[3] * x * y;
      const nx = (xd - dx) / rad, ny = (yd - dy) / rad;
      if (!isFinite(nx) || !isFinite(ny)) return null;
      if (Math.abs(nx - x) < 1e-12 && Math.abs(ny - y) < 1e-12) { x = nx; y = ny; break; }
      x = nx; y = ny;
    }
    return normalize([x, y, 1]);
  }
  const tdTarget = Math.hypot(xd, yd);
  if (tdTarget < 1e-12) return [0, 0, 1];
  let th = Math.min(tdTarget, 3);
  for (let i = 0; i < 20; i++) {
    const t2 = th * th;
    const f = thetaD(d, th) - tdTarget;
    const df = 1 + t2 * (3 * d[0] + t2 * (5 * d[1] + t2 * (7 * d[2] + t2 * 9 * d[3])));
    const step = f / df;
    th -= step;
    if (Math.abs(step) < 1e-12) break;
  }
  if (!isFinite(th) || th < 0 || th > Math.PI) return null;
  const s = Math.sin(th) / tdTarget;
  return [xd * s, yd * s, Math.cos(th)];
}

export function worldToCam(cam, P) {
  return M3.mv(M3.T(cam.R), sub(P, cam.C));
}

export function worldToPixel(cam, P) {
  return projectCam(cam, worldToCam(cam, P));
}

export function pixelRayWorld(cam, u, v) {
  const r = unprojectCam(cam, u, v);
  return r ? M3.mv(cam.R, r) : null;
}

// pixel -> point on the plane z = h, or null if the ray does not hit it in front of the camera
export function pixelToGround(cam, u, v, h) {
  const d = pixelRayWorld(cam, u, v);
  if (!d || Math.abs(d[2]) < 1e-9) return null;
  const s = (h - cam.C[2]) / d[2];
  if (s <= 0) return null;
  return add(cam.C, scale(d, s));
}

export function inImage(cam, px, margin = 0) {
  return px && px[0] >= -margin && px[1] >= -margin && px[0] <= cam.width + margin && px[1] <= cam.height + margin;
}

// Image-space curve of the straight 3D segment between the rays through pixels a and b.
// Independent of extrinsics: interpolates the two ray directions along the great circle.
export function segmentCurve(cam, a, b, n = 32) {
  const da = unprojectCam(cam, a[0], a[1]);
  const db = unprojectCam(cam, b[0], b[1]);
  if (!da || !db) return [a, b];
  const om = Math.acos(Math.max(-1, Math.min(1, da[0] * db[0] + da[1] * db[1] + da[2] * db[2])));
  if (om < 1e-6) return [a, b];
  const pts = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const s0 = Math.sin((1 - t) * om) / Math.sin(om), s1 = Math.sin(t * om) / Math.sin(om);
    const p = projectCam(cam, add(scale(da, s0), scale(db, s1)));
    if (p) pts.push(p);
  }
  return pts.length >= 2 ? pts : [a, b];
}

// Compare two ground segments (2D). Returns angle (deg) and perpendicular distances (m).
export function compareSegments(A, B) {
  const dir = (s) => {
    const dx = s[1][0] - s[0][0], dy = s[1][1] - s[0][1];
    const L = Math.hypot(dx, dy);
    return L > 1e-6 ? [dx / L, dy / L, L] : null;
  };
  const da = dir(A), db = dir(B);
  if (!da || !db) return null;
  const dot = Math.abs(da[0] * db[0] + da[1] * db[1]);
  const angle = Math.acos(Math.min(1, dot)) / DEG;
  const perp = (p, s, d) => Math.abs(d[0] * (p[1] - s[0][1]) - d[1] * (p[0] - s[0][0]));
  const ds = [perp(B[0], A, da), perp(B[1], A, da), perp(A[0], B, db), perp(A[1], B, db)];
  return {
    angle,
    meanDist: ds.reduce((a, b) => a + b, 0) / 4,
    maxDist: Math.max(...ds),
    lenA: da[2], lenB: db[2],
  };
}

export { DEG, sub, add, scale, norm, normalize };
