// Camera models, calibration parsing and geometry helpers.
// Internal conventions:
//   * World frame is right-handed with +Z up; the ground is the plane z = groundHeight.
//   * Camera frame is the OpenCV optical frame: +X right, +Y down, +Z forward.
//   * cam.R is the 3x3 rotation (row-major, 9 numbers) taking camera vectors to world vectors.
//   * cam.C is the camera centre in world coordinates.
//   * Sequences: the calibration places cameras on the rig (vehicle); each frame has a
//     rig -> world pose (odometry). cam.rigR / cam.rigC hold the (nudged) pose on the rig,
//     cam.framePose the current frame's pose, and cam.R / cam.C their composition.
//     The world is the rig frame of the first frame, so the ground is z = groundHeight there.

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
      R: ext.R, C: ext.C, rigR: ext.R, rigC: ext.C, framePose: null,
      nudge: { yaw: 0, pitch: 0, roll: 0, x: 0, y: 0, z: 0 },
      intrNudge: { fx: 0, fy: 0, cx: 0, cy: 0 },
      imgScale: [1, 1],
      warnings: w,
      raw: c,
    };
  });
  const groundHeight = Number(root.ground_height ?? root.ground_z ?? 0) || 0;
  let frames = [];
  try { frames = parseFrames(root.frames ?? root.sequence, defaults.world_up, warnings); } catch (e) { throw new Error(`frames: ${e.message}`); }
  return { cameras, warnings, groundHeight, root, frames };
}

// One rig -> world pose: a 4x4 "matrix", or "position" plus a rotation (any form the
// extrinsics take, or just "yaw_deg"). type "world_to_rig" gives the inverse.
function parseRigPose(p) {
  if (!p || typeof p !== 'object') return { R: M3.I(), t: [0, 0, 0] };
  let R, t;
  const M = flat(p.matrix || p.T || p.transform || p.T_world_rig || p.T_world_vehicle, 16) || flat(p.matrix, 12);
  if (M) {
    R = [M[0], M[1], M[2], M[4], M[5], M[6], M[8], M[9], M[10]];
    t = [M[3], M[7], M[11]];
  } else {
    R = parseRotation(p);
    if (!R) {
      const yaw = p.yaw_deg != null ? p.yaw_deg * DEG : p.yaw_rad ?? p.yaw ?? p.heading ?? 0;
      R = M3.rz(+yaw || 0);
    }
    t = p.position ?? p.translation ?? p.t ?? p.xyz ?? [p.x ?? 0, p.y ?? 0, p.z ?? 0];
    if (!Array.isArray(t)) t = [t.x ?? 0, t.y ?? 0, t.z ?? 0];
    t = [+t[0] || 0, +t[1] || 0, +t[2] || 0];
  }
  if (/world_to|w2r|inverse/.test(String(p.type || '').toLowerCase())) { R = M3.T(R); t = scale(M3.mv(R, t), -1); }
  return { R, t };
}

// frames: [{ name, pose, images: { camera: file } }] -> poses relative to the first frame,
// in the internal z-up axes
export function parseFrames(list, worldUp = 'z', warnings = []) {
  if (list == null) return [];
  if (!Array.isArray(list)) list = Object.entries(list).map(([name, v]) => ({ name, ...v }));
  const W = WORLD_UP[worldUp] || M3.I();
  const names = new Set();
  const raw = list.map((f, i) => {
    let name = String(f.name ?? f.id ?? f.timestamp ?? f.stamp ?? `frame${i}`);
    if (names.has(name)) { warnings.push(`duplicate frame name "${name}"`); name = `${name}#${i}`; }
    names.add(name);
    const { R, t } = parseRigPose(f.pose ?? f.odometry ?? f.T_world_rig ?? f.T_world_vehicle ?? f.vehicle_pose ?? f.rig_pose ?? f);
    if (R.some((v) => !isFinite(v)) || t.some((v) => !isFinite(v))) throw new Error(`${name}: invalid pose`);
    // user world -> internal axes (the rig axes follow the same world_up convention)
    const Ri = M3.mul(W, M3.mul(R, M3.T(W))), ti = M3.mv(W, t);
    let images = f.images ?? f.cameras ?? {};
    if (Array.isArray(images)) images = Object.fromEntries(images.map((x) => [x.camera ?? x.name, x.image ?? x.file ?? x.path]));
    images = Object.fromEntries(Object.entries(images).filter(([, v]) => typeof v === 'string'));
    // optional per-camera rig poses: cameras that fire at slightly different times see the
    // rig where it was at their own timestamp
    const cams = {};
    for (const [cam, cp] of Object.entries(f.camera_poses ?? f.poses ?? {})) {
      const q = parseRigPose(cp);
      cams[cam] = { R: M3.mul(W, M3.mul(q.R, M3.T(W))), t: M3.mv(W, q.t) };
    }
    return { name, R: Ri, t: ti, images, cams, time: f.time ?? f.timestamp ?? f.stamp ?? null };
  });
  if (!raw.length) return [];
  // odometry without height (nuScenes zeroes it): every frame at the same z while the rig tilts
  const tilt = (R) => Math.acos(Math.max(-1, Math.min(1, R[8])));
  const noHeight = raw.length > 1 && raw.every((f) => Math.abs(f.t[2] - raw[0].t[2]) < 1e-6) && raw.some((f) => tilt(f.R) > 0.001);
  // Such a rig still drives along its own ground plane, so the height follows from the tilt:
  // each step's rise is what keeps the displacement in the plane (mean normal of its two ends).
  if (noHeight) {
    const rise = (a, b) => { const n = [a.R[2] + b.R[2], a.R[5] + b.R[5], a.R[8] + b.R[8]]; return -(n[0] * (b.t[0] - a.t[0]) + n[1] * (b.t[1] - a.t[1])) / n[2]; };
    let z = raw[0].t[2];
    const zs = raw.map((f, i) => (i ? (z += rise(raw[i - 1], f)) : z));
    raw.forEach((f, i) => {
      for (const p of Object.values(f.cams)) p.t = [p.t[0], p.t[1], zs[i] + rise(f, p)];
      f.t = [f.t[0], f.t[1], zs[i]]; f.heightFromTilt = true;
    });
  }
  // express everything in the first frame's rig frame (odometry often has a far-away origin)
  const R0T = M3.T(raw[0].R), t0 = raw[0].t;
  const rel = (p) => ({ R: M3.mul(R0T, p.R), t: M3.mv(R0T, sub(p.t, t0)) });
  const out = raw.map((f) => ({ ...f, ...rel(f), cams: Object.fromEntries(Object.entries(f.cams).map(([k, p]) => [k, rel(p)])) }));
  out.origin = { R: raw[0].R, t: t0, W }; // to write a moved pose back (rigPoseOut)
  return out;
}

// a frame pose { R, t } (relative to the first frame) as it is written in a calibration's "pose"
export function rigPoseOut(p, origin) {
  const { R: R0, t: t0, W } = origin, WT = M3.T(W);
  const q = quatFromR(M3.mul(WT, M3.mul(M3.mul(R0, p.R), W))), t = M3.mv(WT, add(M3.mv(R0, p.t), t0));
  return { position: t.map((v) => rnd(v, 5)), quaternion_wxyz: q.map((v) => rnd(v, 8)) };
}

// a camera's world pose in a frame (frame = {R, t, cams?} or null for the rig itself);
// name: the camera, for a frame with per-camera poses
export function poseInFrame(rigR, rigC, f, name) {
  if (!f) return { R: rigR, C: rigC };
  const p = (name != null && f.cams?.[name]) || f;
  return { R: M3.mul(p.R, rigR), C: add(M3.mv(p.R, rigC), p.t) };
}

// Re-derive intrinsics for an image of a different resolution than the calibration.
export function fitToImage(cam, w, h) {
  cam.width = w; cam.height = h;
  let msg = null;
  cam.imgScale = [1, 1];
  if (cam.calibWidth && cam.calibHeight && (cam.calibWidth !== w || cam.calibHeight !== h)) {
    cam.imgScale = [w / cam.calibWidth, h / cam.calibHeight];
    msg = `image is ${w}×${h} but calibration is ${cam.calibWidth}×${cam.calibHeight}; intrinsics scaled`;
  }
  applyIntrinsics(cam);
  return msg;
}

// effective intrinsics = (calibration values + user tweak) scaled to the loaded image
export function applyIntrinsics(cam) {
  const b = cam.baseIntr, n = cam.intrNudge, [sx, sy] = cam.imgScale;
  cam.fx = (b.fx + n.fx) * sx; cam.fy = (b.fy + n.fy) * sy;
  cam.cx = (b.cx + n.cx) * sx; cam.cy = (b.cy + n.cy) * sy;
  cam.skew = b.skew * sx;
}

// Apply the user's nudge: yaw about world Z (through the camera centre),
// pitch about the camera's optical X axis, roll about its optical axis; offsets in world metres.
export function nudgedPose(baseR, baseC, n) {
  return {
    R: M3.mul(M3.rz(n.yaw * DEG), M3.mul(baseR, M3.mul(M3.rx(-n.pitch * DEG), M3.rz(n.roll * DEG)))),
    C: add(baseC, [n.x, n.y, n.z]),
  };
}
export function applyNudge(cam) {
  const { R, C } = nudgedPose(cam.baseR, cam.baseC, cam.nudge);
  cam.rigR = R; cam.rigC = C;
  ({ R: cam.R, C: cam.C } = poseInFrame(R, C, cam.framePose, cam.name));
  applyIntrinsics(cam);
}

const nz = (o) => Object.values(o).some((v) => Math.abs(v) > 1e-12);
export const isExtrNudged = (cam) => nz(cam.nudge);
export const isIntrNudged = (cam) => nz(cam.intrNudge);
export const isNudged = (cam) => isExtrNudged(cam) || isIntrNudged(cam);

// roll/pitch/yaw (deg) of the camera body (x forward, y left, z up) in the internal z-up world
export function bodyRPYdeg(cam) {
  return M3.toRPY(M3.mul(cam.rigR ?? cam.R, M3.T(R_BODY_FROM_OPTICAL))).map((v) => v / DEG);
}

// 4x4 (row-major nested) extrinsics in the user's original conventions
export function exportExtrinsics(cam) {
  const { W, F, isW2C } = cam.extMeta;
  const Ru = M3.mul(M3.T(W), M3.mul(cam.rigR ?? cam.R, M3.T(F)));
  const Cu = M3.mv(M3.T(W), cam.rigC ?? cam.C);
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

// ---------- writing a corrected calibration in the user's own format ----------
export function quatFromR(R) {
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = R;
  const tr = m00 + m11 + m22;
  let w, x, y, z;
  if (tr > 0) { const S = Math.sqrt(tr + 1) * 2; w = 0.25 * S; x = (m21 - m12) / S; y = (m02 - m20) / S; z = (m10 - m01) / S; }
  else if (m00 > m11 && m00 > m22) { const S = Math.sqrt(1 + m00 - m11 - m22) * 2; w = (m21 - m12) / S; x = 0.25 * S; y = (m01 + m10) / S; z = (m02 + m20) / S; }
  else if (m11 > m22) { const S = Math.sqrt(1 + m11 - m00 - m22) * 2; w = (m02 - m20) / S; x = (m01 + m10) / S; y = 0.25 * S; z = (m12 + m21) / S; }
  else { const S = Math.sqrt(1 + m22 - m00 - m11) * 2; w = (m10 - m01) / S; x = (m02 + m20) / S; y = (m12 + m21) / S; z = 0.25 * S; }
  return [w, x, y, z];
}
const rnd = (v, d = 9) => Math.round(v * 10 ** d) / 10 ** d;

function shapeMatrix(orig, rows) {
  // rows: nested matrix to write; keep the original's nesting / size where possible
  const flatRows = rows.flat();
  if (Array.isArray(orig) && !Array.isArray(orig[0])) return orig.length === 12 ? rows.slice(0, 3).flat() : orig.length === 9 ? flatRows.slice(0, 9) : flatRows;
  if (Array.isArray(orig) && orig.length === 3 && rows.length === 4) return rows.slice(0, 3);
  return rows;
}

function writeExtrinsics(raw, cam) {
  const M = exportExtrinsics(cam);
  const R = [M[0][0], M[0][1], M[0][2], M[1][0], M[1][1], M[1][2], M[2][0], M[2][1], M[2][2]];
  const t = [M[0][3], M[1][3], M[2][3]];
  const E = raw.extrinsics || raw.pose || raw;
  for (const k of ['matrix', 'T', 'transform', 'T_cam_world', 'T_world_cam']) {
    if (E[k] != null && Array.isArray(E[k]) && E[k].flat().length >= 12) { E[k] = shapeMatrix(E[k], M); return; }
  }
  const tk = ['translation', 't', 'position', 'tvec'].find((k) => E[k] != null) || 'translation';
  E[tk] = Array.isArray(E[tk]) || E[tk] == null ? t : { ...E[tk], x: t[0], y: t[1], z: t[2] };
  const R3 = [R.slice(0, 3), R.slice(3, 6), R.slice(6, 9)];
  const holder = E.rotation && typeof E.rotation === 'object' && !Array.isArray(E.rotation) ? E.rotation : E;
  let q = quatFromR(R);
  const matchSign = (orig) => { if (orig[0] * q[0] + orig[1] * q[1] + orig[2] * q[2] + orig[3] * q[3] < 0) q = q.map((v) => -v); };
  const rpy = M3.toRPY(R);
  if (E.rotation_matrix != null) E.rotation_matrix = shapeMatrix(E.rotation_matrix, R3);
  else if (E.R != null) E.R = shapeMatrix(E.R, R3);
  else if (Array.isArray(E.rotation)) E.rotation = shapeMatrix(E.rotation, R3);
  else if (holder !== E && holder.matrix != null) holder.matrix = shapeMatrix(holder.matrix, R3);
  else if (holder.quaternion_wxyz || holder.qwxyz) {
    const k = holder.quaternion_wxyz ? 'quaternion_wxyz' : 'qwxyz';
    matchSign(holder[k]); holder[k] = q.map((v) => rnd(v));
  } else if (holder.quaternion_xyzw || holder.qxyzw) {
    const k = holder.quaternion_xyzw ? 'quaternion_xyzw' : 'qxyzw';
    const o = holder[k]; matchSign([o[3], o[0], o[1], o[2]]); holder[k] = [q[1], q[2], q[3], q[0]].map((v) => rnd(v));
  } else if (holder.quaternion && typeof holder.quaternion === 'object') {
    const o = holder.quaternion; matchSign([o.w, o.x, o.y, o.z]);
    holder.quaternion = { w: rnd(q[0]), x: rnd(q[1]), y: rnd(q[2]), z: rnd(q[3]) };
  } else if (holder.rpy_deg) holder.rpy_deg = rpy.map((v) => rnd(v / DEG, 6));
  else if (holder.rpy_rad) holder.rpy_rad = rpy.map((v) => rnd(v));
  else if (holder.rpy) holder.rpy = rpy.map((v) => rnd(v));
  else if (holder.ypr_deg) holder.ypr_deg = [rpy[2], rpy[1], rpy[0]].map((v) => rnd(v / DEG, 6));
  else if (holder.rotation_vector || holder.rvec) {
    if (q[0] < 0) q = q.map((v) => -v);
    const vn = Math.hypot(q[1], q[2], q[3]);
    const ang = 2 * Math.atan2(vn, q[0]);
    const rv = vn > 1e-12 ? [q[1], q[2], q[3]].map((v) => rnd((v / vn) * ang)) : [0, 0, 0];
    holder[holder.rotation_vector ? 'rotation_vector' : 'rvec'] = rv;
  } else E.rotation_matrix = R3;
}

function writeIntrinsics(raw, cam) {
  const I = raw.intrinsics || raw;
  const b = cam.baseIntr, n = cam.intrNudge;
  const fx = rnd(b.fx + n.fx, 6), fy = rnd(b.fy + n.fy, 6), cx = rnd(b.cx + n.cx, 6), cy = rnd(b.cy + n.cy, 6);
  const kk = ['K', 'k', 'camera_matrix', 'matrix'].find((k) => Array.isArray(I[k]) && I[k].flat().length === 9);
  if (kk) {
    const K = I[kk];
    if (Array.isArray(K[0])) { K[0][0] = fx; K[0][2] = cx; K[1][1] = fy; K[1][2] = cy; }
    else { K[0] = fx; K[2] = cx; K[4] = fy; K[5] = cy; }
  } else if (Array.isArray(I.intrinsics)) {
    I.intrinsics = [fx, fy, cx, cy, ...I.intrinsics.slice(4)];
  } else {
    const fKey = ['f', 'focal_length'].find((k) => I[k] != null && I.fx == null);
    if (fKey && Math.abs(fx - fy) < 1e-9) I[fKey] = fx;
    else { if (fKey) delete I[fKey]; I.fx = fx; I.fy = fy; }
    I.cx = cx; I.cy = cy;
  }
}

export function calibCameraList(root) {
  const list = root.cameras ?? root;
  if (Array.isArray(list)) return list;
  return Object.values(list).filter((v) => v && typeof v === 'object');
}

// Returns a copy of the user's calibration with the nudges written back in place,
// keeping the original representation (matrix / quaternion / rpy / K / fx...).
export function correctedCalibration(rootText, cams) {
  const root = JSON.parse(rootText);
  const list = calibCameraList(root);
  cams.forEach((cam, i) => {
    const raw = list[i];
    if (!raw) return;
    if (isExtrNudged(cam)) writeExtrinsics(raw, cam);
    if (isIntrNudged(cam)) writeIntrinsics(raw, cam);
  });
  return root;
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
    // Newton on the distortion function (numeric Jacobian, step halving): the usual fixed-point
    // iteration stalls on strong distortion (wide lenses, rational model) at the image edge
    const dist = (x, y) => {
      const r2 = x * x + y * y, rad = radialPinhole(d, r2);
      return [x * rad + 2 * d[2] * x * y + d[3] * (r2 + 2 * x * x), y * rad + d[2] * (r2 + 2 * y * y) + 2 * d[3] * x * y];
    };
    let x = xd, y = yd, f = dist(x, y), ex = f[0] - xd, ey = f[1] - yd, err = ex * ex + ey * ey;
    for (let i = 0; i < 50 && err > 1e-24; i++) {
      const h = 1e-6, fx = dist(x + h, y), fy = dist(x, y + h);
      const a = (fx[0] - f[0]) / h, b = (fy[0] - f[0]) / h, c = (fx[1] - f[1]) / h, e = (fy[1] - f[1]) / h;
      const det = a * e - b * c;
      if (!isFinite(det) || Math.abs(det) < 1e-12) break;
      const sx = (e * ex - b * ey) / det, sy = (a * ey - c * ex) / det;
      let t = 1, done = true;
      for (; t > 1e-4; t /= 2) {
        const g = dist(x - t * sx, y - t * sy), gx = g[0] - xd, gy = g[1] - yd, ge = gx * gx + gy * gy;
        if (ge < err) { x -= t * sx; y -= t * sy; f = g; ex = gx; ey = gy; err = ge; done = false; break; }
      }
      if (done) break;
    }
    if (!(err < 1e-12)) return null; // no ray distorts to this pixel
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

// The ground a camera sees (h = ground_height, in the rig's frame). Without frames: the plane
// z = h. In a sequence one flat plane at the first frame's height puts each frame's paint
// elsewhere when the road climbs (a camera 10 cm too high over the ground moves paint 10 m away
// by ~60 cm), so groundOpts.mode picks the ground of a sequence:
//   'path'  one road surface for every frame, along the rig's path: near each frame it is that
//           frame's ground plane (z = h of the rig, tilted with it), blended between frames
//           along the path. Shared by all frames, so the same paint lands on the same spot
//   'rig'   each frame its own plane: z = h of the rig in that frame (includes body pitch / roll)
//   'flat'  the plane z = h for every frame
// setGroundPath(frames, h) stores the path for 'path'.
export const groundOpts = { mode: 'path', path: null };
export function setGroundPath(frames, h) {
  const pts = [];
  for (const f of frames || []) {
    if (!f?.R || f.implicit) continue;
    const n = [f.R[2], f.R[5], f.R[8]], g = add(f.t, scale(n, h)); // the ground under the rig origin
    const last = pts[pts.length - 1];
    if (last && Math.hypot(g[0] - last[0], g[1] - last[1]) < 0.5) continue; // standing still: one point
    pts.push([g[0], g[1], g[2], ...n, n[0] * g[0] + n[1] * g[1] + n[2] * g[2]]); // x y z, plane nx ny nz d
  }
  groundOpts.path = pts.length ? pts : null;
  groundOpts.h = h;
}
// height of the path surface at (x, y): on the nearest path segment, the blend of its two ends'
// ground planes by the position along it (past the ends: the end's plane)
const plZ = (q, x, y) => (q[6] - q[3] * x - q[4] * y) / q[5];
export function pathZ(P, x, y) {
  if (P.length === 1) return plZ(P[0], x, y);
  let best = Infinity, z = 0;
  for (let i = 0; i + 1 < P.length; i++) {
    const a = P[i], b = P[i + 1], dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy;
    const t = Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / L2));
    const ex = a[0] + dx * t - x, ey = a[1] + dy * t - y, d = ex * ex + ey * ey; // (squared: Math.hypot is slow)
    if (d < best - 1e-9) { best = d; z = (1 - t) * plZ(a, x, y) + t * plZ(b, x, y); }
  }
  return z;
}
// a camera's pose in its frame (per-camera pose if the frame has one), or null
export function camFramePose(cam) {
  const f = cam?.framePose;
  return f ? (cam.name != null && f.cams?.[cam.name]) || f : null;
}
// the ground of a frame pose p as a function (x, y) -> z, plus a GPU description:
// {z, mode: 0 plane / 1 path, plane: [nx, ny, nz, d] (n·X = d)}
export function groundFor(p, h) {
  if (p?.R && groundOpts.mode === 'rig') {
    const n = [p.R[2], p.R[5], p.R[8]], d = h + n[0] * p.t[0] + n[1] * p.t[1] + n[2] * p.t[2];
    return { z: (x, y) => (d - n[0] * x - n[1] * y) / n[2], mode: 0, plane: [...n, d] };
  }
  if (p && groundOpts.mode === 'path' && groundOpts.path) {
    const P = groundOpts.path;
    return { z: (x, y) => pathZ(P, x, y), mode: 1, plane: [0, 0, 1, h] };
  }
  return { z: () => h, mode: 0, plane: [0, 0, 1, h] };
}
export const groundOf = (cam, h) => groundFor(camFramePose(cam), h);
export const onGround = (cam, h, x, y) => [x, y, groundOf(cam, h).z(x, y)];

// where the ray C + s·d (s > 0) meets the ground z(x, y), or null (Newton on s; exact for a plane)
export function rayToGround(C, d, z) {
  const f = (s) => C[2] + s * d[2] - z(C[0] + s * d[0], C[1] + s * d[1]);
  if (Math.abs(d[2]) < 1e-12) return null;
  let s = (z(C[0], C[1]) - C[2]) / d[2];
  for (let it = 0; it < 8 && isFinite(s); it++) {
    const e = 1e-3, fs = f(s), df = (f(s + e) - fs) / e;
    if (Math.abs(df) < 1e-12) return null;
    const s1 = s - fs / df;
    if (Math.abs(s1 - s) < 1e-7) { s = s1; break; }
    s = s1;
  }
  if (!(s > 0) || !isFinite(s)) return null;
  return [C[0] + s * d[0], C[1] + s * d[1], C[2] + s * d[2]];
}

// pixel -> point on the camera's ground (above), or null if the ray does not hit it in front
export function pixelToGround(cam, u, v, h) {
  const d = pixelRayWorld(cam, u, v);
  return d ? rayToGround(cam.C, d, groundOf(cam, h).z) : null;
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

// How much less precisely a ground point is known at horizontal distance d (m) from the camera
// that sees it: 1 close by, ×2 at d = D, growing with d² as the ground footprint of a pixel or
// of a small angle error does. A far line still constrains (strongly: it is long and far from
// the pivot), but needs not agree to the centimetre. D <= 0: no scaling.
export const rangeScale = (d, D) => (D > 0 ? 1 + (d / D) ** 2 : 1);
// for something seen by two cameras at distances da and db
export const pairScale = (da, db, D) => Math.sqrt((rangeScale(da, D) ** 2 + rangeScale(db, D) ** 2) / 2);

export { DEG, sub, add, scale, norm, normalize };
