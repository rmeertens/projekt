// Writes examples/starter-kit/reference/all_formats.json: the starter kit's front camera
// described in every supported convention. Each entry must parse to the same pose.
//   node tools/build_format_reference.mjs
import fs from 'fs';
import { parseCalibration, M3, quatFromR } from '../js/camera.js';

const kit = new URL('../examples/starter-kit/', import.meta.url);
const src = JSON.parse(fs.readFileSync(new URL('calibration.json', kit)));
const front = src.cameras.find((c) => c.name === 'front');
const cam = parseCalibration({ cameras: [front] }).cameras[0];
const R = cam.R, C = cam.C;                      // optical camera -> z-up world
const Rt = M3.T(R), t = M3.mv(Rt, C).map((v) => -v); // world -> optical camera
const r = (v) => Math.round(v * 1e9) / 1e9;
const rows3 = (m) => [m.slice(0, 3), m.slice(3, 6), m.slice(6, 9)].map((x) => x.map(r));
const mat4 = (m, tr) => [[...m.slice(0, 3), tr[0]], [...m.slice(3, 6), tr[1]], [...m.slice(6, 9), tr[2]], [0, 0, 0, 1]].map((x) => x.map(r));
const q = quatFromR(R), qw = quatFromR(Rt);
const rotvec = (qq) => { if (qq[0] < 0) qq = qq.map((v) => -v); const n = Math.hypot(qq[1], qq[2], qq[3]); const a = 2 * Math.atan2(n, qq[0]); return [qq[1], qq[2], qq[3]].map((v) => r((v / n) * a)); };
const I = front.intrinsics;
const K = [[I.fx, 0, I.cx], [0, I.fy, I.cy], [0, 0, 1]];
const base = { width: front.width, height: front.height };

const cameras = [
  { name: 'ros_translation_rpy', _note: 'ROS camera body frame (x forward, y left, z up), pose of the camera in the world, roll/pitch/yaw in degrees, R = Rz(yaw)*Ry(pitch)*Rx(roll)',
    ...base, intrinsics: { model: 'fisheye', fx: I.fx, fy: I.fy, cx: I.cx, cy: I.cy, distortion: I.distortion }, extrinsics: front.extrinsics },
  { name: 'opencv_camera_to_world_matrix', _note: 'OpenCV optical frame (x right, y down, z forward); 4x4 camera-to-world; intrinsics as a nested K',
    ...base, intrinsics: { model: 'fisheye', K, distortion: I.distortion }, extrinsics: { type: 'camera_to_world', camera_frame: 'opencv', matrix: mat4(R, C) } },
  { name: 'opencv_world_to_camera_matrix', _note: '4x4 world-to-camera (the usual "extrinsic matrix" [R|t]); intrinsics as a flat K',
    ...base, intrinsics: { model: 'fisheye', K: K.flat(), distortion: I.distortion }, extrinsics: { type: 'world_to_camera', camera_frame: 'opencv', matrix: mat4(Rt, t) } },
  { name: 'opencv_rvec_tvec', _note: 'What cv2.solvePnP / calibrateCamera return: world-to-camera rotation vector + translation',
    ...base, intrinsics: { model: 'fisheye', camera_matrix: K, distortion: I.distortion }, extrinsics: { type: 'world_to_camera', camera_frame: 'opencv', rotation_vector: rotvec(qw), translation: t.map(r) } },
  { name: 'quaternion_wxyz', _note: 'camera-to-world, quaternion in w, x, y, z order',
    ...base, intrinsics: { model: 'fisheye', fx: I.fx, fy: I.fy, cx: I.cx, cy: I.cy, distortion: I.distortion }, extrinsics: { type: 'camera_to_world', camera_frame: 'opencv', translation: C.map(r), quaternion_wxyz: q.map(r) } },
  { name: 'quaternion_xyzw', _note: 'camera-to-world, quaternion in x, y, z, w order (ROS / Eigen coeffs / scipy)',
    ...base, intrinsics: { model: 'kannala_brandt', intrinsics: [I.fx, I.fy, I.cx, I.cy], distortion_coeffs: I.distortion }, extrinsics: { type: 'camera_to_world', camera_frame: 'opencv', translation: C.map(r), quaternion_xyzw: [q[1], q[2], q[3], q[0]].map(r) } },
  { name: 'rotation_matrix', _note: 'camera-to-world, 3x3 rotation matrix + camera position',
    ...base, intrinsics: { model: 'fisheye', fx: I.fx, fy: I.fy, cx: I.cx, cy: I.cy, distortion: I.distortion }, extrinsics: { type: 'camera_to_world', camera_frame: 'opencv', translation: C.map(r), rotation_matrix: rows3(R) } },
];
const out = {
  _readme: 'Every camera below is the SAME physical camera (the starter kit\'s "front"), written in a different supported convention. Load this file in Projekt: all frustums coincide. Keys starting with "_" are ignored.',
  world_up: 'z', ground_height: 0, cameras,
};
// self-check
for (const c of parseCalibration(out).cameras) {
  const e = Math.max(...c.R.map((v, i) => Math.abs(v - R[i])), ...c.C.map((v, i) => Math.abs(v - C[i])), Math.abs(c.fx - cam.fx), Math.abs(c.cx - cam.cx));
  if (e > 1e-6) throw new Error(`${c.name} differs by ${e}`);
}
fs.writeFileSync(new URL('reference/all_formats.json', kit), JSON.stringify(out, null, 2) + '\n');
console.log(`wrote ${cameras.length} equivalent cameras`);
