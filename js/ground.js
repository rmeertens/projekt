// GPU ground projection: every fragment of the ground plane is projected into
// every camera (with its distortion model) and the images are blended.
import * as THREE from 'three';
import { groundOf, groundOpts } from './camera.js';

const MAXP = 32; // path points for a sequence's ground surface (more are subsampled)

export const BLEND_MODES = {
  average: 0,
  tinted: 1,
  checker: 2,
  nearest: 3,
  difference: 4,
  fade: 5,
  diffall: 6,
};

const VERT = /* glsl */ `
varying vec3 vWorld;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

function fragSource(N, accum = false) {
  let s = /* glsl */ `
precision highp float;${accum ? '\n#define ACCUM' : ''}
varying vec3 vWorld;
#define N ${N}
uniform mat4 uW2C[N];
uniform vec4 uK[N];       // fx fy cx cy
uniform float uSkew[N];
uniform vec4 uDa[N];
uniform vec4 uDb[N];
uniform float uModel[N];  // 0 pinhole, 1 fisheye
uniform float uFov[N];
uniform vec2 uSize[N];
uniform float uOn[N];
uniform vec3 uCol[N];
uniform vec3 uPos[N];
uniform vec4 uPlane[N];   // the camera's ground: plane n.xyz, d (n·X = d); n = 0: the path surface
uniform vec3 uPath[${MAXP}];  // ground points along the rig's path (see pathZ in camera.js)
uniform vec4 uPathPl[${MAXP}]; // and the ground plane there: n.xyz, d
uniform int uPathN;
uniform float uMaxRange;
uniform int uMode;
uniform int uA;
uniform int uB;
uniform float uChecker;
uniform float uFade;
uniform float uGrp[N];    // 0 / 1: which side of an A/B comparison (frame comparison)
uniform int uGroups;      // 1: A/B modes compare group 0 with group 1 instead of camera A with B
uniform vec3 uBg;
`;
  for (let i = 0; i < N; i++) s += `uniform sampler2D uTex${i};\n`;
  s += /* glsl */ `
float radialP(vec4 Da, vec4 Db, float r2) {
  float num = 1.0 + r2 * (Da.x + r2 * (Da.y + r2 * Db.x));
  float den = 1.0 + r2 * (Db.y + r2 * (Db.z + r2 * Db.w));
  return num / den;
}
float thetaD(vec4 Da, float th) {
  float t2 = th * th;
  return th * (1.0 + t2 * (Da.x + t2 * (Da.y + t2 * (Da.z + t2 * Da.w))));
}
// returns pixel coordinate; ok = 0 if not imageable
vec2 projectPix(vec3 p, vec4 K, float skew, vec4 Da, vec4 Db, float model, float fov, out float ok) {
  ok = 0.0;
  float xd, yd;
  if (model < 0.5) {
    if (p.z <= 1e-5) return vec2(0.0);
    float x = p.x / p.z, y = p.y / p.z;
    float r2 = x * x + y * y, r = sqrt(r2);
    if (atan(r) > fov) return vec2(0.0);
    float rad = radialP(Da, Db, r2);
    float r1 = r * 1.002 + 1e-4;
    if (r1 * radialP(Da, Db, r1 * r1) <= r * rad) return vec2(0.0);
    xd = x * rad + 2.0 * Da.z * x * y + Da.w * (r2 + 2.0 * x * x);
    yd = y * rad + Da.z * (r2 + 2.0 * y * y) + 2.0 * Da.w * x * y;
  } else {
    float r = length(p.xy);
    float th = atan(r, p.z);
    if (th > fov) return vec2(0.0);
    float td = thetaD(Da, th);
    if (thetaD(Da, th * 1.002 + 1e-4) <= td) return vec2(0.0);
    float s = r > 1e-9 ? td / r : 1.0 / p.z;
    xd = p.x * s; yd = p.y * s;
  }
  ok = 1.0;
  return vec2(K.x * xd + skew * yd + K.z, K.y * yd + K.w);
}
float lum(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
// height of the path surface at q (pathZ in camera.js): on the nearest path segment, the blend
// of its ends' ground planes by the position along it
float plZ(vec4 p, vec2 q) { return (p.w - p.x * q.x - p.y * q.y) / p.z; }
float pathZ(vec2 q) {
  if (uPathN < 1) return 0.0;
  if (uPathN == 1) return plZ(uPathPl[0], q);
  float best = 1e20, z = 0.0;
  for (int i = 0; i < ${MAXP - 1}; i++) {
    if (i >= uPathN - 1) break;
    vec3 a = uPath[i], b = uPath[i + 1];
    vec2 ab = b.xy - a.xy;
    float t = clamp(dot(q - a.xy, ab) / dot(ab, ab), 0.0, 1.0);
    float d = length(a.xy + ab * t - q);
    if (d < best - 1e-6) { best = d; z = mix(plZ(uPathPl[i], q), plZ(uPathPl[i + 1], q), t); }
  }
  return z;
}
`;
  for (let i = 0; i < N; i++) {
    s += /* glsl */ `
vec4 cam${i}(vec3 w0, float pz, out float wt) {
  wt = 0.0;
  if (uOn[${i}] < 0.5) return vec4(0.0);
  // the point of this camera's ground under w0 (in a sequence: see groundOf in camera.js)
  vec4 pl = uPlane[${i}];
  vec3 w = vec3(w0.xy, pl.z == 0.0 ? pz : (pl.w - pl.x * w0.x - pl.y * w0.y) / pl.z);
  float dist = length(w.xy - uPos[${i}].xy);
  if (dist > uMaxRange) return vec4(0.0);
  vec3 pc = (uW2C[${i}] * vec4(w, 1.0)).xyz;
  float ok;
  vec2 px = projectPix(pc, uK[${i}], uSkew[${i}], uDa[${i}], uDb[${i}], uModel[${i}], uFov[${i}], ok);
  vec2 sz = uSize[${i}];
  if (ok < 0.5 || px.x < 0.0 || px.y < 0.0 || px.x > sz.x || px.y > sz.y) return vec4(0.0);
  float edge = min(min(px.x, sz.x - px.x), min(px.y, sz.y - px.y)) / (0.12 * min(sz.x, sz.y));
  wt = clamp(edge, 0.02, 1.0) * mix(1.0, 0.15, dist / uMaxRange);
  return texture2D(uTex${i}, vec2(px.x / sz.x, 1.0 - px.y / sz.y));
}`;
  }
  s += /* glsl */ `
// the two sides of an A/B mode: cameras A and B, or the blend of group 0 and of group 1
void pickAB(vec4 c[N], float wt[N], out vec3 ca, out vec3 cb, out bool ha, out bool hb) {
  ca = vec3(0.0); cb = vec3(0.0); ha = false; hb = false;
  float wa = 0.0, wb = 0.0;
  for (int i = 0; i < N; i++) {
    if (wt[i] <= 0.0) continue;
    if (uGroups == 1) {
      if (uGrp[i] < 0.5) { ca += c[i].rgb * wt[i]; wa += wt[i]; } else { cb += c[i].rgb * wt[i]; wb += wt[i]; }
    } else {
      if (i == uA) { ca = c[i].rgb; wa = 1.0; }
      if (i == uB) { cb = c[i].rgb; wb = 1.0; }
    }
  }
  ha = wa > 0.0; hb = wb > 0.0;
  if (ha) ca /= wa;
  if (hb) cb /= wb;
}
void main() {
  vec3 w = vWorld;
  vec4 c[N];
  float wt[N];
  float pz = uPathN > 0 ? pathZ(w.xy) : 0.0;
`;
  for (let i = 0; i < N; i++) s += `  c[${i}] = cam${i}(w, pz, wt[${i}]);\n`;
  s += /* glsl */ `
  float sw = 0.0; int nValid = 0;
  for (int i = 0; i < N; i++) { sw += wt[i]; if (wt[i] > 0.0) nValid++; }
#ifdef ACCUM
  // accumulation pass (several passes add up into a float target): weighted colour sum and
  // weight sum; average, or tinted with each instance's colour (uMode 1)
  vec3 acc = vec3(0.0);
  for (int i = 0; i < N; i++) acc += (uMode == 1 ? lum(c[i].rgb) * uCol[i] * 1.25 : c[i].rgb) * wt[i];
  gl_FragColor = vec4(acc, sw);
  return;
#endif
  if (nValid == 0) { gl_FragColor = vec4(uBg, 1.0); return; }
  vec3 col = vec3(0.0);
  if (uMode == 0) {
    for (int i = 0; i < N; i++) col += c[i].rgb * wt[i];
    col /= sw;
  } else if (uMode == 1) {
    for (int i = 0; i < N; i++) col += lum(c[i].rgb) * uCol[i] * wt[i];
    col = col / sw * 1.25;
  } else if (uMode == 2) {
    float tile = floor(w.x / uChecker) + floor(w.y / uChecker);
    int k = int(mod(tile, float(nValid)));
    int j = 0;
    for (int i = 0; i < N; i++) {
      if (wt[i] > 0.0) { if (j == k) col = c[i].rgb; j++; }
    }
  } else if (uMode == 3) {
    float best = 1e9;
    for (int i = 0; i < N; i++) {
      float d = length(w.xy - uPos[i].xy);
      if (wt[i] > 0.0 && d < best) { best = d; col = c[i].rgb; }
    }
  } else if (uMode == 6) {
    // every overlap: grey where the cameras agree; where one camera sees more paint than the
    // others there, its own colour
    if (nValid < 2) {
      for (int i = 0; i < N; i++) col += c[i].rgb * wt[i];
      col = vec3(lum(col / sw) * 0.18);
    } else {
      float m = 0.0;
      for (int i = 0; i < N; i++) if (wt[i] > 0.0) m += lum(c[i].rgb);
      m /= float(nValid);
      col = vec3(m * 0.35);
      for (int i = 0; i < N; i++) if (wt[i] > 0.0) col += max(lum(c[i].rgb) - m, 0.0) * uCol[i] * 2.6;
    }
  } else if (uMode == 5) {
    // fade from camera A to camera B where both see the ground
    vec3 ca = vec3(0.0), cb = vec3(0.0); bool ha = false, hb = false;
    pickAB(c, wt, ca, cb, ha, hb);
    if (ha && hb) col = mix(ca, cb, uFade);
    else {
      for (int i = 0; i < N; i++) col += c[i].rgb * wt[i];
      col = vec3(lum(col / sw) * 0.18);
    }
  } else {
    vec3 ca = vec3(0.0), cb = vec3(0.0); bool ha = false, hb = false;
    pickAB(c, wt, ca, cb, ha, hb);
    float la = lum(ca), lb = lum(cb);
    if (ha && hb) {
      // red = only in A, cyan = only in B, grey = agreement
      float m = 0.5 * (la + lb);
      col = vec3(m * 0.35) + vec3(max(la - lb, 0.0), max(lb - la, 0.0), max(lb - la, 0.0)) * 2.2;
    } else {
      for (int i = 0; i < N; i++) col += c[i].rgb * wt[i];
      col = vec3(lum(col / sw) * 0.18);
    }
  }
  gl_FragColor = vec4(col, 1.0);
}`;
  return s;
}

const placeholder = new THREE.DataTexture(new Uint8Array([40, 40, 40, 255]), 1, 1);
placeholder.needsUpdate = true;

// accum: a pass that adds (Σ colour·weight, Σ weight) into a float render target
export function createGroundMaterial(N, { accum = false } = {}) {
  if (N === 0) return new THREE.MeshBasicMaterial({ color: 0x1b1f27 });
  const uniforms = {
    uW2C: { value: Array.from({ length: N }, () => new THREE.Matrix4()) },
    uK: { value: Array.from({ length: N }, () => new THREE.Vector4()) },
    uSkew: { value: new Array(N).fill(0) },
    uDa: { value: Array.from({ length: N }, () => new THREE.Vector4()) },
    uDb: { value: Array.from({ length: N }, () => new THREE.Vector4()) },
    uModel: { value: new Array(N).fill(0) },
    uFov: { value: new Array(N).fill(1.5) },
    uSize: { value: Array.from({ length: N }, () => new THREE.Vector2(1, 1)) },
    uOn: { value: new Array(N).fill(0) },
    uCol: { value: Array.from({ length: N }, () => new THREE.Vector3(1, 1, 1)) },
    uPos: { value: Array.from({ length: N }, () => new THREE.Vector3()) },
    uPlane: { value: Array.from({ length: N }, () => new THREE.Vector4(0, 0, 1, 0)) },
    uPath: { value: Array.from({ length: MAXP }, () => new THREE.Vector3()) },
    uPathPl: { value: Array.from({ length: MAXP }, () => new THREE.Vector4(0, 0, 1, 0)) },
    uPathN: { value: 0 },
    uMaxRange: { value: 20 },
    uMode: { value: 0 },
    uA: { value: 0 },
    uB: { value: 1 },
    uChecker: { value: 1 },
    uFade: { value: 0.5 },
    uGrp: { value: new Array(N).fill(0) },
    uGroups: { value: 0 },
    uBg: { value: new THREE.Vector3(0.105, 0.12, 0.15) },
  };
  for (let i = 0; i < N; i++) uniforms[`uTex${i}`] = { value: placeholder };
  const mat = new THREE.ShaderMaterial({ uniforms, vertexShader: VERT, fragmentShader: fragSource(N, accum) });
  if (accum) Object.assign(mat, {
    blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
    blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor, depthTest: false, depthWrite: false,
  });
  return mat;
}

// shows an accumulated ground mosaic (see accum above): colour = Σ colour·weight / Σ weight.
// uRect: the ground area the mosaic covers (x0, y0, width, height in metres)
export function createMosaicMaterial(texture) {
  return new THREE.ShaderMaterial({
    uniforms: { uAcc: { value: texture }, uRect: { value: new THREE.Vector4(0, 0, 1, 1) }, uBg: { value: new THREE.Vector3(0.105, 0.12, 0.15) } },
    vertexShader: VERT,
    fragmentShader: /* glsl */ `
precision highp float;
varying vec3 vWorld;
uniform sampler2D uAcc;
uniform vec4 uRect;
uniform vec3 uBg;
void main() {
  vec2 uv = (vWorld.xy - uRect.xy) / uRect.zw;
  vec4 a = texture2D(uAcc, clamp(uv, 0.0, 1.0));
  gl_FragColor = a.a > 1e-3 && uv == clamp(uv, 0.0, 1.0) ? vec4(a.rgb / a.a, 1.0) : vec4(uBg, 1.0);
}`,
  });
}

const hexToVec = (hex) => {
  const c = new THREE.Color(hex);
  return new THREE.Vector3(...c.toArray()); // raw sRGB values, written straight to the canvas
};

// cams: [{cam, texture, color, visible, group}]; group (0 / 1) is used when settings.groups is set
export function updateGroundMaterial(mat, cams, settings) {
  if (!mat.isShaderMaterial) return;
  const u = mat.uniforms;
  cams.forEach(({ cam, texture, color, visible, group = 0 }, i) => {
    u.uGrp.value[i] = group;
    const Rt = [cam.R[0], cam.R[3], cam.R[6], cam.R[1], cam.R[4], cam.R[7], cam.R[2], cam.R[5], cam.R[8]];
    const C = cam.C;
    const t = [
      -(Rt[0] * C[0] + Rt[1] * C[1] + Rt[2] * C[2]),
      -(Rt[3] * C[0] + Rt[4] * C[1] + Rt[5] * C[2]),
      -(Rt[6] * C[0] + Rt[7] * C[1] + Rt[8] * C[2]),
    ];
    u.uW2C.value[i].set(Rt[0], Rt[1], Rt[2], t[0], Rt[3], Rt[4], Rt[5], t[1], Rt[6], Rt[7], Rt[8], t[2], 0, 0, 0, 1);
    u.uK.value[i].set(cam.fx, cam.fy, cam.cx, cam.cy);
    u.uSkew.value[i] = cam.skew || 0;
    const d = cam.dist;
    if (cam.model === 'pinhole') {
      u.uDa.value[i].set(d[0], d[1], d[2], d[3]);
      u.uDb.value[i].set(d[4], d[5], d[6], d[7]);
    } else {
      u.uDa.value[i].set(d[0], d[1], d[2], d[3]);
      u.uDb.value[i].set(0, 0, 0, 0);
    }
    u.uModel.value[i] = cam.model === 'fisheye' ? 1 : 0;
    u.uFov.value[i] = cam.maxFov;
    u.uSize.value[i].set(cam.width, cam.height);
    u.uOn.value[i] = visible && texture ? 1 : 0;
    u.uCol.value[i].copy(hexToVec(color));
    u.uPos.value[i].set(C[0], C[1], C[2]);
    const gr = groundOf(cam, settings.groundZ ?? 0);
    if (gr.mode === 1) u.uPlane.value[i].set(0, 0, 0, 0); else u.uPlane.value[i].set(...gr.plane);
    u[`uTex${i}`].value = texture || placeholder;
  });
  // the path surface (subsampled to MAXP points, ends kept)
  const P = groundOpts.mode === 'path' ? groundOpts.path : null;
  u.uPathN.value = P ? Math.min(P.length, MAXP) : 0;
  if (P) for (let k = 0; k < u.uPathN.value; k++) {
    const q = P[P.length <= MAXP ? k : Math.round((k * (P.length - 1)) / (MAXP - 1))];
    u.uPath.value[k].set(q[0], q[1], q[2]);
    u.uPathPl.value[k].set(q[3], q[4], q[5], q[6]);
  }
  u.uMaxRange.value = settings.maxRange;
  u.uMode.value = BLEND_MODES[settings.blend] ?? 0;
  u.uA.value = settings.camA;
  u.uB.value = settings.camB;
  u.uChecker.value = settings.checker;
  u.uFade.value = settings.fade ?? 0.5;
  u.uGroups.value = settings.groups ? 1 : 0;
}
