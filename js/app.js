import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import {
  parseCalibration, fitToImage, applyNudge, isNudged, bodyRPYdeg, correctedCalibration, calibCameraList, rigPoseOut,
  worldToPixel, pixelToGround, segmentCurve, compareSegments, inImage, unprojectCam, projectCam, M3, poseInFrame,
  groundOpts, setGroundPath, groundFor, groundOf, onGround, rayToGround, pixelRayWorld, pairScale,
} from './camera.js';
import { imageRGBA, luminance, groundRaster, edgePoints, detectLines, matchSegments, edgeCandidates, snapToEdge, refineInImage } from './lines.js';
import { autoCalibrate, estimateHeights, movePose, PARAMS } from './optimize.js';
import { IMAGE_RE, mimeOf, readZip, filesFromDataTransfer, encodeBundle, decodeBundle, compressImage, blobToDataURL } from './io.js';
import { createGroundMaterial, updateGroundMaterial, createMosaicMaterial } from './ground.js';
import { looksLikeMcap } from './mcap.js';
import { matchGroundPoints, groundCorners } from './points.js';
import { pointLists, xfeatCorners } from './xfeat.js';
import { directAlign, polyMask } from './direct.js';

THREE.ColorManagement.enabled = false; // raw colours everywhere: camera pixels go to the screen untouched

const COLORS = ['#ff5b5b', '#4fc3f7', '#7ee07e', '#ffca3a', '#c084fc', '#ff8fd1', '#5eead4', '#fb923c', '#a3e635', '#93c5fd', '#f472b6', '#fde047'];
const MAX_CAMS = 12;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// ---------------------------------------------------------------- state
function implicitFrame() { return { name: '', R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0], images: {}, implicit: true }; }
const state = {
  cams: [], // {cam, color, visible, imageKey, texture, open}
  images: new Map(), // key -> {name, source, width, height}
  assign: {}, // camera name -> image key (manual)
  lines: [], // {camera, label, a:[u,v], b:[u,v], frame?}  (frame: frame name; none = the first frame)
  frames: [implicitFrame()], // sequence: [{name, R, t, images}] rig -> world poses (see camera.js); one implicit frame without
  frame: 0, // current frame
  cmpFrame: -1, // frame compared with the current one in the preview (-1: none)
  cmpCalib: false, // preview compares the initial calibration (no adjustments) with the adjusted one
  allFrames: false, // preview projects every frame of the sequence at once (a baked mosaic)
  selectedLabel: null,
  selectedLine: null,
  multiSel: new Set(), // several lines selected with the Select tool's box
  tool: (() => { try { return localStorage.getItem('projekt.tool') || 'draw'; } catch { return 'draw'; } })(),
  activeCam: 0,
  hover: null,
  drawMode: false,
  autoLabel: 'L1', // the label the app put in the "Line label" field itself
  bevDraw: null,
  road: [], // outlines of flat road on the ground ({ pts: [[x, y], …], cut } each; cut: left out): the Texture tab compares only there
  roadDraft: null, roadMode: false,
  pendingLocked: null,
  calibRootText: '',
  settings: {
    blend: 'average', camA: 0, camB: 1, checker: 1, maxRange: 15, groundZ: 0, groundMode: 'auto', up: 'x', gridStep: 1,
    grid: true, imgGrid: false, frustums: true, labels: true, previewLines: true, thrAngle: 1, thrDist: 0.05, farD: 10, layout: 'split',
    imgMode: 'raw', rectFov: 160, matchTol: 0.4, alignPoints: false, heights: true, maxPoints: 100, snap: true, fade: 0.5, showDet: false,
    det: null, // line detection parameters, see DET_FIELDS
  },
  tab: 'preview',
};

// line detection parameters. min/max bound typed values; the slider spans smin..smax
// (log: logarithmic slider, for values that matter by their ratio)
const DET_FIELDS = [
  { key: 'method', label: 'Method', def: 'hough', options: [
    ['hough', 'Hough transform (oriented)'], ['lsd', 'Region growing (LSD-style)'], ['chains', 'Edge chains (EDLines-style)'], ['ransac', 'RANSAC'],
  ], help: 'How straight edges are found among the edge points of each camera\'s bird\'s-eye raster. Hough: every point votes for the lines through it; finds long, faint and dashed lines, can merge clutter into a line. Region growing: neighbouring pixels with the same gradient direction form a rectangle that must be densely filled; few false lines from texture. Edge chains: edge points are linked along each edge and split into straight pieces; follows edges exactly, fast. RANSAC: lines through random pairs of nearby edge points, best supported first; robust to clutter. All are followed by the same refinement in the image and matching.' },
  { key: 'ptMethod', label: 'Ground points', def: 'hessian', options: [
    ['shi', 'Shi-Tomasi corners'], ['harris', 'Harris corners'], ['foerstner', 'Förstner (corners, sub-cell)'], ['fast', 'FAST-9'], ['dog', 'Blobs (difference of Gaussians)'], ['sift', 'SIFT detector (scale-space extrema)'], ['hessian', 'Hessian blobs (SURF-style)'], ['xfeat', 'XFeat (neural network, 14 MB download)'],
  ], help: 'What Find points looks for in each camera\'s bird\'s-eye raster before matching it between cameras by how the ground around it looks. Shi-Tomasi and Harris: corners (paint corners, dash ends, cracks). Förstner: the same corners, moved to where the edges around them meet. FAST-9: corners and ends of thin marks, by brightness on a circle. Blobs: spots lighter or darker than their surroundings (studs, manholes, dash ends). SIFT detector: such spots at several sizes, without those on edges. Hessian blobs: the blob measure SURF is built on. XFeat: a small neural network (2024) that scores every cell as a keypoint; it downloads 14 MB the first time and runs on your machine. On the example sequences Hessian blobs gave the best camera calibration by a small margin; the others are within noise of each other.' },
  { key: 'stripes', label: 'Paint stripes only', def: false, help: 'Keep an edge only if an opposite edge runs parallel to it on its light side (the two sides of a painted line, a dash or a crosswalk bar). Drops shadow edges, kerbs, car outlines and patches of different asphalt.' },
  { key: 'stripeMax', label: 'Max. stripe width (m)', def: 0.6, step: 0.05, min: 0.08, max: 3, smin: 0.1, smax: 1.5, help: 'With Paint stripes only: the widest painted stripe (distance between its two edges) to accept.' },
  { key: 'cell', label: 'Ground cell (m)', def: 0.05, step: 0.005, min: 0.02, max: 0.25, smin: 0.02, smax: 0.2, log: true, help: 'Edges are searched in a bird\'s-eye raster of each camera with cells of this size. Smaller: finer but slower and noisier.' },
  { key: 'range', label: 'Search range (m)', def: 14, step: 1, min: 2, max: 80, smin: 2, smax: 40, help: 'Only ground within this distance of each camera is searched (also limited by Max range).' },
  { key: 'minPx', label: 'Min. image pixels per cell', def: 0.5, step: 0.05, min: 0.05, max: 20, smin: 0.05, smax: 10, log: true, help: 'Ground cells covered by fewer image pixels than this (far away, too blurry) are skipped.' },
  { key: 'minThr', label: 'Min. edge contrast', def: 0.02, step: 0.001, min: 0.002, max: 0.5, smin: 0.002, smax: 0.3, log: true, help: 'Weakest light/dark step (in 0–1 brightness) that counts as an edge. Raise it to ignore faint texture.' },
  { key: 'minLen', label: 'Min. line length (m)', def: 1.0, step: 0.1, min: 0.2, max: 20, smin: 0.2, smax: 6, help: 'Shorter straight edges are ignored.' },
  { key: 'maxGap', label: 'Max. gap in a line (m)', def: 0.3, step: 0.05, min: 0, max: 5, smin: 0, smax: 2, help: 'Gaps up to this length (worn paint, dashes) are bridged within one line.' },
  { key: 'maxRms', label: 'Max. straightness error (m)', def: 0.04, step: 0.005, min: 0.005, max: 0.5, smin: 0.005, smax: 0.2, log: true, help: 'Largest RMS distance of the edge points from the fitted straight line.' },
  { key: 'maxLines', label: 'Max. lines per camera', def: 80, step: 5, min: 1, max: 500, smin: 5, smax: 300, help: 'At most this many lines are kept per camera (strongest first).' },
  { key: 'searchM', label: 'Refine search (± m)', def: 0.08, step: 0.01, min: 0.01, max: 0.5, smin: 0.01, smax: 0.3, help: 'How far across a line the sub-pixel refinement in the original image looks for the edge. Also used when snapping.' },
  { key: 'refine', label: 'Refine in the original image', def: true, help: 'Move detected lines onto the exact edge in the camera image (sub-pixel). Off: keep the raster position.' },
  { key: 'maxGroups', label: 'Max. paired lines', def: 100, step: 10, min: 10, max: 1000, smin: 10, smax: 400, group: 'match', help: 'Find all lines keeps at most this many lines seen by two or more cameras: the most useful first (painted stripes, long, spread over every pair of cameras, every direction and the area).' },
  { key: 'angTol', label: 'Match angle ≤ (°)', def: 4, step: 0.5, min: 0.5, max: 30, smin: 0.5, smax: 15, group: 'match', help: 'Largest angle between two cameras\' copies of a line to pair them (auto-propose).' },
];
const tabLayout = { preview: 'split', lines: '2d', align: 'split', texture: '2d' }; // 2D/3D layout per tab
const detDefaults = () => Object.fromEntries(DET_FIELDS.map((f) => [f.key, f.def]));
state.settings.det = detDefaults();
try { Object.assign(state.settings.det, JSON.parse(localStorage.getItem('projekt.det') || '{}')); } catch {}

// ---------------------------------------------------------------- three.js setup
const viewport = $('viewport');
const glCanvas = $('gl');
const overlay = $('overlay');
const octx = overlay.getContext('2d');
const renderer = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: true });
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x0b0d12);
const maxAniso = renderer.capabilities.getMaxAnisotropy();

const scene = new THREE.Scene();
let groundMat = createGroundMaterial(0);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), groundMat);
scene.add(ground);
const gridObj = new THREE.Group();
scene.add(gridObj);
const frustumObj = new THREE.Group();
scene.add(frustumObj);

const cam2d = new THREE.OrthographicCamera(-10, 10, 10, -10, 0.1, 5000);
const cam3d = new THREE.PerspectiveCamera(50, 1, 0.05, 5000);
cam3d.up.set(0, 0, 1);
cam3d.layers.enable(1);
let view2dHeight = 30;
let controls2d, controls3d;

function makeControls2d() {
  controls2d?.dispose();
  const t = controls2d ? controls2d.target.clone() : new THREE.Vector3();
  cam2d.up.set(...(state.settings.up === 'x' ? [1, 0, 0] : [0, 1, 0]));
  cam2d.position.set(t.x, t.y, state.settings.groundZ + 1000);
  cam2d.lookAt(t.x, t.y, state.settings.groundZ);
  controls2d = new OrbitControls(cam2d, $('pane2d'));
  controls2d.target.copy(t);
  controls2d.enableRotate = false;
  controls2d.screenSpacePanning = true;
  controls2d.zoomToCursor = true;
  controls2d.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
  controls2d.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_PAN };
  controls2d.addEventListener('change', requestRender);
  controls2d.update();
}
controls3d = new OrbitControls(cam3d, $('pane3d'));
controls3d.addEventListener('change', requestRender);
controls3d.enableDamping = false;
makeControls2d();

let renderQueued = false;
function requestRender() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => { renderQueued = false; render(); });
}

function paneRects() {
  const W = viewport.clientWidth, H = viewport.clientHeight;
  const L = state.settings.layout;
  const r = {};
  if (L === '2d') r['2d'] = { x: 0, y: 0, w: W, h: H };
  else if (L === '3d') r['3d'] = { x: 0, y: 0, w: W, h: H };
  else { const h = Math.floor(W / 2); r['2d'] = { x: 0, y: 0, w: h, h: H }; r['3d'] = { x: h, y: 0, w: W - h, h: H }; }
  return r;
}

function layoutPanes() {
  const rects = paneRects();
  for (const k of ['2d', '3d']) {
    const el = $('pane' + k), r = rects[k];
    el.style.display = r ? 'block' : 'none';
    if (r) Object.assign(el.style, { left: r.x + 'px', top: r.y + 'px', width: r.w + 'px', height: r.h + 'px' });
  }
}

function render() {
  const W = viewport.clientWidth, H = viewport.clientHeight;
  if (!W || !H) return; // tab without the 2D/3D view
  const size = renderer.getSize(new THREE.Vector2());
  if (size.x !== W || size.y !== H) renderer.setSize(W, H, false);
  const dpr = renderer.getPixelRatio();
  if (overlay.width !== Math.round(W * dpr) || overlay.height !== Math.round(H * dpr)) {
    overlay.width = Math.round(W * dpr); overlay.height = Math.round(H * dpr);
  }
  if (bakeDirty && allFramesOn()) { bakeDirty = false; bakeAllFrames(); }
  renderer.setScissorTest(true);
  renderer.setScissor(0, 0, W, H); renderer.setViewport(0, 0, W, H); renderer.clear();
  const rects = paneRects();
  for (const [k, r] of Object.entries(rects)) {
    const cam = k === '2d' ? cam2d : cam3d;
    const aspect = r.w / Math.max(1, r.h);
    if (cam.isOrthographicCamera) {
      cam.top = view2dHeight / 2; cam.bottom = -view2dHeight / 2;
      cam.left = -view2dHeight * aspect / 2; cam.right = view2dHeight * aspect / 2;
    } else cam.aspect = aspect;
    cam.updateProjectionMatrix();
    renderer.setViewport(r.x, H - r.y - r.h, r.w, r.h);
    renderer.setScissor(r.x, H - r.y - r.h, r.w, r.h);
    renderer.render(scene, cam);
  }
  renderer.setScissorTest(false);
  drawOverlay(rects, dpr);
}

new ResizeObserver(() => { layoutPanes(); requestRender(); }).observe(viewport);

// ---------------------------------------------------------------- scene content
function sceneBounds() {
  if (!state.cams.length) return { cx: 0, cy: 0, ext: 20 };
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  // every camera in every frame of a sequence
  for (const f of state.frames.length ? state.frames : [null]) for (const { cam } of state.cams) {
    const C = f ? poseInFrame(cam.rigR, cam.rigC, f, cam.name).C : cam.C;
    x0 = Math.min(x0, C[0]); x1 = Math.max(x1, C[0]); y0 = Math.min(y0, C[1]); y1 = Math.max(y1, C[1]);
  }
  return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, ext: Math.max(x1 - x0, y1 - y0) + 2 * state.settings.maxRange };
}

// Ground: in a sequence the ground follows the rig's path (or each frame's pose): groundOf /
// groundFor in camera.js. The views draw on the current frame's ground, curGround().
// auto: the path surface (odometry without height gets its heights from the tilt in parseFrames)
const groundModeUsed = () => state.settings.groundMode !== 'auto' ? state.settings.groundMode : 'path';
function syncGround() {
  groundOpts.mode = groundModeUsed();
  const hint = $('ground-mode-hint');
  if (hint) hint.textContent = !multiFrame() ? '' : state.settings.groundMode === 'auto'
    ? (state.frames.some((f) => f.heightFromTilt) ? 'auto: follows the path (the odometry has no height: worked out from the vehicle\'s tilt)' : 'auto: follows the path') : '';
  setGroundPath(state.frames, state.settings.groundZ);
}
const frameGround = (k) => { const f = state.frames[k]; return groundFor(f && !f.implicit ? f : null, state.settings.groundZ); };
const curGround = () => frameGround(state.frame);
// a point (x, y) on a camera's ground
const gp = (cam, x, y) => onGround(cam, state.settings.groundZ, x, y);
// where a three.js ray meets the current ground
const rayGround = (ray) => rayToGround(ray.origin.toArray(), ray.direction.toArray(), curGround().z);
// shape the ground mesh and grid to the current frame's ground (flat without a sequence)
function placeGround() {
  const z = curGround().z, flat = curGround().mode === 0 && z(0, 0) === z(1, 0) && z(0, 0) === z(0, 1);
  const pos = ground.geometry.attributes.position, { x: px, y: py } = ground.position;
  for (let i = 0; i < pos.count; i++) pos.setZ(i, z(pos.getX(i) + px, pos.getY(i) + py));
  pos.needsUpdate = true;
  ground.geometry.computeBoundingSphere();
  for (const obj of gridObj.children) {
    const a = obj.userData.flat, p = obj.geometry.attributes.position;
    if (!a) continue;
    for (let i = 0; i < p.count; i++) p.setZ(i, flat ? a[i * 3 + 2] : z(a[i * 3], a[i * 3 + 1]) + 0.005);
    p.needsUpdate = true;
  }
  requestRender();
}

function rebuildGround() {
  bakeDirty = true;
  syncGround();
  const { cx, cy, ext } = sceneBounds();
  const g = state.settings.groundZ;
  ground.geometry.dispose();
  ground.geometry = new THREE.PlaneGeometry(ext, ext, 96, 96); // (vertices follow the ground: placeGround)
  ground.position.set(cx, cy, 0);

  gridObj.clear();
  if (state.settings.grid) {
    const step = Math.max(0.05, state.settings.gridStep);
    const half = ext / 2;
    const minor = [], major = [];
    const n0x = Math.ceil((cx - half) / step), n1x = Math.floor((cx + half) / step);
    const n0y = Math.ceil((cy - half) / step), n1y = Math.floor((cy + half) / step);
    // on a ground that is not flat (sequences) the lines are cut into pieces that follow it
    const pieces = multiFrame() && groundModeUsed() !== 'flat' ? Math.max(1, Math.min(60, Math.round(ext / 1.5))) : 1;
    const seg = (arr, x0, y0, x1, y1) => {
      for (let k = 0; k < pieces; k++) arr.push(x0 + ((x1 - x0) * k) / pieces, y0 + ((y1 - y0) * k) / pieces, g, x0 + ((x1 - x0) * (k + 1)) / pieces, y0 + ((y1 - y0) * (k + 1)) / pieces, g);
    };
    if (((n1x - n0x) + (n1y - n0y)) * pieces < 40000) {
      for (let i = n0x; i <= n1x; i++) seg(i % 5 ? minor : major, i * step, cy - half, i * step, cy + half);
      for (let i = n0y; i <= n1y; i++) seg(i % 5 ? minor : major, cx - half, i * step, cx + half, i * step);
    }
    const mk = (arr, color, opacity) => {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3));
      geo.userData = {};
      const o = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false }));
      o.userData.flat = arr.slice();
      return o;
    };
    gridObj.add(mk(minor, 0xffffff, 0.12), mk(major, 0xffffff, 0.28));
    const axes = mk([0, 0, g, 2, 0, g], 0xff4444, 1);
    const axesY = mk([0, 0, g, 0, 2, g], 0x44ff44, 1);
    gridObj.add(axes, axesY);
    gridObj.position.z = 0.002;
  }
  placeGround();
}

function rebuildFrustums() {
  frustumObj.clear();
  frustumObj.visible = state.settings.frustums;
  const { ext } = sceneBounds();
  const L = Math.min(2, Math.max(0.35, ext * 0.025));
  for (const c of state.cams) {
    const cam = c.cam;
    const nu = 16, nv = 10;
    const pos = [], uv = [];
    const center = unprojectCam(cam, cam.cx, cam.cy) || [0, 0, 1];
    for (let j = 0; j <= nv; j++) {
      for (let i = 0; i <= nu; i++) {
        const u = (i / nu) * cam.width, v = (j / nv) * cam.height;
        let r = unprojectCam(cam, u, v) || center;
        if (cam.model === 'pinhole') r = r[2] > 1e-3 ? r.map((x) => x / r[2]) : center;
        const w = M3.mv(cam.R, r);
        pos.push(cam.C[0] + w[0] * L, cam.C[1] + w[1] * L, cam.C[2] + w[2] * L);
        uv.push(i / nu, 1 - j / nv);
      }
    }
    const idx = [];
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
      const a = j * (nu + 1) + i, b = a + 1, d = a + nu + 1, e = d + 1;
      idx.push(a, d, b, b, d, e);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    const quad = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      map: c.texture || null, color: c.texture ? 0xffffff : 0x333a48, side: THREE.DoubleSide, transparent: true, opacity: c.visible ? 0.92 : 0.3,
    }));
    quad.layers.set(1);
    frustumObj.add(quad);
    // edges + rays to the corners
    const P = (i, j) => pos.slice((j * (nu + 1) + i) * 3, (j * (nu + 1) + i) * 3 + 3);
    const lines = [];
    const border = [];
    for (let i = 0; i < nu; i++) border.push([i, 0, i + 1, 0], [i, nv, i + 1, nv]);
    for (let j = 0; j < nv; j++) border.push([0, j, 0, j + 1], [nu, j, nu, j + 1]);
    for (const [i0, j0, i1, j1] of border) lines.push(...P(i0, j0), ...P(i1, j1));
    for (const [i, j] of [[0, 0], [nu, 0], [nu, nv], [0, nv]]) lines.push(...cam.C, ...P(i, j));
    const lg = new THREE.BufferGeometry();
    lg.setAttribute('position', new THREE.Float32BufferAttribute(lines, 3));
    frustumObj.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: new THREE.Color(c.color), transparent: true, opacity: c.visible ? 1 : 0.35 })));
    const dot = new THREE.Mesh(new THREE.SphereGeometry(L * 0.08, 12, 8), new THREE.MeshBasicMaterial({ color: new THREE.Color(c.color) }));
    dot.position.set(...cam.C);
    frustumObj.add(dot);
  }
  // a sequence: the rig's path through the frames, the current frame marked
  if (multiFrame()) {
    const fz = (k) => frameGround(k).z(state.frames[k].t[0], state.frames[k].t[1]) + 0.03; // on that frame's ground
    const path = [];
    state.frames.forEach((f, k) => { if (k) path.push(...state.frames[k - 1].t.slice(0, 2), fz(k - 1), f.t[0], f.t[1], fz(k)); });
    const pg = new THREE.BufferGeometry();
    pg.setAttribute('position', new THREE.Float32BufferAttribute(path, 3));
    frustumObj.add(new THREE.LineSegments(pg, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.7 })));
    state.frames.forEach((f, k) => {
      const cur = k === state.frame, cmp = k === state.cmpFrame && cmpFrames();
      const m = new THREE.Mesh(new THREE.SphereGeometry(L * (cur ? 0.14 : 0.08), 12, 8), new THREE.MeshBasicMaterial({ color: cur ? 0xffffff : cmp ? 0xffca3a : 0x8b96a8 }));
      m.position.set(f.t[0], f.t[1], fz(k));
      frustumObj.add(m);
    });
  }
  requestRender();
}

// what the ground shader projects: the cameras in the current frame, and when comparing,
// the shown cameras twice: group 0 (A) and group 1 (B), blended per group. Frames: the
// current frame vs the compared one. Calibration: as loaded (no adjustments) vs adjusted.
const MAX_INST = Math.min(14, renderer.capabilities.maxTextures || 16); // (uniforms: ~14 vec4 each)
function initialCam(cam) {
  const c0 = { ...cam, nudge: Object.fromEntries(Object.keys(cam.nudge).map((k) => [k, 0])), intrNudge: Object.fromEntries(Object.keys(cam.intrNudge).map((k) => [k, 0])) };
  applyNudge(c0);
  return c0;
}
function groundInstances() {
  if (!comparing()) return state.cams.map((c) => ({ cam: c.cam, texture: c.texture, color: c.color, visible: c.visible, group: 0 }));
  const shown = state.cams.filter((c) => c.visible);
  const half = Math.floor(MAX_INST / 2);
  if (!cmpFrames()) { // calibration
    const a = shown.map((c) => ({ cam: initialCam(c.cam), texture: c.texture, color: c.color, visible: true, group: 0 }));
    const b = shown.map((c) => ({ cam: c.cam, texture: c.texture, color: c.color, visible: true, group: 1 }));
    return [...a.slice(0, half), ...b.slice(0, half)];
  }
  const a = shown.map((c) => ({ cam: c.cam, texture: c.texture, color: c.color, visible: true, group: 0 }));
  const b = shown.map((c) => {
    const key = c.frameKeys?.[state.cmpFrame];
    return { cam: camAt(c, state.cmpFrame), texture: key ? textureFor(key) : null, color: c.color, visible: true, group: 1 };
  });
  return [...a.slice(0, half), ...b.slice(0, half)];
}
const cmpFrames = () => state.cmpFrame >= 0 && state.cmpFrame !== state.frame && state.cmpFrame < state.frames.length;
const comparing = () => !allFramesOn() && (cmpFrames() || state.cmpCalib);
const allFramesOn = () => state.allFrames && multiFrame() && canBake();

// ---- all frames at once: every shown camera in every frame of the sequence projected together.
// That is more images than one shader pass takes (MAX_INST), so passes of MAX_INST instances add
// (Σ colour·weight, Σ weight) into a half-float render target over the ground area, and the ground
// shows Σ colour·weight / Σ weight. Rebaked before the next render whenever something changes.
const bakeScene = new THREE.Scene();
const bakeMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1));
bakeScene.add(bakeMesh);
const bakeCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 1000);
let bakeRT = null, bakeMat = null, mosaicMat = null, bakeDirty = true, bakeInfo = null;
const canBake = () => renderer.capabilities.isWebGL2 && (renderer.extensions.has('EXT_color_buffer_float') || renderer.extensions.has('EXT_color_buffer_half_float'));
const frameColor = (k, n) => '#' + new THREE.Color().setHSL((k / Math.max(1, n)) * 0.8, 0.85, 0.6).getHexString();
function allFrameInstances() {
  const tint = state.settings.blend === 'tinted', n = state.frames.length;
  const out = [];
  for (const c of state.cams) {
    if (!c.visible) continue;
    for (let k = 0; k < n; k++) {
      const key = c.frameKeys?.[k], texture = key ? textureFor(key) : null;
      if (texture) out.push({ cam: camAt(c, k), texture, color: tint ? frameColor(k, n) : c.color, visible: true, frame: k });
    }
  }
  return out;
}
function bakeAllFrames() {
  const t0 = performance.now();
  const { cx, cy, ext } = sceneBounds();
  const g = state.settings.groundZ;
  const side = Math.min(3072, renderer.capabilities.maxTextureSize, Math.max(256, Math.ceil(ext / 0.01))); // ≥ 1 cm per texel
  if (!bakeRT || bakeRT.width !== side) {
    bakeRT?.dispose();
    bakeRT = new THREE.WebGLRenderTarget(side, side, { type: THREE.HalfFloatType, format: THREE.RGBAFormat, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, generateMipmaps: false });
    if (mosaicMat) mosaicMat.uniforms.uAcc.value = bakeRT.texture;
  }
  bakeMat ||= createGroundMaterial(MAX_INST, { accum: true });
  bakeMesh.material = bakeMat;
  bakeMesh.scale.set(ext, ext, 1); bakeMesh.position.set(cx, cy, g);
  Object.assign(bakeCam, { left: -ext / 2, right: ext / 2, top: ext / 2, bottom: -ext / 2 });
  bakeCam.position.set(cx, cy, g + 100); bakeCam.up.set(0, 1, 0); bakeCam.lookAt(cx, cy, g);
  bakeCam.updateProjectionMatrix(); bakeCam.updateMatrixWorld();
  const inst = allFrameInstances();
  const autoClear = renderer.autoClear, clear = renderer.getClearColor(new THREE.Color()), clearA = renderer.getClearAlpha();
  renderer.setRenderTarget(bakeRT);
  renderer.setClearColor(0x000000, 0); renderer.clear();
  renderer.autoClear = false;
  for (let i = 0; i < inst.length; i += MAX_INST) {
    const chunk = inst.slice(i, i + MAX_INST);
    while (chunk.length < MAX_INST) chunk.push({ ...inst[0], visible: false }); // unused slots: off
    updateGroundMaterial(bakeMat, chunk, { ...state.settings, blend: state.settings.blend === 'tinted' ? 'tinted' : 'average', groups: false });
    renderer.render(bakeScene, bakeCam);
  }
  renderer.autoClear = autoClear;
  renderer.setRenderTarget(null);
  renderer.setClearColor(clear, clearA);
  mosaicMat.uniforms.uRect.value.set(cx - ext / 2, cy - ext / 2, ext, ext);
  bakeInfo = { images: inst.length, passes: Math.ceil(inst.length / MAX_INST), side, cm: (ext / side) * 100, ms: performance.now() - t0 };
  updateBlendUI();
}

function refreshMaterial() {
  if (allFramesOn()) {
    mosaicMat ||= createMosaicMaterial(null);
    ground.material = mosaicMat;
    bakeDirty = true;
    requestRender();
    return;
  }
  ground.material = groundMat;
  const inst = groundInstances();
  const n = Math.min(inst.length, comparing() ? MAX_INST : MAX_CAMS);
  const needed = n === 0 ? 'basic' : `shader${n}`;
  if (groundMat.userData.kind !== needed) {
    groundMat.dispose();
    groundMat = createGroundMaterial(n);
    groundMat.userData.kind = needed;
    ground.material = groundMat;
  }
  updateGroundMaterial(groundMat, inst.slice(0, n), { ...state.settings, groups: comparing() });
  requestRender();
}

function fitViews() {
  const { cx, cy, ext } = sceneBounds();
  const g = state.settings.groundZ;
  controls2d.target.set(cx, cy, g);
  cam2d.position.set(cx, cy, g + 1000);
  cam2d.zoom = 1;
  view2dHeight = ext * 0.75;
  cam2d.updateProjectionMatrix();
  controls2d.update();
  const d = ext * 0.55;
  controls3d.target.set(cx, cy, g);
  cam3d.position.set(cx - d * 0.9, cy - d * 0.75, g + d * 0.85);
  controls3d.update();
  requestRender();
}

// ---------------------------------------------------------------- geometry helpers for lines
function camByName(name) { return state.cams.find((c) => c.cam.name === name); }
// lines of cameras that are switched on in the camera list (hidden cameras' lines are
// kept, just not drawn, compared or used for auto-calibration)
function shownLines() { return state.lines.filter((l) => camByName(l.camera)?.visible && frameIdx(l) >= 0); }

// ---- sequences: a line belongs to one camera in one frame
const multiFrame = () => state.frames.length > 1;
// index of a line's frame (no frame: the first one), -1 if the sequence has no such frame
function frameIdx(l) { return l.frame == null || l.frame === '' ? 0 : state.frames.findIndex((f) => f.name === l.frame); }
const frameName = (k = state.frame) => state.frames[k]?.name || undefined; // stored on new lines
const inCurFrame = (l) => frameIdx(l) === state.frame;
const sameSlot = (p, q) => p.camera === q.camera && frameIdx(p) === frameIdx(q);
// the active camera in the current frame (the image the annotator shows)
const isActiveSlot = (l) => l.camera === activeEntry()?.cam.name && inCurFrame(l);
// "a, b, c +4 more"
const shortList = (xs, n = 4) => (xs.length <= n ? xs.join(', ') : `${xs.slice(0, n - 1).join(', ')} +${xs.length - n + 1} more`);
// "front", or "front@t1" in a sequence
// lines and points made by Find lines / Find points ('auto 12', 'pt 3'): there are hundreds, so
// their name tags are drawn only for the selected or hovered one
const isAutoLabel = (label) => /^(auto|pt) \d+$/.test(label);
function lineTag(l) { return multiFrame() ? `${l.camera}@${state.frames[frameIdx(l)]?.name ?? l.frame}` : l.camera; }
// a camera posed in frame k (the camera itself for the current frame)
function camAt(c, k = state.frame) {
  if (k === state.frame || !state.frames[k]) return c.cam;
  return { ...c.cam, framePose: state.frames[k], ...poseInFrame(c.cam.rigR, c.cam.rigC, state.frames[k], c.cam.name) };
}

function groundSeg(line) {
  const c = camByName(line.camera), k = frameIdx(line);
  if (!c || k < 0) return null;
  const cam = camAt(c, k);
  const g = state.settings.groundZ, h = heightOf(line.label);
  if (h) { // raised off the road (see refreshHeights): where its rays meet the ground lifted by h
    const z0 = groundOf(cam, g).z, z = (x, y) => z0(x, y) + h;
    const da = pixelRayWorld(cam, line.a[0], line.a[1]), db = pixelRayWorld(cam, line.b[0], line.b[1]);
    const A = da && rayToGround(cam.C, da, z), B = db && rayToGround(cam.C, db, z);
    return A && B ? [A, B] : null;
  }
  const A = pixelToGround(cam, line.a[0], line.a[1], g);
  const B = pixelToGround(cam, line.b[0], line.b[1], g);
  return A && B ? [A, B] : null;
}

// ---- heights: a label seen from three or more positions gets its own height above the road
// by triangulation (estimateHeights in optimize.js; the road, height 0, is the prior). Kept in
// step with the lines and cameras by updateResults; everything that places a line on the
// ground goes through groundSeg, so the views, the Align check and Auto-calibrate all use it.
let heights = new Map(), heightsHold = false, heightsTimer = 0;
const heightOf = (label) => heights.get(label)?.h || 0;
function refreshHeights() {
  if (!state.settings.heights) { heights = new Map(); return; }
  const g = state.settings.groundZ, posed = new Map();
  const at = (l) => { // the line's camera in its frame
    const k = frameIdx(l), key = `${l.camera}|${k}`;
    if (!posed.has(key)) { const c = camByName(l.camera); posed.set(key, c && k >= 0 ? camAt(c, k) : null); }
    return posed.get(key);
  };
  heights = estimateHeights({ lines: shownLines(), cams: state.cams, poseOf: at, groundOf: (l) => groundOf(at(l), g).z, farD: state.settings.farD });
}

function labelsInOrder() {
  const seen = [];
  for (const l of shownLines()) if (!seen.includes(l.label)) seen.push(l.label);
  return seen;
}

// horizontal distance from a line's camera (in its frame) to the line's middle on the ground
function segRange({ line, seg }) {
  const c = camByName(line.camera);
  if (!c || !seg) return 0;
  const C = camAt(c, frameIdx(line)).C;
  return Math.hypot((seg[0][0] + seg[1][0]) / 2 - C[0], (seg[0][1] + seg[1][1]) / 2 - C[1]);
}
// a ground point against another point (distance) or against a line (distance to it)
function comparePoint(A, B) {
  const [P, O] = A.line.pt ? [A, B] : [B, A], p = P.seg[0];
  let d;
  if (O.line.pt) d = Math.hypot(O.seg[0][0] - p[0], O.seg[0][1] - p[1]);
  else {
    const [a, b] = O.seg, dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1;
    d = Math.abs(dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / L;
  }
  return { point: true, angle: null, meanDist: d, maxDist: d };
}
function computeResults() {
  const s = state.settings;
  const out = [];
  for (const label of labelsInOrder()) {
    const ls = shownLines().filter((l) => l.label === label);
    const segs = ls.map((l) => ({ line: l, seg: groundSeg(l) }));
    const pairs = [];
    for (let i = 0; i < segs.length; i++) for (let j = i + 1; j < segs.length; j++) {
      const A = segs[i], B = segs[j];
      let m = null;
      if (A.seg && B.seg) m = A.line.pt || B.line.pt ? comparePoint(A, B) : compareSegments(A.seg, B.seg);
      // the offset tolerance grows with the lines' distance from their cameras (farD)
      const tol = m ? s.thrDist * pairScale(segRange(A), segRange(B), s.farD) : s.thrDist;
      const pass = m ? (m.point || m.angle <= s.thrAngle) && m.maxDist <= tol : null;
      pairs.push({ a: lineTag(A.line), b: lineTag(B.line), ca: A.line.camera, cb: B.line.camera, m, pass, tol, noGround: !A.seg || !B.seg });
    }
    const status = pairs.length === 0 ? 'single' : pairs.some((p) => p.pass === false) ? 'fail' : pairs.some((p) => p.pass === null) ? 'na' : 'pass';
    out.push({ label, segs, pairs, status });
  }
  return out;
}

// ---------------------------------------------------------------- overlay (2D / 3D panes)
const _v = new THREE.Vector3();
function toView(P, cam) { return _v.set(P[0], P[1], P[2]).applyMatrix4(cam.matrixWorldInverse).toArray(); }
function viewToScreen(v, cam, r) {
  _v.set(v[0], v[1], v[2]).applyMatrix4(cam.projectionMatrix);
  return [r.x + (_v.x + 1) / 2 * r.w, r.y + (1 - _v.y) / 2 * r.h];
}
function projSeg(A, B, cam, r) {
  let a = toView(A, cam), b = toView(B, cam);
  if (cam.isPerspectiveCamera) {
    const zn = -cam.near * 1.01;
    if (a[2] > zn && b[2] > zn) return null;
    const clip = (p, q) => { const t = (zn - p[2]) / (q[2] - p[2]); return [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, zn]; };
    if (a[2] > zn) a = clip(a, b);
    else if (b[2] > zn) b = clip(b, a);
  }
  return [viewToScreen(a, cam, r), viewToScreen(b, cam, r)];
}
function projPt(P, cam, r) {
  const v = toView(P, cam);
  if (cam.isPerspectiveCamera && v[2] > -cam.near) return null;
  return viewToScreen(v, cam, r);
}

function tag(ctx, text, x, y, fg, bg) {
  ctx.font = '600 11px ui-sans-serif, system-ui, sans-serif';
  const w = ctx.measureText(text).width + 8;
  ctx.fillStyle = bg; ctx.fillRect(x - w / 2, y - 8, w, 16);
  ctx.fillStyle = fg; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(text, x, y);
}

// lines on the 2D / 3D views. In the Preview only those of the frames whose images are shown
// (the current one, the compared one, or all with All frames); the other tabs show every frame
// Lines tab, "future lines" off: lines marked in later frames of the sequence are not shown
const futureHidden = (l) => state.tab === 'lines' && !$('img-future').checked && frameIdx(l) > state.frame;
function overlayLines() {
  let ls = shownLines();
  if (state.tab === 'lines' && multiFrame() && !$('img-future').checked) ls = ls.filter((l) => !futureHidden(l));
  if (state.tab !== 'preview' || allFramesOn() || !multiFrame()) return ls;
  return ls.filter((l) => { const k = frameIdx(l); return k === state.frame || (cmpFrames() && k === state.cmpFrame); });
}
// a line on the ground, cut to the part within range of its camera: the ground image stops at
// that range, and points near the horizon would otherwise draw streaks far beyond it
function overlaySeg(l) {
  const seg = groundSeg(l), c = camByName(l.camera);
  if (!seg || !c) return seg;
  const C = camAt(c, frameIdx(l)).C, R = state.settings.maxRange;
  const [A, B] = seg, dx = B[0] - A[0], dy = B[1] - A[1], fx = A[0] - C[0], fy = A[1] - C[1];
  const a = dx * dx + dy * dy, b = 2 * (fx * dx + fy * dy), cc = fx * fx + fy * fy - R * R;
  if (a < 1e-12) return cc <= 0 ? seg : null;
  const disc = b * b - 4 * a * cc;
  if (disc <= 0) return null;
  const sq = Math.sqrt(disc), lo = Math.max(0, (-b - sq) / (2 * a)), hi = Math.min(1, (-b + sq) / (2 * a));
  if (lo >= hi) return null;
  const at = (t) => [A[0] + dx * t, A[1] + dy * t, A[2] + (B[2] - A[2]) * t];
  return [at(lo), at(hi)];
}

let lastResults = [];
function drawOverlay(rects, dpr) {
  const ctx = octx;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const g = state.settings.groundZ + 0.01;
  const statusOf = Object.fromEntries(lastResults.map((r) => [r.label, r.status]));
  for (const [k, r] of Object.entries(rects)) {
    const cam = k === '2d' ? cam2d : cam3d;
    ctx.save();
    ctx.beginPath(); ctx.rect(r.x, r.y, r.w, r.h); ctx.clip();
    // projected ground lines
    const labelPos = {};
    const pv = state.tab === 'preview';
    const hideLines = (pv && !state.settings.previewLines) || state.tab === 'texture'; // Preview's "Lines" toggle
    // road outlines of the Texture tab
    if (state.tab === 'texture') {
      const path = (pts) => { let n = 0; ctx.beginPath(); for (const P of pts) { const q = projPt([P[0], P[1], state.settings.groundZ + 0.01], cam, r); if (q) { if (n++) ctx.lineTo(...q); else ctx.moveTo(...q); } } return n; };
      const ADD = '#3ddc97', CUT = '#ff6b6b';
      const dots = (pts, col) => { for (const P of pts) { const q = projPt([P[0], P[1], state.settings.groundZ + 0.01], cam, r); if (q) { ctx.beginPath(); ctx.arc(q[0], q[1], 4, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill(); } } };
      ctx.lineWidth = 2;
      for (const poly of [...state.road].sort((a, b) => !!a.cut - !!b.cut)) { // cut-outs on top
        const col = poly.cut ? CUT : ADD;
        ctx.strokeStyle = col; ctx.fillStyle = col + (poly.cut ? '38' : '22');
        if (path(poly.pts) > 2) { ctx.closePath(); ctx.fill(); ctx.stroke(); }
        if (k === '2d' && !state.roadMode) dots(poly.pts, col);
      }
      if (state.roadDraft && k === '2d') {
        const d = state.roadDraft, col = d.cut ? CUT : ADD;
        ctx.strokeStyle = col;
        ctx.setLineDash([6, 4]); if (path(d.hover ? [...d.pts, d.hover] : d.pts)) ctx.stroke(); ctx.setLineDash([]);
        dots(d.pts, col);
      }
    }
    for (const l of hideLines ? [] : overlayLines()) {
      const c = camByName(l.camera);
      if (!c) continue;
      const seg = overlaySeg(l);
      if (!seg) continue;
      const A = [seg[0][0], seg[0][1], seg[0][2] + 0.01], B = [seg[1][0], seg[1][1], seg[1][2] + 0.01]; // on its frame's ground
      const s = projSeg(A, B, cam, r);
      if (!s) continue;
      const sel = state.selectedLabel === l.label, other = !inCurFrame(l); // other frames: thinner
      if (l.pt) { // a ground point: a dot (labelled only when selected: there are many)
        ctx.beginPath(); ctx.arc(s[0][0], s[0][1], sel ? 5.5 : other || pv ? 2.6 : 3.4, 0, Math.PI * 2);
        ctx.fillStyle = c.color; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = '#000c'; ctx.stroke();
        if (sel && !labelPos[l.label]) labelPos[l.label] = s[0];
        continue;
      }
      // thin in the Preview, so the paint edge under the line stays visible
      ctx.strokeStyle = '#000a'; ctx.lineWidth = sel ? 6 : other || pv ? 3.2 : 4.5; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(...s[0]); ctx.lineTo(...s[1]); ctx.stroke();
      ctx.strokeStyle = c.color; ctx.lineWidth = sel ? 3.5 : other ? 1.4 : pv ? 1.6 : 2.2;
      ctx.beginPath(); ctx.moveTo(...s[0]); ctx.lineTo(...s[1]); ctx.stroke();
      if (!labelPos[l.label] && (sel || !isAutoLabel(l.label))) labelPos[l.label] = [(s[0][0] + s[1][0]) / 2, (s[0][1] + s[1][1]) / 2];
    }
    if (state.settings.labels) {
      for (const [label, p] of Object.entries(labelPos)) {
        const st = statusOf[label];
        const bg = st === 'fail' ? '#7a1f26e6' : st === 'pass' ? '#1d5a3ae6' : '#263040e6';
        tag(ctx, label, p[0], p[1] - 12, '#fff', bg);
      }
      // camera names
      // each sits where its camera looks, and steps further out until it is clear of the others:
      // the cameras of a compact head are a few pixels apart
      const placed = [];
      for (const c of state.cams) {
        const p = projPt(c.cam.C, cam, r);
        if (!p) continue;
        const f = M3.mv(c.cam.R, [0, 0, 1]);
        const q = projPt([c.cam.C[0] + f[0], c.cam.C[1] + f[1], c.cam.C[2] + f[2]], cam, r);
        let dx = q ? q[0] - p[0] : 0, dy = q ? q[1] - p[1] : 0;
        const n = Math.hypot(dx, dy);
        if (n < 1) { dx = 0; dy = -1; } else { dx /= n; dy /= n; }
        ctx.font = '600 11px ui-sans-serif, system-ui, sans-serif';
        const w = ctx.measureText(c.cam.name).width + 8;
        let x = p[0], y = p[1];
        for (let k = 0; k < 8; k++) {
          x = p[0] + dx * (16 + k * 14) * (1 + Math.abs(dx) * w / 40); y = p[1] + dy * (16 + k * 14);
          if (!placed.some((b) => Math.abs(b[0] - x) < (b[2] + w) / 2 + 2 && Math.abs(b[1] - y) < 18)) break;
        }
        placed.push([x, y, w]);
        tag(ctx, c.cam.name, x, y, c.color, '#0b0d12cc');
      }
      if (multiFrame() && state.settings.frustums) state.frames.forEach((f, i) => {
        if (i === state.frame) return;
        const p = projPt([f.t[0], f.t[1], frameGround(i).z(f.t[0], f.t[1])], cam, r);
        if (p) tag(ctx, f.name, p[0], p[1] + 14, i === state.cmpFrame && cmpFrames() ? '#ffca3a' : '#8b96a8', '#0b0d12aa');
      });
    }
    // line being drawn on the bird's-eye view
    if (k === '2d' && state.bevDraw) {
      const s = projSeg([state.bevDraw.a[0], state.bevDraw.a[1], g], [state.bevDraw.b[0], state.bevDraw.b[1], g], cam, r);
      if (s) {
        ctx.setLineDash([6, 4]); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(...s[0]); ctx.lineTo(...s[1]); ctx.stroke(); ctx.setLineDash([]);
      }
    }
    // hover cross in the 2D view
    if (k === '2d' && state.hover) {
      const p = projPt(state.hover, cam, r);
      if (p) {
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(p[0] - 8, p[1]); ctx.lineTo(p[0] + 8, p[1]); ctx.moveTo(p[0], p[1] - 8); ctx.lineTo(p[0], p[1] + 8); ctx.stroke();
      }
    }
    // scale bar for 2D
    if (k === '2d') {
      const mPerPx = view2dHeight / cam2d.zoom / r.h;
      const target = 110 * mPerPx;
      const p10 = Math.pow(10, Math.floor(Math.log10(target)));
      const nice = [1, 2, 5, 10].map((m) => m * p10).filter((v) => v <= target).pop() || p10;
      const px = nice / mPerPx;
      const x0 = r.x + r.w - px - 16, y0 = r.y + r.h - 18;
      ctx.fillStyle = '#0b0d12cc'; ctx.fillRect(x0 - 6, y0 - 16, px + 12, 24);
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x0, y0 - 4); ctx.lineTo(x0, y0); ctx.lineTo(x0 + px, y0); ctx.lineTo(x0 + px, y0 - 4); ctx.stroke();
      ctx.fillStyle = '#fff'; ctx.font = '11px ui-sans-serif, system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
      ctx.fillText(`${+nice.toPrecision(3)} m`, x0 + px / 2, y0 - 5);
    }
    ctx.restore();
  }
}

// hover readout
const raycaster = new THREE.Raycaster();
function onPaneMove(e, cam) {
  const el = e.currentTarget, rect = el.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(ndc, cam);
  const h = rayGround(raycaster.ray), hit = h && { x: h[0], y: h[1], z: h[2] };
  if (!hit) { state.hover = null; $('readout').textContent = ''; return; }
  state.hover = [hit.x, hit.y, hit.z];
  const seen = state.cams.filter((c) => {
    const px = worldToPixel(c.cam, state.hover);
    return px && inImage(c.cam, px) && Math.hypot(hit.x - c.cam.C[0], hit.y - c.cam.C[1]) <= state.settings.maxRange;
  }).map((c) => c.cam.name);
  $('readout').textContent = `x ${hit.x.toFixed(2)}  y ${hit.y.toFixed(2)} m   ·   seen by: ${seen.join(', ') || '—'}`;
  requestRender();
  drawImage();
}
for (const [id, cam] of [['pane2d', cam2d], ['pane3d', cam3d]]) {
  $(id).addEventListener('pointermove', (e) => onPaneMove(e, cam));
  $(id).addEventListener('pointerleave', () => { state.hover = null; $('readout').textContent = ''; requestRender(); drawImage(); });
}

// ---------------------------------------------------------------- images & calibration
function baseName(s) { return String(s).split(/[\\/?#]/).filter(Boolean).pop()?.toLowerCase() || ''; }
function stem(s) { return baseName(s).replace(/\.[^.]+$/, ''); }

// an image key for a file reference: the same path, a path ending in it, or the only
// image with that file name
function findImageKey(ref, keys, skip = new Set()) {
  const norm = (k) => String(k).replace(/\\/g, '/').replace(/^\.\//, '').toLowerCase();
  const r = norm(ref);
  const pool = keys.filter((k) => !skip.has(k));
  const hit = pool.find((k) => norm(k) === r) || pool.find((k) => norm(k).endsWith('/' + r) || r.endsWith('/' + norm(k)));
  if (hit) return hit;
  const same = pool.filter((k) => baseName(k) === baseName(r));
  return same.length === 1 ? same[0] : null;
}
const assignKey = (name, k) => (k ? `${name}@${state.frames[k]?.name}` : name);

// camera -> image key, per frame. A frame's "images" are used first; the first frame also
// takes the camera's own "image", an image named after the camera, or (single frame) any
// image left over, in order.
function matchImages() {
  const keys = [...state.images.keys()];
  const per = state.frames.map(() => ({}));
  const used = new Set();
  state.frames.forEach((f, k) => {
    for (const c of state.cams) {
      const name = c.cam.name, manual = state.assign[assignKey(name, k)];
      if (manual && state.images.has(manual)) { per[k][name] = manual; used.add(manual); continue; }
      const ref = f.images?.[name];
      const key = ref ? findImageKey(ref, keys, used) : null;
      if (key) { per[k][name] = key; used.add(key); }
    }
  });
  for (const c of state.cams) {
    const name = c.cam.name;
    if (per[0][name]) continue;
    const want = c.cam.image, free = keys.filter((x) => !used.has(x));
    let k = null;
    if (want) k = free.find((x) => baseName(x) === baseName(want)) || free.find((x) => stem(x) === stem(want));
    if (!k) k = free.find((x) => stem(x) === name.toLowerCase());
    if (k) { per[0][name] = k; used.add(k); }
  }
  // fall back on order for the rest
  if (!multiFrame()) {
    const free = keys.filter((k) => !used.has(k));
    for (const c of state.cams) if (!per[0][c.cam.name] && free.length) per[0][c.cam.name] = free.shift();
  }
  return per;
}

// one texture per image, shared by every frame and camera that shows it
const texCache = new Map(); // image key -> {source, texture}
function textureFor(key) {
  const im = state.images.get(key);
  if (!im) return null;
  let t = texCache.get(key);
  if (t && t.source !== im.source) { t.texture.dispose(); t = null; }
  if (!t) {
    const tex = new THREE.Texture(im.source);
    tex.anisotropy = maxAniso;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.needsUpdate = true;
    texCache.set(key, (t = { source: im.source, texture: tex }));
  }
  return t.texture;
}

function bindImages() {
  const per = matchImages();
  for (const [key, t] of texCache) if (!state.images.has(key)) { t.texture.dispose(); texCache.delete(key); }
  for (const c of state.cams) c.frameKeys = per.map((m) => m[c.cam.name] || null);
  applyFrame();
  renderUnmatched(per);
}

// pose every camera in the current frame and show that frame's images
function applyFrame() {
  const f = state.frames[state.frame];
  for (const c of state.cams) {
    const key = c.frameKeys?.[state.frame] ?? null;
    const im = key ? state.images.get(key) : null;
    c.imageKey = key;
    c.imageSource = im?.source;
    c.texture = im ? textureFor(key) : null;
    c.imgWarn = im ? fitToImage(c.cam, im.width, im.height) : null;
    c.cam.framePose = f && !f.implicit ? f : null;
    applyNudge(c.cam);
  }
  syncGround(); placeGround();
}

function renderUnmatched(per) {
  const used = new Set(per.flatMap((m) => Object.values(m)));
  const free = [...state.images.keys()].filter((k) => !used.has(k));
  $('unmatched').innerHTML = free.length && state.cams.length
    ? `<div class="msg"><span class="warn">${free.length} image(s) not assigned to a camera:</span></div>` + free.map((k) => `<div class="um"><span title="${esc(k)}">${esc(k)}</span></div>`).join('')
    : '';
}

function applyCalibration({ keepNudges = false, refit = true } = {}) {
  const text = $('calib').value.trim();
  const msg = $('calib-msg');
  if (!text) { msg.textContent = ''; return false; }
  let parsed;
  try {
    parsed = parseCalibration(JSON.parse(text));
  } catch (e) {
    msg.className = 'msg err';
    msg.textContent = '✗ ' + e.message;
    return false;
  }
  restoreAfter();
  const old = Object.fromEntries(state.cams.map((c) => [c.cam.name, c]));
  const oldFrame = state.frames[state.frame]?.name, oldCmp = state.frames[state.cmpFrame]?.name;
  state.frames = parsed.frames.length ? parsed.frames : [implicitFrame()];
  state.frame = Math.max(0, state.frames.findIndex((f) => f.name === oldFrame));
  state.cmpFrame = state.frames.findIndex((f) => f.name === oldCmp && oldCmp !== oldFrame);
  state.cams = parsed.cameras.map((cam, i) => {
    const prev = old[cam.name];
    if (keepNudges && prev) { cam.nudge = { ...prev.cam.nudge }; cam.intrNudge = { ...prev.cam.intrNudge }; applyNudge(cam); }
    const locked = state.pendingLocked ? state.pendingLocked.has(cam.name) : !!prev?.locked;
    return { cam, color: COLORS[i % COLORS.length], visible: prev ? prev.visible : true, locked, imageKey: null, texture: null, frameKeys: [], open: prev?.open || false };
  });
  state.pendingLocked = null;
  state.calibRootText = text;
  state.settings.groundZ = parsed.groundHeight;
  $('set-ground').value = parsed.groundHeight;
  state.activeCam = Math.min(state.activeCam, Math.max(0, state.cams.length - 1));
  bindImages();
  const warn = [...parsed.warnings];
  if (state.cams.length > MAX_CAMS) warn.push(`only the first ${MAX_CAMS} cameras are projected on the ground`);
  msg.className = 'msg ok';
  msg.innerHTML = `✓ ${state.cams.length} camera(s)${multiFrame() ? `, ${state.frames.length} frames` : ''} loaded` + warn.map((w) => `<span class="warn">⚠ ${esc(w)}</span>`).join('');
  try { localStorage.setItem('projekt.calib', text); } catch {}
  updateAll({ refit });
  return true;
}

function updateAll({ refit = false } = {}) {
  const n = state.cams.length;
  if (!(state.settings.camA >= 0 && state.settings.camA < n)) state.settings.camA = 0;
  if (!(state.settings.camB >= 0 && state.settings.camB < n)) state.settings.camB = Math.max(0, Math.min(1, n - 1));
  refreshMaterial();
  rebuildGround();
  rebuildFrustums();
  renderCamList();
  renderAbSelects();
  renderTabs();
  renderFrameUI();
  if (refit) { fitViews(); fitImageView(); }
  updateResults();
  drawImage();
}

// ---- sequences: step through the frames
function setFrame(k, { follow = true } = {}) {
  k = Math.max(0, Math.min(state.frames.length - 1, k));
  if (k === state.frame || !state.cams.length) { renderFrameUI(); return; }
  hideSameBar();
  const before = state.frames[state.frame], after = state.frames[k];
  state.frame = k;
  if (state.selectedLine && !inCurFrame(state.selectedLine)) state.selectedLine = null;
  applyFrame();
  // the 2D / 3D views move along with the vehicle
  if (follow && before && after) {
    const d = [after.t[0] - before.t[0], after.t[1] - before.t[1], 0];
    for (const [cam, ctl] of [[cam2d, controls2d], [cam3d, controls3d]]) {
      cam.position.x += d[0]; cam.position.y += d[1]; ctl.target.x += d[0]; ctl.target.y += d[1]; ctl.update();
    }
  }
  refreshMaterial(); rebuildFrustums();
  renderTabs(); renderFrameUI(); updateBlendUI(); renderGroups();
  updateResults(); drawImage(); requestRender();
  clearTimeout(movedTimer);
  movedTimer = setTimeout(updateCamBadges, 80);
}
function setCmpFrame(k) {
  state.cmpFrame = k;
  refreshMaterial(); renderFrameUI(); updateBlendUI(); requestRender();
}
// the frame pickers (preview bar, annotator): ◀ t1 (2 / 5) ▶, and "compare with"
function renderFrameUI() {
  const on = multiFrame();
  document.body.classList.toggle('has-frames', on);
  $('img-future-wrap').hidden = !on;
  if (!on) state.cmpFrame = -1;
  const opts = (sel) => state.frames.map((f, i) => `<option value="${i}" ${i === sel ? 'selected' : ''}>${esc(f.name)}</option>`).join('');
  for (const el of document.querySelectorAll('.frame-nav')) {
    el.hidden = !on;
    if (!on) continue;
    el.querySelector('select').innerHTML = opts(state.frame);
    el.querySelector('.fn-prev').disabled = state.frame === 0;
    el.querySelector('.fn-next').disabled = state.frame === state.frames.length - 1;
    el.querySelector('.fn-count').textContent = `${state.frame + 1} / ${state.frames.length}`;
  }
  const cmp = $('set-cmp-frame');
  if (cmp) {
    cmp.innerHTML = `<option value="-1">—</option><option value="calib" ${state.cmpCalib ? 'selected' : ''}>initial calibration</option>`
      + (on ? `<optgroup label="another frame">${state.frames.map((f, i) => (i === state.frame ? '' : `<option value="${i}" ${i === state.cmpFrame && !state.cmpCalib ? 'selected' : ''}>frame ${esc(f.name)}</option>`)).join('')}</optgroup>` : '');
    $('frame-cmp').hidden = !state.cams.length;
    cmp.disabled = allFramesOn();
  }
  const af = $('set-all-frames');
  if (af) { af.checked = allFramesOn(); af.disabled = !canBake(); $('all-frames').hidden = !on; }
  $('preview-bar')?.classList.toggle('allframes', allFramesOn());
  $('preview-bar')?.classList.toggle('cmp', comparing());
}
for (const el of document.querySelectorAll('.frame-nav')) {
  el.querySelector('.fn-prev').addEventListener('click', () => setFrame(state.frame - 1));
  el.querySelector('.fn-next').addEventListener('click', () => setFrame(state.frame + 1));
  el.querySelector('select').addEventListener('change', (e) => { setFrame(+e.target.value); e.target.blur(); });
}
$('set-all-frames')?.addEventListener('change', (e) => {
  state.allFrames = e.target.checked;
  if (state.allFrames) track('all_frames');
  refreshMaterial(); renderFrameUI(); updateBlendUI(); requestRender();
  e.target.blur();
});
// "Compare": nothing, the initial calibration, or another frame of the sequence
$('set-cmp-frame')?.addEventListener('change', (e) => {
  const v = e.target.value, calib = v === 'calib', k = calib ? -1 : +v;
  // comparing is about the A/B modes: switch to fade unless one is chosen already
  if ((calib || k >= 0) && !['fade', 'difference'].includes(state.settings.blend)) { state.settings.blend = 'fade'; $('set-blend').value = 'fade'; }
  state.cmpCalib = calib;
  setCmpFrame(k);
  e.target.blur();
});

// ---- loading from files, zips, folders, URLs and embedded bundles
function status(text, kind = '') {
  const el = $('status');
  el.className = kind;
  el.textContent = text;
  if (kind !== 'err' && text) setTimeout(() => { if (el.textContent === text) el.textContent = ''; }, 6000);
}

async function addImage(name, blob) {
  const img = new Image();
  const url = URL.createObjectURL(blob);
  img.src = url;
  await img.decode();
  const prev = state.images.get(name);
  if (prev?.url) URL.revokeObjectURL(prev.url);
  state.images.set(name, { name, source: img, width: img.naturalWidth, height: img.naturalHeight, blob, url });
}

async function fetchBlob(url) {
  let res;
  try { res = await fetch(url); } catch (e) { throw new Error(`${url}: request failed (offline, or the server does not allow cross-origin requests / CORS)`); }
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.blob();
}

const isUrlLike = (s) => typeof s === 'string' && /^(data:|blob:|https?:\/\/|\.{0,2}\/|[\w.-]+\/)/i.test(s) || (typeof s === 'string' && IMAGE_RE.test(s));

// Load an image reference: data: URL, absolute URL, or path relative to baseUrl.
async function loadImageRef(name, ref, baseUrl) {
  if (ref.startsWith('data:') || ref.startsWith('blob:')) return addImage(name, await (await fetch(ref)).blob());
  if (!baseUrl && !/^https?:\/\//i.test(ref)) return; // a bare file name: expect the user to drop the file
  return addImage(name, await fetchBlob(new URL(ref, baseUrl || location.href).href));
}

function splitBundle(obj) {
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return { calibration: obj };
  const { calibration, images, lines, settings, ...rest } = obj;
  const restIsCalib = rest.cameras != null;
  return {
    calibration: calibration ?? (restIsCalib ? rest : (!images && !lines && !settings ? obj : null)),
    images, lines, settings,
  };
}

// obj may be a calibration, a lines file, or a bundle {calibration, images, lines, settings}
async function loadObject(obj, { baseUrl = null } = {}) {
  const { calibration, images, lines, settings } = splitBundle(obj);
  const errors = [];
  const jobs = [];
  const bundled = new Set();
  if (images && Object.keys(images).length) { state.images.clear(); state.assign = {}; }
  if (images) {
    const list = Array.isArray(images)
      ? images.map((x) => (typeof x === 'string' ? { name: baseName(x) || 'image', ref: x } : { name: x.name, ref: x.data || x.url || x.src }))
      : Object.entries(images).map(([name, ref]) => ({ name, ref }));
    for (const { name } of list) { bundled.add(baseName(name)); bundled.add(String(name).toLowerCase()); }
    for (const { name, ref } of list) if (ref) jobs.push(loadImageRef(name, ref, baseUrl).catch((e) => errors.push(e.message)));
  }
  if (calibration) {
    for (const [i, raw] of calibCameraList(calibration).entries()) {
      const ref = raw.image ?? raw.image_file ?? raw.file;
      if (typeof ref !== 'string' || !isUrlLike(ref) || bundled.has(baseName(ref))) continue;
      const already = [...state.images.keys()].some((k) => baseName(k) === baseName(ref));
      if (already && !ref.startsWith('data:')) continue;
      const name = ref.startsWith('data:') ? `${raw.name ?? 'cam' + i}.image` : ref;
      if (ref.startsWith('data:')) state.assign[String(raw.name ?? raw.id ?? `cam${i}`)] = name;
      jobs.push(loadImageRef(name, ref, baseUrl).catch((e) => errors.push(e.message)));
    }
    // a sequence's images, by their path (several frames have a front.jpg)
    for (const f of rawFrameList(calibration)) {
      const imgs = f && typeof f.images === 'object' && !Array.isArray(f.images) ? Object.values(f.images) : (Array.isArray(f?.images) ? f.images.map((x) => x?.image ?? x?.file ?? x?.path) : []);
      for (const ref of imgs) {
        if (typeof ref !== 'string' || !isUrlLike(ref) || bundled.has(ref.toLowerCase()) || state.images.has(ref)) continue;
        if (!ref.startsWith('data:') && !baseUrl && !/^https?:\/\//i.test(ref)) continue; // dropped files are matched by path
        bundled.add(ref.toLowerCase());
        jobs.push(loadImageRef(ref.startsWith('data:') ? `frame-image-${jobs.length}` : ref, ref, baseUrl).catch((e) => errors.push(e.message)));
      }
    }
  }
  await Promise.all(jobs);
  if (Array.isArray(lines)) setLines(lines);
  if (settings) applySettings(settings);
  if (calibration) {
    $('calib').value = JSON.stringify(calibration, null, 2);
    applyCalibration({ refit: true });
  } else { bindImages(); updateAll({ refit: false }); }
  return errors;
}

// recognise files without a (known) extension by their first bytes
async function sniffType(blob) {
  const h = new Uint8Array(await blob.slice(0, 12).arrayBuffer());
  const str = String.fromCharCode(...h);
  if (str.startsWith('PK\x03\x04')) return 'application/zip';
  if (h[0] === 0x89 && str.slice(1, 4) === 'PNG') return 'image/png';
  if (h[0] === 0xff && h[1] === 0xd8) return 'image/jpeg';
  if (str.startsWith('RIFF') && str.slice(8, 12) === 'WEBP') return 'image/webp';
  if (/^\s*[{[]/.test(str)) return 'application/json';
  return '';
}

// usage statistics (Google Analytics, set up in index.html on the live site only): event names
// and fixed parameters, never images, calibration, lines or URLs
const track = (name, params = {}) => { try { window.gtag?.('event', name, params); } catch {} };

async function loadItems(items, { source = 'files' } = {}) {
  const mc = items.find((it) => /\.mcap$/i.test(it.name));
  if (mc) { // a recording: pick its topics first (other files of the drop are left out)
    openMcapPanel(mc.blob, baseName(mc.name));
    if (items.length > 1) status(`Opened ${baseName(mc.name)}; the other ${items.length - 1} file(s) were left out`, 'warn');
    return;
  }
  if (source !== 'mcap_topics') track('load_data', { source }); // (a recording was counted when it was opened)
  $('demo-note').hidden = true; // your own data now
  const queue = [...items];
  const jsons = [];
  const errors = [];
  status('Loading…');
  while (queue.length) {
    const it = queue.shift();
    const type = it.blob.type || mimeOf(it.name) || await sniffType(it.blob);
    try {
      if (/\.zip$/i.test(it.name) || type === 'application/zip' || type === 'application/x-zip-compressed') queue.push(...await readZip(await it.blob.arrayBuffer()));
      else if (/\.json$/i.test(it.name) || type === 'application/json') jsons.push(it);
      else if (type.startsWith('image/') || IMAGE_RE.test(it.name)) await addImage(it.name, it.blob);
    } catch (e) { errors.push(`${it.name}: ${e.message}`); }
  }
  // parse JSONs; when several calibrations come in (e.g. a whole starter-kit folder),
  // use calibration.json or the shallowest one and skip the rest
  const parsed = [];
  for (const it of jsons) {
    try { parsed.push({ it, obj: JSON.parse(await it.blob.text()) }); } catch (e) { errors.push(`${it.name}: ${e.message}`); }
  }
  const depth = (n) => n.split('/').length;
  const calibs = parsed.filter((x) => splitBundle(x.obj).calibration)
    .sort((a, b) => (baseName(a.it.name) === 'calibration.json' ? 0 : 1) - (baseName(b.it.name) === 'calibration.json' ? 0 : 1) || depth(a.it.name) - depth(b.it.name));
  const skipped = new Set(calibs.slice(1).map((x) => x.it));
  const notes = [...skipped].map((it) => `skipped ${it.name} (using ${calibs[0].it.name} as the calibration)`);
  let loaded = false;
  for (const { it, obj } of [...parsed.filter((x) => !splitBundle(x.obj).calibration), ...calibs.slice(0, 1)]) {
    try { errors.push(...await loadObject(obj)); loaded = true; } catch (e) { errors.push(`${it.name}: ${e.message}`); }
  }
  if (!loaded) { bindImages(); updateAll({ refit: false }); }
  status(errors.length ? '⚠ ' + [...errors, ...notes].join(' · ') : `Loaded ${items.length} item(s)` + (notes.length ? ' · ' + notes.join(' · ') : ''), errors.length ? 'err' : 'ok');
  // loaded from the Data tab: go and look at it
  if (loaded && !errors.length && state.tab === 'data' && state.cams.length && source !== 'url') setTab('preview');
}

async function loadFromUrl(url, extra = {}) {
  track('load_data', { source: 'url' });
  status(`Fetching ${url}…`);
  const abs = new URL(url, location.href).href;
  const blob = await fetchBlob(abs);
  if (/\.mcap(\?|#|$)/i.test(abs) || await looksLikeMcap(blob)) return openMcapPanel(blob, baseName(new URL(abs).pathname) || 'recording.mcap');
  const errors = [];
  if (/\.zip(\?|#|$)/i.test(abs) || blob.type.includes('zip')) {
    await loadItems((await readZip(await blob.arrayBuffer())), { source: 'url' });
  } else {
    errors.push(...await loadObject(JSON.parse(await blob.text()), { baseUrl: abs }));
  }
  if (extra.images) for (const u of extra.images) await loadImageRef(baseName(u), u, abs).catch((e) => errors.push(e.message));
  if (extra.lines) {
    try { setLines(JSON.parse(await (await fetchBlob(new URL(extra.lines, abs).href)).text()).lines || []); } catch (e) { errors.push(e.message); }
  }
  bindImages(); updateAll({ refit: false });
  status(errors.length ? '⚠ ' + errors.join(' · ') : `Loaded ${url}`, errors.length ? 'err' : 'ok');
}

function setLines(lines) {
  state.lines = lines.filter((l) => l && l.camera != null && l.a && l.b).map((l) => ({
    camera: String(l.camera), label: String(l.label ?? 'L1'), a: [+l.a[0], +l.a[1]], b: [+l.b[0], +l.b[1]],
    ...(l.frame != null && l.frame !== '' ? { frame: String(l.frame) } : {}),
    ...(l.pt ? { pt: true } : {}), // a ground point (a = b), see proposePoints
  }));
  resetHistory();
  saveLines();
}
function saveLines() { try { localStorage.setItem('projekt.lines', JSON.stringify(state.lines)); } catch {} }

// view settings that can travel in a bundle or in URL parameters
const SETTING_INPUTS = {
  blend: 'set-blend', maxRange: 'set-range', groundZ: 'set-ground', up: 'set-up', gridStep: 'set-gridstep', checker: 'set-checker',
  grid: 'set-grid', imgGrid: 'set-imggrid', frustums: 'set-frustums', labels: 'set-labels', groundMode: 'set-ground-mode', previewLines: 'set-pv-lines', thrAngle: 'set-thr-angle', thrDist: 'set-thr-dist', farD: 'set-far-d',
};
function applySettings(s) {
  for (const [k, id] of Object.entries(SETTING_INPUTS)) {
    if (s[k] == null) continue;
    const el = $(id);
    if (el.type === 'checkbox') el.checked = !!s[k]; else el.value = s[k];
    el.dispatchEvent(new Event(el.type === 'checkbox' || el.tagName === 'SELECT' ? 'change' : 'input'));
  }
  if (s.layout) setLayout(s.layout);
  if (s.camA != null) pendingAB.a = s.camA;
  if (s.camB != null) pendingAB.b = s.camB;
  if (Array.isArray(s.locked)) {
    state.pendingLocked = new Set(s.locked.map(String));
    for (const c of state.cams) c.locked = state.pendingLocked.has(c.cam.name);
  }
}
const pendingAB = { a: null, b: null };
function shareableSettings() {
  const s = state.settings;
  return {
    blend: s.blend, maxRange: s.maxRange, up: s.up, layout: s.layout, thrAngle: s.thrAngle, thrDist: s.thrDist, farD: s.farD,
    camA: state.cams[s.camA]?.cam.name, camB: state.cams[s.camB]?.cam.name, locked: state.cams.filter((c) => c.locked).map((c) => c.cam.name),
  };
}

// ---------------------------------------------------------------- camera list UI
const NUDGES = [
  ['yaw', '°', 5, 0.01], ['pitch', '°', 5, 0.01], ['roll', '°', 5, 0.01],
  ['x', 'm', 0.5, 0.001], ['y', 'm', 0.5, 0.001], ['z', 'm', 0.5, 0.001],
];

function camMeta(c) {
  const cam = c.cam;
  const [r, p, y] = bodyRPYdeg(cam);
  const b = cam.baseIntr, n = cam.intrNudge;
  const warns = [...cam.warnings, c.imgWarn].filter(Boolean);
  return `${cam.width}×${cam.height} · ${cam.model} · image: ${c.imageKey ? esc(c.imageKey) : '<span class="w">none</span>'}<br>
    position <b>${(cam.rigC ?? cam.C).map((v) => v.toFixed(3)).join(', ')}</b> m${multiFrame() ? ' (on the rig)' : ''}<br>
    yaw <b>${y.toFixed(2)}°</b> · pitch <b>${p.toFixed(2)}°</b> · roll <b>${r.toFixed(2)}°</b> <span title="Orientation of an x-forward / y-left / z-up camera body in the z-up world">(body)</span><br>
    f <b>${(b.fx + n.fx).toFixed(1)} / ${(b.fy + n.fy).toFixed(1)}</b> · c <b>${(b.cx + n.cx).toFixed(1)}, ${(b.cy + n.cy).toFixed(1)}</b> px (calibration resolution)
    ${warns.map((w) => `<br><span class="w">⚠ ${esc(w)}</span>`).join('')}`;
}

function sliderRow(grid, label, unit, range, step, get, set, disabled = false) {
  const lab = document.createElement('span'); lab.textContent = label; lab.title = unit;
  const sl = document.createElement('input'); sl.type = 'range'; sl.min = -range; sl.max = range; sl.step = step; sl.value = get();
  const num = document.createElement('input'); num.type = 'number'; num.step = step; num.value = get(); num.title = unit;
  const apply = (v) => { set(+v || 0); sl.value = get(); num.value = +get().toFixed(4); onCameraMoved(); };
  sl.addEventListener('input', () => apply(sl.value));
  num.addEventListener('change', () => apply(num.value));
  sl.addEventListener('dblclick', () => apply(0));
  sl.disabled = num.disabled = disabled;
  grid.append(lab, sl, num);
}

// show/hide cameras: their ground projection, frustum and lines
function setVisible(pred) {
  for (const c of state.cams) c.visible = !!pred(c);
  refreshMaterial(); rebuildFrustums();
  renderCamList();
  updateResults(); drawImage(); requestRender();
}
function updateCamAll() {
  const all = $('cam-all'), n = state.cams.filter((c) => c.visible).length;
  $('cam-all-row').hidden = state.cams.length < 2;
  all.checked = n === state.cams.length && n > 0;
  all.indeterminate = n > 0 && n < state.cams.length;
  $('cam-all-count').textContent = `${n} / ${state.cams.length} shown`;
}
$('cam-all').addEventListener('change', (e) => setVisible(() => e.target.checked));

// the only camera shown
const solo = (c) => c.visible && state.cams.length > 1 && state.cams.every((x) => x === c || !x.visible);
function renderCamList() {
  queueMicrotask(renderCalInfo);
  renderHomeLoaded();
  const el = $('cam-list');
  updateCamAll();
  if (!state.cams.length) { el.innerHTML = '<p class="empty">No cameras yet.</p>'; return; }
  el.innerHTML = '';
  state.cams.forEach((c, i) => {
    const cam = c.cam;
    const div = document.createElement('div');
    div.className = 'cam' + (c.visible ? '' : ' off');
    div.innerHTML = `
      <div class="cam-head">
        <input type="checkbox" ${c.visible ? 'checked' : ''} title="Show this camera (ground projection, frustum and its lines). Alt/Option-click: show only this camera.">
        <span class="sw" style="background:${c.color}"></span>
        <span class="nm" title="${esc(cam.name)}">${esc(cam.name)}</span>
        <span class="st"></span>
        <button class="solo ${solo(c) ? 'on' : ''}" title="${solo(c) ? 'Only this camera is shown. Click to show all cameras again.' : 'Show only this camera (hide the others)'}">${solo(c) ? 'all' : 'only'}</button>
        <button class="lock ${c.locked ? 'on' : ''}" title="${c.locked ? 'Locked: auto-calibration and sliders leave this camera alone. Click to unlock.' : 'Lock this camera: auto-calibration will not move it and it becomes a reference'}">${c.locked ? '🔒' : '🔓'}</button>
        <button class="tog">${c.open ? '▴' : 'Adjust'}</button>
      </div>`;
    const head = div.querySelector('.cam-head');
    head.querySelector('input').addEventListener('click', (e) => {
      // Alt/Option-click: show only this camera
      if (e.altKey) { e.preventDefault(); setVisible((x) => x === c); return; }
      setVisible((x) => (x === c ? e.target.checked : x.visible));
    });
    head.querySelector('.solo').addEventListener('click', () => setVisible(solo(c) ? () => true : (x) => x === c));
    head.querySelector('.tog').addEventListener('click', () => { c.open = !c.open; renderCamList(); });
    head.querySelector('.lock').addEventListener('click', () => toggleLock(c));
    head.querySelector('.nm').addEventListener('click', () => selectCam(i));
    if (c.open) {
      const body = document.createElement('div');
      body.className = 'cam-body';
      body.innerHTML = `<div class="meta">${camMeta(c)}</div>`;
      if (state.images.size) {
        const sel = document.createElement('select');
        const ak = assignKey(cam.name, state.frame);
        sel.innerHTML = `<option value="">image${multiFrame() ? ` (frame ${esc(state.frames[state.frame].name)})` : ''}: auto</option>` + [...state.images.keys()].map((k) => `<option value="${esc(k)}" ${state.assign[ak] === k ? 'selected' : ''}>${esc(k)}</option>`).join('');
        sel.style.width = '100%'; sel.style.marginBottom = '6px';
        sel.addEventListener('change', () => { if (sel.value) state.assign[ak] = sel.value; else delete state.assign[ak]; bindImages(); updateAll(); });
        body.appendChild(sel);
      }
      const h1 = document.createElement('div'); h1.className = 'sub'; h1.textContent = 'Extrinsics (relative)';
      const grid = document.createElement('div'); grid.className = 'nudge';
      for (const [key, unit, range, step] of NUDGES) {
        sliderRow(grid, key, unit, range, step, () => cam.nudge[key], (v) => { cam.nudge[key] = v; applyNudge(cam); }, c.locked || !!beforeStash);
      }
      const h2 = document.createElement('div'); h2.className = 'sub'; h2.textContent = 'Intrinsics (px, relative)';
      const grid2 = document.createElement('div'); grid2.className = 'nudge';
      const b = cam.baseIntr;
      const fr = Math.max(1, Math.round(b.fx * 0.05)), cr = Math.max(1, Math.round((cam.calibWidth || cam.width) * 0.03));
      for (const [key, range] of [['fx', fr], ['fy', fr], ['cx', cr], ['cy', cr]]) {
        sliderRow(grid2, key, 'px', range, 0.1, () => cam.intrNudge[key], (v) => { cam.intrNudge[key] = v; applyNudge(cam); }, c.locked || !!beforeStash);
      }
      body.append(h1, grid, h2, grid2);
      const row = document.createElement('div'); row.className = 'row';
      const reset = document.createElement('button'); reset.textContent = 'Reset this camera';
      reset.disabled = c.locked || !!beforeStash;
      if (c.locked) { const note = document.createElement('div'); note.className = 'meta'; note.textContent = 'Locked. Unlock (🔓) to change it.'; body.append(note); }
      else if (beforeStash) { const note = document.createElement('div'); note.className = 'meta'; note.textContent = 'Showing the calibration before your adjustments. Click After (or press B) to change it.'; body.append(note); }
      reset.addEventListener('click', () => {
        for (const k in cam.nudge) cam.nudge[k] = 0;
        for (const k in cam.intrNudge) cam.intrNudge[k] = 0;
        applyNudge(cam); onCameraMoved(); renderCamList();
      });
      row.appendChild(reset);
      body.appendChild(row);
      div.appendChild(body);
    }
    el.appendChild(div);
  });
  updateCamBadges();
}

function toggleLock(c) { c.locked = !c.locked; state.pendingLocked = null; renderCamList(); renderTabs(); }

// lock / unlock buttons for every camera, and a note on what will move
function renderLockButtons(el) {
  el.innerHTML = '';
  for (const c of state.cams) {
    const b = document.createElement('button');
    b.className = c.locked ? 'locked' : '';
    b.innerHTML = `<i style="background:${c.color}"></i>${esc(c.cam.name)} <span class="st">${c.locked ? '🔒 fixed' : '↻ adjusted'}</span>`;
    b.title = c.locked ? `${c.cam.name} is a reference: it does not move. Click to unlock.` : `${c.cam.name} will be adjusted. Click to lock it as a reference.`;
    b.addEventListener('click', () => toggleLock(c));
    el.appendChild(b);
  }
  const locked = state.cams.filter((c) => c.locked), free = state.cams.filter((c) => !c.locked && c.visible);
  const note = document.createElement('span');
  note.className = 'note';
  if (!state.cams.length) note.textContent = 'No cameras loaded.';
  else if (!locked.length) { note.className += ' warn'; note.textContent = 'Lock at least one camera you trust first.'; }
  else if (!free.length) { note.className += ' warn'; note.textContent = 'All cameras are locked: nothing would move.'; }
  else note.textContent = `→ adjusts ${free.map((c) => c.cam.name).join(', ')}`;
  el.appendChild(note);
}
// Align tab, step 1: lock / unlock cameras right there, and say what will happen
function renderCalInfo() {
  renderLockButtons($('tex-cams'));
  const el = $('cal-cams');
  if (!el) return;
  renderLockButtons(el);

  // how many paired lines Auto-calibrate has to work with
  const info = $('cal-info-lines');
  const paired = lastResults.filter((r) => r.pairs.length);
  if (!paired.length) { info.className = 'cal-info warn'; info.textContent = 'No paired lines yet: mark lines in the Lines tab, or use Auto-align.'; }
  else { info.className = 'cal-info'; info.textContent = `Now: ${paired.length} paired label${paired.length === 1 ? '' : 's'}, ${paired.reduce((n, r) => n + r.pairs.length, 0)} camera pairs.`; }
  const t = state.settings.matchTol;
  $('cal-tols').textContent = [t, t / 2, Math.max(0.08, t / 4)].map((x) => Math.round(x * 100)).join(' → ') + ' cm';
}

function updateCamBadges() {
  document.querySelectorAll('#cam-list .cam').forEach((div, i) => {
    const c = state.cams[i]; if (!c) return;
    const st = div.querySelector('.st');
    const n = isNudged(c.cam);
    st.className = 'st' + (!c.imageKey ? ' bad' : n ? ' nudged' : '');
    st.textContent = !c.imageKey ? 'no image' : n ? 'adjusted' : c.cam.model;
    div.classList.toggle('locked', !!c.locked);
    const meta = div.querySelector('.meta');
    if (meta) meta.innerHTML = camMeta(c);
  });
  const any = state.cams.some((c) => isNudged(c.cam));
  $('nudge-bar').hidden = !any && !beforeStash;
  $('nudge-bar').classList.toggle('before', !!beforeStash);
  $('nudge-bar-msg').textContent = beforeStash
    ? `Showing the calibration as loaded, before your adjustments (${beforeStash.filter((s) => s.moved).length} camera(s) adjusted).`
    : 'Cameras adjusted.';
  $('btn-show-before').setAttribute('aria-pressed', String(!!beforeStash));
  $('btn-show-after').setAttribute('aria-pressed', String(!beforeStash));
}

// Before / After: show everything (views, lines, Align numbers) with the calibration as loaded.
// The adjustments are kept aside and put back by After, and before anything that changes or
// writes the calibration (sliders are disabled meanwhile).
let beforeStash = null;
function restoreAfter() {
  if (!beforeStash) return false;
  state.cams.forEach((c, i) => { const s = beforeStash[i]; if (s) { c.cam.nudge = s.nudge; c.cam.intrNudge = s.intr; applyNudge(c.cam); } });
  beforeStash = null;
  return true;
}
function showBefore(on) {
  if (on === !!beforeStash) return;
  if (on) {
    if (!state.cams.some((c) => isNudged(c.cam))) return;
    beforeStash = state.cams.map((c) => ({ nudge: { ...c.cam.nudge }, intr: { ...c.cam.intrNudge }, moved: isNudged(c.cam) }));
    for (const c of state.cams) {
      for (const k in c.cam.nudge) c.cam.nudge[k] = 0;
      for (const k in c.cam.intrNudge) c.cam.intrNudge[k] = 0;
      applyNudge(c.cam);
    }
  } else restoreAfter();
  onCameraMoved(); renderCamList(); updateCamBadges();
}
$('btn-show-before').addEventListener('click', () => showBefore(true));
$('btn-show-after').addEventListener('click', () => showBefore(false));
// anything that changes or writes the calibration acts on the adjusted one
document.addEventListener('click', (e) => {
  if (beforeStash && e.target.closest('#btn-autocal, #btn-autoalign, #btn-undo-cal, #btn-reset-all, #btn-dl-calib2, #btn-bake, #btn-export, #btn-share')) showBefore(false);
}, true);

let movedTimer = null;
function onCameraMoved() {
  refreshMaterial();
  rebuildFrustums();
  // with many lines the heights are worked out again once the camera stops moving
  heightsHold = state.settings.heights && state.lines.length > 300;
  updateResults();
  clearTimeout(heightsTimer);
  if (heightsHold) { heightsHold = false; heightsTimer = setTimeout(() => { updateResults(); drawImage(); requestRender(); }, 250); }
  drawImage();
  clearTimeout(movedTimer);
  movedTimer = setTimeout(() => { updateCamBadges(); if (state.cmpCalib) updateBlendUI(); }, 80);
}

function renderAbSelects() {
  for (const [k, key] of [['a', 'camA'], ['b', 'camB']]) {
    if (pendingAB[k] != null) {
      const idx = state.cams.findIndex((c) => c.cam.name === pendingAB[k]);
      if (idx >= 0) { state.settings[key] = idx; pendingAB[k] = null; }
    }
  }
  for (const [id, key] of [['set-a', 'camA'], ['set-b', 'camB']]) {
    const sel = $(id);
    sel.innerHTML = state.cams.slice(0, MAX_CAMS).map((c, i) => `<option value="${i}" ${state.settings[key] === i ? 'selected' : ''}>${esc(c.cam.name)}</option>`).join('');
  }
}

// ---------------------------------------------------------------- annotator
const imgCanvas = $('img-canvas');
const ictx = imgCanvas.getContext('2d');
const iview = { s: 1, ox: 0, oy: 0 };
let drag = null;

function renderTabs() {
  const el = $('cam-tabs');
  el.innerHTML = '';
  state.cams.forEach((c, i) => {
    const b = document.createElement('button');
    const n = state.lines.filter((l) => l.camera === c.cam.name && inCurFrame(l)).length;
    b.innerHTML = `<i style="background:${c.color}"></i>${c.locked ? '🔒 ' : ''}${esc(c.cam.name)}${n ? ` <span style="color:var(--muted)">${n}</span>` : ''}`;
    if (i === state.activeCam) b.className = 'on';
    b.addEventListener('click', () => selectCam(i));
    el.appendChild(b);
  });
}

function selectCam(i) {
  hideSameBar();
  state.activeCam = i;
  state.selectedLine = null;
  renderTabs();
  fitImageView();
  drawImage();
}

function activeEntry() { return state.cams[state.activeCam]; }

// ---- raw vs rectified display. Lines are always stored in raw image pixels.
// The rectified view is sized to hold every pixel of the raw image: the raw image's outline is
// unprojected and the pinhole image plane is made just large enough for it, at the camera's own
// focal length (so the centre keeps its resolution), shrunk only to stay within RECT_MAX_PX.
// Only rays wider than the max field of view (very wide fisheyes) cannot fit a pinhole and are cut.
const RECT_MAX_PX = 6e6, RECT_MAX_SIDE = 6000;
const rectKCache = new Map();
function rectIntrinsics(cam) {
  const maxHalf = (Math.min(170, Math.max(20, state.settings.rectFov)) * Math.PI) / 360;
  const key = [cam.model, cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy, cam.skew, cam.dist.join(), maxHalf].join('|');
  const hit = rectKCache.get(cam.name);
  if (hit && hit.key === key) return hit.K;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, clipped = false;
  const N = 48;
  for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) {
    const r = unprojectCam(cam, (cam.width * i) / N, (cam.height * j) / N);
    if (!r) continue;
    const rho = Math.hypot(r[0], r[1]);
    let x = 0, y = 0;
    if (rho > 1e-12) {
      const th = Math.atan2(rho, r[2]);
      if (th > maxHalf + 1e-9) clipped = true;
      const t = Math.tan(Math.min(th, maxHalf)) / rho;
      x = r[0] * t; y = r[1] * t;
    }
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (!(x1 > x0 && y1 > y0)) { x0 = y0 = -1; x1 = y1 = 1; }
  const fx = Math.abs(cam.fx), fy = Math.abs(cam.fy);
  const w = (x1 - x0) * fx, h = (y1 - y0) * fy;
  const s = Math.min(1, Math.sqrt(RECT_MAX_PX / (w * h)), RECT_MAX_SIDE / w, RECT_MAX_SIDE / h);
  const K = { fx: fx * s, fy: fy * s, cx: -x0 * fx * s, cy: -y0 * fy * s, width: Math.ceil(w * s), height: Math.ceil(h * s), clipped };
  rectKCache.set(cam.name, { key, K });
  return K;
}
// the camera model used for drawing: the real one, or a distortion-free pinhole with the same pose
function viewCam(c) {
  const cam = c.cam;
  if (state.settings.imgMode !== 'rect') return cam;
  return { name: cam.name, model: 'pinhole', dist: [0, 0, 0, 0, 0, 0, 0, 0], skew: 0, maxFov: (89.5 * Math.PI) / 180, R: cam.R, C: cam.C, framePose: cam.framePose, ...rectIntrinsics(cam) };
}
function rawToView(c, v, p) {
  if (v === c.cam) return p;
  const r = unprojectCam(c.cam, p[0], p[1]);
  return r ? projectCam(v, r) : null;
}
function viewToRaw(c, v, q) {
  if (v === c.cam) return q;
  const r = unprojectCam(v, q[0], q[1]);
  return r ? projectCam(c.cam, r) : null;
}

const rectCache = new Map();
function rectifiedImage(c, v) {
  const im = state.images.get(c.imageKey);
  const cam = c.cam;
  const key = [cam.model, cam.fx, cam.fy, cam.cx, cam.cy, cam.skew, cam.dist.join(), v.width, v.height, v.fx, v.fy, v.cx, v.cy].join('|');
  const hit = rectCache.get(cam.name);
  if (hit && hit.key === key && hit.source === im.source) return hit.canvas;
  const src = imageRGBA(im.source);
  const sx = src.w / cam.width, sy = src.h / cam.height;
  const out = document.createElement('canvas');
  out.width = v.width; out.height = v.height;
  const octx2 = out.getContext('2d');
  const img = octx2.createImageData(v.width, v.height);
  const d = src.data, o = img.data, W = src.w;
  const ray = [0, 0, 1];
  for (let y = 0; y < v.height; y++) {
    ray[1] = (y + 0.5 - v.cy) / v.fy;
    for (let x = 0; x < v.width; x++) {
      ray[0] = (x + 0.5 - v.cx) / v.fx;
      const q = projectCam(cam, ray);
      if (!q) continue;
      const u = q[0] * sx - 0.5, w = q[1] * sy - 0.5;
      if (u < 0 || w < 0 || u > src.w - 1.001 || w > src.h - 1.001) continue;
      const iu = Math.floor(u), iw = Math.floor(w), fu = u - iu, fw = w - iw;
      const i00 = (iw * W + iu) * 4, i01 = i00 + 4, i10 = i00 + W * 4, i11 = i10 + 4;
      const k = (y * v.width + x) * 4;
      for (let ch = 0; ch < 3; ch++) {
        o[k + ch] = (d[i00 + ch] * (1 - fu) + d[i01 + ch] * fu) * (1 - fw) + (d[i10 + ch] * (1 - fu) + d[i11 + ch] * fu) * fw;
      }
      o[k + 3] = 255;
    }
  }
  octx2.putImageData(img, 0, 0);
  rectCache.set(cam.name, { key, source: im.source, canvas: out });
  return out;
}

function fitImageView() {
  const c = activeEntry();
  const W = imgCanvas.clientWidth, H = imgCanvas.clientHeight - 22;
  if (!c || !W || !H) return;
  const v = viewCam(c);
  const s = Math.min(W / v.width, H / v.height);
  iview.s = s; iview.ox = (W - v.width * s) / 2; iview.oy = (H - v.height * s) / 2;
}

const toScr = (p) => [p[0] * iview.s + iview.ox, p[1] * iview.s + iview.oy];
const toImg = (x, y) => [(x - iview.ox) / iview.s, (y - iview.oy) / iview.s];

function polyline(ctx, pts, cam, opts = {}) {
  // draws a polyline in image coords, splitting at large jumps
  ctx.beginPath();
  let pen = false, prev = null;
  for (const p of pts) {
    if (!p) { pen = false; prev = null; continue; }
    const s = toScr(p);
    if (prev && Math.hypot(p[0] - prev[0], p[1] - prev[1]) > (opts.maxJump || 1e9)) pen = false;
    if (pen) ctx.lineTo(...s); else ctx.moveTo(...s);
    pen = true; prev = p;
  }
  ctx.stroke();
}

function sampleGroundInto(cam, A, B, n) {
  const out = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const P = [A[0] + (B[0] - A[0]) * t, A[1] + (B[1] - A[1]) * t, A[2] + (B[2] - A[2]) * t];
    const px = worldToPixel(cam, P);
    out.push(px && inImage(cam, px, Math.max(cam.width, cam.height)) ? px : null);
  }
  return out;
}

// curve of a stored (raw-pixel) line in view coordinates
// A line's end may lie outside the image, up to one image size past the border, where the camera
// model still maps that pixel to a ray and back and that ray meets the ground: a long straight line then shows on the ground
// where it would run beyond what the camera sees.
const edgeM = (cam) => Math.max(cam.width, cam.height);
function okEnd(cam, p) {
  if (!p || !inImage(cam, p, edgeM(cam)) || !pixelToGround(cam, p[0], p[1], state.settings.groundZ)) return false; // (sky has no ground)
  if (inImage(cam, p, 1)) return true;
  const r = unprojectCam(cam, p[0], p[1]), q = r && projectCam(cam, r);
  return !!q && Math.hypot(q[0] - p[0], q[1] - p[1]) < 1;
}
// Pixel ends of the ground segment `seg` stretched along its own direction to span A..B (`want`
// says per side whether to stretch), each as far out as okEnd allows and the pixel maps back to
// that ground point. null if an end has no pixel.
function stretchedEnds(cam, seg, A, B, want = [true, true]) {
  const d = [seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]], L2 = d[0] * d[0] + d[1] * d[1];
  if (L2 < 1e-9) return null;
  const tOf = (P) => ((P[0] - seg[0][0]) * d[0] + (P[1] - seg[0][1]) * d[1]) / L2;
  const tA = tOf(A), tB = tOf(B), g = state.settings.groundZ;
  const end = (tIn, tOut) => {
    for (let k = 0; k <= 40; k++) {
      const t = tOut + ((tIn - tOut) * k) / 40, x = seg[0][0] + d[0] * t, y = seg[0][1] + d[1] * t;
      const px = worldToPixel(cam, gp(cam, x, y));
      if (k === 40) return px;
      const G = okEnd(cam, px) && pixelToGround(cam, px[0], px[1], g);
      if (G && Math.hypot(G[0] - x, G[1] - y) < 0.02) return px;
    }
    return null;
  };
  const a = end(0, want[0] ? Math.min(0, tA, tB) : 0), b = end(1, want[1] ? Math.max(1, tA, tB) : 1);
  return a && b ? [a, b] : null;
}
// view point nearest to `to` on the way from `from` that is a valid line end (a wide lens maps
// only so far past its border)
function fitEnd(c, v, from, to) {
  const ok = (q) => okEnd(c.cam, viewToRaw(c, v, q));
  if (ok(to)) return to;
  const at = (t) => [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t];
  if (!ok(from)) return to;
  let lo = 0, hi = 1;
  for (let i = 0; i < 20; i++) { const m = (lo + hi) / 2; if (ok(at(m))) lo = m; else hi = m; }
  return at(lo);
}
function lineInView(c, v, l) {
  const A = rawToView(c, v, l.a), B = rawToView(c, v, l.b);
  if (!A || !B) return null;
  return { A, B, pts: segmentCurve(v, A, B, 40) };
}

function drawImage() { drawImageInner(); placeLinePop(); }
function drawImageInner() {
  const dpr = Math.min(window.devicePixelRatio, 2);
  const W = imgCanvas.clientWidth, H = imgCanvas.clientHeight;
  if (imgCanvas.width !== Math.round(W * dpr) || imgCanvas.height !== Math.round(H * dpr)) {
    imgCanvas.width = Math.round(W * dpr); imgCanvas.height = Math.round(H * dpr);
    fitImageView();
  }
  const ctx = ictx;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#07090c'; ctx.fillRect(0, 0, imgCanvas.width, imgCanvas.height);
  const c = activeEntry();
  if (!c) return;
  const v = viewCam(c);
  $('rect-fov-wrap').hidden = !v.clipped;
  // image
  ctx.setTransform(dpr * iview.s, 0, 0, dpr * iview.s, dpr * iview.ox, dpr * iview.oy);
  ctx.imageSmoothingEnabled = iview.s < 2;
  if (c.imageKey) {
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, v.width, v.height);
    ctx.drawImage(v === c.cam ? state.images.get(c.imageKey).source : rectifiedImage(c, v), 0, 0, v.width, v.height);
  } else {
    ctx.fillStyle = '#151a22'; ctx.fillRect(0, 0, v.width, v.height);
    ctx.fillStyle = '#8b96a8'; ctx.font = `${Math.max(12, v.height / 20)}px sans-serif`; ctx.textAlign = 'center';
    ctx.fillText('no image for this camera', v.width / 2, v.height / 2);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.save();
  const [ix0, iy0] = toScr([0, 0]), [ix1, iy1] = toScr([v.width, v.height]);
  ctx.beginPath(); ctx.rect(ix0, iy0, ix1 - ix0, iy1 - iy0); ctx.clip();
  const g = state.settings.groundZ;
  const unclip = () => { ctx.restore(); ctx.save(); }; // lines may end outside the image

  // ground grid reprojected
  if (state.settings.imgGrid) {
    const step = Math.max(0.1, state.settings.gridStep), R = state.settings.maxRange;
    const cx = v.C[0], cy = v.C[1];
    const n = Math.max(20, Math.round((2 * R) / 0.2));
    const jump = Math.max(v.width, v.height) * 0.5;
    ctx.lineWidth = 1;
    for (const axis of [0, 1]) {
      const c0 = axis ? cy : cx;
      for (let k = Math.ceil((c0 - R) / step); k <= Math.floor((c0 + R) / step); k++) {
        const val = k * step;
        const isAxis = Math.abs(val) < 1e-9, major = k % 5 === 0;
        const A = axis ? gp(v, cx - R, val) : gp(v, val, cy - R);
        const B = axis ? gp(v, cx + R, val) : gp(v, val, cy + R);
        ctx.strokeStyle = isAxis ? (axis ? '#ff5555cc' : '#55ff55cc') : major ? '#ffffff88' : '#ffffff40';
        polyline(ctx, sampleGroundInto(v, A, B, n), v, { maxJump: jump });
      }
    }
  }

  // other cameras' lines reprojected through the ground into this camera
  const ownLabels = new Set(state.lines.filter(isActiveSlot).map((l) => l.label));
  const detOnly = state.tab === 'settings'; // Settings: only the detected edges
  for (const l of detOnly ? [] : shownLines()) {
    if (isActiveSlot(l) || futureHidden(l)) continue; // (lines of other frames are drawn like other cameras')
    const oc = camByName(l.camera);
    if (!oc) continue;
    const seg = groundSeg(l);
    if (!seg) continue;
    if (l.pt) { // another camera's ground point: a dashed ring where it lands in this camera
      const q = worldToPixel(v, seg[0]);
      if (!q || !inImage(v, q, 0)) continue;
      const s = toScr(q), sel = state.selectedLabel === l.label || state.hoverLine === l;
      ctx.setLineDash([3, 3]); ctx.lineWidth = sel ? 2.4 : 1.6; ctx.strokeStyle = oc.color;
      ctx.beginPath(); ctx.arc(s[0], s[1], sel ? 9 : 6.5, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
      if (sel) tag(ctx, `${l.label} · ${lineTag(l)}`, s[0], s[1] + 18, oc.color, '#000a');
      continue;
    }
    const pts = sampleGroundInto(v, seg[0], seg[1], 48);
    if (!pts.some(Boolean)) continue;
    const sel = state.selectedLabel === l.label || state.hoverLine === l;
    ctx.setLineDash([7, 5]);
    ctx.strokeStyle = '#000b'; ctx.lineWidth = sel ? 4.5 : 3.5;
    polyline(ctx, pts, v, { maxJump: v.width * 0.5 });
    ctx.strokeStyle = oc.color; ctx.lineWidth = sel ? 2.5 : 1.6;
    polyline(ctx, pts, v, { maxJump: v.width * 0.5 });
    ctx.setLineDash([]);
    if (sel || (!ownLabels.has(l.label) && !isAutoLabel(l.label))) {
      const vis = pts.filter(Boolean);
      const s = toScr(vis[Math.floor(vis.length / 2)]);
      tag(ctx, `${l.label} · ${lineTag(l)}`, s[0], s[1] + 14, oc.color, '#000a');
    }
  }

  // edges found by the line detector (yellow), to check the detection settings
  if (state.settings.showDet || state.tab === 'settings') {
    const segs = detectedSegments(c);
    ctx.lineWidth = 1.6;
    for (const sg of segs) {
      const pts = sampleGroundInto(v, gp(v, sg.a[0], sg.a[1]), gp(v, sg.b[0], sg.b[1]), 24);
      ctx.strokeStyle = '#000a'; ctx.lineWidth = 3.2; polyline(ctx, pts, v, { maxJump: v.width * 0.5 });
      ctx.strokeStyle = '#ffe14d'; ctx.lineWidth = 1.6; polyline(ctx, pts, v, { maxJump: v.width * 0.5 });
    }
    // ground-point candidates of the chosen detector (cyan), before matching between cameras
    const kps = detectedPoints(c);
    for (const kp of kps || []) {
      const q = worldToPixel(v, gp(v, kp.x, kp.y));
      if (!q || !inImage(v, q, 0)) continue;
      const s = toScr(q);
      ctx.beginPath(); ctx.arc(s[0], s[1], 3.5, 0, Math.PI * 2);
      ctx.strokeStyle = '#000a'; ctx.lineWidth = 3; ctx.stroke();
      ctx.strokeStyle = '#4de1ff'; ctx.lineWidth = 1.4; ctx.stroke();
    }
    const ptTxt = kps ? `${kps.length} ground point${kps.length === 1 ? '' : 's'}` : 'ground points: loading…';
    const txt = `${segs.length} edge line${segs.length === 1 ? '' : 's'} (yellow), ${ptTxt} (blue) detected in ${c.cam.name}`;
    ctx.font = '600 11px ui-sans-serif, system-ui, sans-serif';
    tag(ctx, txt, Math.max(ix0, 0) + 10 + ctx.measureText(txt).width / 2, Math.max(iy0, 0) + 16, '#ffe14d', '#000b');
    const dc = $('det-count');
    if (dc) dc.textContent = `${c.cam.name}: ${segs.length} edge lines${state.detMs != null ? ` · ${Math.round(state.detMs)} ms` : ''} · ${ptTxt}${kps && state.ptMs != null ? ` · ${Math.round(state.ptMs)} ms` : ''}`;
  }

  // own lines
  unclip();
  for (const l of detOnly ? [] : state.lines) {
    if (!isActiveSlot(l)) continue;
    const lv = lineInView(c, v, l);
    if (!lv) continue;
    const sel = state.selectedLine === l || state.multiSel.has(l), hov = state.hoverLine === l && !sel;
    const selLabel = state.selectedLabel === l.label;
    const doomed = hov && state.tool === 'erase';
    if (l.pt) { // own ground point: a ring with a dot
      const s = toScr(lv.A);
      ctx.lineWidth = sel || hov ? 4.5 : 3.5; ctx.strokeStyle = doomed ? '#ff4d4d' : sel ? '#fff' : '#000c';
      ctx.beginPath(); ctx.arc(s[0], s[1], sel ? 8 : 6, 0, Math.PI * 2); ctx.stroke();
      ctx.lineWidth = sel || hov || selLabel ? 2.4 : 1.8; ctx.strokeStyle = c.color; ctx.stroke();
      ctx.beginPath(); ctx.arc(s[0], s[1], 1.6, 0, Math.PI * 2); ctx.fillStyle = c.color; ctx.fill();
      if (sel || hov || selLabel) tag(ctx, l.label, s[0], s[1] - 16, '#fff', '#000b');
      continue;
    }
    ctx.strokeStyle = doomed ? '#ff4d4d' : sel ? '#fff' : hov ? '#fffa' : '#000c'; ctx.lineWidth = doomed ? 8 : sel ? 6 : hov ? 6 : selLabel ? 4.5 : 4;
    polyline(ctx, lv.pts, v);
    ctx.strokeStyle = c.color; ctx.lineWidth = selLabel || sel || hov ? 2.8 : 2;
    polyline(ctx, lv.pts, v);
    for (const p of [lv.A, lv.B]) {
      const s = toScr(p);
      ctx.beginPath(); ctx.arc(s[0], s[1], sel ? 6 : 4.5, 0, Math.PI * 2);
      ctx.fillStyle = c.color; ctx.fill(); ctx.strokeStyle = '#000'; ctx.lineWidth = 1.5; ctx.stroke();
    }
    const s = toScr(lv.A);
    if (sel || hov || selLabel || !isAutoLabel(l.label)) tag(ctx, l.label, s[0], s[1] - 14, '#fff', '#000b');
  }

  // selection box
  if (drag && drag.kind === 'box') {
    const [bx, by] = [Math.min(drag.x0, drag.x1), Math.min(drag.y0, drag.y1)];
    ctx.fillStyle = '#4da3ff22'; ctx.strokeStyle = '#4da3ff'; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
    ctx.fillRect(bx, by, Math.abs(drag.x1 - drag.x0), Math.abs(drag.y1 - drag.y0));
    ctx.strokeRect(bx + 0.5, by + 0.5, Math.abs(drag.x1 - drag.x0), Math.abs(drag.y1 - drag.y0));
    ctx.setLineDash([]);
  }
  // line being drawn (view coordinates)
  if (drag && drag.kind === 'draw' && drag.b && !drag.noDraw) {
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
    polyline(ctx, segmentCurve(v, drag.a, drag.b, 40), v);
    ctx.setLineDash([]);
  }

  // hovered ground point from the 2D/3D views
  if (state.hover) {
    const px = worldToPixel(v, state.hover);
    if (px && inImage(v, px)) {
      const s = toScr(px);
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(s[0], s[1], 9, 0, Math.PI * 2);
      ctx.moveTo(s[0] - 15, s[1]); ctx.lineTo(s[0] + 15, s[1]); ctx.moveTo(s[0], s[1] - 15); ctx.lineTo(s[0], s[1] + 15); ctx.stroke();
    }
  }
  ctx.restore();
}

new ResizeObserver(() => { fitImageView(); drawImage(); }).observe($('img-wrap'));

function linesOfActive() { return state.lines.filter(isActiveSlot); }

function hitTest(x, y) {
  const c = activeEntry();
  if (!c) return null;
  const v = viewCam(c);
  // the selected line first, then the closest one
  const views = linesOfActive().map((l) => [l, lineInView(c, v, l)]).filter(([, lv]) => lv)
    .sort(([l1], [l2]) => (l2 === state.selectedLine) - (l1 === state.selectedLine));
  let best = null;
  for (const [l, lv] of views) {
    for (const [end, p] of [['a', lv.A], ['b', lv.B]]) {
      // generous grab zone on the selected line, tight on the others (so new lines can
      // be started right next to them)
      if (l !== state.selectedLine || l.pt) continue; // only the selected line has handles (a point has none)
      const s = toScr(p), d = Math.hypot(s[0] - x, s[1] - y), tol = 9;
      if (d < tol && (!best || d < best.d - (l === state.selectedLine ? 4 : 0))) best = { kind: 'end', line: l, end, d };
    }
  }
  if (best) return best;
  for (const [l, lv] of views) {
    const pts = lv.pts.map(toScr);
    for (let i = 0; i + 1 < pts.length; i++) {
      const [p, q] = [pts[i], pts[i + 1]];
      const dx = q[0] - p[0], dy = q[1] - p[1];
      const t = Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / (dx * dx + dy * dy || 1)));
      const d = Math.hypot(p[0] + dx * t - x, p[1] + dy * t - y);
      if (d < 7 && (!best || d < best.d)) best = { kind: 'line', line: l, d };
    }
  }
  if (best) return best;
  // other cameras' lines, drawn dashed (labels this camera does not have yet): clicking
  // one pairs the selected line with it, or picks its label for the next drag
  const own = new Set(linesOfActive().map((l) => l.label));
  for (const l of shownLines()) {
    if (isActiveSlot(l) || own.has(l.label) || futureHidden(l)) continue;
    const seg = groundSeg(l);
    if (!seg) continue;
    const pts = sampleGroundInto(v, seg[0], seg[1], 48).map((q) => q && inImage(v, q, 0) ? toScr(q) : null);
    for (let i = 0; i + 1 < pts.length; i++) {
      const [p, q] = [pts[i], pts[i + 1]];
      if (!p || !q) continue;
      const dx = q[0] - p[0], dy = q[1] - p[1];
      const t = Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / (dx * dx + dy * dy || 1)));
      const d = Math.hypot(p[0] + dx * t - x, p[1] + dy * t - y);
      if (d < 7 && (!best || d < best.d)) best = { kind: 'ghost', line: l, d };
    }
  }
  return best;
}

function evPos(e) { const r = imgCanvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }

// ---- line tools: select (box selection), draw, erase
const TOOL_HINTS = {
  select: '<b>Select</b>: click a line to select it · drag a box around lines to select several (Shift adds / Shift-click toggles) · drag a selected line to move it, its end handles to adjust it · Del deletes, Esc deselects · wheel zooms, right-drag pans, double-click fits · R: raw / rectified · V / D / E switch tools.',
  draw: "<b>Draw</b>: drag along a painted ground line to add it (also past the image border, to show where a long straight line runs on); every drag adds the next line (it gets the label of another camera's line on the same paint, else a new one) · click a line to select it, then click another camera's dashed line to pair them · drag the selected line's end handles to adjust, Alt-drag to move · ⌘Z / Ctrl+Z undoes · wheel zooms, right-drag pans, double-click fits · R: raw / rectified · V / D / E switch tools.",
  erase: '<b>Erase</b>: click a line, or drag across several, to delete them from this camera · ⌘Z / Ctrl+Z brings them back · wheel zooms, right-drag pans · V / D / E switch tools.',
};
function setTool(tool) {
  if (!TOOL_HINTS[tool]) tool = 'draw';
  state.tool = tool;
  try { localStorage.setItem('projekt.tool', tool); } catch {}
  for (const b of $('tool-seg').querySelectorAll('button')) b.classList.toggle('on', b.dataset.tool === tool);
  imgCanvas.classList.toggle('tool-select', tool === 'select');
  imgCanvas.classList.toggle('tool-erase', tool === 'erase');
  imgCanvas.style.cursor = '';
  $('img-hint').innerHTML = TOOL_HINTS[tool] + ' Mark the <b>same label</b> in two or more cameras to compare them.';
  if (tool === 'erase' && (state.selectedLine || state.multiSel.size)) { selectLine(null); updateMultiBar(); }
  state.hoverLine = null;
  drawImage();
}
for (const b of $('tool-seg').querySelectorAll('button')) b.addEventListener('click', () => setTool(b.dataset.tool));
// delete this camera's line under (x, y) screen px, during an eraser stroke
function eraseAt(x, y) {
  const hit = hitTest(x, y);
  if (!hit || hit.kind === 'ghost') return;
  const l = hit.line;
  state.lines = state.lines.filter((o) => o !== l);
  drag.erased.push(l);
  if (state.selectedLine === l) state.selectedLine = null;
  state.multiSel.delete(l);
  state.hoverLine = null;
  onLinesChanged(false);
}
// this camera's lines with any part inside the screen rectangle
function linesInBox(x0, y0, x1, y1) {
  const c = activeEntry();
  if (!c) return [];
  const v = viewCam(c);
  const [l, r, t, b] = [Math.min(x0, x1), Math.max(x0, x1), Math.min(y0, y1), Math.max(y0, y1)];
  const inside = (p) => p[0] >= l && p[0] <= r && p[1] >= t && p[1] <= b;
  return linesOfActive().filter((line) => {
    const lv = lineInView(c, v, line);
    if (!lv) return false;
    const pts = lv.pts.filter(Boolean).map(toScr);
    for (let i = 0; i < pts.length; i++) {
      if (inside(pts[i])) return true;
      // a segment crossing the box without a sample inside it
      if (i && segHitsBox(pts[i - 1], pts[i], l, r, t, b)) return true;
    }
    return false;
  });
}
function segHitsBox(p, q, l, r, t, b) {
  let t0 = 0, t1 = 1;
  const dx = q[0] - p[0], dy = q[1] - p[1];
  for (const [pp, qq] of [[-dx, p[0] - l], [dx, r - p[0]], [-dy, p[1] - t], [dy, b - p[1]]]) {
    if (pp === 0) { if (qq < 0) return false; continue; }
    const k = qq / pp;
    if (pp < 0) t0 = Math.max(t0, k); else t1 = Math.min(t1, k);
    if (t0 > t1) return false;
  }
  return true;
}
function setMultiSel(set) {
  set = new Set([...set].filter((l) => state.lines.includes(l)));
  if (set.size === 1) { state.multiSel = new Set(); selectLine([...set][0]); return; }
  state.multiSel = set;
  state.selectedLine = null;
  if (set.size) state.selectedLabel = null;
  updateMultiBar();
  updateResults(); drawImage(); requestRender();
}
function updateMultiBar() {
  const n = state.multiSel.size;
  $('multi-bar').hidden = n < 2;
  if (n >= 2) $('mb-text').textContent = `${n} lines selected: ${shortList([...state.multiSel].map((l) => l.label), 5)}`;
}
function deleteMultiSel() {
  const del = state.multiSel;
  if (!del.size) return;
  state.lines = state.lines.filter((l) => !del.has(l));
  status(`Deleted ${del.size} lines · ⌘Z / Ctrl+Z brings them back`, 'ok');
  state.multiSel = new Set(); state.hoverLine = null;
  updateMultiBar();
  onLinesChanged(true);
}
$('mb-del').addEventListener('click', deleteMultiSel);
$('mb-x').addEventListener('click', () => setMultiSel(new Set()));
$('mb-snap').addEventListener('click', () => {
  let ok = 0;
  for (const l of state.multiSel) { const c = camByName(l.camera); if (c && snapLineInImage(c, l)) ok++; }
  status(`Snapped ${ok} of ${state.multiSel.size} lines to the nearest edge.`, ok ? 'ok' : 'warn');
  onLinesChanged(true);
});

// view coordinate under the cursor, kept within one image size of the view's border
function viewAt(v, x, y) {
  const m = edgeM(v);
  return toImg(x, y).map((val, i) => Math.max(-m, Math.min(val, (i ? v.height : v.width) + m)));
}
// view coordinate under the cursor -> raw pixel (may lie outside the image: okEnd), or null
function rawAt(c, v, x, y) {
  const p = viewToRaw(c, v, viewAt(v, x, y));
  return okEnd(c.cam, p) ? p : null;
}

imgCanvas.addEventListener('contextmenu', (e) => e.preventDefault());
imgCanvas.addEventListener('pointerdown', (e) => {
  const c = activeEntry();
  if (!c) return;
  imgCanvas.setPointerCapture(e.pointerId);
  const [x, y] = evPos(e);
  const tool = state.tab === 'settings' ? 'pan' : state.tool;
  if (e.button === 1 || e.button === 2 || (e.shiftKey && tool !== 'select') || tool === 'pan') {
    drag = { kind: 'pan', x, y, ox: iview.ox, oy: iview.oy };
    return;
  }
  if (tool === 'erase') {
    hideSameBar();
    drag = { kind: 'erase', erased: [], x, y };
    eraseAt(x, y);
    return;
  }
  if (tool === 'select') {
    const hit = hitTest(x, y);
    if (hit?.kind === 'end' && hit.line === state.selectedLine) { drag = { kind: 'end', line: hit.line, end: hit.end }; return; }
    if (hit && hit.kind !== 'ghost') {
      // drag a line (or the whole selection it belongs to) to move it; a click selects it
      const v = viewCam(c);
      const group = state.multiSel.has(hit.line) ? [...state.multiSel] : [hit.line];
      drag = { kind: 'move', line: hit.line, group: group.map((l) => ({ l, a0: rawToView(c, v, l.a), b0: rawToView(c, v, l.b) })), sx: x, sy: y, moved: false, toggle: e.shiftKey };
      return;
    }
    if (hit?.kind === 'ghost' && !e.shiftKey) { drag = { kind: 'draw', a: toImg(x, y), b: null, sx: x, sy: y, hit, noDraw: true }; return; }
    drag = { kind: 'box', x0: x, y0: y, x1: x, y1: y, add: e.shiftKey };
    return;
  }
  // Dragging draws a new line. Only the end handles of the selected line adjust it,
  // and Alt-drag moves a line; a click without dragging selects the line under it.
  const hit = hitTest(x, y);
  if (hit?.kind === 'end' && hit.line === state.selectedLine && !e.altKey) { drag = { kind: 'end', line: hit.line, end: hit.end }; return; }
  if (hit && hit.kind !== 'ghost' && e.altKey) {
    const v = viewCam(c);
    drag = { kind: 'move', line: hit.line, group: [{ l: hit.line, a0: rawToView(c, v, hit.line.a), b0: rawToView(c, v, hit.line.b) }], sx: x, sy: y, moved: false };
    return;
  }
  const vw = viewCam(c);
  hideSameBar();
  drag = { kind: 'draw', a: viewAt(vw, x, y), b: null, sx: x, sy: y, hit };
});
imgCanvas.addEventListener('pointermove', (e) => {
  const [x, y] = evPos(e);
  if (!drag) {
    let hit = hitTest(x, y);
    if (state.tool === 'erase' && hit?.kind === 'ghost') hit = null; // only this camera's lines can be erased
    const handle = hit?.kind === 'end' && hit.line === state.selectedLine && !e.altKey;
    imgCanvas.style.cursor = state.tool === 'erase' || state.tab === 'settings' ? ''
      : handle ? 'grab' : hit?.kind === 'ghost' ? (state.selectedLine ? 'copy' : 'pointer')
      : hit && (e.altKey || state.tool === 'select') ? 'move' : hit ? 'pointer' : state.tool === 'select' ? 'default' : 'crosshair';
    if ((hit?.line || null) !== state.hoverLine) { state.hoverLine = hit?.line || null; drawImage(); }
    return;
  }
  if (drag.kind === 'move') {
    if (!drag.moved && Math.hypot(x - drag.sx, y - drag.sy) < 4) return;
    drag.moved = true;
    if (drag.group.length === 1 && state.selectedLine !== drag.line) selectLine(drag.line);
    for (const g of drag.group) moveLine(g.l, g.a0, g.b0, (x - drag.sx) / iview.s, (y - drag.sy) / iview.s);
    onLinesChanged(false);
    return;
  }
  if (drag.kind === 'erase') {
    // erase everything the pointer passes over (sampled every few pixels, so fast strokes do not skip lines)
    const n = Math.ceil(Math.hypot(x - drag.x, y - drag.y) / 3);
    for (let i = 1; i <= n; i++) eraseAt(drag.x + ((x - drag.x) * i) / n, drag.y + ((y - drag.y) * i) / n);
    drag.x = x; drag.y = y;
    return;
  }
  if (drag.kind === 'box') { drag.x1 = x; drag.y1 = y; drawImage(); return; }
  if (drag.kind === 'pan') { iview.ox = drag.ox + x - drag.x; iview.oy = drag.oy + y - drag.y; drawImage(); return; }
  const c = activeEntry(), v = viewCam(c);
  if (drag.kind === 'end') {
    const from = rawToView(c, v, drag.line[drag.end === 'a' ? 'b' : 'a']);
    const p = from ? viewToRaw(c, v, fitEnd(c, v, from, viewAt(v, x, y))) : rawAt(c, v, x, y);
    if (okEnd(c.cam, p)) { drag.line[drag.end] = p; onLinesChanged(false); }
    return;
  }
  if (drag.kind === 'draw' && Math.hypot(x - drag.sx, y - drag.sy) > 4) {
    drag.b = fitEnd(c, v, drag.a, viewAt(v, x, y));
    drawImage();
  }
});
imgCanvas.addEventListener('pointerup', () => {
  if (!drag) return;
  const d = drag; drag = null;
  if (d.kind === 'erase') {
    if (d.erased.length) {
      status(`Erased ${d.erased.length} line${d.erased.length === 1 ? '' : 's'}: ${shortList(d.erased.map((l) => l.label), 6)} · ⌘Z / Ctrl+Z brings ${d.erased.length === 1 ? 'it' : 'them'} back`, 'ok');
      onLinesChanged(true);
    }
  } else if (d.kind === 'box') {
    const picked = linesInBox(d.x0, d.y0, d.x1, d.y1);
    const set = new Set(d.add ? [...state.multiSel, ...(state.selectedLine ? [state.selectedLine] : [])] : []);
    for (const l of picked) set.add(l);
    setMultiSel(set);
  } else if (d.kind === 'draw') {
    if (d.b && !d.noDraw) {
      const c = activeEntry(), v = viewCam(c);
      const a = viewToRaw(c, v, d.a), b = viewToRaw(c, v, d.b);
      if (okEnd(c.cam, a) && okEnd(c.cam, b)) {
        // One drag = one new line; the label field then moves on to the next free label,
        // so the next drag adds another line instead of replacing this one. A label typed
        // or picked by hand is used as given (and replaces that label's line here).
        const field = $('line-label').value.trim();
        const auto = !field || field === state.autoLabel;
        const line = { camera: c.cam.name, label: field || nextLabel(), a: a.map((val) => +val.toFixed(2)), b: b.map((val) => +val.toFixed(2)) };
        if (frameName()) line.frame = frameName();
        let warn = '';
        if (state.settings.snap && !snapLineInImage(c, line)) warn = ' · no light/dark edge nearby, kept as drawn';
        // automatic label: reuse the label of another camera's line on the same stretch of
        // ground, so marking the same paint in a second camera pairs them up by itself
        const match = auto ? labelNear(c, line) : null;
        if (match) line.label = match;
        else if (auto) line.label = nextLabel();
        // one segment per (camera, label): replace an existing one
        const replaced = state.lines.some((l) => sameSlot(l, line) && l.label === line.label);
        state.lines = state.lines.filter((l) => !(sameSlot(l, line) && l.label === line.label));
        state.lines.push(line);
        state.selectedLine = null; state.selectedLabel = line.label;
        suggestLabel();
        showSameBar(line, match);
        status(`${line.label} ${replaced ? 'replaced' : 'added'} in ${lineTag(line)}${match ? ' (same line as in ' + shortList(state.lines.filter((l) => l.label === match && l !== line).map(lineTag)) + ')' : ''}${warn} · click a line to edit it`, warn ? 'warn' : 'ok');
        onLinesChanged(true);
      }
    } else {
      if (d.hit?.kind === 'ghost') {
        const label = d.hit.line.label;
        if (state.selectedLine) pairLine(state.selectedLine, label); // pair the selected line with it
        else { // use its label for the next line drawn in this camera
          $('line-label').value = label; state.selectedLabel = label;
          status(`Next line: ${label}. Drag along the paint to mark it in ${activeEntry().cam.name}.`, 'ok');
          updateResults(); requestRender();
        }
      } else selectLine(d.hit?.line || null); // a click: select the line under the cursor (or none)
    }
  } else if (d.kind === 'move') {
    if (!d.moved) {
      if (d.toggle) { // Shift-click: add to / remove from the selection
        const set = new Set([...state.multiSel, ...(state.selectedLine ? [state.selectedLine] : [])]);
        set.has(d.line) ? set.delete(d.line) : set.add(d.line);
        setMultiSel(set);
      } else selectLine(d.line);
    } else { for (const g of d.group) roundLine(g.l); onLinesChanged(true); }
  } else if (d.kind === 'end') {
    d.line.a = d.line.a.map((val) => +val.toFixed(2)); d.line.b = d.line.b.map((val) => +val.toFixed(2));
    onLinesChanged(true);
  }
  drawImage();
});
imgCanvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  const [x, y] = evPos(e);
  const k = Math.exp(-e.deltaY * 0.0015);
  const [ix, iy] = toImg(x, y);
  iview.s = Math.max(0.02, Math.min(iview.s * k, 40));
  iview.ox = x - ix * iview.s; iview.oy = y - iview.s * iy;
  drawImage();
}, { passive: false });
imgCanvas.addEventListener('dblclick', () => { fitImageView(); drawImage(); });
function setImgMode(mode) {
  state.settings.imgMode = mode;
  for (const b of $('img-mode').querySelectorAll('button')) b.classList.toggle('on', b.dataset.mode === mode);
  fitImageView(); drawImage();
}
for (const b of $('img-mode').querySelectorAll('button')) b.addEventListener('click', () => setImgMode(b.dataset.mode));

// ---- line editing helpers
const roundLine = (l) => { l.a = l.a.map((val) => +val.toFixed(2)); l.b = l.b.map((val) => +val.toFixed(2)); };
// move a line by (dx, dy) view pixels from its view-space endpoints a0, b0
function moveLine(line, a0, b0, dx, dy) {
  const c = camByName(line.camera), v = viewCam(c);
  if (!a0 || !b0) return;
  const a = viewToRaw(c, v, [a0[0] + dx, a0[1] + dy]), b = viewToRaw(c, v, [b0[0] + dx, b0[1] + dy]);
  if (okEnd(c.cam, a) && okEnd(c.cam, b)) { line.a = a; line.b = b; }
}
// snap an image line to the nearest straight light/dark edge on the ground (this camera only)
function snapLineInImage(c, line) {
  if (line.pt) return false; // points are not snapped to edges
  const g = state.settings.groundZ;
  const A = pixelToGround(c.cam, line.a[0], line.a[1], g), B = pixelToGround(c.cam, line.b[0], line.b[1], g);
  const P = detection(c);
  if (!A || !B || !P) return false;
  let cands = edgeCandidates(P, A, B, { corridor: state.settings.matchTol });
  const top = Math.max(0, ...cands.map((x) => x.score));
  cands = cands.filter((x) => x.score >= 0.3 * top).sort((p, q) => Math.abs(p.off) - Math.abs(q.off));
  for (const cand of cands) {
    const r0 = snapToEdge(c.cam, luminance(state.images.get(c.imageKey).source), P, A, B, cand, g, { searchM: state.settings.det.searchM });
    const vp = r0 && visiblePart(c, r0.a, r0.b, { range: false, minLen: 0.05 });
    if (!vp) continue;
    // the edge is found in the part the camera sees; an end drawn outside the image stays out there
    const flip = (vp[1][0] - vp[0][0]) * (B[0] - A[0]) + (vp[1][1] - vp[0][1]) * (B[1] - A[1]) < 0;
    const out = [!inImage(c.cam, line.a, 0), !inImage(c.cam, line.b, 0)];
    const ends = stretchedEnds(c.cam, vp, A, B, flip ? [out[1], out[0]] : out);
    if (ends && okEnd(c.cam, ends[0]) && okEnd(c.cam, ends[1])) { line.a = flip ? ends[1] : ends[0]; line.b = flip ? ends[0] : ends[1]; roundLine(line); return true; }
  }
  return false;
}
function deleteSelectedLine() {
  if (!state.selectedLine) return;
  state.lines = state.lines.filter((l) => l !== state.selectedLine);
  state.selectedLine = null; state.hoverLine = null;
  onLinesChanged(true);
}
function renameSelectedLine(label) {
  const l = state.selectedLine;
  label = label.trim();
  if (!l || !label || label === l.label) return;
  // one line per (camera, label): an existing line with that label in this camera is replaced
  state.lines = state.lines.filter((x) => x === l || !(sameSlot(x, l) && x.label === label));
  l.label = label;
  state.selectedLabel = label; $('line-label').value = label;
  onLinesChanged(true);
}
// small popup next to the selected line
function placeLinePop() {
  const pop = $('line-pop'), l = state.selectedLine, c = activeEntry();
  const lv = l && c && isActiveSlot(l) && !drag ? lineInView(c, viewCam(c), l) : null;
  if (!lv) { pop.hidden = true; return; }
  $('lp-snap').hidden = !!l.pt;
  // outside the line's bounding box (below, else above, else to the side), so it never
  // covers the line or the area right next to it
  // ...and outside the dashed lines it could be paired with, so they stay clickable
  const v = viewCam(c), cands = pairCandidates(l).slice(0, 3);
  const pts = lv.pts.filter(Boolean).map(toScr);
  for (const o of state.lines) {
    if (sameSlot(o, l) || !cands.some((x) => x.label === o.label) || !camByName(o.camera)?.visible) continue;
    const seg = groundSeg(o);
    if (seg) for (const q of sampleGroundInto(v, seg[0], seg[1], 16)) if (q && inImage(v, q, 0)) pts.push(toScr(q));
  }
  const x0 = Math.min(...pts.map((q) => q[0])), x1 = Math.max(...pts.map((q) => q[0]));
  const y0 = Math.min(...pts.map((q) => q[1])), y1 = Math.max(...pts.map((q) => q[1]));
  const W = imgCanvas.clientWidth, H = imgCanvas.clientHeight;
  pop.hidden = false;
  if (document.activeElement !== $('lp-label')) $('lp-label').value = l.label;
  updatePairRow(l, cands);
  const pw = pop.offsetWidth, ph = pop.offsetHeight, gap = 14;
  const cx = Math.max(4, Math.min(W - pw - 4, (x0 + x1) / 2 - pw / 2));
  let left = cx, top;
  if (y1 + gap + ph < H - 4) top = y1 + gap;
  else if (y0 - gap - ph > 4) top = y0 - gap - ph;
  else {
    top = Math.max(4, Math.min(H - ph - 4, (y0 + y1) / 2 - ph / 2));
    left = x1 + gap + pw < W - 4 ? x1 + gap : Math.max(4, x0 - gap - pw);
  }
  pop.style.left = left + 'px';
  pop.style.top = top + 'px';
}
// ---- "same line?" bar: right after drawing a line in the image, one click (or Enter)
// gives it the label of another camera's line on the same paint
const sameBar = { line: null, cands: [] };
function hideSameBar() { sameBar.line = null; sameBar.cands = []; const el = $('same-bar'); if (el) el.hidden = true; }
function showSameBar(line, matched) {
  const el = $('same-bar');
  const cands = matched ? [] : pairCandidates(line).slice(0, 3);
  const mates = state.lines.filter((l) => l !== line && l.label === line.label).map(lineTag);
  if (!matched && !cands.length) return hideSameBar();
  sameBar.line = line; sameBar.cands = cands;
  el.innerHTML = '';
  const txt = (t) => { const e = document.createElement('span'); e.innerHTML = t; el.appendChild(e); };
  const btn = (t, title, fn, cls = '') => { const b = document.createElement('button'); b.textContent = t; b.title = title; b.className = cls; b.addEventListener('click', fn); el.appendChild(b); };
  const dist = (d) => (d < 1 ? Math.round(d * 100) + ' cm' : d.toFixed(1) + ' m');
  if (matched) {
    txt(`<b>${esc(line.label)}</b>: same line as in ${esc(shortList(mates))}.`);
    btn('Not the same', 'Give this line a label of its own', () => { unpairLine(line); hideSameBar(); });
  } else {
    txt(`<b>${esc(line.label)}</b> is new. Same line as`);
    cands.forEach((cnd, i) => btn(`${cnd.label} · ${cnd.cams.join(', ')} · ${dist(cnd.d)}${i === 0 ? ' ⏎' : ''}`,
      `Give the line you just drew the label ${cnd.label}${i === 0 ? ' (Enter)' : ''}`, () => acceptSame(cnd.label), i === 0 ? 'primary' : ''));
    txt('?');
  }
  btn('✕', 'Keep it as it is (Esc)', hideSameBar, 'x');
  el.hidden = false;
}
function acceptSame(label) {
  const l = sameBar.line;
  hideSameBar();
  if (l && state.lines.includes(l)) { pairLine(l, label); suggestLabel(); }
}

// second row of the popup: who this line is paired with, closest unpaired lines of other
// cameras to pair it with, and unpair (rebuilt only when something changed)
let pairRowKey = '';
function updatePairRow(l, cands) {
  const mates = state.lines.filter((x) => x !== l && x.label === l.label).map(lineTag);
  const key = JSON.stringify([l.camera, l.label, l.a, l.b, mates, cands.map((x) => [x.label, x.d.toFixed(2)])]);
  if (key === pairRowKey) return;
  pairRowKey = key;
  const row = $('lp-pair');
  row.innerHTML = '';
  const txt = (t) => { const e = document.createElement('span'); e.textContent = t; row.appendChild(e); };
  txt(mates.length ? `paired with ${shortList(mates)}` : 'not paired');
  if (cands.length) txt(mates.length ? '· pair instead:' : '· pair with:');
  for (const cnd of cands) {
    const b = document.createElement('button');
    b.textContent = `${cnd.label} · ${cnd.d < 1 ? Math.round(cnd.d * 100) + ' cm' : cnd.d.toFixed(1) + ' m'}`;
    b.title = `Give this line the label ${cnd.label} (${cnd.cams.join(', ')})`;
    b.addEventListener('click', () => pairLine(state.selectedLine, cnd.label));
    row.appendChild(b);
  }
  if (mates.length) {
    const b = document.createElement('button');
    b.textContent = 'Unpair'; b.title = 'Give this line a new label of its own';
    b.addEventListener('click', () => unpairLine(state.selectedLine));
    row.appendChild(b);
  }
  if (!cands.length && !mates.length) txt('· click a dashed line of another camera to pair');
}
$('lp-label').addEventListener('keydown', (e) => { if (e.key === 'Enter') { renameSelectedLine(e.target.value); e.target.blur(); } if (e.key === 'Escape') { e.target.value = state.selectedLine?.label || ''; e.target.blur(); } });
$('lp-label').addEventListener('change', (e) => renameSelectedLine(e.target.value));
$('lp-del').addEventListener('click', deleteSelectedLine);
$('lp-snap').addEventListener('click', () => {
  const l = state.selectedLine, c = l && isActiveSlot(l) && camByName(l.camera);
  if (!c) return;
  if (snapLineInImage(c, l)) { status(`${l.label} snapped to the edge in ${c.cam.name}.`, 'ok'); onLinesChanged(true); }
  else status(`No light/dark edge found near ${l.label} in ${c.cam.name}.`, 'warn');
});
// snap setting, shared by the image and the bird's-eye view
function setSnap(on) { state.settings.snap = on; $('img-snap').checked = on; $('bev-snap').checked = on; }
$('img-snap').addEventListener('change', (e) => setSnap(e.target.checked));
$('bev-snap').addEventListener('change', (e) => setSnap(e.target.checked));
$('rect-fov').addEventListener('change', (e) => {
  state.settings.rectFov = Math.max(20, Math.min(170, +e.target.value || 160));
  fitImageView(); drawImage();
});

function selectLine(line) {
  state.selectedLine = line;
  if (state.multiSel.size) { state.multiSel = new Set(); updateMultiBar(); }
  // highlight its label, but leave the "Line label" field alone: that is the label of the
  // next line you draw (rename a line with the bar next to it)
  if (line) state.selectedLabel = line.label;
  updateResults();
  drawImage();
  requestRender();
}

window.addEventListener('keydown', (e) => {
  if (e.target.closest('input, textarea, select, dialog')) return;
  if ((e.metaKey || e.ctrlKey) && !e.altKey && (e.key === 'z' || e.key === 'Z' || e.key === 'y')) {
    undoLines(e.key === 'y' || e.shiftKey);
    e.preventDefault();
    return;
  }
  if (e.key === 'Enter' && sameBar.line && sameBar.cands.length && !e.metaKey && !e.ctrlKey) { acceptSame(sameBar.cands[0].label); e.preventDefault(); return; }
  if (e.key === 'Escape' && sameBar.line) hideSameBar();
  if (e.metaKey || e.ctrlKey) return;
  const l = state.selectedLine;
  if ((e.key === 'Delete' || e.key === 'Backspace') && state.multiSel.size) { deleteMultiSel(); e.preventDefault(); }
  else if ((e.key === 'Delete' || e.key === 'Backspace') && l) { deleteSelectedLine(); e.preventDefault(); }
  else if (e.key === 'Escape' && state.multiSel.size && !state.drawMode) setMultiSel(new Set());
  else if (e.key === 'Escape' && l && !state.drawMode) { selectLine(null); }
  else if (state.tab === 'lines' && !e.altKey && { v: 1, d: 1, e: 1 }[e.key.toLowerCase()]) setTool({ v: 'select', d: 'draw', e: 'erase' }[e.key.toLowerCase()]);
  else if (e.key.startsWith('Arrow') && l && isActiveSlot(l)) {
    // nudge the selected line by one screen pixel (Shift: ten)
    const c = activeEntry(), v = viewCam(c), k = (e.shiftKey ? 10 : 1) / iview.s;
    const d = { ArrowLeft: [-k, 0], ArrowRight: [k, 0], ArrowUp: [0, -k], ArrowDown: [0, k] }[e.key];
    moveLine(l, rawToView(c, v, l.a), rawToView(c, v, l.b), d[0], d[1]);
    roundLine(l); onLinesChanged(true);
    e.preventDefault();
  } else if ((e.key === 'r' || e.key === 'R') && !e.altKey) setImgMode(state.settings.imgMode === 'rect' ? 'raw' : 'rect');
  else if ((e.key === '[' || e.key === ']') && multiFrame()) setFrame(state.frame + (e.key === ']' ? 1 : -1));
});

// put the next free label in the "Line label" field (remembered as automatic, so the
// next drag may still take a matching label from another camera instead)
function suggestLabel() { state.autoLabel = nextLabel(); $('line-label').value = state.autoLabel; }

// Labels of other cameras' lines that could be the same paint as `line`: lines in other
// cameras whose label this camera does not have yet, nearly parallel on the ground and
// overlapping it; closest first ({label, d: mean distance in m, cams})
function pairCandidates(line, { maxAng = 15, maxDist = 3 } = {}) {
  if (line.pt) return [];
  const G = groundSeg(line);
  if (!G) return [];
  const [A, B] = G, len = Math.hypot(B[0] - A[0], B[1] - A[1]);
  if (len < 0.05) return [];
  const u = [(B[0] - A[0]) / len, (B[1] - A[1]) / len];
  const here = new Set(state.lines.filter((l) => sameSlot(l, line)).map((l) => l.label));
  const along = (P) => (P[0] - A[0]) * u[0] + (P[1] - A[1]) * u[1];
  const best = new Map();
  for (const l of shownLines()) {
    if (sameSlot(l, line) || here.has(l.label)) continue; // (the same camera in another frame is fine)
    const S = groundSeg(l);
    if (!S) continue;
    const sx = S[1][0] - S[0][0], sy = S[1][1] - S[0][1], sl = Math.hypot(sx, sy);
    if (sl < 0.05) continue;
    if (Math.abs((sx * u[0] + sy * u[1]) / sl) < Math.cos(maxAng * Math.PI / 180)) continue;
    const t0 = Math.min(along(S[0]), along(S[1])), t1 = Math.max(along(S[0]), along(S[1]));
    const o0 = Math.max(0, t0), o1 = Math.min(len, t1);
    if (o1 - o0 < 0.3 * Math.min(len, sl)) continue; // must overlap
    // mean distance between the two lines over their common part
    const dist = (t) => Math.abs((A[0] + u[0] * t - S[0][0]) * sy - (A[1] + u[1] * t - S[0][1]) * sx) / sl;
    const d = (dist(o0) + dist(o1)) / 2;
    if (d > maxDist) continue;
    const b = best.get(l.label);
    if (!b) best.set(l.label, { label: l.label, d, cams: [lineTag(l)] });
    else { b.d = Math.min(b.d, d); b.cams.push(lineTag(l)); }
  }
  return [...best.values()].sort((p, q) => p.d - q.d);
}
// label for a freshly drawn line: another camera's line on the same stretch of paint
function labelNear(c, line) {
  const m = pairCandidates(line, { maxAng: 10, maxDist: state.settings.matchTol })[0];
  return m ? m.label : null;
}

// give `line` the label `label` (pair it with the other cameras' lines of that label).
// If its camera already has a line with that label, the two lines swap labels.
function pairLine(line, label) {
  if (!line || !label || line.label === label) return;
  const old = line.label;
  const clash = state.lines.find((l) => l !== line && sameSlot(l, line) && l.label === label);
  if (clash) clash.label = old;
  line.label = label;
  state.selectedLabel = label;
  const others = state.lines.filter((l) => l.label === label && l !== line).map(lineTag);
  status(`${lineTag(line)} ${old} → ${label}: paired with ${others.join(', ') || 'no other camera'}${clash ? ` (its old ${label} in ${lineTag(line)} is now ${old})` : ''}.`, 'ok');
  onLinesChanged(true);
}
// take `line` out of its pair: a new label of its own
function unpairLine(line) {
  if (!line) return;
  const old = line.label, label = nextLabel();
  line.label = label; state.selectedLabel = label;
  status(`${lineTag(line)} ${old} → ${label}: no longer paired.`, 'ok');
  onLinesChanged(true);
}

function nextLabel() {
  const used = new Set(state.lines.map((l) => l.label));
  let n = 1;
  while (used.has(`L${n}`)) n++;
  return `L${n}`;
}

// ---- undo / redo of line changes (every committed change is one step)
const lineHistory = { undo: [], redo: [], committed: '[]' };
const snapLines = () => JSON.stringify(state.lines);
function resetHistory() {
  lineHistory.undo = []; lineHistory.redo = []; lineHistory.committed = snapLines();
  updateUndoButtons();
}
function recordHistory() {
  const now = snapLines();
  if (now === lineHistory.committed) return;
  lineHistory.undo.push(lineHistory.committed);
  if (lineHistory.undo.length > 200) lineHistory.undo.shift();
  lineHistory.redo = [];
  lineHistory.committed = now;
  updateUndoButtons();
}
function updateUndoButtons() {
  const u = $('btn-undo'), r = $('btn-redo');
  if (u) u.disabled = !lineHistory.undo.length;
  if (r) r.disabled = !lineHistory.redo.length;
}
// what changed between two line lists, in words ("added L3 in front")
function describeChange(from, to) {
  const key = (l) => `${l.camera}\u0000${l.frame ?? ''}\u0000${l.label}`;
  const A = new Map(from.map((l) => [key(l), l])), B = new Map(to.map((l) => [key(l), l]));
  const name = (l) => `${l.label} in ${lineTag(l)}`;
  let added = to.filter((l) => !A.has(key(l))), removed = from.filter((l) => !B.has(key(l)));
  const moved = to.filter((l) => A.has(key(l)) && JSON.stringify(A.get(key(l))) !== JSON.stringify(l));
  // the same line under another label: a relabel (pair / unpair / rename)
  const same = (p, q) => p.camera === q.camera && (p.frame ?? '') === (q.frame ?? '') && p.a.join() === q.a.join() && p.b.join() === q.b.join();
  const relabelled = [];
  const done = new Set();
  for (const l of added) {
    const o = removed.find((r) => same(r, l));
    if (!o) continue;
    relabelled.push(`${o.label} → ${l.label} in ${lineTag(l)}`);
    removed = removed.filter((r) => r !== o);
    done.add(l);
  }
  added = added.filter((l) => !done.has(l));
  const part = (verb, xs) => (xs.length ? `${verb} ${xs.length <= 2 ? xs.map(name).join(', ') : xs.length + ' lines'}` : '');
  const rel = relabelled.length ? `relabelled ${relabelled.length <= 2 ? relabelled.join(', ') : relabelled.length + ' lines'}` : '';
  return [part('added', added), part('removed', removed), part('changed', moved), rel].filter(Boolean).join(', ') || 'no change';
}
function undoLines(redo = false) {
  const [src, dst] = redo ? [lineHistory.redo, lineHistory.undo] : [lineHistory.undo, lineHistory.redo];
  if (!src.length) return status(redo ? 'Nothing to redo.' : 'Nothing to undo.', 'warn');
  const before = state.lines;
  dst.push(lineHistory.committed);
  lineHistory.committed = src.pop();
  state.lines = JSON.parse(lineHistory.committed);
  state.selectedLine = null; state.hoverLine = null;
  hideSameBar();
  // undo: describe what is taken back; redo: what is done again
  status(`${redo ? 'Redone' : 'Undone'}: ${redo ? describeChange(before, state.lines) : describeChange(state.lines, before)}`, 'ok');
  onLinesChanged(true, { record: false });
  updateUndoButtons();
}

function onLinesChanged(full, { record = true } = {}) {
  if (state.multiSel.size) {
    const keep = new Set([...state.multiSel].filter((l) => state.lines.includes(l) && isActiveSlot(l)));
    if (keep.size !== state.multiSel.size) { state.multiSel = keep.size > 1 ? keep : new Set(); updateMultiBar(); }
  }
  if (full) {
    if (record) recordHistory();
    saveLines(); renderTabs();
    // keep an automatic label suggestion free (e.g. after loading lines that use it)
    if ($('line-label').value.trim() === state.autoLabel && state.lines.some((l) => l.label === state.autoLabel)) suggestLabel();
  }
  updateResults();
  drawImage();
  requestRender();
}

// ---------------------------------------------------------------- line detection, BEV drawing, auto-calibration
const detCache = new Map();
// edge points of one camera's own ground projection (cached per calibration state)
function detection(c, k = state.frame) {
  const imageKey = c.frameKeys?.[k] ?? (k === state.frame ? c.imageKey : null);
  if (!imageKey) return null;
  const im = state.images.get(imageKey);
  const cam = camAt(c, k), slot = `${cam.name}@${k}`;
  const det = state.settings.det;
  const range = Math.min(state.settings.maxRange, det.range);
  const key = [cam.R.join(), cam.C.join(), cam.fx, cam.fy, cam.cx, cam.cy, cam.dist.join(), range, state.settings.groundZ, groundOpts.mode, groundOpts.path?.length, det.cell, det.minPx, det.minThr].join('|');
  const hit = detCache.get(slot);
  if (hit && hit.key === key && hit.source === im.source) return hit.P;
  const raster = groundRaster(cam, luminance(im.source), { range, cell: det.cell, groundZ: state.settings.groundZ, minPx: det.minPx });
  const P = edgePoints(raster, { minThr: det.minThr });
  detCache.set(slot, { key, source: im.source, P, raster });
  return P;
}
// ground-point candidates of one camera for the chosen detector (cached with its edge points);
// null while the neural detector is still working (the image is redrawn when it is done)
const ptCache = new Map();
function detectedPoints(c, k = state.frame) {
  const P = detection(c, k);
  if (!P?.raster) return [];
  const slot = `${c.cam.name}@${k}`, method = state.settings.det.ptMethod, hit = ptCache.get(slot);
  if (hit && hit.P === P && hit.method === method) return hit.pts;
  const patch = Math.max(3, Math.round(0.3 / P.raster.cell)) + 2, t0 = performance.now();
  const entry = { P, method, pts: null };
  ptCache.set(slot, entry);
  if (method === 'xfeat') {
    xfeatCorners(P.raster, { patch }).then((pts) => { entry.pts = pts; state.ptMs = performance.now() - t0; }, () => { entry.pts = []; }).then(() => { if (ptCache.get(slot) === entry) drawImage(); });
  } else {
    entry.pts = groundCorners(P.raster, { patch, method });
    state.ptMs = performance.now() - t0;
  }
  return entry.pts;
}
// straight edge segments found in one camera (cached with its edge points)
const segOpts = () => { const d = state.settings.det; return { method: d.method, stripes: d.stripes, stripeMax: d.stripeMax, minLen: d.minLen, maxGap: d.maxGap, maxRms: d.maxRms, maxLines: d.maxLines }; };
const segCache = new Map();
function detectedSegments(c, k = state.frame) {
  const P = detection(c, k);
  if (!P) return [];
  const slot = `${c.cam.name}@${k}`;
  const key = JSON.stringify(segOpts()), hit = segCache.get(slot);
  if (hit && hit.P === P && hit.key === key) return hit.segs;
  const t0 = performance.now();
  const segs = detectLines(P, segOpts());
  state.detMs = performance.now() - t0;
  segCache.set(slot, { P, key, segs });
  return segs;
}
const nextFrame = () => new Promise((r) => setTimeout(r, 20));
const AUTO_PREFIX = 'auto ';

function autoMsg(html, kind = '') { const el = $('auto-msg'); el.className = 'msg ' + kind; el.innerHTML = html; }

// Detect paint in every camera, match it across cameras and replace the auto lines.
// Every shown camera in every frame of a sequence takes part: paint seen at two moments
// (by the same or another camera) is matched too.
function usableSlots() {
  const out = [];
  state.frames.forEach((f, k) => {
    for (const c of state.cams) if (c.visible && (c.frameKeys?.[k] ?? (k === state.frame ? c.imageKey : null))) out.push({ c, k });
  });
  return out;
}
function proposeLines(tol, max = Infinity) {
  const usable = usableSlots();
  const det = state.settings.det;
  // (pairing keeps one distance tolerance at every range: widening it for far segments let wrong
  // pairs in on real data, which then turned weakly constrained cameras)
  const segsPerCam = usable.map(({ c, k }) => detectedSegments(c, k));
  const groups = matchSegments(segsPerCam, { angTol: det.angTol, distTol: tol, gapTol: 1.0, maxGroups: max, centres: usable.map(({ c, k }) => camAt(c, k).C), camOf: usable.map(({ c }) => state.cams.indexOf(c)),
    rasters: usable.map(({ c, k }) => (detection(c, k), detCache.get(`${c.cam.name}@${k}`)?.raster)) });
  state.lines = state.lines.filter((l) => !l.label.startsWith(AUTO_PREFIX));
  const g = state.settings.groundZ;
  let k = 1;
  for (const group of groups) {
    const label = `${AUTO_PREFIX}${k}`;
    const made = [];
    for (const [ci, seg] of group) {
      const { c, k } = usable[ci], cam = camAt(c, k);
      const im = state.images.get(c.frameKeys?.[k] ?? c.imageKey);
      const s = det.refine ? refineInImage(cam, luminance(im.source), seg, g, { searchM: det.searchM }) : seg;
      const a = worldToPixel(cam, gp(cam, s.a[0], s.a[1])), b = worldToPixel(cam, gp(cam, s.b[0], s.b[1]));
      if (a && b && inImage(cam, a, 1) && inImage(cam, b, 1)) {
        made.push({ camera: cam.name, label, a: a.map((v) => +v.toFixed(2)), b: b.map((v) => +v.toFixed(2)), ...(frameName(k) ? { frame: frameName(k) } : {}) });
      }
    }
    if (made.length >= 2) { state.lines.push(...made); k++; }
  }
  return { segments: segsPerCam.reduce((s, x) => s + x.length, 0), groups: k - 1 };
}

async function autoProposeLines() {
  track('find_lines');
  if (usableSlots().length < 2) {
    const m = 'Need at least two cameras (or frames) with images.';
    status(m, 'err'); return autoMsg(m, 'err');
  }
  autoMsg('Detecting painted lines…'); status('Detecting painted lines in every camera…');
  $('btn-findlines').disabled = true;
  await nextFrame(); await nextFrame();
  const t0 = performance.now();
  let r;
  try { r = await proposeLinesAsync(state.settings.matchTol, state.settings.det.maxGroups); } finally { $('btn-findlines').disabled = false; }
  autoMsg(`Found ${r.segments} line segments; ${r.groups} of them are seen by two or more cameras and were added as <b>auto 1…${r.groups}</b> (${Math.round(performance.now() - t0)} ms). Check them in the images, delete wrong ones, then auto-calibrate.`, r.groups ? 'ok' : 'err');
  const here = state.lines.filter(isActiveSlot).filter((l) => l.label.startsWith(AUTO_PREFIX)).length;
  status(r.groups
    ? `Found ${r.segments} edge lines; ${r.groups} seen by two or more cameras were added and paired as auto 1…${r.groups} (${here} in ${lineTag({ camera: activeEntry().cam.name, frame: frameName() })}). Erase (E) wrong ones, then Auto-calibrate in the Align tab.`
    : `Found ${r.segments} edge lines, but none seen by two cameras: check the calibration or the detection settings.`, r.groups ? 'ok' : 'warn');
  onLinesChanged(true);
}

// ---- ground points: corners on the road (paint corners, dash ends, cracks, manholes) that two or
// more cameras (or frames) see, matched by how the ground around them looks (js/points.js).
// Stored like lines with a = b and pt: true, labelled 'pt 1', 'pt 2'…; replaced on every run.
const PT_PREFIX = 'pt ';
async function proposePoints(tol) {
  const usable = usableSlots();
  const rasters = usable.map(({ c, k }) => detection(c, k)?.raster ?? null);
  const groups = matchGroundPoints(rasters, { tol, maxGroups: state.settings.maxPoints, corners: { method: state.settings.det.ptMethod }, lists: await pointLists(rasters, { method: state.settings.det.ptMethod }), camOf: usable.map(({ c }) => state.cams.indexOf(c)) });
  state.lines = state.lines.filter((l) => !l.label.startsWith(PT_PREFIX));
  let n = 1;
  for (const g of groups) {
    const label = `${PT_PREFIX}${n}`, made = [];
    for (const [ni, x, y] of g.pts) {
      const { c, k } = usable[ni], cam = camAt(c, k);
      const a = worldToPixel(cam, gp(cam, x, y));
      if (!a || !inImage(cam, a, 1)) continue;
      const px = a.map((v) => +v.toFixed(2));
      made.push({ camera: cam.name, label, a: px, b: px.slice(), pt: true, ...(frameName(k) ? { frame: frameName(k) } : {}) });
    }
    if (made.length >= 2) { state.lines.push(...made); n++; }
  }
  return { groups: n - 1 };
}
async function autoProposePoints() {
  track('find_points');
  if (usableSlots().length < 2) { const m = 'Need at least two cameras (or frames) with images.'; status(m, 'err'); return autoMsg(m, 'err'); }
  autoMsg('Detecting ground points…'); status('Detecting ground points in every camera…');
  for (const b of ['btn-findpoints', 'btn-autopoints']) $(b).disabled = true;
  await nextFrame(); await nextFrame();
  const t0 = performance.now();
  let r;
  try { r = await proposePointsAsync(state.settings.matchTol); } finally { for (const b of ['btn-findpoints', 'btn-autopoints']) $(b).disabled = false; }
  const ms = Math.round(performance.now() - t0);
  autoMsg(r.groups ? `Found <b>${r.groups}</b> ground points seen by two or more cameras (or frames), added as <b>pt 1…${r.groups}</b> (${ms} ms). Auto-calibrate uses them together with the lines.`
    : 'No ground point was matched between cameras: the overlaps may have no corners (paint corners, dash ends, cracks), or the calibration is too far off (raise the pairing distance).', r.groups ? 'ok' : 'err');
  status(r.groups ? `Matched ${r.groups} ground points across cameras as pt 1…${r.groups} (${ms} ms). Erase (E) wrong ones, then Auto-calibrate in the Align tab.`
    : 'No ground points matched between cameras.', r.groups ? 'ok' : 'warn');
  onLinesChanged(true);
}

function clearAutoLines() {
  state.lines = state.lines.filter((l) => !l.label.startsWith(AUTO_PREFIX) && !l.label.startsWith(PT_PREFIX));
  onLinesChanged(true);
  autoMsg('');
}

// Dense ground alignment of camera ci against the other shown cameras (js/direct.js): its ground
// in every frame against theirs. `only`: use only these cameras as the reference.
function directFor(ci, { search = true, only = null, span, mask = null, free = null } = {}) {
  const c = state.cams[ci], slots = [], refs = [];
  for (const { c: o, k } of usableSlots()) {
    const raster = detection(o, k)?.raster;
    if (!raster) continue;
    if (o !== c) { if (!only || only.has(o)) refs.push(raster); continue; }
    const cam = camAt(c, k), f = state.frames[k];
    slots.push({ raster, R: cam.R, C: cam.C, F: f.implicit ? null : f.cams?.[cam.name] || f, ground: groundOf(cam, state.settings.groundZ) });
  }
  if (!slots.length || !refs.length) return null;
  return directAlign({ target: { cam: c.cam, slots }, refs, free: free || freeParams(), search, mask, ...(span ? { span } : {}) });
}

// The same in a background worker (js/direct-worker.js), so the page stays responsive: the worker
// gets each image once, makes the ground rasters itself and keeps them. Falls back to directFor.
const dense = { worker: null, seq: 0, wait: new Map(), sent: new Map(), broken: false };
function denseWorker() {
  if (dense.worker) return dense.worker;
  const w = new Worker(new URL('./direct-worker.js', import.meta.url), { type: 'module' });
  const fail = (err) => { for (const p of dense.wait.values()) p.reject(err); dense.wait.clear(); dense.sent.clear(); dense.worker = null; dense.broken = true; w.terminate(); };
  w.onmessage = (e) => {
    const p = dense.wait.get(e.data.id);
    if (!p) return;
    dense.wait.delete(e.data.id);
    if (e.data.error) fail(new Error(e.data.error)), p.reject(new Error(e.data.error)); else p.resolve(e.data.r);
  };
  w.onerror = (e) => fail(new Error(e.message || 'worker failed'));
  return (dense.worker = w);
}
const plainPose = (p) => (p ? { R: [...p.R], t: [...p.t] } : null);
function plainCam(cam) {
  const out = {};
  for (const [k, v] of Object.entries(cam)) if (typeof v !== 'function' && k !== 'framePose') out[k] = v;
  const f = cam.framePose;
  if (f) out.framePose = { ...plainPose(f), cams: f.cams ? Object.fromEntries(Object.entries(f.cams).map(([n, p]) => [n, plainPose(p)])) : undefined };
  return out;
}
const canWork = () => !dense.broken && typeof Worker !== 'undefined' && typeof createImageBitmap !== 'undefined';
// the usable camera slots as the worker wants them (images it does not have yet are sent along)
async function workerSlots(keep = () => true) {
  const det = state.settings.det, range = Math.min(state.settings.maxRange, det.range);
  const slots = [], images = [], forget = [];
  for (const { c: o, k } of usableSlots()) {
    if (!keep(o)) continue;
    const image = o.frameKeys?.[k] ?? o.imageKey, src = state.images.get(image)?.source;
    if (!src) continue;
    if (dense.sent.get(image) !== src) {
      if (dense.sent.has(image)) forget.push(image);
      images.push([image, await createImageBitmap(src)]);
      dense.sent.set(image, src);
    }
    const cam = camAt(o, k), f = state.frames[k];
    const key = [cam.R.join(), cam.C.join(), cam.fx, cam.fy, cam.cx, cam.cy, cam.dist.join(), range, state.settings.groundZ, groundOpts.mode, groundOpts.path?.length, det.cell, det.minPx].join('|');
    slots.push({ slot: `${cam.name}@${k}`, key, image, cam: plainCam(cam), frame: frameName(k), pose: f.implicit ? null : plainPose(f.cams?.[cam.name] || f), c: o });
  }
  return { slots, images, forget, ground: { mode: groundOpts.mode, path: groundOpts.path, h: groundOpts.h },
    raster: { range, cell: det.cell, groundZ: state.settings.groundZ, minPx: det.minPx } };
}
function workerCall(msg) {
  const id = ++dense.seq, w = denseWorker();
  const done = new Promise((resolve, reject) => dense.wait.set(id, { resolve, reject }));
  w.postMessage({ ...msg, id, slots: msg.slots?.map(({ c, ...s }) => s) }, (msg.images || []).map((i) => i[1]));
  return done;
}
// in the worker when there is one, else on the page
async function offPage(job, local) {
  if (!canWork()) return local();
  try { return await job(); } catch (err) {
    console.warn('Background job failed, running on the page instead:', err);
    dense.broken = true;
    return local();
  }
}
// proposeLines / proposePoints / calibrateOnce in the worker
async function proposeLinesAsync(tol, max = Infinity) {
  return offPage(async () => {
    const det = state.settings.det, w = await workerSlots();
    const r = await workerCall({ ...w, op: 'lines', prefix: AUTO_PREFIX, match: { angTol: det.angTol, distTol: tol, gapTol: 1.0, maxGroups: max, camOf: w.slots.map((sl) => state.cams.indexOf(sl.c)) },
      det: { minThr: det.minThr, seg: segOpts(), refine: det.refine, searchM: det.searchM } });
    state.lines = state.lines.filter((l) => !l.label.startsWith(AUTO_PREFIX)).concat(r.lines);
    return { segments: r.segments, groups: r.groups };
  }, () => proposeLines(tol, max));
}
async function proposePointsAsync(tol) {
  return offPage(async () => {
    const w = await workerSlots();
    const r = await workerCall({ ...w, op: 'points', prefix: PT_PREFIX, match: { tol, maxGroups: state.settings.maxPoints, corners: { method: state.settings.det.ptMethod }, camOf: w.slots.map((sl) => state.cams.indexOf(sl.c)) } });
    state.lines = state.lines.filter((l) => !l.label.startsWith(PT_PREFIX)).concat(r.lines);
    return { groups: r.groups };
  }, () => proposePoints(tol));
}
async function calibrateOnceAsync() {
  return offPage(async () => {
    const pc = (cam) => { const o = plainCam(cam); delete o.framePose; return o; };
    const res = await workerCall({ op: 'calibrate', ground: { mode: groundOpts.mode, path: groundOpts.path, h: groundOpts.h },
      cams: state.cams.map((c) => ({ cam: pc(c.cam), locked: !!c.locked })), lines: shownLines(),
      frames: state.frames.map((f) => ({ name: f.name, implicit: !!f.implicit, ...(f.implicit ? {} : plainPose(f)), cams: f.cams ? Object.fromEntries(Object.entries(f.cams).map(([n, p]) => [n, plainPose(p)])) : undefined })),
      groundZ: state.settings.groundZ, free: freeParams(), farD: state.settings.farD, heights: !!state.settings.heights, rig: rigFree() });
    return applyCalResult(res);
  }, () => calibrateOnce());
}
async function directForAsync(ci, opts = {}) {
  const { search = true, only = null, span, road = null, free = null } = opts;
  const local = () => directFor(ci, { search, only, span, free, mask: road?.length ? polyMask(road) : null });
  if (!canWork()) return local();
  try {
    const c = state.cams[ci];
    const job = await workerSlots((o) => o === c || !only || only.has(o));
    for (const s of job.slots) { s.target = s.c === c; s.F = s.target ? s.pose : null; }
    return await workerCall({ ...job,
      base: { baseR: [...c.cam.baseR], baseC: [...c.cam.baseC], nudge: { ...c.cam.nudge } },
      opts: { free: free || freeParams(), search, ...(span ? { span } : {}) }, road });
  } catch (err) {
    console.warn('Background alignment failed, running on the page instead:', err);
    dense.broken = true;
    return local();
  }
}

// Step list shown while Auto-align runs: what is done, what runs now, what is still to come.
const progress = {
  steps: [], t0: 0,
  start(title, labels) { this.title = title; this.steps = labels.map((label) => ({ label, state: '', detail: '' })); this.t0 = performance.now(); this.busy(true); this.draw(); },
  add(labels) { this.steps.push(...labels.map((label) => ({ label, state: '', detail: '' }))); this.draw(); },
  // step i runs now (earlier ones are done); frac: how far along it is
  async at(i, detail = '', frac = 0) {
    this.steps.forEach((s, k) => { if (k < i) { if (s.state !== 'skip') s.state = 'done'; } else if (k === i) { s.state = 'now'; s.detail = detail; s.frac = frac; } });
    this.draw(); await nextFrame();
  },
  note(i, detail) { this.steps[i].detail = detail; },
  draw() {
    const el = $('auto-progress'), n = this.steps.length;
    const done = this.steps.reduce((a, s) => a + (s.state === 'done' ? 1 : s.state === 'now' ? s.frac || 0 : 0), 0);
    el.hidden = false;
    el.innerHTML = `<div class="head"><span>${esc(this.title)}</span><span>${Math.round((performance.now() - this.t0) / 1000)} s</span></div><div class="bar"><i style="width:${Math.round((100 * done) / n)}%"></i></div>`
      + `<ol>${this.steps.map((s) => `<li class="${s.state === 'skip' ? 'done' : s.state}">${esc(s.label)}${s.detail ? ` <small>${esc(s.detail)}</small>` : ''}</li>`).join('')}</ol>`;
  },
  busy(on) { for (const b of ['btn-autoalign', 'btn-autocal', 'btn-autolines', 'btn-autopoints', 'btn-undo-cal']) $(b).disabled = on; },
  end() { $('auto-progress').hidden = true; this.busy(false); },
};
const freeParams = () => Object.fromEntries(PARAMS.map((k) => [k, $('opt-cams').checked && $(`opt-${k}`).checked])); // "Perturb rig" off: the cameras stay
// one solver run; applies the result to the cameras
function calibrateOnce() {
  // the line's frame pose (that camera's own pose when the frame has per-camera poses)
  const frameOf = (l) => { const k = frameIdx(l), f = state.frames[k]; return k < 0 ? undefined : f.implicit ? null : f.cams?.[l.camera] || f; };
  clearTimeout(heightsTimer); refreshHeights(); // heights at the cameras' current poses
  const res = autoCalibrate({ cams: state.cams, lines: shownLines(), groundZ: state.settings.groundZ, free: freeParams(), frameOf, farD: state.settings.farD, heights: new Map([...heights].map(([k, v]) => [k, v.h])),
    rig: rigFree() ? { frames: state.frames, indexOf: frameIdx } : null });
  return applyCalResult(res);
}
function applyCalResult(res) {
  if (res.unconnected) res.unconnected = res.unconnected.filter((n) => camByName(n)?.visible); // hidden ones are simply left alone
  if (!res.ok) return res;
  for (const [i, n] of res.nudges) { state.cams[i].cam.nudge = n; applyNudge(state.cams[i].cam); }
  // "Change rig positions": the whole rig of a frame shifted and turned about its own position
  let moved = false;
  for (const [k, m] of res.frameMoves || []) {
    const f = state.frames[k], pivot = f.t, yaw = (m.yaw * Math.PI) / 180;
    if (Math.hypot(m.x, m.y) < 1e-6 && Math.abs(m.yaw) < 1e-5) continue;
    for (const p of Object.values(f.cams || {})) Object.assign(p, movePose(p, pivot, m.x, m.y, yaw));
    Object.assign(f, movePose(f, pivot, m.x, m.y, yaw));
    f.moved = moved = true;
  }
  if (moved) applyFrame();
  onCameraMoved();
  return res;
}
// "Change rig positions": may the fit move the whole rig in each frame? (sequences only)
const rigFree = () => $('opt-frames').checked && multiFrame();
// the cameras' nudges, with the frames' rig poses, to go back to
function snapNudges() {
  const s = state.cams.map((c) => ({ ...c.cam.nudge }));
  s.frames = state.frames.map((f) => (f.implicit ? null : { R: f.R.slice(), t: f.t.slice(), moved: !!f.moved, cams: Object.fromEntries(Object.entries(f.cams || {}).map(([n, p]) => [n, { R: p.R.slice(), t: p.t.slice() }])) }));
  return s;
}
function restoreFrames(fr) {
  if (!fr) return;
  state.frames.forEach((f, k) => {
    const o = fr[k];
    if (!o) return;
    f.R = o.R.slice(); f.t = o.t.slice(); f.moved = o.moved;
    for (const [n, p] of Object.entries(o.cams)) if (f.cams?.[n]) Object.assign(f.cams[n], { R: p.R.slice(), t: p.t.slice() });
  });
  applyFrame();
}
function calibrationErr(res) {
  return esc(res.message) + (res.unconnected?.length ? `<br>Not linked to a locked camera: ${res.unconnected.map(esc).join(', ')}` : '');
}
function changesSince(snapshot) {
  const out = [];
  state.cams.forEach((c, i) => {
    const n = c.cam.nudge, o = snapshot[i];
    const d = PARAMS.filter((k) => Math.abs(n[k] - o[k]) > 1e-4)
      .map((k) => `${k} ${n[k] - o[k] >= 0 ? '+' : '−'}${Math.abs(n[k] - o[k]).toFixed(k.length > 1 ? 2 : 3)}${k.length > 1 ? '°' : ' m'}`);
    if (d.length) out.push(`<b>${esc(c.cam.name)}</b>: ${d.join(', ')}`);
  });
  if (snapshot.frames) {
    const fr = [];
    state.frames.forEach((f, k) => {
      const o = snapshot.frames[k];
      if (!o || f.implicit) return;
      const sh = Math.hypot(f.t[0] - o.t[0], f.t[1] - o.t[1]), yaw = (Math.atan2(f.R[3], f.R[0]) - Math.atan2(o.R[3], o.R[0])) * 180 / Math.PI;
      if (sh > 5e-4 || Math.abs(yaw) > 5e-3) fr.push(`${esc(f.name)}: ${(sh * 100).toFixed(1)} cm, ${yaw >= 0 ? '+' : '−'}${Math.abs(yaw).toFixed(2)}°`);
    });
    if (fr.length) out.push(`<b>Rig moved in ${fr.length} frame${fr.length === 1 ? '' : 's'}</b> (shift, heading): ${fr.join(' · ')}`);
  }
  return out.join('<br>') || 'No change needed.';
}
const unlinkedNote = (res) => (res.unconnected.length ? `<br><span class="warn">Not linked to a locked camera, left as is: ${res.unconnected.map(esc).join(', ')}</span>` : '');

let calUndo = null;
async function runAutoCalibrate() {
  track('auto_calibrate');
  const snapshot = snapNudges();
  $('btn-autocal').disabled = true;
  let res;
  try { res = await calibrateOnceAsync(); } finally { $('btn-autocal').disabled = false; }
  if (!res.ok) return autoMsg(calibrationErr(res), 'err');
  calUndo = snapshot;
  renderCamList();
  $('btn-undo-cal').hidden = false;
  autoMsg(`Misalignment (RMS over ${res.pairs} pairs): <b>${(res.before * 100).toFixed(1)} cm → ${(res.after * 100).toFixed(1)} cm</b>.<br>${changesSince(snapshot)}${unlinkedNote(res)}`, 'ok');
}

// Propose lines and calibrate, a few rounds with a tighter match tolerance each time:
// once the cameras are closer, wrong matches drop out and new correct ones come in.
// Auto-align is for fine corrections (its first round pairs lines at most matchTol apart); a
// camera that would turn or shift by more than this got there through wrong pairs (often too
// few or only parallel lines): it is put back and held still for the remaining rounds.
const DENSE_MIN = 0.4, DENSE_GAIN = 0.1; // ground correlation from which the dense step is trusted, and the gain it must bring
const ALIGN_MAX_DEG = 5, ALIGN_MAX_M = 0.5;
async function autoAlign() {
  if (!$('auto-progress').hidden) return;
  try { await autoAlignRun(); } finally { progress.end(); }
}
async function autoAlignRun() {
  track('auto_align');
  if (usableSlots().length < 2) return autoMsg('Need at least two cameras (or frames) with images.', 'err');
  const fp = freeParams(), camsFree = PARAMS.some((k) => fp[k]);
  if (!camsFree && !rigFree()) return autoMsg('Nothing may change: tick "Perturb rig" or "Change rig positions" in step 1.', 'err');
  if (camsFree && !state.cams.some((c) => c.locked)) return autoMsg('Lock at least one camera you trust in step 1: the others are moved to match it.', 'err');
  const snapshot = snapNudges();
  const t0 = performance.now();
  const tol0 = state.settings.matchTol;
  const tols = [tol0, tol0 / 2, Math.max(0.08, tol0 / 4)];
  // the line rounds from the poses the cameras have now: pair, calibrate, tighten
  const cm = (t) => Math.round(t * 100);
  const roundLabels = (again) => tols.map((t, i) => `${again ? 'Again from the original poses, round' : 'Round'} ${i + 1}: pair lines within ${cm(t)} cm, move the cameras`);
  $('auto-msg').textContent = '';
  progress.start('Auto-align is running…', ['Compare the road texture between cameras', ...roundLabels(false)]);
  const lineRounds = async (base) => {
    const held = new Set(), start = snapNudges();
    let res, r, rounds = 0;
    try {
      for (let i = 0; i < tols.length; i++) {
        await progress.at(base + i, 'finding and pairing lines…');
        r = await proposeLinesAsync(tols[i]);
        if (state.settings.alignPoints) { await progress.at(base + i, `${r.groups} lines paired; matching ground points…`, 0.5); r.points = (await proposePointsAsync(tols[i])).groups; }
        await progress.at(base + i, `${r.groups} lines${r.points != null ? ` and ${r.points} points` : ''} paired; moving the cameras…`, 0.7);
        if (r.groups === 0 && !r.points) break;
        if (!rigFree() && !state.cams.some((c) => !c.locked && c.visible)) break;
        const ri = await calibrateOnceAsync();
        if (!ri.ok) { if (!res) res = ri; break; }
        res = ri; rounds = i + 1;
        progress.note(base + i, `${r.groups} lines${r.points != null ? ` and ${r.points} points` : ''} paired, ${(ri.after * 100).toFixed(1)} cm apart afterwards`);
        // implausible jumps: back to the start, held still from now on
        let jumped = false;
        state.cams.forEach((c, k) => {
          if (c.locked) return;
          const n = c.cam.nudge, s0 = snapshot[k];
          const rot = Math.max(...['yaw', 'pitch', 'roll'].map((q) => Math.abs(n[q] - s0[q])));
          const sh = Math.max(...['x', 'y', 'z'].map((q) => Math.abs(n[q] - s0[q])));
          if (rot > ALIGN_MAX_DEG || sh > ALIGN_MAX_M) { c.cam.nudge = { ...start[k] }; applyNudge(c.cam); c.locked = true; held.add(k); jumped = true; }
        });
        if (jumped) onCameraMoved();
      }
    } finally {
      for (const k of held) state.cams[k].locked = false;
    }
    return { res, r, rounds, held, lines: state.lines, nudges: snapNudges() };
  };
  const restore = (nudges) => { state.cams.forEach((c, i) => { c.cam.nudge = { ...nudges[i] }; }); restoreFrames(nudges.frames); state.cams.forEach((c) => applyNudge(c.cam)); onCameraMoved(); };
  // The dense step first (js/direct.js): each free camera's ground against the others'. It
  // reaches degrees where line pairing reaches tenths, but repeating paint can fool it, so the
  // line rounds run from both starts and the one that ends with more line pairs wins.
  let denseStart = null;
  if (fp.yaw || fp.pitch || fp.roll) {
    const todo = state.cams.map((c, k) => k).filter((k) => !state.cams[k].locked && state.cams[k].visible);
    for (let sweep = 0; sweep < (todo.length > 1 ? 2 : 1); sweep++) {
      for (const k of todo) {
        const c = state.cams[k];
        const nSweep = todo.length > 1 ? 2 : 1, at = sweep * todo.length + todo.indexOf(k);
        await progress.at(0, `${c.cam.name} (${at + 1} of ${nSweep * todo.length})`, at / (nSweep * todo.length));
        const d = await directForAsync(k);
        if (!d || d.after < DENSE_MIN || d.after < d.before + DENSE_GAIN) continue;
        c.cam.nudge = { ...d.nudge }; applyNudge(c.cam);
        denseStart = true;
      }
    }
    if (denseStart) { onCameraMoved(); denseStart = snapNudges(); }
    progress.note(0, denseStart ? 'cameras turned to match' : 'no clear match, cameras left as they are');
  } else progress.steps[0].state = 'skip', progress.note(0, 'skipped: no rotation may change');
  const ok = (o) => !!(o.res && o.res.ok);
  let out = null, viaDense = false;
  if (denseStart) {
    progress.add(roundLabels(true)); // the better of the two starts is kept
    const a = await lineRounds(1);
    restore(snapshot);
    const b = await lineRounds(1 + tols.length);
    const better = ok(a) && (!ok(b) || a.res.pairs > b.res.pairs * 1.1 || (a.res.pairs >= b.res.pairs * 0.9 && a.res.after <= b.res.after));
    out = better ? a : b; viaDense = better;
    if (better) { state.lines = a.lines; restore(a.nudges); }
    else if (!ok(b)) { out = a; viaDense = true; state.lines = a.lines; restore(denseStart); }
  } else out = await lineRounds(1);
  const { res, r, rounds, held } = out;
  // the rounds used every pair found; keep the most useful ones to look at (they come most useful first)
  const keep = state.settings.det.maxGroups;
  if (r && r.groups > keep) { state.lines = state.lines.filter((l) => !l.label.startsWith(AUTO_PREFIX) || +l.label.slice(AUTO_PREFIX.length) <= keep); r.shown = keep; }
  onLinesChanged(true);
  if (!ok(out) && !viaDense) {
    restore(snapshot); renderCamList();
    return autoMsg(res ? calibrationErr(res) : 'No lines seen by two cameras were found.', 'err');
  }
  if (!ok(out)) {
    calUndo = snapshot; renderCamList(); $('btn-undo-cal').hidden = false;
    return autoMsg(`Auto-aligned on the ground texture only (${((performance.now() - t0) / 1000).toFixed(1)} s): no usable line pairs were found.<br>${changesSince(snapshot)}`, 'ok');
  }
  const moved = state.cams.some((c, i) => PARAMS.some((q) => Math.abs(c.cam.nudge[q] - snapshot[i][q]) > 1e-9)) || state.frames.some((f, k) => snapshot.frames[k] && f.t.some((v, q) => v !== snapshot.frames[k].t[q]));
  if (held.size && !moved) {
    renderCamList();
    return autoMsg(`Nothing moved: the lines found would have turned ${[...held].map((k) => esc(state.cams[k].cam.name)).join(', ')} by more than ${ALIGN_MAX_DEG}° or shifted ${held.size === 1 ? 'it' : 'them'} by more than ${ALIGN_MAX_M} m, which comes from wrongly paired lines rather than a real calibration error. Mark a few lines by hand in the Lines tab and use Auto-calibrate.`, 'err');
  }
  calUndo = snapshot;
  renderCamList();
  $('btn-undo-cal').hidden = false;
  const heldNote = held.size ? `<br><b>Not moved:</b> ${[...held].map((k) => esc(state.cams[k].cam.name)).join(', ')}: the lines found would have turned ${held.size === 1 ? 'it' : 'them'} by more than ${ALIGN_MAX_DEG}° or shifted ${held.size === 1 ? 'it' : 'them'} by more than ${ALIGN_MAX_M} m, which comes from wrongly paired lines rather than a real calibration error. Check ${held.size === 1 ? 'its' : 'their'} lines (or mark a few by hand) and use Auto-calibrate.` : '';
  autoMsg(`<b>Done in ${((performance.now() - t0) / 1000).toFixed(0)} s: ${res.pairs} line pairs are now ${(res.after * 100).toFixed(1)} cm apart (RMS).</b><br>`
    + `${changesSince(snapshot)}${unlinkedNote(res)}${heldNote}<br>`
    + `<span class="how">Auto-aligned in ${rounds} round${rounds === 1 ? '' : 's'} (pairing distance ${tols.slice(0, Math.max(1, rounds)).map(cm).join(' → ')} cm); ${r.shown ? `the ${r.shown} most useful of ${r.groups}` : r.groups} auto line groups${r.points != null ? ` and ${r.points} ground points` : ''} remain.${viaDense ? ' Started from a coarse match of the ground texture between the cameras.' : ''} Look at the result in the Preview tab; ↶ Undo calibration puts the cameras back.</span>`, 'ok');
}
function undoAutoCalibrate() {
  if (!calUndo) return;
  state.cams.forEach((c, i) => { if (calUndo[i]) c.cam.nudge = calUndo[i]; });
  restoreFrames(calUndo.frames);
  state.cams.forEach((c) => applyNudge(c.cam));
  calUndo = null;
  $('btn-undo-cal').hidden = true;
  onCameraMoved(); renderCamList();
  autoMsg('Auto-calibration undone.');
}
$('opt-cams').addEventListener('change', (e) => $('opt-cam-params').classList.toggle('off', !e.target.checked));
$('btn-autolines').addEventListener('click', autoProposeLines);
$('btn-clear-auto').addEventListener('click', clearAutoLines);
$('btn-findlines').addEventListener('click', autoProposeLines);
$('btn-findpoints').addEventListener('click', autoProposePoints);
$('btn-autopoints').addEventListener('click', autoProposePoints);
$('btn-clear-auto2').addEventListener('click', () => {
  const n = state.lines.filter((l) => l.label.startsWith(AUTO_PREFIX)).length, np = state.lines.filter((l) => l.label.startsWith(PT_PREFIX)).length;
  clearAutoLines();
  status(n + np ? `Deleted ${[n && `${n} auto lines`, np && `${np} auto points`].filter(Boolean).join(' and ')} · ⌘Z / Ctrl+Z brings them back` : 'No auto lines or points to delete.', n + np ? 'ok' : 'warn');
});
$('btn-autocal').addEventListener('click', runAutoCalibrate);
$('btn-autoalign').addEventListener('click', autoAlign);
$('btn-undo-cal').addEventListener('click', undoAutoCalibrate);

// ---- drawing lines on the bird's-eye view
function setDrawMode(on) {
  state.drawMode = on;
  $('btn-draw').classList.toggle('on', on);
  controls2d.mouseButtons.LEFT = on ? null : THREE.MOUSE.PAN;
  $('pane2d').classList.toggle('drawing', on);
  if (on && state.settings.layout === '3d') setLayout('split');
}
$('btn-draw').addEventListener('click', () => setDrawMode(!state.drawMode));
window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && state.drawMode && !e.target.closest('input, textarea, select, dialog')) setDrawMode(false); });

function groundAt(e, cam) {
  const rect = e.currentTarget.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(ndc, cam);
  return rayGround(raycaster.ray);
}
$('pane2d').addEventListener('pointerdown', (e) => {
  if (state.roadMode && e.button === 0) return roadClick(e);
  if (!state.drawMode || e.button !== 0) return;
  const p = groundAt(e, cam2d);
  if (!p) return;
  e.currentTarget.setPointerCapture(e.pointerId);
  state.bevDraw = { a: p, b: p };
});
$('pane2d').addEventListener('pointermove', (e) => {
  if (state.roadDraft) { const p = groundAt(e, cam2d); if (p) { state.roadDraft.hover = [p[0], p[1]]; requestRender(); } }
  if (!state.bevDraw) return;
  const p = groundAt(e, cam2d);
  if (p) { state.bevDraw.b = p; requestRender(); }
});
$('pane2d').addEventListener('pointerup', () => {
  const d = state.bevDraw;
  state.bevDraw = null;
  requestRender();
  if (d && Math.hypot(d.b[0] - d.a[0], d.b[1] - d.a[1]) > 0.2) linesFromGround(d.a, d.b);
});

// ---- click a line in the 2D / 3D view to select it (and open its camera)
// show the camera and frame a line belongs to in the annotator
function openLineSlot(l) {
  const k = frameIdx(l);
  if (k >= 0 && k !== state.frame) setFrame(k);
  const idx = state.cams.findIndex((c) => c.cam.name === l.camera);
  if (idx >= 0 && idx !== state.activeCam) selectCam(idx);
}
function lineNearScreen(k, cx, cy) {
  const r = paneRects()[k], vr = viewport.getBoundingClientRect();
  if (!r) return null;
  const x = cx - vr.left, y = cy - vr.top, cam = k === '2d' ? cam2d : cam3d, g = state.settings.groundZ + 0.01;
  let best = null;
  // the lines as drawn on the views (overlayLines / overlaySeg), none if the Preview hides them
  for (const l of state.tab === 'preview' && !state.settings.previewLines ? [] : overlayLines()) {
    const seg = overlaySeg(l);
    const sp = seg && projSeg([seg[0][0], seg[0][1], seg[0][2] + 0.01], [seg[1][0], seg[1][1], seg[1][2] + 0.01], cam, r);
    if (!sp) continue;
    const [p, q] = sp, dx = q[0] - p[0], dy = q[1] - p[1];
    const t = Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / (dx * dx + dy * dy || 1)));
    const d = Math.hypot(p[0] + dx * t - x, p[1] + dy * t - y);
    if (d < 8 && (!best || d < best.d)) best = { l, d };
  }
  return best?.l || null;
}
for (const k of ['2d', '3d']) {
  const pane = $('pane' + k);
  let down = null;
  pane.addEventListener('pointerdown', (e) => { down = e.button === 0 && !state.drawMode && !state.roadMode ? [e.clientX, e.clientY] : null; }, true);
  pane.addEventListener('pointerup', (e) => {
    const d = down; down = null;
    if (!d || Math.hypot(e.clientX - d[0], e.clientY - d[1]) > 4) return;
    const l = lineNearScreen(k, e.clientX, e.clientY);
    if (!l) return;
    // Shift-click: pair the clicked line with the selected one (it takes its label)
    const sel = state.selectedLine;
    if (e.shiftKey && sel && sel !== l) {
      if (sameSlot(l, sel)) status(`Both lines are in ${lineTag(l)}; pair lines of different cameras or frames.`, 'warn');
      else if (l.label === sel.label) status(`Already paired (${l.label}).`, 'ok');
      else pairLine(l, sel.label);
      selectLine(sel);
      return;
    }
    openLineSlot(l);
    selectLine(l);
  }, true);
}

// part of the ground segment A-B that camera c sees (longest visible run), or null
// (range: also within the bird's-eye view range; minLen: shortest useful piece, m)
function visiblePart(c, A, B, { range = true, minLen = 1.0 } = {}) {
  const cam = c.cam, N = 200, gz = groundOf(cam, state.settings.groundZ).z;
  let best = null, cur = null;
  for (let i = 0; i <= N; i++) {
    const t = i / N;
    const x = A[0] + (B[0] - A[0]) * t, y = A[1] + (B[1] - A[1]) * t, P = [x, y, gz(x, y)];
    const px = worldToPixel(cam, P);
    const ok = px && inImage(cam, px, -2) && (!range || Math.hypot(P[0] - cam.C[0], P[1] - cam.C[1]) <= state.settings.maxRange);
    if (ok) { if (!cur) cur = { t0: t }; cur.t1 = t; if (!best || cur.t1 - cur.t0 > best.t1 - best.t0) best = { ...cur }; } else cur = null;
  }
  if (!best) return null;
  const L = Math.hypot(B[0] - A[0], B[1] - A[1]) * (best.t1 - best.t0);
  if (L < minLen) return null; // shorter pieces give unreliable angles
  const at = (t) => [A[0] + (B[0] - A[0]) * t, A[1] + (B[1] - A[1]) * t];
  return [at(best.t0), at(best.t1)];
}

// A line drawn on the ground becomes one image line per camera that sees it,
// optionally snapped to the paint as that camera sees it.
function linesFromGround(A, B) {
  const label = $('line-label').value.trim() || nextLabel();
  const snap = state.settings.snap;
  const g = state.settings.groundZ;
  const made = [], noPaint = [];
  const views = [];
  for (const c of state.cams) {
    if (!c.imageKey || !c.visible) continue;
    const part = visiblePart(c, A, B);
    if (!part) continue;
    let cands = [];
    if (snap) {
      // strong edges (light/dark transitions) near the drawn line, in this camera
      cands = edgeCandidates(detection(c), part[0], part[1], { corridor: state.settings.matchTol });
      const top = Math.max(0, ...cands.map((x) => x.score));
      cands = cands.filter((x) => x.score >= 0.3 * top).sort((p, q) => Math.abs(p.off) - Math.abs(q.off));
    }
    views.push({ c, part, cands });
  }
  // every camera snaps to the same side of the paint: the side that most cameras find
  // closest to the drawn line (lighter to the left or to the right of the drawing direction)
  const votes = { 1: 0, '-1': 0 };
  for (const v of views) if (v.cands.length) votes[v.cands[0].pol] += 1 + 0.001 * v.cands[0].score;
  const pol = votes['-1'] > votes[1] ? -1 : 1;
  for (const { c, part, cands } of views) {
    let seg = part;
    if (snap) {
      seg = null;
      for (const cand of cands.filter((x) => x.pol === pol)) {
        const r = snapToEdge(c.cam, luminance(state.images.get(c.imageKey).source), detection(c), part[0], part[1], cand, g, { searchM: state.settings.det.searchM });
        // the snapped ends can shift just out of view: keep the part this camera sees
        seg = r && visiblePart(c, r.a, r.b);
        if (seg) break;
      }
      if (!seg) { noPaint.push(c.cam.name); continue; }
    }
    // "whole line": each camera keeps the full drawn length, also where it runs out of its image
    const ends = stretchedEnds(c.cam, seg, A, B, $('bev-extend').checked ? [true, true] : [false, false]);
    if (!ends) continue;
    const [a, b] = ends;
    made.push({ camera: c.cam.name, label, a: a.map((v) => +v.toFixed(2)), b: b.map((v) => +v.toFixed(2)), ...(frameName() ? { frame: frameName() } : {}) });
  }
  if (!made.length) {
    status(noPaint.length ? `No light/dark edge found near the drawn line (${noPaint.join(', ')}). Draw closer to the paint, or turn off snapping.` : 'No camera sees that line.', 'err');
    return;
  }
  state.lines = state.lines.filter((l) => !(l.label === label && made.some((m) => sameSlot(m, l))));
  state.lines.push(...made);
  state.selectedLabel = label;
  suggestLabel();
  status(`${label}: ${made.map((m) => m.camera).join(', ')}${noPaint.length ? ` · no edge found in ${noPaint.join(', ')}` : ''}`, 'ok');
  onLinesChanged(true);
}

// ---------------------------------------------------------------- Texture tab
// Align on the road texture inside outlines drawn on the 2D view (js/direct.js with a mask).
let texBlend = null;
function enterTexture() {
  texBlend = state.settings.blend;
  state.settings.blend = 'diffall'; $('set-blend').value = 'diffall'; updateBlendUI(); refreshMaterial();
  renderRoadInfo();
}
function leaveTexture() {
  setRoadMode(false);
  if (texBlend) { state.settings.blend = texBlend; $('set-blend').value = texBlend; updateBlendUI(); refreshMaterial(); }
  texBlend = null;
}
// every change of the outlines can be undone
const roadHist = [];
function roadSave() { roadHist.push(JSON.stringify(state.road)); if (roadHist.length > 100) roadHist.shift(); }
function setRoadMode(on, cut = false) {
  state.roadMode = on;
  state.roadDraft = on ? { pts: [], hover: null, cut } : null;
  $('btn-road').classList.toggle('on', on && !cut);
  $('btn-road-cut').classList.toggle('on', on && cut);
  controls2d.mouseButtons.LEFT = on || state.drawMode ? null : THREE.MOUSE.PAN;
  $('pane2d').classList.toggle('outlining', on);
  if (on && state.settings.layout === '3d') setLayout('split');
  renderRoadInfo(); requestRender();
}
function closeRoad() {
  const d = state.roadDraft;
  if (d && d.pts.length >= 3) { roadSave(); state.road.push({ pts: d.pts, cut: d.cut }); }
  setRoadMode(false);
}
function roadClick(e) {
  const p = groundAt(e, cam2d), d = state.roadDraft;
  if (!p || !d) return;
  const scr = (P) => projekt.groundToScreen2d([[P[0], P[1], p[2]]])[0];
  const near = (P) => { const q = scr(P); return Math.hypot(q[0] - e.clientX, q[1] - e.clientY) < 8; };
  if (d.pts.length >= 3 && near(d.pts[0])) return closeRoad(); // back on the first corner
  if (d.pts.length && near(d.pts[d.pts.length - 1])) return; // second half of a double-click
  d.pts.push([p[0], p[1]]);
  renderRoadInfo(); requestRender();
}
$('pane2d').addEventListener('dblclick', () => { if (state.roadMode) closeRoad(); });
window.addEventListener('keydown', (e) => {
  if (!state.roadMode || e.target.closest('input, textarea, select, dialog')) return;
  if (e.key === 'Enter') closeRoad(); else if (e.key === 'Escape') setRoadMode(false);
});
$('btn-road').addEventListener('click', () => setRoadMode(!(state.roadMode && !state.roadDraft.cut)));
$('btn-road-cut').addEventListener('click', () => setRoadMode(!(state.roadMode && state.roadDraft.cut), true));
$('btn-road-undo').addEventListener('click', () => { if (roadHist.length) state.road = JSON.parse(roadHist.pop()); setRoadMode(false); });
$('btn-road-clear').addEventListener('click', () => { roadSave(); state.road = []; setRoadMode(false); });
// Editing the outlines in the 2D view: drag a corner, drag an edge (adds a corner there),
// right-click a corner to remove it.
function roadHit(e) {
  if (state.tab !== 'texture' || state.roadMode || !state.road.length) return null;
  const p = groundAt(e, cam2d);
  if (!p) return null;
  const scr = (P) => projekt.groundToScreen2d([[P[0], P[1], p[2]]])[0], x = e.clientX, y = e.clientY;
  let best = null;
  state.road.forEach((poly) => poly.pts.forEach((P, i) => {
    const q = scr(P), d = Math.hypot(q[0] - x, q[1] - y);
    if (d < 9 && (!best || d < best.d)) best = { poly, i, d };
  }));
  if (best) return best;
  state.road.forEach((poly) => poly.pts.forEach((P, i) => {
    const a = scr(P), b = scr(poly.pts[(i + 1) % poly.pts.length]), dx = b[0] - a[0], dy = b[1] - a[1];
    const t = Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy || 1)));
    const d = Math.hypot(a[0] + dx * t - x, a[1] + dy * t - y);
    if (d < 6 && (!best || d < best.d)) best = { poly, i, d, edge: true, at: [p[0], p[1]] };
  }));
  return best;
}
let roadDrag = null;
$('pane2d').addEventListener('pointerdown', (e) => {
  const h = e.button === 0 && roadHit(e);
  if (!h) return;
  e.stopPropagation(); e.preventDefault();
  roadSave();
  if (h.edge) { h.poly.pts.splice(h.i + 1, 0, h.at); h.i++; }
  roadDrag = h;
  controls2d.enabled = false;
  e.currentTarget.setPointerCapture(e.pointerId);
  requestRender();
}, true);
$('pane2d').addEventListener('pointermove', (e) => {
  if (!roadDrag) { if (state.tab === 'texture' && !state.roadMode) e.currentTarget.style.cursor = roadHit(e) ? 'move' : ''; return; }
  const p = groundAt(e, cam2d);
  if (p) { roadDrag.poly.pts[roadDrag.i] = [p[0], p[1]]; requestRender(); }
});
for (const ev of ['pointerup', 'pointercancel']) $('pane2d').addEventListener(ev, () => {
  if (!roadDrag) return;
  roadDrag = null; controls2d.enabled = true; renderRoadInfo();
});
$('pane2d').addEventListener('contextmenu', (e) => {
  const h = roadHit(e);
  if (!h || h.edge) return;
  e.preventDefault(); e.stopPropagation();
  roadSave();
  h.poly.pts.splice(h.i, 1);
  if (h.poly.pts.length < 3) state.road.splice(state.road.indexOf(h.poly), 1);
  renderRoadInfo(); requestRender();
}, true);
// area inside the outlines minus the cut-outs (counted on a grid)
function roadArea() {
  const adds = state.road.filter((p) => !p.cut);
  if (!adds.length) return 0;
  const all = adds.flatMap((p) => p.pts), xs = all.map((q) => q[0]), ys = all.map((q) => q[1]);
  const x0 = Math.min(...xs), y0 = Math.min(...ys), w = Math.max(...xs) - x0, h = Math.max(...ys) - y0;
  const st = Math.max(0.05, Math.sqrt((w * h) / 40000)), m = polyMask(state.road);
  let n = 0;
  for (let y = y0 + st / 2; y < y0 + h; y += st) for (let x = x0 + st / 2; x < x0 + w; x += st) if (m(x, y)) n++;
  return n * st * st;
}
function renderRoadInfo() {
  const el = $('road-info'), n = state.road.filter((p) => !p.cut).length, cuts = state.road.length - n, d = state.roadDraft;
  $('btn-road-undo').disabled = !roadHist.length; $('btn-road-clear').disabled = !state.road.length; $('btn-road-cut').disabled = !n;
  el.className = 'cal-info' + (n || d ? '' : ' warn');
  el.textContent = d ? (d.pts.length < 3 ? `Click corners in the 2D view (${d.pts.length} so far, 3 or more needed). Esc cancels.` : `${d.pts.length} corners: double-click, Enter or the first corner closes the ${d.cut ? 'cut-out' : 'outline'}.`)
    : n ? `${roadArea().toFixed(0)} m² of road in ${n} outline${n === 1 ? '' : 's'}${cuts ? `, ${cuts} cut-out${cuts === 1 ? '' : 's'}` : ''}. Drag a corner or an edge to reshape; right-click a corner to remove it.`
    : 'No outline yet: all ground the cameras share is compared, cars and kerbs included.';
}
// inside any outline (even-odd)
const roadMask = () => (state.road.some((p) => !p.cut) ? polyMask(state.road) : null);
function texMsg(html, kind = '') { const el = $('tex-msg'); el.className = 'msg ' + kind; el.innerHTML = html; }
let texUndo = null;
async function textureAlign() {
  const shown = state.cams.map((c, k) => k).filter((k) => state.cams[k].visible);
  const todo = shown.filter((k) => !state.cams[k].locked);
  if (!todo.length) return texMsg('All cameras are locked: unlock the ones to adjust in step 1.', 'err');
  if (todo.length === shown.length) return texMsg('Lock at least one camera you trust in step 1: the others are moved to match it.', 'err');
  track('texture_align');
  const mask = roadMask(), road = roadMask() ? JSON.parse(JSON.stringify(state.road)) : null, pos = $('tex-pos').checked, span = Math.max(1, Math.min(6, +$('tex-span').value || 3));
  const free = { yaw: true, pitch: true, roll: true, x: pos, y: pos, z: pos };
  const snapshot = state.cams.map((c) => ({ ...c.cam.nudge }));
  const t0 = performance.now(), prog = $('tex-progress'), btns = ['btn-texalign', 'btn-undo-tex', 'btn-road', 'btn-road-cut', 'btn-road-undo', 'btn-road-clear'];
  const say = async (t, frac) => {
    prog.hidden = false;
    prog.innerHTML = `<div class="head"><span>Aligning on road texture</span><span class="secs">${Math.round((performance.now() - t0) / 1000)} s</span></div><div class="bar"><i style="width:${Math.round(frac * 100)}%"></i></div><ol><li class="now">${esc(t)}</li></ol>`;
    await nextFrame();
  };
  for (const b of btns) $(b).disabled = true;
  setRoadMode(false);
  const tick = setInterval(() => { const el = prog.querySelector('.secs'); if (el) el.textContent = `${Math.round((performance.now() - t0) / 1000)} s`; }, 500);
  const before = new Map(), after = new Map();
  try {
    await say('reading the ground of every camera', 0);
    for (const k of shown) before.set(k, await directForAsync(k, { search: false, road, free }));
    const SWEEPS = 3;
    for (let sweep = 0; sweep < SWEEPS; sweep++) {
      let moved = 0;
      for (const k of todo) {
        const c = state.cams[k], at = sweep * todo.length + todo.indexOf(k);
        await say(`round ${sweep + 1} of ${SWEEPS}: ${c.cam.name}`, at / (SWEEPS * todo.length));
        const d = await directForAsync(k, { road, free, span: sweep ? Math.min(span, 1) : span });
        if (!d || !(d.after > d.before + 0.002)) continue;
        moved = Math.max(moved, ...PARAMS.map((p) => Math.abs(d.nudge[p] - c.cam.nudge[p]) * (p.length > 1 ? 1 : 10)));
        c.cam.nudge = { ...d.nudge }; applyNudge(c.cam);
      }
      if (moved < 0.02) break; // settled
    }
    onCameraMoved(); renderCamList();
    await say('measuring the result', 1);
    for (const k of shown) after.set(k, await directForAsync(k, { search: false, road, free }));
  } finally {
    clearInterval(tick);
    prog.hidden = true;
    for (const b of btns) $(b).disabled = false;
    renderRoadInfo();
  }
  texUndo = snapshot; $('btn-undo-tex').hidden = false;
  const pct = (d) => (d ? `${Math.round(Math.max(0, d.before) * 100)}%` : '—');
  $('tex-table').innerHTML = `<table><tr><th>Camera</th><th>Match before</th><th>now</th><th></th></tr>${shown.map((k) => {
    const c = state.cams[k], b = before.get(k), a = after.get(k);
    return `<tr><td><i style="background:${c.color}"></i>${esc(c.cam.name)}</td><td>${pct(b)}</td><td><b>${pct(a)}</b></td><td>${!b ? `<span class="warn">shares no road with the others${mask ? ' inside the outline' : ''}</span>` : c.locked ? '🔒 fixed' : ''}</td></tr>`;
  }).join('')}</table>`;
  const mean = (m) => { const v = todo.map((k) => m.get(k)).filter(Boolean).map((d) => Math.max(0, d.before)); return v.length ? v.reduce((x, y) => x + y, 0) / v.length : null; };
  const m0 = mean(before), m1 = mean(after), secs = Math.round((performance.now() - t0) / 1000);
  if (m0 == null) return texMsg(`The unlocked cameras share no road texture with the others${mask ? ' inside the outline: outline road where two or more cameras overlap' : ''}.`, 'err');
  const changes = changesSince(snapshot);
  texMsg(`Done in ${secs} s: road texture match of the adjusted cameras <b>${Math.round(m0 * 100)}% → ${Math.round(m1 * 100)}%</b>.<br>${changes}${m1 < 0.3 ? '<br><span class="warn">The match is still weak: the road may have too little texture here, or the outline holds things that are not flat on the ground.</span>' : ''}`, 'ok');
}
$('btn-texalign').addEventListener('click', textureAlign);
$('btn-undo-tex').addEventListener('click', () => {
  if (!texUndo) return;
  state.cams.forEach((c, i) => { if (texUndo[i]) { c.cam.nudge = texUndo[i]; applyNudge(c.cam); } });
  texUndo = null; $('btn-undo-tex').hidden = true; $('tex-table').innerHTML = '';
  onCameraMoved(); renderCamList(); texMsg('Cameras put back.', '');
});

// ---------------------------------------------------------------- results table
const hTag = (label) => { const h = heightOf(label); return h ? ` <small class="na" title="Height above the road, triangulated">${h < 0 ? '−' : '+'}${Math.abs(h * 100).toFixed(0)} cm</small>` : ''; };
function fmt(v, d) { return v == null ? '—' : v.toFixed(d); }
function updateResults() {
  if (!heightsHold) refreshHeights();
  lastResults = computeResults();
  const el = $('results-body');
  renderGroups();
  renderCalInfo();
  if (!lastResults.length) {
    el.innerHTML = '<p class="empty">Mark the same ground line in two or more cameras (same label) to compare where they project. Try a demo (<b>Demos</b>, top right) and <i>Auto-align</i>.</p>';
    return;
  }
  const colorOf = (name) => camByName(name)?.color || '#888';
  const pairs = lastResults.flatMap((r) => r.pairs);
  const measured = pairs.filter((p) => p.m);
  const nPass = measured.filter((p) => p.pass).length;
  let html = `<div class="summary">${measured.length ? `<span class="${nPass === measured.length ? 'pass' : 'fail'}">${nPass} / ${measured.length}</span> camera pairs within ${state.settings.thrAngle}° and ${state.settings.thrDist} m${state.settings.farD > 0 ? ` (×2 at ${state.settings.farD} m away)` : ''}` : 'No comparable pairs yet.'}</div>`;
  if (heights.size) {
    const hs = [...heights.values()].map((v) => v.h * 100), cm = (v) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(0)}`;
    html += `<div class="summary heights" title="Seen from three or more positions, these line up better at their own height than on the road. Switch off under Auto-align's options.">${heights.size} of ${lastResults.length} labels are placed off the road, ${cm(Math.min(...hs))} to ${cm(Math.max(...hs))} cm (triangulated)</div>`;
  }
  html += '<table><thead><tr><th>Label</th><th>Cameras</th><th title="Angle between the projected lines">Δ angle</th><th title="Mean / max perpendicular distance between the projected lines">Offset mean / max</th><th></th></tr></thead><tbody>';
  for (const r of lastResults) {
    const sel = state.selectedLabel === r.label ? ' class="sel"' : '';
    if (!r.pairs.length) {
      const only = r.segs[0]?.line;
      html += `<tr data-label="${esc(r.label)}"${sel}><td>${esc(r.label)}${hTag(r.label)}</td><td><span class="sw" style="background:${colorOf(only?.camera)}"></span>${esc(only ? lineTag(only) : '?')} only</td><td class="na" colspan="3">mark it in another camera</td></tr>`;
      continue;
    }
    for (const p of r.pairs) {
      const cams = `<span class="sw" style="background:${colorOf(p.ca)}"></span>${esc(p.a)} ↔ <span class="sw" style="background:${colorOf(p.cb)}"></span>${esc(p.b)}`;
      if (!p.m) {
        html += `<tr data-label="${esc(r.label)}"${sel}><td>${esc(r.label)}${hTag(r.label)}</td><td>${cams}</td><td class="na" colspan="3">${p.noGround ? 'a point does not hit the ground' : 'degenerate'}</td></tr>`;
        continue;
      }
      html += `<tr data-label="${esc(r.label)}"${sel}><td>${esc(r.label)}${hTag(r.label)}</td><td>${cams}</td><td>${p.m.point ? '<span class="na" title="A ground point: only its distance counts">·</span>' : `${fmt(p.m.angle, 2)}°`}</td><td title="Allowed: ${fmt(p.tol * 100, 1)} cm (the lines' distance from their cameras)">${p.m.point ? fmt(p.m.maxDist * 100, 1) : `${fmt(p.m.meanDist * 100, 1)} / ${fmt(p.m.maxDist * 100, 1)}`} cm${p.tol > state.settings.thrDist * 1.05 ? ` <span class="tol">≤ ${fmt(p.tol * 100, 0)}</span>` : ''}</td><td class="${p.pass ? 'pass' : 'fail'}">${p.pass ? '✓' : '✗'}</td></tr>`;
    }
  }
  html += '</tbody></table>';
  el.innerHTML = html;
  el.querySelectorAll('tr[data-label]').forEach((tr) => tr.addEventListener('dblclick', () => setTab('lines')));
  el.querySelectorAll('tr[data-label]').forEach((tr) => tr.addEventListener('click', () => {
    const label = tr.dataset.label;
    state.selectedLabel = label; $('line-label').value = label;
    // jump to a camera (and frame) that has this label if the current one does not
    if (!state.lines.some((l) => l.label === label && isActiveSlot(l))) {
      const l = state.lines.find((x) => x.label === label && inCurFrame(x)) || state.lines.find((x) => x.label === label);
      if (l) openLineSlot(l);
    }
    // and select that line in the camera shown below
    state.selectedLine = state.lines.find((l) => l.label === label && isActiveSlot(l)) || null;
    updateResults(); drawImage(); requestRender();
  }));
}

// ---------------------------------------------------------------- settings wiring
function bindSetting(id, key, parse = (v) => v, after = () => { refreshMaterial(); }) {
  const el = $(id);
  const ev = el.type === 'checkbox' ? 'change' : el.tagName === 'SELECT' ? 'change' : 'input';
  el.addEventListener(ev, () => {
    const v = el.type === 'checkbox' ? el.checked : parse(el.value);
    if (typeof v === 'number' && !isFinite(v)) return;
    state.settings[key] = v;
    after();
  });
}
bindSetting('set-blend', 'blend');
bindSetting('set-checker', 'checker', (v) => Math.max(0.01, +v));
bindSetting('set-a', 'camA', (v) => +v);
bindSetting('set-b', 'camB', (v) => +v);
bindSetting('set-range', 'maxRange', (v) => Math.max(0.5, +v), () => { refreshMaterial(); rebuildGround(); drawImage(); });
bindSetting('set-ground', 'groundZ', (v) => +v, () => { rebuildGround(); segCache.clear(); refreshMaterial(); updateResults(); drawImage(); });
bindSetting('set-ground-mode', 'groundMode', (v) => v, () => {
  rebuildGround(); segCache.clear(); refreshMaterial(); rebuildFrustums(); updateResults(); drawImage();
});
bindSetting('set-up', 'up', (v) => v, () => { makeControls2d(); requestRender(); });
bindSetting('set-gridstep', 'gridStep', (v) => Math.max(0.05, +v), () => { rebuildGround(); drawImage(); });
bindSetting('set-grid', 'grid', (v) => v, rebuildGround);
bindSetting('set-imggrid', 'imgGrid', (v) => v, drawImage);
bindSetting('set-frustums', 'frustums', (v) => v, rebuildFrustums);
bindSetting('set-labels', 'labels', (v) => v, requestRender);
bindSetting('set-pv-lines', 'previewLines', (v) => v, requestRender);
bindSetting('set-thr-angle', 'thrAngle', (v) => +v, () => { updateResults(); requestRender(); });
bindSetting('set-thr-dist', 'thrDist', (v) => +v, () => { updateResults(); requestRender(); });
bindSetting('set-far-d', 'farD', (v) => Math.max(0, +v || 0), () => { updateResults(); requestRender(); });
bindSetting('set-align-points', 'alignPoints', (v) => v, () => {});
bindSetting('set-heights', 'heights', (v) => v, () => { updateResults(); drawImage(); requestRender(); });
$('set-heights').checked = state.settings.heights !== false;
$('set-align-points').checked = !!state.settings.alignPoints;
// the match tolerance has an input in the Align tab and one in Settings: keep them in step
for (const el of document.querySelectorAll('input.match-tol')) {
  el.addEventListener('input', () => {
    const v = +el.value;
    if (!isFinite(v)) return;
    state.settings.matchTol = Math.max(0.05, v);
    for (const o of document.querySelectorAll('input.match-tol')) if (o !== el) o.value = el.value;
    renderCalInfo();
  });
}

// ---- line detection settings (Settings tab)
function saveDet() { try { localStorage.setItem('projekt.det', JSON.stringify(state.settings.det)); } catch {} }
// recompute the edge preview at most once per frame while a slider is dragged
let detPending = false;
function onDetChanged() {
  saveDet();
  if (detPending) return;
  detPending = true;
  requestAnimationFrame(() => { detPending = false; detCache.clear(); segCache.clear(); drawImage(); });
}
// the match distance is a general setting (also in the Align tab), shown with the matching fields
const MATCH_TOL_FIELD = { key: 'matchTol', label: 'Match distance ≤ (m)', step: 0.05, min: 0.05, max: 3, smin: 0.05, smax: 2, group: 'match',
  help: 'How far apart (m) the same line may land in two cameras to still be paired or snapped.' };
const sigRound = (v) => +v.toPrecision(2);
function sliderField(f, get, set) {
  const lab = document.createElement('label');
  lab.title = f.help;
  if (f.options) {
    lab.className = 'sfield sel';
    lab.innerHTML = `<span>${esc(f.label)}</span><select id="det-${f.key}">${f.options.map(([v, t]) => `<option value="${v}">${esc(t)}</option>`).join('')}</select>`;
    const sel = lab.querySelector('select');
    sel.value = get();
    sel.addEventListener('change', () => set(sel.value));
    return lab;
  }
  if (typeof get() === 'boolean') {
    lab.className = 'chk';
    lab.innerHTML = `<span><input type="checkbox"> ${esc(f.label)}</span>`;
    const cb = lab.querySelector('input');
    cb.checked = get();
    cb.addEventListener('change', () => set(cb.checked));
    return lab;
  }
  lab.className = 'sfield';
  const dec = Math.max(0, -Math.floor(Math.log10(f.step) + 1e-9));
  lab.innerHTML = `<span>${esc(f.label)}</span><input type="range" min="0" max="1000" step="1"><input type="number" step="${f.step}" min="${f.min}" max="${f.max}">`;
  const [range, num] = lab.querySelectorAll('input');
  num.id = f.key === 'matchTol' ? 'set-match-tol2' : `det-${f.key}`;
  range.id = num.id + '-slider';
  if (f.key === 'matchTol') num.classList.add('match-tol');
  const toT = (v) => Math.round(1000 * Math.min(1, Math.max(0, f.log ? Math.log(v / f.smin) / Math.log(f.smax / f.smin) : (v - f.smin) / (f.smax - f.smin))));
  const fromT = (t) => {
    const v = f.log ? f.smin * Math.pow(f.smax / f.smin, t / 1000) : f.smin + (t / 1000) * (f.smax - f.smin);
    return f.log ? sigRound(v) : +(Math.round(v / f.step) * f.step).toFixed(dec);
  };
  const show = (v) => { num.value = v; range.value = toT(v); };
  show(get());
  range.addEventListener('input', () => { const v = fromT(+range.value); num.value = v; set(v); });
  num.addEventListener('input', () => {
    const v = +num.value;
    if (num.value === '' || !isFinite(v)) return;
    const c = Math.min(f.max, Math.max(f.min, v));
    range.value = toT(c); set(c);
  });
  return lab;
}
function renderDetSettings() {
  const det = state.settings.det;
  $('det-settings').innerHTML = ''; $('match-settings').innerHTML = '';
  for (const f of DET_FIELDS) {
    $(f.group === 'match' ? 'match-settings' : 'det-settings').appendChild(
      sliderField(f, () => det[f.key], (v) => { det[f.key] = v; if (f.group === 'match') saveDet(); else onDetChanged(); }));
  }
  $('match-settings').prepend(sliderField(MATCH_TOL_FIELD, () => state.settings.matchTol, (v) => {
    state.settings.matchTol = v;
    $('set-match-tol').value = v; // the Align tab's copy
    renderCalInfo();
  }));
}
renderDetSettings();
$('btn-det-reset').addEventListener('click', () => {
  state.settings.det = detDefaults();
  renderDetSettings();
  onDetChanged();
});
$('img-future').addEventListener('change', () => { drawImage(); requestRender(); });
$('img-det').addEventListener('change', (e) => { state.settings.showDet = e.target.checked; drawImage(); });

// ---- Preview tab: blend mode, A/B, fade slider
const BLEND_HINTS = {
  average: 'All cameras blended. Doubled paint means the cameras disagree.',
  tinted: 'Each camera in its own colour: where colours separate, the cameras disagree.',
  checker: 'Tiles alternate between cameras: lines should run straight across tile borders.',
  nearest: 'Each point from the closest camera: look for kinks at the seams.',
  difference: 'Where A and B both see the ground: red only in A, cyan only in B, grey where they agree.',
  diffall: 'Every place two or more cameras see the ground: grey where they agree; paint only one camera sees shows in that camera\'s colour (as in Tinted).',
  fade: 'Slide from camera A to camera B (or press Play): anything that moves while you slide is misaligned.',
};
function updateBlendUI() {
  const m = state.settings.blend, bar = $('preview-bar');
  bar.classList.toggle('ab', m === 'difference' || m === 'fade');
  bar.classList.toggle('fade', m === 'fade');
  bar.classList.toggle('checker', m === 'checker');
  $('blend-hint').textContent = BLEND_HINTS[m] || '';
  if (allFramesOn()) {
    const n = state.frames.length;
    $('blend-hint').textContent = (`All ${n} frames at once${bakeInfo ? ` (${bakeInfo.images} images, ${bakeInfo.cm.toFixed(1)} cm per texel)` : ''}: with a good calibration and odometry the paint of every frame lands on the same spot and stays sharp; blurred or doubled paint shows where they disagree. `)
      + (m === 'tinted' ? 'Tinted: one colour per frame (red → purple), so you see which frames disagree.' : m === 'average' ? 'Try Tinted to colour each frame.' : 'This view only averages (or tints per frame with Tinted).');
  } else if (state.cmpCalib && !cmpFrames()) {
    const moved = state.cams.filter((c) => c.visible && isNudged(c.cam)).map((c) => c.cam.name);
    $('blend-hint').textContent = (m === 'fade' ? 'Slide from the initial calibration (A, as loaded) to the adjusted one (B), all shown cameras: paint that is doubled in A and comes together in B is what the adjustment fixed.'
      : m === 'difference' ? 'Initial vs adjusted calibration: red only with the initial one, cyan only with the adjusted one, grey where they agree.'
      : 'Initial and adjusted calibration together. Pick Fade or Difference to compare them.')
      + (moved.length ? ` Adjusted: ${moved.length > 4 ? moved.slice(0, 4).join(', ') + ` +${moved.length - 4}` : moved.join(', ')}.` : ' No shown camera is adjusted yet, so both are the same.');
  } else if (comparing()) {
    const a = state.frames[state.frame].name, b = state.frames[state.cmpFrame].name;
    $('blend-hint').textContent = m === 'fade' ? `Slide from frame ${a} (A) to frame ${b} (B), all shown cameras: with good calibration and odometry the ground stands still.`
      : m === 'difference' ? `Frame ${a} vs frame ${b}: red only in ${a}, cyan only in ${b}, grey where they agree.`
      : `Cameras of frames ${a} and ${b} together. Pick Fade or Difference to compare the two frames.`;
  }
  bar.classList.toggle('cmp', comparing());
  if (m !== 'fade') stopFade();
}
function setFade(f) {
  state.settings.fade = f;
  $('set-fade').value = f;
  if (groundMat.isShaderMaterial) groundMat.uniforms.uFade.value = f;
  requestRender();
}
let fadeAnim = null;
function stopFade() { if (fadeAnim) cancelAnimationFrame(fadeAnim); fadeAnim = null; $('btn-fade-play').classList.remove('on'); $('btn-fade-play').textContent = '▶ Play'; }
$('btn-fade-play').addEventListener('click', () => {
  if (fadeAnim) return stopFade();
  const t0 = performance.now() - Math.acos(1 - 2 * state.settings.fade) / Math.PI * 1200;
  const step = (t) => { setFade(0.5 - 0.5 * Math.cos(((t - t0) / 1200) * Math.PI)); fadeAnim = requestAnimationFrame(step); };
  fadeAnim = requestAnimationFrame(step);
  $('btn-fade-play').classList.add('on'); $('btn-fade-play').textContent = '❚❚ Pause';
});
$('set-fade').addEventListener('input', (e) => { stopFade(); setFade(+e.target.value); });
$('set-blend').addEventListener('change', updateBlendUI);
$('btn-swap-ab').addEventListener('click', () => {
  const s = state.settings;
  [s.camA, s.camB] = [s.camB, s.camA];
  $('set-a').value = s.camA; $('set-b').value = s.camB;
  refreshMaterial();
});
updateBlendUI();

// ---- full screen: one view (or both) takes over the whole screen; in the Preview tab
// the blend bar comes along so the fade slider stays usable
let fsEl = null, fsPrevLayout = null;
function updateFsUI() {
  const L = state.settings.layout;
  $('btn-full').textContent = fsEl ? '✕' : '⛶';
  $('btn-full').title = fsEl ? 'Leave full screen (Esc)' : 'Full screen (F); Esc to leave';
  for (const b of document.querySelectorAll('.pane-full')) {
    const on = fsEl && L === b.dataset.full;
    b.textContent = on ? '✕' : '⛶';
    b.title = on ? 'Leave full screen (Esc)' : 'Only this view, full screen (F)';
  }
}
async function enterFull(layout) {
  if (layout) { if (!fsEl) fsPrevLayout = state.settings.layout; setLayout(layout); }
  if (fsEl) return updateFsUI();
  fsPrevLayout ??= state.settings.layout;
  const el = state.tab === 'preview' ? $('work') : viewport;
  fsEl = el;
  try {
    if (!el.requestFullscreen) throw new Error('no Fullscreen API');
    await el.requestFullscreen();
  } catch { el.classList.add('maxed'); } // e.g. inside an iframe, or iOS
  updateFsUI(); layoutPanes(); requestRender();
}
function exitFull() {
  if (!fsEl) return;
  const el = fsEl;
  fsEl = null;
  el.classList.remove('maxed');
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  if (fsPrevLayout) setLayout(fsPrevLayout);
  fsPrevLayout = null;
  updateFsUI(); layoutPanes(); requestRender();
}
document.addEventListener('fullscreenchange', () => {
  // left with Esc or the browser's own controls
  if (!document.fullscreenElement && fsEl && !fsEl.classList.contains('maxed')) exitFull();
});
$('btn-full').addEventListener('click', () => (fsEl ? exitFull() : enterFull()));
for (const b of document.querySelectorAll('.pane-full')) {
  b.addEventListener('pointerdown', (e) => e.stopPropagation()); // not a pan / orbit of the view
  b.addEventListener('click', (e) => {
    e.stopPropagation();
    if (fsEl && state.settings.layout === b.dataset.full) exitFull(); else enterFull(b.dataset.full);
  });
}
window.addEventListener('keydown', (e) => {
  if (e.target.closest('input, textarea, select, dialog') || e.metaKey || e.ctrlKey || e.altKey) return;
  if ((e.key === 'f' || e.key === 'F') && state.tab !== 'settings') { fsEl ? exitFull() : enterFull(); e.preventDefault(); }
  else if (e.key === 'Escape' && fsEl) exitFull();
  else if ((e.key === 'b' || e.key === 'B') && !$('nudge-bar').hidden) showBefore(!beforeStash);
  else if ((e.key === 'l' || e.key === 'L') && state.tab === 'preview') { const el = $('set-pv-lines'); el.checked = !el.checked; el.dispatchEvent(new Event('change')); }
});

// ---- main tabs
const TABS = ['data', 'preview', 'lines', 'align', 'texture', 'settings'];
function setTab(t) {
  if (!TABS.includes(t)) t = 'preview';
  if (fsEl && t !== state.tab) exitFull();
  if (state.tab === 'texture' && t !== 'texture') leaveTexture();
  if (t === 'texture' && state.tab !== 'texture') enterTexture();
  state.tab = t;
  for (const x of TABS) document.body.classList.toggle('tab-' + x, x === t);
  for (const b of document.querySelectorAll('#main-tabs button')) b.classList.toggle('on', b.dataset.tab === t);
  try { localStorage.setItem('projekt.tab', t); } catch {}
  if (t === 'settings') renderDetSettings();
  if (t in tabLayout) setLayout(tabLayout[t]);
  layoutPanes(); requestRender(); renderGroups();
  requestAnimationFrame(() => { fitImageView(); drawImage(); });
}
for (const b of document.querySelectorAll('#main-tabs button')) b.addEventListener('click', () => setTab(b.dataset.tab));
window.addEventListener('keydown', (e) => {
  if (e.target.closest('input, textarea, select, dialog') || e.metaKey || e.ctrlKey || e.altKey) return;
  const i = ['1', '2', '3', '4', '5', '6'].indexOf(e.key);
  if (i >= 0) setTab(TABS[i]);
});
{
  // a bare visit opens the Data tab (the home page); a link with data opens where you were
  const q = new URLSearchParams(location.search);
  let t = q.get('tab');
  if (!t && (q.has('demo') || q.has('config') || new URLSearchParams(location.hash.slice(1)).has('b'))) {
    try { t = localStorage.getItem('projekt.tab'); } catch {}
    if (!t || t === 'data') t = 'preview';
  }
  setTab(t || 'data');
}

// ---- Lines tab: line pairs table (labels x cameras)
let dragPairLine = null;
function renderGroups() {
  const el = $('groups-body');
  if (state.tab !== 'lines') return; // rendered when the tab opens
  if (!lastResults.length) {
    el.innerHTML = '<p class="empty">No lines yet. Drag along a painted line in the image (✎ Draw), or click <i>⚡ Find all lines</i> above the image.</p>';
    return;
  }
  // columns: the shown cameras; in a sequence, per frame (the current frame, and the other
  // frames that have lines)
  const cols = [];
  state.frames.forEach((f, k) => {
    for (const c of state.cams) {
      if (!c.visible) continue;
      if (k === state.frame || state.lines.some((l) => l.camera === c.cam.name && frameIdx(l) === k)) cols.push({ c, k });
    }
  });
  const multi = multiFrame();
  const sel = state.selectedLine;
  const only = $('grp-unpaired').checked;
  const rows = lastResults.filter((r) => !only || r.pairs.length === 0 || r.label === sel?.label);
  let html = '<table><thead><tr><th>Label</th>';
  for (const { c, k } of cols) {
    const t = multi ? `${c.cam.name} in frame ${state.frames[k].name}` : c.cam.name;
    html += `<th class="cam${multi && k === state.frame ? ' cur' : ''}" title="${esc(t)}"><i style="background:${c.color}"></i>${esc(c.cam.name)}${multi ? `<small>${esc(state.frames[k].name)}</small>` : ''}</th>`;
  }
  html += '<th title="Worst camera pair of this label">Check</th><th></th></tr></thead><tbody>';
  for (const r of rows) {
    const rowSel = state.selectedLabel === r.label ? ' class="sel"' : '';
    html += `<tr data-label="${esc(r.label)}"${rowSel}><td class="gl-label" title="Click: use this label for the next line you draw">${esc(r.label)}</td>`;
    for (const { c, k } of cols) {
      const l = state.lines.find((x) => x.camera === c.cam.name && frameIdx(x) === k && x.label === r.label);
      if (l) html += `<td class="c"><button class="dot${l === sel ? ' sel' : ''}" draggable="true" data-cam="${esc(c.cam.name)}" data-frame="${k}" style="background:${c.color}" title="${esc(r.label)} in ${esc(lineTag(l))}: click to open, drag onto another row to pair"></button></td>`;
      else if (sel && sel.camera === c.cam.name && frameIdx(sel) === k && sel.label !== r.label) html += `<td class="c"><button class="plus" title="Move the selected line (${esc(sel.label)} in ${esc(lineTag(sel))}) into this row">＋</button></td>`;
      else html += '<td class="c"></td>';
    }
    const worst = r.pairs.filter((p) => p.m).sort((a, b) => b.m.maxDist - a.m.maxDist)[0];
    const chk = r.status === 'single' ? '<span class="na">1 camera</span>'
      : worst ? `<span class="${r.status === 'pass' ? 'pass' : 'fail'}">${r.status === 'pass' ? '✓' : '✗'} ${fmt(worst.m.maxDist * 100, 0)} cm</span>` : '<span class="na">—</span>';
    html += `<td>${chk}</td><td><button class="gl-del" title="Delete ${esc(r.label)} in every camera">🗑</button></td></tr>`;
  }
  html += '</tbody></table>';
  if (!rows.length) html = '<p class="empty">Every line is paired with at least one other camera.</p>';
  el.innerHTML = html;
}
function lineOfDot(btn) { const label = btn.closest('tr').dataset.label; return state.lines.find((l) => l.camera === btn.dataset.cam && frameIdx(l) === +btn.dataset.frame && l.label === label); }
function openLine(l) {
  openLineSlot(l);
  selectLine(l);
}
$('grp-unpaired').addEventListener('change', renderGroups);
$('groups-body').addEventListener('click', (e) => {
  const tr = e.target.closest('tr[data-label]');
  if (!tr) return;
  const label = tr.dataset.label;
  if (e.target.closest('.dot')) { const l = lineOfDot(e.target.closest('.dot')); if (l) openLine(l); }
  else if (e.target.closest('.plus')) { const l = state.selectedLine; if (l) { pairLine(l, label); selectLine(l); } }
  else if (e.target.closest('.gl-del')) {
    const n = state.lines.filter((l) => l.label === label).length;
    if (!confirm(`Delete ${label} (${n} line${n === 1 ? '' : 's'})?`)) return;
    state.lines = state.lines.filter((l) => l.label !== label);
    if (state.selectedLine && !state.lines.includes(state.selectedLine)) state.selectedLine = null;
    onLinesChanged(true);
  } else if (e.target.closest('.gl-label')) {
    $('line-label').value = label; state.selectedLabel = label;
    status(`Next line: ${label}. Drag along the paint in the image to mark it.`, 'ok');
    updateResults(); drawImage(); requestRender();
  }
});
$('groups-body').addEventListener('dragstart', (e) => {
  const dot = e.target.closest('.dot');
  dragPairLine = dot ? lineOfDot(dot) : null;
  if (dragPairLine) { e.dataTransfer.setData('text/plain', dragPairLine.label); e.dataTransfer.effectAllowed = 'move'; }
});
$('groups-body').addEventListener('dragover', (e) => {
  const tr = e.target.closest('tr[data-label]');
  for (const x of $('groups-body').querySelectorAll('tr.drop')) if (x !== tr) x.classList.remove('drop');
  if (tr && dragPairLine && tr.dataset.label !== dragPairLine.label) { e.preventDefault(); tr.classList.add('drop'); }
});
$('groups-body').addEventListener('dragend', () => { dragPairLine = null; for (const x of $('groups-body').querySelectorAll('tr.drop')) x.classList.remove('drop'); });
$('groups-body').addEventListener('drop', (e) => {
  const tr = e.target.closest('tr[data-label]'), l = dragPairLine;
  dragPairLine = null;
  if (!tr || !l) return;
  e.preventDefault(); e.stopPropagation();
  pairLine(l, tr.dataset.label);
  openLine(l);
});

function setLayout(layout) {
  if (!['2d', '3d', 'split'].includes(layout)) return;
  state.settings.layout = layout;
  if (state.tab in tabLayout) tabLayout[state.tab] = layout;
  document.querySelectorAll('.layout-switch [data-layout]').forEach((x) => x.classList.toggle('on', x.dataset.layout === layout));
  layoutPanes(); requestRender();
  if (typeof updateFsUI === 'function' && $('btn-full')) updateFsUI();
}
document.querySelectorAll('.layout-switch [data-layout]').forEach((b) => b.addEventListener('click', () => setLayout(b.dataset.layout)));
$('btn-fit').addEventListener('click', fitViews);

// ---------------------------------------------------------------- files, buttons
const drop = $('drop');
$('file-input').addEventListener('change', (e) => { loadItems([...e.target.files].map((f) => ({ name: f.name, blob: f }))); e.target.value = ''; });
$('folder-input').addEventListener('change', (e) => { loadItems([...e.target.files].map((f) => ({ name: f.webkitRelativePath || f.name, blob: f }))); e.target.value = ''; });
$('btn-folder').addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); $('folder-input').click(); });
for (const t of [drop, document.body]) {
  // only files dragged in from outside (not a line dragged in the line pairs table)
  const isFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
  t.addEventListener('dragover', (e) => { if (!isFiles(e)) return; e.preventDefault(); drop.classList.add('over'); });
  t.addEventListener('dragleave', (e) => { if (e.target === drop || e.target === document.body) drop.classList.remove('over'); });
  t.addEventListener('drop', async (e) => {
    if (!isFiles(e)) return;
    e.preventDefault(); e.stopPropagation(); drop.classList.remove('over');
    loadItems(await filesFromDataTransfer(e.dataTransfer));
  });
}
$('btn-url').addEventListener('click', () => {
  const u = $('url-input').value.trim();
  if (u) loadFromUrl(u).then(() => { if (state.tab === 'data' && state.cams.length && $('mcap-panel').hidden) setTab('preview'); }).catch((e) => status('⚠ ' + e.message, 'err'));
});
$('url-input').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('btn-url').click(); });
$('btn-apply').addEventListener('click', () => applyCalibration({ keepNudges: false, refit: true }));
$('calib').addEventListener('keydown', (e) => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') applyCalibration({ refit: true }); });

const TEMPLATE = {
  world_up: 'z',
  ground_height: 0,
  cameras: [
    {
      name: 'front', image: 'front.jpg', width: 1920, height: 1080,
      intrinsics: { model: 'pinhole', fx: 1000, fy: 1000, cx: 960, cy: 540, distortion: [-0.1, 0.02, 0, 0, 0] },
      extrinsics: { type: 'camera_to_world', camera_frame: 'ros', translation: [2.0, 0, 1.5], rpy_deg: [0, 10, 0] },
    },
    {
      name: 'left', image: 'left.jpg', width: 1280, height: 800,
      intrinsics: { model: 'fisheye', K: [[330, 0, 640], [0, 330, 400], [0, 0, 1]], distortion: [0.05, -0.01, 0, 0] },
      extrinsics: {
        type: 'camera_to_world', camera_frame: 'opencv',
        matrix: [[-1, 0, 0, 1.0], [0, -0.7071, 0.7071, 1.0], [0, -0.7071, -0.7071, 1.1], [0, 0, 0, 1]],
      },
    },
  ],
};
$('btn-template').addEventListener('click', () => {
  if ($('calib').value.trim() && !confirm('Replace the current calibration text with a template?')) return;
  $('calib').value = JSON.stringify(TEMPLATE, null, 2);
});

function download(name, obj) {
  const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function currentCalibration() {
  if (!state.calibRootText) return null;
  const root = correctedCalibration(state.calibRootText, state.cams.map((c) => c.cam));
  // frames whose rig "Change rig positions" moved: their pose as position + quaternion
  const raw = rawFrameList(root), origin = state.frames.origin;
  if (origin) state.frames.forEach((f, k) => {
    const rf = raw[k];
    if (!f.moved || !rf) return;
    for (const key of ['odometry', 'T_world_rig', 'T_world_vehicle', 'vehicle_pose', 'rig_pose']) delete rf[key];
    rf.pose = rigPoseOut(f, origin);
    const cp = rf.camera_poses ?? rf.poses;
    if (cp) for (const n of Object.keys(cp)) if (f.cams?.[n]) cp[n] = rigPoseOut(f.cams[n], origin);
  });
  return root;
}
function downloadCalibration() {
  track('download_calibration');
  const calib = currentCalibration();
  if (!calib) return status('Nothing to download: load a calibration first', 'err');
  const adjusted = state.cams.some((c) => isNudged(c.cam));
  download(adjusted ? 'calibration_adjusted.json' : 'calibration.json', calib);
}
function bakeAdjustments() {
  const calib = currentCalibration();
  if (!calib) return;
  $('calib').value = JSON.stringify(calib, null, 2);
  applyCalibration({ keepNudges: false, refit: false });
  status('Adjustments written into the calibration JSON', 'ok');
}
function resetAll() {
  for (const c of state.cams) {
    if (c.locked) continue;
    for (const k in c.cam.nudge) c.cam.nudge[k] = 0;
    for (const k in c.cam.intrNudge) c.cam.intrNudge[k] = 0;
    applyNudge(c.cam);
  }
  onCameraMoved(); renderCamList();
}
$('btn-export').addEventListener('click', downloadCalibration);
$('btn-dl-calib2').addEventListener('click', downloadCalibration);
$('btn-bake').addEventListener('click', bakeAdjustments);
$('btn-reset-all').addEventListener('click', resetAll);
$('btn-save-lines').addEventListener('click', () => download('ground_lines.json', { lines: state.lines }));
$('btn-undo').addEventListener('click', () => undoLines(false));
$('btn-redo').addEventListener('click', () => undoLines(true));
$('btn-newlabel').addEventListener('click', () => { suggestLabel(); state.selectedLabel = state.autoLabel; state.selectedLine = null; updateResults(); drawImage(); requestRender(); });
$('btn-clearcam').addEventListener('click', () => {
  const c = activeEntry();
  if (!c) return;
  const n = state.lines.filter(isActiveSlot).length;
  if (n && confirm(`Delete ${n} line(s) in ${multiFrame() ? `${c.cam.name}, frame ${state.frames[state.frame].name}` : c.cam.name}?`)) { state.lines = state.lines.filter((l) => !isActiveSlot(l)); onLinesChanged(true); }
});
$('btn-help').addEventListener('click', () => $('help').showModal());
// clicking the dark backdrop around a dialog closes it (only a real click: press and release
// outside the box, so selecting text inside it and letting go outside does not)
for (const dlg of document.querySelectorAll('dialog')) {
  const outside = (e) => { const r = dlg.getBoundingClientRect(); return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom; };
  let downOutside = false;
  dlg.addEventListener('pointerdown', (e) => { downOutside = e.target === dlg && outside(e); });
  dlg.addEventListener('click', (e) => { if (downOutside && e.target === dlg && outside(e)) dlg.close(); downOutside = false; });
}

// ---------------------------------------------------------------- share & download dialog
const FORMAT_EXT = { 'image/webp': 'webp', 'image/jpeg': 'jpg', 'image/png': 'png' };
const compressCache = new Map();

async function imageForKey(imageKey, opts) {
  const im = state.images.get(imageKey);
  const key = [imageKey, opts.maxWidth, opts.format, opts.quality, opts.gray].join('|');
  if (compressCache.get(key)?.source !== im.source) compressCache.set(key, { source: im.source, result: await compressImage(im.source, opts) });
  return { im, r: compressCache.get(key).result };
}
// the frames of a sequence as written in the calibration JSON ("frames" or "sequence", list or object)
function rawFrameList(root) {
  const fr = root && typeof root === 'object' ? root.frames ?? root.sequence : null;
  if (!fr || typeof fr !== 'object') return [];
  return Array.isArray(fr) ? fr : Object.values(fr);
}

// Build a bundle: corrected calibration + (re-encoded) images + lines + view settings.
async function buildBundle(opts) {
  const calibration = currentCalibration();
  if (!calibration) throw new Error('load a calibration first');
  const list = calibCameraList(calibration);
  const images = {};
  const report = [];
  const scale = {};
  if (opts.images) {
    // every frame of a sequence: <frame>_<camera>.<ext>, listed in the frame's "images"
    const rawFrames = multiFrame() ? rawFrameList(calibration) : [];
    for (const [k, f] of state.frames.entries()) {
      if (k > 0 && !rawFrames[k]) break;
      for (const [i, c] of state.cams.entries()) {
        const imageKey = c.frameKeys?.[k];
        if (!imageKey || !list[i]) continue;
        let blob, width, height, s = [1, 1];
        const im = state.images.get(imageKey);
        if (opts.original && im.blob) { blob = im.blob; width = im.width; height = im.height; }
        else {
          const { r } = await imageForKey(imageKey, opts.original ? { maxWidth: 0, format: 'image/png', quality: 1, gray: false } : opts);
          ({ blob, width, height } = r); s = [r.scale, r.scaleY ?? r.scale];
        }
        const ext = FORMAT_EXT[blob.type] || (IMAGE_RE.exec(imageKey)?.[1] ?? 'img');
        const name = rawFrames.length ? `${f.name.replace(/[^\w.-]+/g, '_')}_${c.cam.name}.${ext}` : `${c.cam.name}.${ext}`;
        images[name] = await blobToDataURL(blob);
        if (rawFrames[k]) {
          const rf = rawFrames[k];
          rf.images = Array.isArray(rf.images) || !rf.images ? {} : rf.images;
          rf.images[c.cam.name] = name;
        }
        report.push({ name, width, height, bytes: blob.size, type: blob.type });
        if (scale[c.cam.name]) continue; // the camera itself: its first image
        const raw = list[i];
        delete raw.image_file; delete raw.file;
        raw.image = name;
        // intrinsics are given for the original image: record its size so the smaller copy is rescaled
        if (c.cam.calibWidth == null) { raw.width = im.width; raw.height = im.height; }
        scale[c.cam.name] = s;
      }
    }
  }
  const bundle = { projekt: 1, calibration };
  if (opts.images) bundle.images = images;
  if (opts.lines && state.lines.length) {
    bundle.lines = state.lines.map((l) => {
      const s = scale[l.camera] ?? [1, 1];
      return { ...l, a: l.a.map((v, k) => Math.round(v * s[k] * 100) / 100), b: l.b.map((v, k) => Math.round(v * s[k] * 100) / 100) };
    });
  }
  if (opts.settings) bundle.settings = shareableSettings();
  return { bundle, report };
}

function shareOpts() {
  return {
    images: $('sh-images').checked, lines: $('sh-lines').checked, settings: $('sh-settings').checked,
    maxWidth: +$('sh-width').value, format: $('sh-format').value, quality: +$('sh-quality').value, gray: $('sh-gray').checked,
  };
}
const baseLink = () => location.origin + location.pathname;
const kb = (n) => (n / 1024).toFixed(n < 10240 ? 1 : 0) + ' KB';

function verdict(len) {
  if (len <= 2000) return ['ok', 'Tiny: works everywhere, including old tools and most QR codes (≈ 2.9 KB max).'];
  if (len <= 40000) return ['ok', 'Fine in every browser and short enough to paste into chat apps (Slack allows 40,000 characters per message).'];
  if (len <= 1000000) return ['warn', 'Opens in Chrome, Edge, Firefox and Safari, but too long for most chat messages and e-mail clients. Share it as a file or via a link shortener that accepts long URLs, or host the data and use a ?config= link.'];
  if (len <= 2097152) return ['warn', 'Chrome and Edge only (2 MB URL limit). Firefox rejects URLs over 1 MB. Reduce the image width or quality, or use greyscale.'];
  return ['bad', 'Too long: above the 2 MB URL limit of every browser. Reduce the image width/quality, drop images, or host the files and use a ?config= link.'];
}

let shareSeq = 0;
async function updateShare() {
  const seq = ++shareSeq;
  const out = $('sh-result');
  $('sh-quality-val').textContent = (+$('sh-quality').value).toFixed(2);
  if (!state.calibRootText) { out.innerHTML = '<p class="empty">Load a calibration first.</p>'; return; }
  out.innerHTML = '<p class="empty">Compressing…</p>';
  try {
    const { bundle, report } = await buildBundle(shareOpts());
    const encoded = await encodeBundle(bundle);
    if (seq !== shareSeq) return;
    const url = `${baseLink()}#b=${encoded}`;
    const [cls, text] = verdict(url.length);
    const typeNote = report.some((r) => r.type !== $('sh-format').value) && $('sh-images').checked
      ? `<p class="warn">This browser cannot encode ${$('sh-format').value}; it fell back to ${report[0]?.type}. Try JPEG.</p>` : '';
    out.innerHTML = `
      <table><thead><tr><th>Image</th><th>Size</th><th>Bytes</th></tr></thead><tbody>
      ${report.map((r) => `<tr><td>${esc(r.name)}</td><td>${r.width}×${r.height}</td><td>${kb(r.bytes)}</td></tr>`).join('') || '<tr><td colspan="3" class="na">no images</td></tr>'}
      </tbody></table>
      ${typeNote}
      <p class="summary">Link length: <b>${url.length.toLocaleString()}</b> characters (${kb(url.length)})</p>
      <p class="verdict ${cls}">${text}</p>
      <textarea readonly class="link">${esc(url.length > 4000 ? url.slice(0, 4000) + '… (truncated here; use Copy)' : url)}</textarea>
      <div class="row"><button class="primary" id="sh-copy">Copy link</button><button id="sh-open">Open in new tab</button></div>`;
    $('sh-copy').addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(url); $('sh-copy').textContent = 'Copied ✓'; }
      catch { status('Clipboard not available; select the text instead', 'err'); }
    });
    $('sh-open').addEventListener('click', () => window.open(url, '_blank'));
  } catch (e) {
    if (seq === shareSeq) out.innerHTML = `<p class="fail">${esc(e.message)}</p>`;
  }
}
let shareTimer = null;
for (const id of ['sh-images', 'sh-lines', 'sh-settings', 'sh-width', 'sh-format', 'sh-quality', 'sh-gray']) {
  $(id).addEventListener('input', () => { clearTimeout(shareTimer); shareTimer = setTimeout(updateShare, 250); });
}
function updateConfigLink() {
  const u = $('sh-config-url').value.trim();
  const out = $('sh-config-link');
  if (!u) { out.value = ''; return; }
  const p = new URLSearchParams({ config: u });
  const s = state.settings;
  if ($('sh-config-settings').checked) { p.set('blend', s.blend); p.set('range', s.maxRange); p.set('layout', s.layout); }
  out.value = `${baseLink()}?${p}`;
}
$('sh-config-url').addEventListener('input', updateConfigLink);
$('sh-config-settings').addEventListener('change', updateConfigLink);
$('btn-share').addEventListener('click', () => { $('share').showModal(); updateShare(); updateConfigLink(); });
$('sh-dl-calib').addEventListener('click', downloadCalibration);
$('sh-dl-lines').addEventListener('click', () => download('ground_lines.json', { lines: state.lines }));
$('sh-dl-bundle').addEventListener('click', async () => {
  try {
    const { bundle } = await buildBundle({ images: true, lines: true, settings: true, original: true });
    download('projekt_bundle.json', bundle);
  } catch (e) { status('⚠ ' + e.message, 'err'); }
});

// ---------------------------------------------------------------- demo
async function loadDemo({ sequence = false } = {}) {
  $('busy').textContent = 'Rendering demo images…'; $('busy').hidden = false;
  await new Promise((r) => setTimeout(r, 30));
  const { buildDemo } = await import('./demo.js');
  const demo = await buildDemo({ sequence });
  state.frame = 0; state.cmpFrame = -1; state.cmpCalib = false; state.allFrames = false;
  state.images.clear();
  state.assign = {};
  for (const [name, canvas] of Object.entries(demo.images)) state.images.set(name, { name, source: canvas, width: canvas.width, height: canvas.height });
  state.lines = demo.lines;
  resetHistory();
  saveLines();
  $('calib').value = JSON.stringify(demo.calib, null, 2);
  state.settings.blend = 'average'; $('set-blend').value = 'average';
  state.settings.maxRange = 12; $('set-range').value = 12;
  state.activeCam = 2;
  applyCalibration({ refit: true });
  state.settings.camA = 0; state.settings.camB = 2; renderAbSelects(); refreshMaterial();
  selectCam(2);
  $('busy').hidden = true;
}

// ---- demos: synthetic ones (rendered in the browser) and excerpts of open driving datasets
// (examples/datasets/<dir>: calibration.json with frames + images; built by tools/datasets/)
const DEMOS = [
  { id: 'synthetic', group: 'Synthetic', title: 'Surround view', sub: '5 cameras, the left one 1.5° / 1° off', synth: {} },
  { id: 'seq', group: 'Synthetic', title: 'Sequence', sub: 'the same car driving: 6 frames with odometry', synth: { sequence: true } },
  { id: 'nuscenes', group: 'Open datasets', title: 'nuScenes · Boston', sub: '6 cameras, 10 frames · crosswalk, centre line', dir: 'nuscenes-boston',
    settings: { maxRange: 20 }, source: 'nuScenes v1.0-mini (Motional), scene-0103', url: 'https://www.nuscenes.org', license: 'CC BY-NC-SA 4.0' },
  { id: 'argoverse2', group: 'Open datasets', title: 'Argoverse 2 · crosswalk', sub: '7 ring cameras, 10 frames · drives over a crosswalk', dir: 'argoverse2-crosswalk',
    settings: { maxRange: 20 }, source: 'Argoverse 2 Sensor Dataset (Argo AI), val log 1f434d15', url: 'https://www.argoverse.org', license: 'CC BY-NC-SA 4.0' },
  { id: 'kitti', group: 'Open datasets', title: 'KITTI · stereo', sub: '2 colour cameras, 10 frames · lane dashes, tram tracks', dir: 'kitti-tram',
    settings: { maxRange: 30 }, source: 'KITTI raw data (KIT / TTIC), 2011_09_26_drive_0001', url: 'https://www.cvlibs.net/datasets/kitti/raw_data.php', license: 'CC BY-NC-SA 3.0' },
  { id: 'kitti360', group: 'Open datasets', title: 'KITTI-360 · stereo + fisheyes', sub: '2 front cameras, 2 side fisheyes (180°), 10 frames · lane dashes', dir: 'kitti360-lanes',
    settings: { maxRange: 20 }, source: 'KITTI-360 (Tübingen / KIT), 2013_05_28_drive_0003', url: 'https://www.cvlibs.net/datasets/kitti-360/', license: 'CC BY-NC-SA 3.0' },
  { id: 'pandaset', group: 'Open datasets', title: 'PandaSet · San Francisco', sub: '6 cameras, 10 frames · crosswalk, lane lines', dir: 'pandaset-sf',
    settings: { maxRange: 20 }, source: 'PandaSet (Hesai / Scale AI), sequence 011', url: 'https://pandaset.org', license: 'CC BY 4.0' },
  { id: 'tokyo', group: 'Open datasets', title: 'Tokyo · Takanawadai', sub: '5 cameras of a 360° head, 10 frames · crosswalks', dir: 'tokyo-takanawadai',
    settings: { maxRange: 20 }, source: 'Hard Intersection Multimodal Samples (Dynamic Map Platform), 26047_Record004', url: 'https://huggingface.co/datasets/dynamic-maps/hard-intersection-multimodal-sample', license: 'CC BY 4.0' },
  { id: 'parking', group: 'Open datasets', title: 'ParkRecon3D · car park', sub: '4 surround-view fisheyes, 1 frame · parking bays', dir: 'parkrecon-garage',
    settings: { maxRange: 8 }, source: 'ParkRecon3D (ParkGaussian, CVPR 2026), data1', url: 'https://huggingface.co/datasets/pipa83165/ParkRecon3D', license: 'Apache-2.0' },
];
function renderDemoMenu() {
  const el = $('demo-list');
  let html = '', group = '';
  for (const d of DEMOS) {
    if (d.group !== group) { group = d.group; html += `<div class="mh">${esc(group)}</div>`; }
    html += `<button data-demo="${d.id}"><b>${esc(d.title)}</b><small>${esc(d.sub)}${d.license ? ` · ${esc(d.license)}` : ''}</small></button>`;
  }
  el.innerHTML = html;
}
renderDemoMenu();
function renderDemoCards() {
  $('demo-cards').innerHTML = DEMOS.map((d) => `<button class="demo-card" data-demo="${d.id}">`
    + `<img src="img/demos/${d.id}.jpg" alt="" loading="lazy">`
    + `<span class="dc-body"><b>${esc(d.title)}</b><small>${esc(d.sub)}</small>`
    + `<span class="dc-tag ${d.dir ? 'real' : 'synth'}">${d.dir ? `open dataset · ${esc(d.license)}` : 'synthetic · rendered in your browser'}</span></span></button>`).join('');
}
renderDemoCards();
function toggleDemoMenu(open = $('demo-list').hidden) {
  $('demo-list').hidden = !open;
  $('btn-demo').setAttribute('aria-expanded', String(open));
}
$('btn-demo').addEventListener('click', (e) => { e.stopPropagation(); toggleDemoMenu(); });
$('demo-list').addEventListener('click', (e) => {
  const b = e.target.closest('[data-demo]');
  if (!b) return;
  toggleDemoMenu(false);
  openDemoAndLook(b.dataset.demo);
});
document.addEventListener('click', (e) => { if (!e.target.closest('#demo-menu')) toggleDemoMenu(false); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !$('demo-list').hidden) toggleDemoMenu(false); });

// load a demo and put it in the address bar (?demo=<id>), so the link opens it again
async function openDemo(id) {
  const params = new URLSearchParams(location.search);
  for (const k of ['config', 'lines', 'image']) params.delete(k);
  params.set('demo', id);
  history.replaceState(null, '', `${location.pathname}?${params}`);
  await loadDemoById(id);
}
async function loadDemoById(id) {
  track('open_demo', { demo: String(id).slice(0, 20) });
  const d = DEMOS.find((x) => x.id === id) || (/^seq/.test(id) ? DEMOS[1] : DEMOS[0]);
  const note = $('demo-note');
  note.hidden = !d.dir;
  if (!d.dir) { status(''); return loadDemo(d.synth); }
  note.innerHTML = `<b>${esc(d.title)}</b>: ${esc(d.source)}. <a href="${d.url}" target="_blank" rel="noopener">Source</a>, license <b>${esc(d.license)}</b> (${/NC/.test(d.license) ? 'non-commercial' : 'attribution required'}); `
    + `<a href="examples/datasets/${d.dir}/README.md" target="_blank" rel="noopener">about this excerpt</a>. Calibration as published: try <i>Auto-align</i> or nudge a camera to see what a calibration error looks like.`;
  $('busy').textContent = `Loading ${d.title}…`; $('busy').hidden = false;
  try {
    state.images.clear(); state.assign = {}; state.lines = []; state.road = []; roadHist.length = 0; state.roadDraft = null; state.frame = 0; state.cmpFrame = -1; state.cmpCalib = false; state.allFrames = false;
    state.activeCam = 0; state.pendingLocked = null;
    await loadFromUrl(`examples/datasets/${d.dir}/calibration.json`);
    applySettings({ blend: 'average', ...d.settings });
    resetHistory(); saveLines();
    fitViews(); fitImageView();
    status(`Loaded ${d.title} (${d.license})`, 'ok');
  } catch (e) { status('⚠ ' + e.message, 'err'); } finally { $('busy').hidden = true; }
}

// ---------------------------------------------------------------- Data tab (home page)
async function openDemoAndLook(id) {
  await openDemo(id);
  if (state.tab === 'data') setTab('preview');
}
function renderHomeLoaded() {
  const el = $('home-loaded'), n = state.cams.length;
  el.hidden = !n;
  if (!n) return;
  const imgs = state.cams.filter((c) => c.imageKey).length;
  el.innerHTML = `<span>✓ In use: <b>${n}</b> camera${n > 1 ? 's' : ''}${multiFrame() ? `, <b>${state.frames.length}</b> frames` : ''}`
    + ` · ${imgs === n ? 'all with an image' : `${imgs} of ${n} with an image`}</span><button class="primary" data-go="preview">Open Preview →</button>`;
}
$('home').addEventListener('click', (e) => {
  const go = e.target.closest('[data-go]'), demo = e.target.closest('[data-demo]');
  if (go) { e.preventDefault(); if (go.dataset.go === 'data') $('load-sec').scrollIntoView({ behavior: 'smooth' }); else setTab(go.dataset.go); }
  else if (demo) { e.preventDefault(); openDemoAndLook(demo.dataset.demo); }
});
$('home-load').addEventListener('click', () => $('load-sec').scrollIntoView({ behavior: 'smooth' }));
$('home-help').addEventListener('click', (e) => { e.preventDefault(); $('help').showModal(); });
const MCAP_SAMPLE = 'examples/datasets/nuscenes-boston/nuscenes-boston.mcap';
$('mcap-sample').addEventListener('click', async (e) => {
  e.preventDefault();
  try { status('Fetching the sample recording…'); openMcapPanel(await fetchBlob(MCAP_SAMPLE), 'nuscenes-boston.mcap'); } catch (err) { status('⚠ ' + err.message, 'err'); }
});

// ---- MCAP recordings: pick camera topics, calibration topics, tf frames and moments
let mcap = null; // { mod, R, ins, name, size, o: options }
async function openMcapPanel(blob, name) {
  track('load_data', { source: 'mcap' });
  if (state.tab !== 'data') setTab('data');
  const el = $('mcap-panel');
  el.hidden = false;
  el.innerHTML = `<p class="mc-busy">Reading the index of <b>${esc(name)}</b>…</p>`;
  requestAnimationFrame(() => el.scrollIntoView({ behavior: 'smooth', block: 'start' }));
  try {
    const mod = await import('./mcap.js');
    const R = await mod.openMcap(blob);
    const ins = await mod.inspectMcap(R);
    const used = ins.cams.filter((c) => c.use);
    const [a, b] = mod.cameraSpan(R, used.length ? used : ins.cams);
    const counts = used.map((c) => c.count).filter((x) => x != null);
    const maxN = counts.length ? Math.min(...counts) : 50;
    mcap = {
      mod, R, ins, name, size: blob.size, t0: a, dur: Math.max(0, (b - a) / 1e9),
      o: { rig: ins.rig, world: ins.world, ground: ins.ground ?? 0, groundFrom: ins.ground != null, axes: 'opencv', count: ins.world ? Math.min(6, maxN) : 1, from: 0, to: Math.max(0, (b - a) / 1e9) },
    };
    status(`${name}: pick the topics, then Load`, 'ok');
    renderMcapPanel();
  } catch (e) {
    el.innerHTML = `<p class="msg err">✗ ${esc(name)}: ${esc(e.message)}</p>`;
    status('⚠ ' + e.message, 'err');
  }
}
const fmtBytes = (n) => (n > 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.round(n / 1e3)} kB`);
function mcapCamStatus(c) {
  const { ins, o } = mcap;
  if (!c.use) return '';
  if (c.info == null) return '<span class="bad">no camera_info topic</span>';
  if (!c.frameId) return '<span class="bad">no frame_id</span>';
  if (!o.rig || !ins.tf.connected(o.rig, c.frameId)) return `<span class="bad">${esc(c.frameId)} is not linked to ${esc(o.rig || 'a rig frame')} in /tf</span>`;
  const fmt = ins.first.get(c.id)?.format;
  return `<span class="ok">✓ ${esc(c.frameId)}</span>${mcap.mod.isVideoFormat(fmt) ? ` <span class="hint">· ${esc(mcap.mod.videoFormat(fmt))} video</span>` : ''}`;
}
function renderMcapPanel() {
  const { ins, R, o, name, size, dur } = mcap, el = $('mcap-panel');
  const opt = (v, label, sel) => `<option value="${esc(v)}"${sel ? ' selected' : ''}>${esc(label)}</option>`;
  const infoOpts = (c) => opt('', '— none —', c.info == null) + ins.infos.map((i) => opt(i.id, i.topic, i.id === c.info)).join('');
  const rows = ins.cams.map((c, k) => `<tr data-k="${k}" class="${c.use ? '' : 'off'}">
      <td><input type="checkbox" class="mc-use" ${c.use ? 'checked' : ''} aria-label="Use ${esc(c.topic)}"></td>
      <td><code>${esc(c.topic)}</code><small>${esc(c.schema)}${c.count != null ? ` · ${c.count} msgs` : ''}</small></td>
      <td><input class="mc-name" value="${esc(c.name)}" size="10" aria-label="Camera name"></td>
      <td><select class="mc-info">${infoOpts(c)}</select></td>
      <td class="mc-st">${mcapCamStatus(c)}</td></tr>`).join('');
  const frameOpts = (cur, none) => (none ? opt('', none, !cur) : '') + ins.frames.map((f) => opt(f, f, f === cur)).join('');
  const usable = ins.cams.filter((c) => c.use && c.info != null && c.frameId && o.rig && ins.tf.connected(o.rig, c.frameId));
  const n = Math.max(1, Math.round(o.count) || 1);
  el.innerHTML = `
    <div class="mc-head"><div><h3>${esc(name)}</h3><span class="hint">${fmtBytes(size)} · ${dur.toFixed(1)} s · ${R.channels.size} topics · ${R.indexed ? 'indexed: only the needed parts are read' : 'no index: read from start to end'}</span></div>
      <button class="x" id="mc-close" title="Close">✕</button></div>
    ${ins.errors.length ? `<p class="msg err">${ins.errors.map(esc).join('<br>')}</p>` : ''}
    ${!ins.cams.length ? '<p class="msg err">No image topics (sensor_msgs/Image, CompressedImage, foxglove RawImage / CompressedImage) in this recording.</p>' : `
    <h4>1 · Cameras <span class="hint">image topic → camera; intrinsics from its calibration topic</span></h4>
    <div class="mc-scroll"><table class="mc-cams"><thead><tr><th></th><th>Image topic</th><th>Name</th><th>Calibration topic</th><th>Mounted at (tf frame)</th></tr></thead><tbody>${rows}</tbody></table></div>
    <div class="mc-grid">
      <div>
        <h4>2 · Poses <span class="hint">from /tf and /tf_static</span></h4>
        ${ins.frames.length ? `
        <label title="The frame the cameras are mounted on, e.g. base_link. Camera extrinsics are relative to it.">Vehicle (rig) frame <select id="mc-rig">${frameOpts(o.rig)}</select></label>
        <label title="The odometry frame the vehicle moves in (map, odom). Without one, every frame gets the same vehicle pose.">Odometry frame <select id="mc-world">${frameOpts(o.world, 'none: the vehicle stands still')}</select></label>
        <label title="Height of the road surface in the rig frame: base_footprint is on the ground by convention; base_link is often at the rear axle.">Ground height in the rig frame (m) <input id="mc-ground" type="number" step="0.01" value="${+o.ground.toFixed(3)}"></label>
        <p class="hint">${o.groundFrom ? 'From the base_footprint frame (on the ground by convention).' : 'No base_footprint frame: enter the height of the road in the rig frame (negative if the rig frame is above the road).'}</p>
        <label title="How the image frame_id's axes point. REP 103 optical frames (…_optical) look along +z.">Camera frame axes <select id="mc-axes">${opt('opencv', 'optical: z forward (REP 103)', o.axes === 'opencv')}${opt('ros', 'body: x forward, z up', o.axes === 'ros')}</select></label>`
        : '<p class="msg err">No /tf or /tf_static in this recording: the camera mounts are unknown. Export the images and load them with a calibration JSON instead.</p>'}
      </div>
      <div>
        <h4>3 · Moments <span class="hint">spread evenly; each camera's nearest image</span></h4>
        <label>Frames <input id="mc-count" type="number" min="1" max="50" step="1" value="${n}"></label>
        <label>From (s) <input id="mc-from" type="number" min="0" step="0.1" value="${+o.from.toFixed(2)}"></label>
        <label>To (s) <input id="mc-to" type="number" min="0" step="0.1" value="${+o.to.toFixed(2)}"></label>
        <p class="hint">Camera images cover 0 – ${dur.toFixed(1)} s.${o.world ? ' Each frame gets the vehicle pose at its images\' timestamps.' : ' Pick an odometry frame to load several moments of a drive.'}</p>
      </div>
    </div>
    <div class="row mc-actions"><button id="mc-load" class="primary" ${usable.length ? '' : 'disabled'}>Load ${usable.length} camera${usable.length === 1 ? '' : 's'} × ${n} frame${n === 1 ? '' : 's'}</button><span id="mc-msg" class="hint"></span></div>`}
    <details class="mc-all"><summary>All topics (${ins.chans.length})</summary><table>${ins.chans.map((c) => `<tr><td><code>${esc(c.topic)}</code></td><td>${esc(c.schema)}</td><td>${esc(c.encoding)}</td><td>${c.count ?? ''}</td><td>${c.kind ? esc({ image: 'camera', info: 'calibration', tf: 'transforms' }[c.kind]) : ''}</td></tr>`).join('')}</table></details>`;
  const q = (id) => el.querySelector('#' + id);
  q('mc-close').onclick = () => { el.hidden = true; mcap = null; };
  el.querySelectorAll('tr[data-k]').forEach((tr) => {
    const c = ins.cams[+tr.dataset.k];
    tr.querySelector('.mc-use').onchange = (e) => { c.use = e.target.checked; renderMcapPanel(); };
    tr.querySelector('.mc-name').onchange = (e) => { c.name = e.target.value.trim().replace(/[^\w.-]+/g, '_') || c.name; e.target.value = c.name; };
    tr.querySelector('.mc-info').onchange = (e) => { c.info = e.target.value === '' ? null : +e.target.value; renderMcapPanel(); };
  });
  if (q('mc-rig')) q('mc-rig').onchange = (e) => {
    o.rig = e.target.value; o.world = mcap.mod.pickWorld(ins.tf, o.rig);
    const g = mcap.mod.groundGuess(ins.tf, o.rig); o.groundFrom = g != null; if (g != null) o.ground = g;
    renderMcapPanel();
  };
  if (q('mc-world')) q('mc-world').onchange = (e) => { o.world = e.target.value; if (!o.world) o.count = 1; renderMcapPanel(); };
  if (q('mc-ground')) q('mc-ground').onchange = (e) => { o.ground = +e.target.value || 0; o.groundFrom = false; };
  if (q('mc-axes')) q('mc-axes').onchange = (e) => { o.axes = e.target.value; };
  for (const k of ['count', 'from', 'to']) if (q('mc-' + k)) q('mc-' + k).onchange = (e) => { o[k] = Math.max(0, +e.target.value || 0); if (k === 'count') o.count = Math.min(50, Math.max(1, Math.round(o.count))); renderMcapPanel(); };
  if (q('mc-load')) q('mc-load').onclick = loadMcapSelection;
}
async function rgbaToJpeg({ width, height, rgba }) {
  const cv = document.createElement('canvas');
  cv.width = width; cv.height = height;
  cv.getContext('2d').putImageData(new ImageData(rgba, width, height), 0, 0);
  return new Promise((res) => cv.toBlob(res, 'image/jpeg', 0.92));
}
// a CompressedVideo frame: decode the run from its keyframe (WebCodecs), keep the last picture
async function videoToJpeg({ format, frames }, codec) {
  if (typeof VideoDecoder === 'undefined') throw new Error('this browser cannot decode video (no WebCodecs): use a recent Chrome, Edge or Safari');
  if (!(await VideoDecoder.isConfigSupported({ codec })).supported) {
    throw new Error(`this browser cannot decode ${format} video (${codec})${format === 'h265' ? ': H.265 needs a browser with hardware HEVC decoding (Chrome or Edge on macOS / Windows, Safari)' : ''}`);
  }
  let last = null, err = null;
  const dec = new VideoDecoder({ output: (f) => { last?.close(); last = f; }, error: (e) => { err = e; } });
  dec.configure({ codec, optimizeForLatency: true });
  frames.forEach((data, i) => dec.decode(new EncodedVideoChunk({ type: i ? 'delta' : 'key', timestamp: i * 33333, data })));
  try { await dec.flush(); } catch (e) { err ||= e; }
  if (dec.state !== 'closed') dec.close();
  if (!last) throw new Error(`could not decode the ${format} video${err ? ': ' + err.message : ''}`);
  const cv = document.createElement('canvas');
  cv.width = last.displayWidth; cv.height = last.displayHeight;
  cv.getContext('2d').drawImage(last, 0, 0);
  last.close();
  return new Promise((res) => cv.toBlob(res, 'image/jpeg', 0.92));
}
async function loadMcapSelection() {
  const { mod, R, ins, o, name, t0 } = mcap, msg = $('mc-msg'), btn = $('mc-load');
  const cams = ins.cams.filter((c) => c.use && c.info != null && c.frameId && ins.tf.connected(o.rig, c.frameId));
  const names = new Set(cams.map((c) => c.name));
  if (names.size < cams.length) { msg.textContent = 'Two cameras have the same name: rename one.'; return; }
  btn.disabled = true;
  try {
    const from = t0 + Math.min(o.from, o.to) * 1e9, to = t0 + Math.max(o.from, o.to) * 1e9;
    const out = await mod.extractRig(R, ins, { cams, rig: o.rig, world: o.world, ground: o.ground, axes: o.axes, count: o.count, from, to, fileName: name },
      (p) => { msg.textContent = `Reading the recording… ${Math.round(p * 100)} %`; });
    msg.textContent = 'Decoding images…';
    const items = [{ name: 'calibration.json', blob: new Blob([JSON.stringify(out.calibration, null, 2)], { type: 'application/json' }) }];
    for (const [i, f] of out.files.entries()) {
      const v = f.image.video;
      if (v) msg.textContent = `Decoding video… ${i + 1} / ${out.files.length}`;
      items.push({ name: f.name, blob: f.image.mime ? new Blob([f.image.bytes], { type: f.image.mime })
        : v ? await videoToJpeg(v, mod.videoCodec(v.format, v.frames[0])) : await rgbaToJpeg(f.image) });
    }
    state.images.clear(); state.assign = {}; state.lines = []; state.road = []; roadHist.length = 0; state.roadDraft = null; state.frame = 0; state.cmpFrame = -1; state.cmpCalib = false; state.allFrames = false;
    state.activeCam = 0; state.pendingLocked = null;
    $('demo-note').hidden = true;
    await loadItems(items, { source: 'mcap_topics' });
    resetHistory(); saveLines();
    fitViews(); fitImageView();
    const nf = out.calibration.frames?.length || 1;
    status(`Loaded ${out.calibration.cameras.length} cameras × ${nf} frame(s) from ${name}` + (out.warnings.length ? ' · ⚠ ' + out.warnings.join(' · ') : ''), out.warnings.length ? 'warn' : 'ok');
    msg.textContent = `Loaded ${out.calibration.cameras.length} cameras × ${nf} frame(s).` + (out.warnings.length ? ' ⚠ ' + out.warnings.join(' · ') : '');
    if (state.cams.length) setTab('preview');
  } catch (e) {
    msg.innerHTML = `<span class="bad">✗ ${esc(e.message)}</span>`;
    status('⚠ ' + e.message, 'err');
  } finally { btn.disabled = false; }
}

// ---------------------------------------------------------------- startup
function urlSettings(params) {
  const s = {};
  const map = { blend: 'blend', range: 'maxRange', layout: 'layout', up: 'up', ground: 'groundZ', grid: 'gridStep', a: 'camA', b: 'camB' };
  for (const [p, k] of Object.entries(map)) if (params.has(p)) s[k] = ['maxRange', 'groundZ', 'gridStep'].includes(k) ? +params.get(p) : params.get(p);
  if (params.has('lock')) s.locked = params.get('lock').split(',').filter(Boolean);
  return s;
}

async function loadFromLocation() {
  const params = new URLSearchParams(location.search);
  const hash = new URLSearchParams(location.hash.slice(1));
  const embedded = hash.get('b');
  try {
    if (embedded) {
      $('busy').textContent = 'Unpacking embedded data…'; $('busy').hidden = false;
      track('load_data', { source: 'link' });
      const obj = await decodeBundle(embedded);
      state.images.clear(); state.assign = {}; state.lines = []; state.road = []; roadHist.length = 0; state.roadDraft = null;
      const errors = await loadObject(obj);
      status(errors.length ? '⚠ ' + errors.join(' · ') : 'Loaded data embedded in the link', errors.length ? 'err' : 'ok');
    } else if (params.get('config')) {
      state.lines = [];
      await loadFromUrl(params.get('config'), { images: params.getAll('image'), lines: params.get('lines') });
    } else if (params.has('demo')) {
      await loadDemoById(params.get('demo'));
    } else return false;
  } catch (e) {
    status('⚠ Could not load from the link: ' + e.message, 'err');
  } finally { $('busy').hidden = true; }
  applySettings(urlSettings(params));
  renderAbSelects(); refreshMaterial();
  resetHistory();
  return true;
}
window.addEventListener('hashchange', () => { if (new URLSearchParams(location.hash.slice(1)).get('b')) loadFromLocation(); });

(async function init() {
  setTool(state.tool);
  layoutPanes();
  updateAll({ refit: true });
  if (await loadFromLocation()) { requestRender(); return; }
  let saved = null, savedLines = null;
  try { saved = localStorage.getItem('projekt.calib'); savedLines = JSON.parse(localStorage.getItem('projekt.lines') || 'null'); } catch {}
  if (Array.isArray(savedLines)) state.lines = savedLines;
  resetHistory();
  if (saved) { $('calib').value = saved; applyCalibration({ refit: true }); }
  requestRender();
})();

// debugging handle
window.projekt = {
  state, render: requestRender, buildBundle, encodeBundle, decodeBundle,
  viewCam, rawToView, setTool, groundKind: () => groundMat.userData.kind, groundSeg: (l) => groundSeg(l), heights: () => heights,
  setNudge: (i, n) => { Object.assign(state.cams[i].cam.nudge, n); applyNudge(state.cams[i].cam); onCameraMoved(); renderCamList(); },
  setDet: (o) => { Object.assign(state.settings.det, o); segCache.clear(); saveDet(); drawImage(); }, // (segment options only)
  detectedSegments: (i, k) => detectedSegments(state.cams[i], k),
  directFor,
  centre: (l) => { const c = camByName(l.camera), k = frameIdx(l); return c && k >= 0 ? camAt(c, k).C : null; },
  // test helpers
  linesChanged: () => onLinesChanged(true),
  groundToScreen2d: (pts) => {
    const r = paneRects()['2d'], vr = viewport.getBoundingClientRect();
    return pts.map((P) => { const q = projPt(P, cam2d, r); return [vr.left + q[0], vr.top + q[1]]; });
  },
  ground: (cam, px) => pixelToGround(cam, px[0], px[1], state.settings.groundZ),
  groundToImageScreen: (P) => {
    const c = activeEntry(), v = viewCam(c), q = worldToPixel(v, P), s = toScr(q), r = imgCanvas.getBoundingClientRect();
    return [r.left + s[0], r.top + s[1]];
  },
  hitAt: (cx, cy) => { const r = imgCanvas.getBoundingClientRect(), h = hitTest(cx - r.left, cy - r.top); return h && { kind: h.kind, label: h.line.label, end: h.end, d: h.d }; },
  rawToScreen: (px) => { const c = activeEntry(), s = toScr(rawToView(c, viewCam(c), px)), r = imgCanvas.getBoundingClientRect(); return [r.left + s[0], r.top + s[1]]; },
  lineScreenMid: (l) => {
    const c = activeEntry(), lv = lineInView(c, viewCam(c), l), s = toScr(lv.pts[Math.floor(lv.pts.length / 2)]), r = imgCanvas.getBoundingClientRect();
    return [r.left + s[0], r.top + s[1]];
  },
  rectRoundTrip: () => {
    const c = activeEntry(), v = viewCam(c);
    let worst = 0;
    for (const l of state.lines.filter(isActiveSlot)) for (const p of [l.a, l.b]) {
      const q = rawToView(c, v, p), back = q && viewToRaw(c, v, q);
      if (back) worst = Math.max(worst, Math.hypot(back[0] - p[0], back[1] - p[1]));
    }
    return worst;
  },
};
