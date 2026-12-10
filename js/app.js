import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import {
  parseCalibration, fitToImage, applyNudge, isNudged, bodyRPYdeg, correctedCalibration, calibCameraList,
  worldToPixel, pixelToGround, segmentCurve, compareSegments, inImage, unprojectCam, M3,
} from './camera.js';
import { IMAGE_RE, mimeOf, readZip, filesFromDataTransfer, encodeBundle, decodeBundle, compressImage, blobToDataURL } from './io.js';
import { createGroundMaterial, updateGroundMaterial } from './ground.js';

THREE.ColorManagement.enabled = false; // raw colours everywhere: camera pixels go to the screen untouched

const COLORS = ['#ff5b5b', '#4fc3f7', '#7ee07e', '#ffca3a', '#c084fc', '#ff8fd1', '#5eead4', '#fb923c', '#a3e635', '#93c5fd', '#f472b6', '#fde047'];
const MAX_CAMS = 12;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// ---------------------------------------------------------------- state
const state = {
  cams: [], // {cam, color, visible, imageKey, texture, open}
  images: new Map(), // key -> {name, source, width, height}
  assign: {}, // camera name -> image key (manual)
  lines: [], // {camera, label, a:[u,v], b:[u,v]}
  selectedLabel: null,
  selectedLine: null,
  activeCam: 0,
  hover: null,
  calibRootText: '',
  settings: {
    blend: 'average', camA: 0, camB: 1, checker: 1, maxRange: 15, groundZ: 0, up: 'x', gridStep: 1,
    grid: true, imgGrid: false, frustums: true, labels: true, thrAngle: 1, thrDist: 0.05, layout: 'split',
  },
};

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
  const size = renderer.getSize(new THREE.Vector2());
  if (size.x !== W || size.y !== H) renderer.setSize(W, H, false);
  const dpr = renderer.getPixelRatio();
  if (overlay.width !== Math.round(W * dpr) || overlay.height !== Math.round(H * dpr)) {
    overlay.width = Math.round(W * dpr); overlay.height = Math.round(H * dpr);
  }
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
  const cams = state.cams.map((c) => c.cam);
  if (!cams.length) return { cx: 0, cy: 0, ext: 20 };
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const c of cams) { x0 = Math.min(x0, c.C[0]); x1 = Math.max(x1, c.C[0]); y0 = Math.min(y0, c.C[1]); y1 = Math.max(y1, c.C[1]); }
  return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, ext: Math.max(x1 - x0, y1 - y0) + 2 * state.settings.maxRange };
}

function rebuildGround() {
  const { cx, cy, ext } = sceneBounds();
  const g = state.settings.groundZ;
  ground.geometry.dispose();
  ground.geometry = new THREE.PlaneGeometry(ext, ext);
  ground.position.set(cx, cy, g);

  gridObj.clear();
  if (state.settings.grid) {
    const step = Math.max(0.05, state.settings.gridStep);
    const half = ext / 2;
    const minor = [], major = [];
    const n0x = Math.ceil((cx - half) / step), n1x = Math.floor((cx + half) / step);
    const n0y = Math.ceil((cy - half) / step), n1y = Math.floor((cy + half) / step);
    if ((n1x - n0x) + (n1y - n0y) < 4000) {
      for (let i = n0x; i <= n1x; i++) (i % 5 ? minor : major).push(i * step, cy - half, g, i * step, cy + half, g);
      for (let i = n0y; i <= n1y; i++) (i % 5 ? minor : major).push(cx - half, i * step, g, cx + half, i * step, g);
    }
    const mk = (arr, color, opacity) => {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3));
      return new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false }));
    };
    gridObj.add(mk(minor, 0xffffff, 0.12), mk(major, 0xffffff, 0.28));
    const axes = mk([0, 0, g, 2, 0, g], 0xff4444, 1);
    const axesY = mk([0, 0, g, 0, 2, g], 0x44ff44, 1);
    gridObj.add(axes, axesY);
    gridObj.position.z = 0.002;
  }
  requestRender();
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
  requestRender();
}

function refreshMaterial() {
  const n = Math.min(state.cams.length, MAX_CAMS);
  const needed = n === 0 ? 'basic' : `shader${n}`;
  if (groundMat.userData.kind !== needed) {
    groundMat.dispose();
    groundMat = createGroundMaterial(n);
    groundMat.userData.kind = needed;
    ground.material = groundMat;
  }
  updateGroundMaterial(groundMat, state.cams.slice(0, n), state.settings);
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

function groundSeg(line) {
  const c = camByName(line.camera);
  if (!c) return null;
  const g = state.settings.groundZ;
  const A = pixelToGround(c.cam, line.a[0], line.a[1], g);
  const B = pixelToGround(c.cam, line.b[0], line.b[1], g);
  return A && B ? [A, B] : null;
}

function labelsInOrder() {
  const seen = [];
  for (const l of state.lines) if (!seen.includes(l.label)) seen.push(l.label);
  return seen;
}

function computeResults() {
  const s = state.settings;
  const out = [];
  for (const label of labelsInOrder()) {
    const ls = state.lines.filter((l) => l.label === label && camByName(l.camera));
    const segs = ls.map((l) => ({ line: l, seg: groundSeg(l) }));
    const pairs = [];
    for (let i = 0; i < segs.length; i++) for (let j = i + 1; j < segs.length; j++) {
      const A = segs[i], B = segs[j];
      let m = null;
      if (A.seg && B.seg) m = compareSegments(A.seg, B.seg);
      const pass = m ? m.angle <= s.thrAngle && m.maxDist <= s.thrDist : null;
      pairs.push({ a: A.line.camera, b: B.line.camera, m, pass, noGround: !A.seg || !B.seg });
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
    for (const l of state.lines) {
      const c = camByName(l.camera);
      if (!c) continue;
      const seg = groundSeg(l);
      if (!seg) continue;
      const A = [seg[0][0], seg[0][1], g], B = [seg[1][0], seg[1][1], g];
      const s = projSeg(A, B, cam, r);
      if (!s) continue;
      const sel = state.selectedLabel === l.label;
      ctx.strokeStyle = '#000a'; ctx.lineWidth = sel ? 6 : 4.5; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(...s[0]); ctx.lineTo(...s[1]); ctx.stroke();
      ctx.strokeStyle = c.color; ctx.lineWidth = sel ? 3.5 : 2.2;
      ctx.beginPath(); ctx.moveTo(...s[0]); ctx.lineTo(...s[1]); ctx.stroke();
      if (!labelPos[l.label]) labelPos[l.label] = [(s[0][0] + s[1][0]) / 2, (s[0][1] + s[1][1]) / 2];
    }
    if (state.settings.labels) {
      for (const [label, p] of Object.entries(labelPos)) {
        const st = statusOf[label];
        const bg = st === 'fail' ? '#7a1f26e6' : st === 'pass' ? '#1d5a3ae6' : '#263040e6';
        tag(ctx, label, p[0], p[1] - 12, '#fff', bg);
      }
      // camera names
      for (const c of state.cams) {
        const p = projPt(c.cam.C, cam, r);
        if (p) tag(ctx, c.cam.name, p[0], p[1] - 14, c.color, '#0b0d12cc');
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
  const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -state.settings.groundZ);
  const hit = raycaster.ray.intersectPlane(plane, new THREE.Vector3());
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

function matchImages() {
  const keys = [...state.images.keys()];
  const used = new Set();
  const result = {};
  for (const c of state.cams) {
    const name = c.cam.name;
    if (state.assign[name] && state.images.has(state.assign[name])) { result[name] = state.assign[name]; used.add(state.assign[name]); continue; }
    const want = c.cam.image;
    let k = null;
    if (want) k = keys.find((x) => baseName(x) === baseName(want)) || keys.find((x) => stem(x) === stem(want));
    if (!k) k = keys.find((x) => stem(x) === name.toLowerCase());
    if (k && !used.has(k)) { result[name] = k; used.add(k); }
  }
  // fall back on order for the rest
  const free = keys.filter((k) => !used.has(k));
  for (const c of state.cams) if (!result[c.cam.name] && free.length) result[c.cam.name] = free.shift();
  return result;
}

function bindImages() {
  const match = matchImages();
  for (const c of state.cams) {
    const key = match[c.cam.name] || null;
    const im = key ? state.images.get(key) : null;
    if (c.imageKey !== key || c.imageSource !== im?.source || (key && !c.texture)) {
      c.texture?.dispose();
      c.texture = null;
      c.imageKey = key;
      c.imageSource = im?.source;
      if (im) {
        const tex = new THREE.Texture(im.source);
        tex.anisotropy = maxAniso;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.needsUpdate = true;
        c.texture = tex;
      }
    }
    c.imgWarn = im ? fitToImage(c.cam, im.width, im.height) : null;
  }
  renderUnmatched(match);
}

function renderUnmatched(match) {
  const used = new Set(Object.values(match));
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
  const old = Object.fromEntries(state.cams.map((c) => [c.cam.name, c]));
  state.cams = parsed.cameras.map((cam, i) => {
    const prev = old[cam.name];
    if (keepNudges && prev) { cam.nudge = { ...prev.cam.nudge }; cam.intrNudge = { ...prev.cam.intrNudge }; applyNudge(cam); }
    return { cam, color: COLORS[i % COLORS.length], visible: prev ? prev.visible : true, imageKey: null, texture: null, open: prev?.open || false };
  });
  for (const p of Object.values(old)) p.texture?.dispose();
  state.calibRootText = text;
  state.settings.groundZ = parsed.groundHeight;
  $('set-ground').value = parsed.groundHeight;
  state.activeCam = Math.min(state.activeCam, Math.max(0, state.cams.length - 1));
  bindImages();
  for (const c of state.cams) applyNudge(c.cam);
  const warn = [...parsed.warnings];
  if (state.cams.length > MAX_CAMS) warn.push(`only the first ${MAX_CAMS} cameras are projected on the ground`);
  msg.className = 'msg ok';
  msg.innerHTML = `✓ ${state.cams.length} camera(s) loaded` + warn.map((w) => `<span class="warn">⚠ ${esc(w)}</span>`).join('');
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
  if (refit) { fitViews(); fitImageView(); }
  updateResults();
  drawImage();
}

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
    for (const { name } of list) bundled.add(baseName(name));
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

async function loadItems(items) {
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
}

async function loadFromUrl(url, extra = {}) {
  status(`Fetching ${url}…`);
  const abs = new URL(url, location.href).href;
  const blob = await fetchBlob(abs);
  const errors = [];
  if (/\.zip(\?|#|$)/i.test(abs) || blob.type.includes('zip')) {
    await loadItems((await readZip(await blob.arrayBuffer())));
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
  state.lines = lines.filter((l) => l && l.camera != null && l.a && l.b).map((l) => ({ camera: String(l.camera), label: String(l.label ?? 'L1'), a: [+l.a[0], +l.a[1]], b: [+l.b[0], +l.b[1]] }));
  saveLines();
}
function saveLines() { try { localStorage.setItem('projekt.lines', JSON.stringify(state.lines)); } catch {} }

// view settings that can travel in a bundle or in URL parameters
const SETTING_INPUTS = {
  blend: 'set-blend', maxRange: 'set-range', groundZ: 'set-ground', up: 'set-up', gridStep: 'set-gridstep', checker: 'set-checker',
  grid: 'set-grid', imgGrid: 'set-imggrid', frustums: 'set-frustums', labels: 'set-labels', thrAngle: 'set-thr-angle', thrDist: 'set-thr-dist',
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
}
const pendingAB = { a: null, b: null };
function shareableSettings() {
  const s = state.settings;
  return { blend: s.blend, maxRange: s.maxRange, up: s.up, layout: s.layout, thrAngle: s.thrAngle, thrDist: s.thrDist, camA: state.cams[s.camA]?.cam.name, camB: state.cams[s.camB]?.cam.name };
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
    position <b>${cam.C.map((v) => v.toFixed(3)).join(', ')}</b> m<br>
    yaw <b>${y.toFixed(2)}°</b> · pitch <b>${p.toFixed(2)}°</b> · roll <b>${r.toFixed(2)}°</b> <span title="Orientation of an x-forward / y-left / z-up camera body in the z-up world">(body)</span><br>
    f <b>${(b.fx + n.fx).toFixed(1)} / ${(b.fy + n.fy).toFixed(1)}</b> · c <b>${(b.cx + n.cx).toFixed(1)}, ${(b.cy + n.cy).toFixed(1)}</b> px (calibration resolution)
    ${warns.map((w) => `<br><span class="w">⚠ ${esc(w)}</span>`).join('')}`;
}

function sliderRow(grid, label, unit, range, step, get, set) {
  const lab = document.createElement('span'); lab.textContent = label; lab.title = unit;
  const sl = document.createElement('input'); sl.type = 'range'; sl.min = -range; sl.max = range; sl.step = step; sl.value = get();
  const num = document.createElement('input'); num.type = 'number'; num.step = step; num.value = get(); num.title = unit;
  const apply = (v) => { set(+v || 0); sl.value = get(); num.value = +get().toFixed(4); onCameraMoved(); };
  sl.addEventListener('input', () => apply(sl.value));
  num.addEventListener('change', () => apply(num.value));
  sl.addEventListener('dblclick', () => apply(0));
  grid.append(lab, sl, num);
}

function renderCamList() {
  const el = $('cam-list');
  if (!state.cams.length) { el.innerHTML = '<p class="empty">No cameras yet.</p>'; return; }
  el.innerHTML = '';
  state.cams.forEach((c, i) => {
    const cam = c.cam;
    const div = document.createElement('div');
    div.className = 'cam';
    div.innerHTML = `
      <div class="cam-head">
        <input type="checkbox" ${c.visible ? 'checked' : ''} title="Show on the ground">
        <span class="sw" style="background:${c.color}"></span>
        <span class="nm" title="${esc(cam.name)}">${esc(cam.name)}</span>
        <span class="st"></span>
        <button class="tog">${c.open ? '▴' : 'Adjust'}</button>
      </div>`;
    const head = div.querySelector('.cam-head');
    head.querySelector('input').addEventListener('change', (e) => { c.visible = e.target.checked; refreshMaterial(); rebuildFrustums(); });
    head.querySelector('.tog').addEventListener('click', () => { c.open = !c.open; renderCamList(); });
    head.querySelector('.nm').addEventListener('click', () => selectCam(i));
    if (c.open) {
      const body = document.createElement('div');
      body.className = 'cam-body';
      body.innerHTML = `<div class="meta">${camMeta(c)}</div>`;
      if (state.images.size) {
        const sel = document.createElement('select');
        sel.innerHTML = `<option value="">image: auto</option>` + [...state.images.keys()].map((k) => `<option value="${esc(k)}" ${state.assign[cam.name] === k ? 'selected' : ''}>${esc(k)}</option>`).join('');
        sel.style.width = '100%'; sel.style.marginBottom = '6px';
        sel.addEventListener('change', () => { if (sel.value) state.assign[cam.name] = sel.value; else delete state.assign[cam.name]; bindImages(); updateAll(); });
        body.appendChild(sel);
      }
      const h1 = document.createElement('div'); h1.className = 'sub'; h1.textContent = 'Extrinsics (relative)';
      const grid = document.createElement('div'); grid.className = 'nudge';
      for (const [key, unit, range, step] of NUDGES) {
        sliderRow(grid, key, unit, range, step, () => cam.nudge[key], (v) => { cam.nudge[key] = v; applyNudge(cam); });
      }
      const h2 = document.createElement('div'); h2.className = 'sub'; h2.textContent = 'Intrinsics (px, relative)';
      const grid2 = document.createElement('div'); grid2.className = 'nudge';
      const b = cam.baseIntr;
      const fr = Math.max(1, Math.round(b.fx * 0.05)), cr = Math.max(1, Math.round((cam.calibWidth || cam.width) * 0.03));
      for (const [key, range] of [['fx', fr], ['fy', fr], ['cx', cr], ['cy', cr]]) {
        sliderRow(grid2, key, 'px', range, 0.1, () => cam.intrNudge[key], (v) => { cam.intrNudge[key] = v; applyNudge(cam); });
      }
      body.append(h1, grid, h2, grid2);
      const row = document.createElement('div'); row.className = 'row';
      const reset = document.createElement('button'); reset.textContent = 'Reset this camera';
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

function updateCamBadges() {
  document.querySelectorAll('#cam-list .cam').forEach((div, i) => {
    const c = state.cams[i]; if (!c) return;
    const st = div.querySelector('.st');
    const n = isNudged(c.cam);
    st.className = 'st' + (!c.imageKey ? ' bad' : n ? ' nudged' : '');
    st.textContent = !c.imageKey ? 'no image' : n ? 'adjusted' : c.cam.model;
    const meta = div.querySelector('.meta');
    if (meta) meta.innerHTML = camMeta(c);
  });
  const any = state.cams.some((c) => isNudged(c.cam));
  $('nudge-bar').hidden = !any;
}

let movedTimer = null;
function onCameraMoved() {
  refreshMaterial();
  rebuildFrustums();
  updateResults();
  drawImage();
  clearTimeout(movedTimer);
  movedTimer = setTimeout(updateCamBadges, 80);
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
    const n = state.lines.filter((l) => l.camera === c.cam.name).length;
    b.innerHTML = `<i style="background:${c.color}"></i>${esc(c.cam.name)}${n ? ` <span style="color:var(--muted)">${n}</span>` : ''}`;
    if (i === state.activeCam) b.className = 'on';
    b.addEventListener('click', () => selectCam(i));
    el.appendChild(b);
  });
}

function selectCam(i) {
  state.activeCam = i;
  state.selectedLine = null;
  renderTabs();
  fitImageView();
  drawImage();
}

function activeEntry() { return state.cams[state.activeCam]; }

function fitImageView() {
  const c = activeEntry();
  const W = imgCanvas.clientWidth, H = imgCanvas.clientHeight - 22;
  if (!c || !W || !H) return;
  const s = Math.min(W / c.cam.width, H / c.cam.height);
  iview.s = s; iview.ox = (W - c.cam.width * s) / 2; iview.oy = (H - c.cam.height * s) / 2;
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

function drawImage() {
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
  const cam = c.cam;
  // image
  ctx.setTransform(dpr * iview.s, 0, 0, dpr * iview.s, dpr * iview.ox, dpr * iview.oy);
  ctx.imageSmoothingEnabled = iview.s < 2;
  if (c.imageKey) ctx.drawImage(state.images.get(c.imageKey).source, 0, 0, cam.width, cam.height);
  else {
    ctx.fillStyle = '#151a22'; ctx.fillRect(0, 0, cam.width, cam.height);
    ctx.fillStyle = '#8b96a8'; ctx.font = `${Math.max(12, cam.height / 20)}px sans-serif`; ctx.textAlign = 'center';
    ctx.fillText('no image for this camera', cam.width / 2, cam.height / 2);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.save();
  const [ix0, iy0] = toScr([0, 0]), [ix1, iy1] = toScr([cam.width, cam.height]);
  ctx.beginPath(); ctx.rect(ix0, iy0, ix1 - ix0, iy1 - iy0); ctx.clip();
  const g = state.settings.groundZ;

  // ground grid reprojected
  if (state.settings.imgGrid) {
    const step = Math.max(0.1, state.settings.gridStep), R = state.settings.maxRange;
    const cx = cam.C[0], cy = cam.C[1];
    const n = Math.max(20, Math.round((2 * R) / 0.2));
    const jump = Math.max(cam.width, cam.height) * 0.5;
    ctx.lineWidth = 1;
    for (const axis of [0, 1]) {
      const c0 = axis ? cy : cx;
      for (let k = Math.ceil((c0 - R) / step); k <= Math.floor((c0 + R) / step); k++) {
        const v = k * step;
        const isAxis = Math.abs(v) < 1e-9, major = k % 5 === 0;
        const A = axis ? [cx - R, v, g] : [v, cy - R, g];
        const B = axis ? [cx + R, v, g] : [v, cy + R, g];
        ctx.strokeStyle = isAxis ? (axis ? '#ff5555cc' : '#55ff55cc') : major ? '#ffffff88' : '#ffffff40';
        polyline(ctx, sampleGroundInto(cam, A, B, n), cam, { maxJump: jump });
      }
    }
  }

  // other cameras' lines reprojected through the ground into this camera
  const ownLabels = new Set(state.lines.filter((l) => l.camera === cam.name).map((l) => l.label));
  for (const l of state.lines) {
    if (l.camera === cam.name) continue;
    const oc = camByName(l.camera);
    if (!oc) continue;
    const seg = groundSeg(l);
    if (!seg) continue;
    const pts = sampleGroundInto(cam, seg[0], seg[1], 48);
    if (!pts.some(Boolean)) continue;
    const sel = state.selectedLabel === l.label;
    ctx.setLineDash([7, 5]);
    ctx.strokeStyle = '#000b'; ctx.lineWidth = sel ? 4.5 : 3.5;
    polyline(ctx, pts, cam, { maxJump: cam.width * 0.5 });
    ctx.strokeStyle = oc.color; ctx.lineWidth = sel ? 2.5 : 1.6;
    polyline(ctx, pts, cam, { maxJump: cam.width * 0.5 });
    ctx.setLineDash([]);
    if (sel || (state.selectedLabel == null && !ownLabels.has(l.label))) {
      const mid = pts.filter(Boolean)[Math.floor(pts.filter(Boolean).length / 2)];
      const s = toScr(mid);
      if (s) tag(ctx, `${l.label} · ${l.camera}`, s[0], s[1] + 14, oc.color, '#000a');
    }
  }

  // own lines
  for (const l of state.lines) {
    if (l.camera !== cam.name) continue;
    const pts = segmentCurve(cam, l.a, l.b, 40);
    const sel = state.selectedLine === l;
    const selLabel = state.selectedLabel === l.label;
    ctx.strokeStyle = sel ? '#fff' : '#000c'; ctx.lineWidth = sel ? 5 : selLabel ? 4.5 : 4;
    polyline(ctx, pts, cam);
    ctx.strokeStyle = c.color; ctx.lineWidth = selLabel || sel ? 2.6 : 2;
    polyline(ctx, pts, cam);
    for (const p of [l.a, l.b]) {
      const s = toScr(p);
      ctx.beginPath(); ctx.arc(s[0], s[1], 4.5, 0, Math.PI * 2);
      ctx.fillStyle = c.color; ctx.fill(); ctx.strokeStyle = '#000'; ctx.lineWidth = 1.5; ctx.stroke();
    }
    const s = toScr(l.a);
    tag(ctx, l.label, s[0], s[1] - 14, '#fff', '#000b');
  }

  // line being drawn
  if (drag && drag.kind === 'draw' && drag.b) {
    const pts = segmentCurve(cam, drag.a, drag.b, 40);
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
    polyline(ctx, pts, cam);
    ctx.setLineDash([]);
  }

  // hovered ground point from the 2D/3D views
  if (state.hover) {
    const px = worldToPixel(cam, state.hover);
    if (px && inImage(cam, px)) {
      const s = toScr(px);
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(s[0], s[1], 9, 0, Math.PI * 2);
      ctx.moveTo(s[0] - 15, s[1]); ctx.lineTo(s[0] + 15, s[1]); ctx.moveTo(s[0], s[1] - 15); ctx.lineTo(s[0], s[1] + 15); ctx.stroke();
    }
  }
  ctx.restore();
}

new ResizeObserver(() => { fitImageView(); drawImage(); }).observe($('img-wrap'));

function linesOfActive() { const c = activeEntry(); return c ? state.lines.filter((l) => l.camera === c.cam.name) : []; }

function hitTest(x, y) {
  const c = activeEntry();
  if (!c) return null;
  for (const l of linesOfActive()) {
    for (const end of ['a', 'b']) {
      const s = toScr(l[end]);
      if (Math.hypot(s[0] - x, s[1] - y) < 9) return { kind: 'end', line: l, end };
    }
  }
  for (const l of linesOfActive()) {
    const pts = segmentCurve(c.cam, l.a, l.b, 40).map(toScr);
    for (let i = 0; i + 1 < pts.length; i++) {
      const [p, q] = [pts[i], pts[i + 1]];
      const dx = q[0] - p[0], dy = q[1] - p[1];
      const t = Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / (dx * dx + dy * dy || 1)));
      if (Math.hypot(p[0] + dx * t - x, p[1] + dy * t - y) < 6) return { kind: 'line', line: l };
    }
  }
  return null;
}

function evPos(e) { const r = imgCanvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }

imgCanvas.addEventListener('contextmenu', (e) => e.preventDefault());
imgCanvas.addEventListener('pointerdown', (e) => {
  const c = activeEntry();
  if (!c) return;
  imgCanvas.setPointerCapture(e.pointerId);
  const [x, y] = evPos(e);
  if (e.button === 1 || e.button === 2 || e.shiftKey) {
    drag = { kind: 'pan', x, y, ox: iview.ox, oy: iview.oy };
    return;
  }
  const hit = hitTest(x, y);
  if (hit?.kind === 'end') { drag = { kind: 'end', line: hit.line, end: hit.end }; selectLine(hit.line); return; }
  drag = { kind: 'draw', a: toImg(x, y), b: null, sx: x, sy: y, hit };
});
imgCanvas.addEventListener('pointermove', (e) => {
  const [x, y] = evPos(e);
  if (!drag) {
    const hit = hitTest(x, y);
    imgCanvas.style.cursor = hit?.kind === 'end' ? 'move' : hit ? 'pointer' : 'crosshair';
    return;
  }
  if (drag.kind === 'pan') { iview.ox = drag.ox + x - drag.x; iview.oy = drag.oy + y - drag.y; drawImage(); return; }
  const c = activeEntry();
  const p = toImg(x, y).map((v, i) => Math.max(0, Math.min(v, i ? c.cam.height : c.cam.width)));
  if (drag.kind === 'end') { drag.line[drag.end] = p; onLinesChanged(false); return; }
  if (drag.kind === 'draw' && Math.hypot(x - drag.sx, y - drag.sy) > 4) { drag.b = p; drawImage(); }
});
imgCanvas.addEventListener('pointerup', () => {
  if (!drag) return;
  const d = drag; drag = null;
  if (d.kind === 'draw') {
    if (d.b) {
      const c = activeEntry();
      const label = $('line-label').value.trim() || nextLabel();
      $('line-label').value = label;
      // one segment per (camera, label): replace an existing one
      state.lines = state.lines.filter((l) => !(l.camera === c.cam.name && l.label === label));
      const line = { camera: c.cam.name, label, a: d.a.map((v) => +v.toFixed(2)), b: d.b.map((v) => +v.toFixed(2)) };
      state.lines.push(line);
      selectLine(line);
      onLinesChanged(true);
    } else {
      selectLine(d.hit?.line || null);
    }
  } else if (d.kind === 'end') {
    d.line.a = d.line.a.map((v) => +v.toFixed(2)); d.line.b = d.line.b.map((v) => +v.toFixed(2));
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

function selectLine(line) {
  state.selectedLine = line;
  if (line) { state.selectedLabel = line.label; $('line-label').value = line.label; }
  updateResults();
  drawImage();
  requestRender();
}

window.addEventListener('keydown', (e) => {
  if (e.target.closest('input, textarea, select')) return;
  if ((e.key === 'Delete' || e.key === 'Backspace') && state.selectedLine) {
    state.lines = state.lines.filter((l) => l !== state.selectedLine);
    state.selectedLine = null;
    onLinesChanged(true);
    e.preventDefault();
  }
});

function nextLabel() {
  const used = new Set(state.lines.map((l) => l.label));
  let n = 1;
  while (used.has(`L${n}`)) n++;
  return `L${n}`;
}

function onLinesChanged(full) {
  if (full) { saveLines(); renderTabs(); }
  updateResults();
  drawImage();
  requestRender();
}

// ---------------------------------------------------------------- results table
function fmt(v, d) { return v == null ? '—' : v.toFixed(d); }
function updateResults() {
  lastResults = computeResults();
  const el = $('results-body');
  const chips = $('label-chips');
  chips.innerHTML = '';
  for (const r of lastResults) {
    const b = document.createElement('button');
    b.textContent = r.label;
    b.className = state.selectedLabel === r.label ? 'on' : '';
    b.title = 'Use this label for the next line';
    b.addEventListener('click', () => { $('line-label').value = r.label; state.selectedLabel = r.label; updateResults(); drawImage(); requestRender(); });
    chips.appendChild(b);
  }
  if (!lastResults.length) {
    el.innerHTML = '<p class="empty">Mark the same ground line in two or more cameras (same label) to compare where they project. Try <b>Load demo</b>.</p>';
    return;
  }
  const colorOf = (name) => camByName(name)?.color || '#888';
  const pairs = lastResults.flatMap((r) => r.pairs);
  const measured = pairs.filter((p) => p.m);
  const nPass = measured.filter((p) => p.pass).length;
  let html = `<div class="summary">${measured.length ? `<span class="${nPass === measured.length ? 'pass' : 'fail'}">${nPass} / ${measured.length}</span> camera pairs within ${state.settings.thrAngle}° and ${state.settings.thrDist} m` : 'No comparable pairs yet.'}</div>`;
  html += '<table><thead><tr><th>Label</th><th>Cameras</th><th title="Angle between the projected lines">Δ angle</th><th title="Mean / max perpendicular distance between the projected lines">Offset mean / max</th><th></th></tr></thead><tbody>';
  for (const r of lastResults) {
    const sel = state.selectedLabel === r.label ? ' class="sel"' : '';
    if (!r.pairs.length) {
      const only = r.segs[0]?.line.camera ?? '?';
      html += `<tr data-label="${esc(r.label)}"${sel}><td>${esc(r.label)}</td><td><span class="sw" style="background:${colorOf(only)}"></span>${esc(only)} only</td><td class="na" colspan="3">mark it in another camera</td></tr>`;
      continue;
    }
    for (const p of r.pairs) {
      const cams = `<span class="sw" style="background:${colorOf(p.a)}"></span>${esc(p.a)} ↔ <span class="sw" style="background:${colorOf(p.b)}"></span>${esc(p.b)}`;
      if (!p.m) {
        html += `<tr data-label="${esc(r.label)}"${sel}><td>${esc(r.label)}</td><td>${cams}</td><td class="na" colspan="3">${p.noGround ? 'a point does not hit the ground' : 'degenerate'}</td></tr>`;
        continue;
      }
      html += `<tr data-label="${esc(r.label)}"${sel}><td>${esc(r.label)}</td><td>${cams}</td><td>${fmt(p.m.angle, 2)}°</td><td>${fmt(p.m.meanDist * 100, 1)} / ${fmt(p.m.maxDist * 100, 1)} cm</td><td class="${p.pass ? 'pass' : 'fail'}">${p.pass ? '✓' : '✗'}</td></tr>`;
    }
  }
  html += '</tbody></table>';
  el.innerHTML = html;
  el.querySelectorAll('tr[data-label]').forEach((tr) => tr.addEventListener('click', () => {
    const label = tr.dataset.label;
    state.selectedLabel = label; $('line-label').value = label;
    // jump to a camera that has this label if the current one does not
    const c = activeEntry();
    if (c && !state.lines.some((l) => l.label === label && l.camera === c.cam.name)) {
      const l = state.lines.find((x) => x.label === label);
      const idx = state.cams.findIndex((x) => x.cam.name === l?.camera);
      if (idx >= 0) { selectCam(idx); }
    }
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
bindSetting('set-ground', 'groundZ', (v) => +v, () => { refreshMaterial(); rebuildGround(); updateResults(); drawImage(); });
bindSetting('set-up', 'up', (v) => v, () => { makeControls2d(); requestRender(); });
bindSetting('set-gridstep', 'gridStep', (v) => Math.max(0.05, +v), () => { rebuildGround(); drawImage(); });
bindSetting('set-grid', 'grid', (v) => v, rebuildGround);
bindSetting('set-imggrid', 'imgGrid', (v) => v, drawImage);
bindSetting('set-frustums', 'frustums', (v) => v, rebuildFrustums);
bindSetting('set-labels', 'labels', (v) => v, requestRender);
bindSetting('set-thr-angle', 'thrAngle', (v) => +v, () => { updateResults(); requestRender(); });
bindSetting('set-thr-dist', 'thrDist', (v) => +v, () => { updateResults(); requestRender(); });

function setLayout(layout) {
  if (!['2d', '3d', 'split'].includes(layout)) return;
  state.settings.layout = layout;
  document.querySelectorAll('.layout-switch [data-layout]').forEach((x) => x.classList.toggle('on', x.dataset.layout === layout));
  layoutPanes(); requestRender();
}
document.querySelectorAll('.layout-switch [data-layout]').forEach((b) => b.addEventListener('click', () => setLayout(b.dataset.layout)));
$('btn-fit').addEventListener('click', fitViews);

// ---------------------------------------------------------------- files, buttons
const drop = $('drop');
$('file-input').addEventListener('change', (e) => { loadItems([...e.target.files].map((f) => ({ name: f.name, blob: f }))); e.target.value = ''; });
$('folder-input').addEventListener('change', (e) => { loadItems([...e.target.files].map((f) => ({ name: f.webkitRelativePath || f.name, blob: f }))); e.target.value = ''; });
$('btn-folder').addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); $('folder-input').click(); });
for (const t of [drop, document.body]) {
  t.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  t.addEventListener('dragleave', (e) => { if (e.target === drop || e.target === document.body) drop.classList.remove('over'); });
  t.addEventListener('drop', async (e) => {
    e.preventDefault(); e.stopPropagation(); drop.classList.remove('over');
    loadItems(await filesFromDataTransfer(e.dataTransfer));
  });
}
$('btn-url').addEventListener('click', () => {
  const u = $('url-input').value.trim();
  if (u) loadFromUrl(u).catch((e) => status('⚠ ' + e.message, 'err'));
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
  return correctedCalibration(state.calibRootText, state.cams.map((c) => c.cam));
}
function downloadCalibration() {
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
  for (const c of state.cams) { for (const k in c.cam.nudge) c.cam.nudge[k] = 0; for (const k in c.cam.intrNudge) c.cam.intrNudge[k] = 0; applyNudge(c.cam); }
  onCameraMoved(); renderCamList();
}
$('btn-export').addEventListener('click', downloadCalibration);
$('btn-dl-calib2').addEventListener('click', downloadCalibration);
$('btn-bake').addEventListener('click', bakeAdjustments);
$('btn-reset-all').addEventListener('click', resetAll);
$('btn-save-lines').addEventListener('click', () => download('ground_lines.json', { lines: state.lines }));
$('btn-newlabel').addEventListener('click', () => { const l = nextLabel(); $('line-label').value = l; state.selectedLabel = l; state.selectedLine = null; updateResults(); drawImage(); requestRender(); });
$('btn-clearcam').addEventListener('click', () => {
  const c = activeEntry();
  if (!c) return;
  const n = state.lines.filter((l) => l.camera === c.cam.name).length;
  if (n && confirm(`Delete ${n} line(s) in ${c.cam.name}?`)) { state.lines = state.lines.filter((l) => l.camera !== c.cam.name); onLinesChanged(true); }
});
$('btn-help').addEventListener('click', () => $('help').showModal());

// ---------------------------------------------------------------- share & download dialog
const FORMAT_EXT = { 'image/webp': 'webp', 'image/jpeg': 'jpg', 'image/png': 'png' };
const compressCache = new Map();

async function imageForCamera(c, opts) {
  const im = state.images.get(c.imageKey);
  const key = [c.imageKey, opts.maxWidth, opts.format, opts.quality, opts.gray].join('|');
  if (compressCache.get(key)?.source !== im.source) compressCache.set(key, { source: im.source, result: await compressImage(im.source, opts) });
  return { im, r: compressCache.get(key).result };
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
    for (const [i, c] of state.cams.entries()) {
      if (!c.imageKey || !list[i]) continue;
      let blob, width, height, s = 1;
      const im = state.images.get(c.imageKey);
      if (opts.original && im.blob) { blob = im.blob; width = im.width; height = im.height; }
      else {
        const { r } = await imageForCamera(c, opts.original ? { maxWidth: 0, format: 'image/png', quality: 1, gray: false } : opts);
        ({ blob, width, height } = r); s = r.scale;
      }
      const ext = FORMAT_EXT[blob.type] || (IMAGE_RE.exec(c.imageKey)?.[1] ?? 'img');
      const name = `${c.cam.name}.${ext}`;
      images[name] = await blobToDataURL(blob);
      const raw = list[i];
      delete raw.image_file; delete raw.file;
      raw.image = name;
      // intrinsics are given for the original image: record its size so the smaller copy is rescaled
      if (c.cam.calibWidth == null) { raw.width = im.width; raw.height = im.height; }
      scale[c.cam.name] = s;
      report.push({ name, width, height, bytes: blob.size, type: blob.type });
    }
  }
  const bundle = { projekt: 1, calibration };
  if (opts.images) bundle.images = images;
  if (opts.lines && state.lines.length) {
    bundle.lines = state.lines.map((l) => {
      const s = scale[l.camera] ?? 1;
      return { ...l, a: l.a.map((v) => Math.round(v * s * 100) / 100), b: l.b.map((v) => Math.round(v * s * 100) / 100) };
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
async function loadDemo() {
  $('busy').hidden = false;
  await new Promise((r) => setTimeout(r, 30));
  const { buildDemo } = await import('./demo.js');
  const demo = buildDemo();
  state.images.clear();
  state.assign = {};
  for (const [name, canvas] of Object.entries(demo.images)) state.images.set(name, { name, source: canvas, width: canvas.width, height: canvas.height });
  state.lines = demo.lines;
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
$('btn-demo').addEventListener('click', loadDemo);

// ---------------------------------------------------------------- startup
function urlSettings(params) {
  const s = {};
  const map = { blend: 'blend', range: 'maxRange', layout: 'layout', up: 'up', ground: 'groundZ', grid: 'gridStep', a: 'camA', b: 'camB' };
  for (const [p, k] of Object.entries(map)) if (params.has(p)) s[k] = ['maxRange', 'groundZ', 'gridStep'].includes(k) ? +params.get(p) : params.get(p);
  return s;
}

async function loadFromLocation() {
  const params = new URLSearchParams(location.search);
  const hash = new URLSearchParams(location.hash.slice(1));
  const embedded = hash.get('b');
  try {
    if (embedded) {
      $('busy').textContent = 'Unpacking embedded data…'; $('busy').hidden = false;
      const obj = await decodeBundle(embedded);
      state.images.clear(); state.assign = {}; state.lines = [];
      const errors = await loadObject(obj);
      status(errors.length ? '⚠ ' + errors.join(' · ') : 'Loaded data embedded in the link', errors.length ? 'err' : 'ok');
    } else if (params.get('config')) {
      state.lines = [];
      await loadFromUrl(params.get('config'), { images: params.getAll('image'), lines: params.get('lines') });
    } else if (params.has('demo')) {
      await loadDemo();
    } else return false;
  } catch (e) {
    status('⚠ Could not load from the link: ' + e.message, 'err');
  } finally { $('busy').hidden = true; }
  applySettings(urlSettings(params));
  renderAbSelects(); refreshMaterial();
  return true;
}
window.addEventListener('hashchange', () => { if (new URLSearchParams(location.hash.slice(1)).get('b')) loadFromLocation(); });

(async function init() {
  layoutPanes();
  updateAll({ refit: true });
  if (await loadFromLocation()) { requestRender(); return; }
  let saved = null, savedLines = null;
  try { saved = localStorage.getItem('projekt.calib'); savedLines = JSON.parse(localStorage.getItem('projekt.lines') || 'null'); } catch {}
  if (Array.isArray(savedLines)) state.lines = savedLines;
  if (saved) { $('calib').value = saved; applyCalibration({ refit: true }); }
  requestRender();
})();

// debugging handle
window.projekt = { state, render: requestRender, buildBundle, encodeBundle, decodeBundle };
