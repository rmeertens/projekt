import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import {
  parseCalibration, fitToImage, applyNudge, isNudged, exportExtrinsics,
  worldToPixel, pixelToGround, segmentCurve, compareSegments, inImage, unprojectCam, M3,
} from './camera.js';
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
function baseName(s) { return String(s).split(/[\\/]/).pop().toLowerCase(); }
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
    if (c.imageKey !== key || (key && !c.texture)) {
      c.texture?.dispose();
      c.texture = null;
      c.imageKey = key;
      if (key) {
        const im = state.images.get(key);
        const tex = new THREE.Texture(im.source);
        tex.anisotropy = maxAniso;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.needsUpdate = true;
        c.texture = tex;
      }
    }
    c.imgWarn = null;
    if (key) {
      const im = state.images.get(key);
      c.imgWarn = fitToImage(c.cam, im.width, im.height);
    }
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
    if (keepNudges && prev) { cam.nudge = { ...prev.cam.nudge }; applyNudge(cam); }
    return { cam, color: COLORS[i % COLORS.length], visible: prev ? prev.visible : true, imageKey: null, texture: null, open: prev?.open || false };
  });
  for (const p of Object.values(old)) p.texture?.dispose();
  state.calibRootText = text;
  state.settings.groundZ = parsed.groundHeight;
  $('set-ground').value = parsed.groundHeight;
  state.activeCam = Math.min(state.activeCam, Math.max(0, state.cams.length - 1));
  bindImages();
  const warn = [...parsed.warnings];
  if (state.cams.length > MAX_CAMS) warn.push(`only the first ${MAX_CAMS} cameras are projected on the ground`);
  msg.className = 'msg ok';
  msg.innerHTML = `✓ ${state.cams.length} camera(s) loaded` + warn.map((w) => `<span class="warn">⚠ ${esc(w)}</span>`).join('');
  try { localStorage.setItem('projekt.calib', text); } catch {}
  updateAll({ refit });
  return true;
}

function updateAll({ refit = false } = {}) {
  if (state.settings.camA >= state.cams.length) state.settings.camA = 0;
  if (state.settings.camB >= state.cams.length) state.settings.camB = Math.min(1, state.cams.length - 1);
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

async function loadFiles(files) {
  const jsons = [], imgs = [];
  for (const f of files) {
    if (/\.json$/i.test(f.name) || f.type === 'application/json') jsons.push(f);
    else if (f.type.startsWith('image/') || /\.(png|jpe?g|webp|bmp|gif|avif)$/i.test(f.name)) imgs.push(f);
  }
  for (const f of imgs) {
    const url = URL.createObjectURL(f);
    const img = new Image();
    img.src = url;
    try { await img.decode(); } catch { console.warn('could not decode', f.name); continue; }
    state.images.set(f.name, { name: f.name, source: img, width: img.naturalWidth, height: img.naturalHeight });
  }
  let calibChanged = false;
  for (const f of jsons) {
    const text = await f.text();
    let obj;
    try { obj = JSON.parse(text); } catch (e) { $('calib-msg').className = 'msg err'; $('calib-msg').textContent = `✗ ${f.name}: ${e.message}`; continue; }
    if (obj && Array.isArray(obj.lines)) setLines(obj.lines);
    if (obj && (obj.cameras || (!obj.lines && typeof obj === 'object'))) {
      const calibObj = obj.calibration || obj;
      if (calibObj.cameras || !obj.lines) { $('calib').value = JSON.stringify(stripLines(calibObj), null, 2); calibChanged = true; }
    }
  }
  if (calibChanged) applyCalibration({ refit: true });
  else { bindImages(); updateAll({ refit: false }); }
}
function stripLines(o) { if (o && o.lines) { const c = { ...o }; delete c.lines; return c; } return o; }

function setLines(lines) {
  state.lines = lines.filter((l) => l && l.camera != null && l.a && l.b).map((l) => ({ camera: String(l.camera), label: String(l.label ?? 'L1'), a: [+l.a[0], +l.a[1]], b: [+l.b[0], +l.b[1]] }));
  saveLines();
}
function saveLines() { try { localStorage.setItem('projekt.lines', JSON.stringify(state.lines)); } catch {} }

// ---------------------------------------------------------------- camera list UI
const NUDGES = [
  ['yaw', '°', 5, 0.01], ['pitch', '°', 5, 0.01], ['roll', '°', 5, 0.01],
  ['x', 'm', 0.5, 0.001], ['y', 'm', 0.5, 0.001], ['z', 'm', 0.5, 0.001],
];

function renderCamList() {
  const el = $('cam-list');
  if (!state.cams.length) { el.innerHTML = '<p class="empty">No cameras yet.</p>'; return; }
  el.innerHTML = '';
  state.cams.forEach((c, i) => {
    const cam = c.cam;
    const div = document.createElement('div');
    div.className = 'cam';
    const nudged = isNudged(cam);
    const status = !c.imageKey ? '<span class="st bad">no image</span>' : nudged ? '<span class="st nudged">nudged</span>' : `<span class="st">${cam.model}</span>`;
    div.innerHTML = `
      <div class="cam-head">
        <input type="checkbox" ${c.visible ? 'checked' : ''} title="Show on the ground">
        <span class="sw" style="background:${c.color}"></span>
        <span class="nm" title="${esc(cam.name)}">${esc(cam.name)}</span>
        ${status}
        <button class="tog">${c.open ? '▴' : 'Adjust'}</button>
      </div>`;
    const head = div.querySelector('.cam-head');
    head.querySelector('input').addEventListener('change', (e) => { c.visible = e.target.checked; refreshMaterial(); rebuildFrustums(); });
    head.querySelector('.tog').addEventListener('click', () => { c.open = !c.open; renderCamList(); });
    head.querySelector('.nm').addEventListener('click', () => selectCam(i));
    if (c.open) {
      const body = document.createElement('div');
      body.className = 'cam-body';
      const warns = [...cam.warnings, c.imgWarn].filter(Boolean);
      body.innerHTML = `<div class="meta">${cam.width}×${cam.height} · ${cam.model} · f ${cam.fx.toFixed(1)}/${cam.fy.toFixed(1)} · c ${cam.cx.toFixed(1)}, ${cam.cy.toFixed(1)}<br>
        pos ${cam.C.map((v) => v.toFixed(3)).join(', ')} · image: ${c.imageKey ? esc(c.imageKey) : '<span class="w">none</span>'}
        ${warns.map((w) => `<br><span class="w">⚠ ${esc(w)}</span>`).join('')}</div>`;
      // manual image assignment
      if (state.images.size) {
        const sel = document.createElement('select');
        sel.innerHTML = `<option value="">(auto)</option>` + [...state.images.keys()].map((k) => `<option ${state.assign[cam.name] === k ? 'selected' : ''}>${esc(k)}</option>`).join('');
        sel.style.width = '100%'; sel.style.marginBottom = '6px';
        sel.addEventListener('change', () => { if (sel.value) state.assign[cam.name] = sel.value; else delete state.assign[cam.name]; bindImages(); updateAll(); });
        body.appendChild(sel);
      }
      const grid = document.createElement('div');
      grid.className = 'nudge';
      for (const [key, unit, range, step] of NUDGES) {
        const lab = document.createElement('span'); lab.textContent = key;
        const sl = document.createElement('input'); sl.type = 'range'; sl.min = -range; sl.max = range; sl.step = step; sl.value = cam.nudge[key];
        const num = document.createElement('input'); num.type = 'number'; num.step = step; num.value = cam.nudge[key]; num.title = unit;
        const set = (v) => {
          cam.nudge[key] = +v || 0;
          sl.value = cam.nudge[key]; num.value = +cam.nudge[key].toFixed(4);
          applyNudge(cam);
          onCameraMoved();
        };
        sl.addEventListener('input', () => set(sl.value));
        num.addEventListener('change', () => set(num.value));
        grid.append(lab, sl, num);
      }
      body.appendChild(grid);
      const row = document.createElement('div'); row.className = 'row';
      const reset = document.createElement('button'); reset.textContent = 'Reset nudge';
      reset.addEventListener('click', () => { for (const k in cam.nudge) cam.nudge[k] = 0; applyNudge(cam); onCameraMoved(); renderCamList(); });
      row.appendChild(reset);
      body.appendChild(row);
      div.appendChild(body);
    }
    el.appendChild(div);
  });
}

let movedTimer = null;
function onCameraMoved() {
  refreshMaterial();
  rebuildFrustums();
  updateResults();
  drawImage();
  clearTimeout(movedTimer);
  movedTimer = setTimeout(() => {
    // refresh status badges without killing the slider being dragged
    document.querySelectorAll('#cam-list .cam').forEach((div, i) => {
      const c = state.cams[i]; if (!c) return;
      const st = div.querySelector('.st');
      if (st && c.imageKey) { const n = isNudged(c.cam); st.className = 'st' + (n ? ' nudged' : ''); st.textContent = n ? 'nudged' : c.cam.model; }
    });
  }, 150);
}

function renderAbSelects() {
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

document.querySelectorAll('.layout-switch [data-layout]').forEach((b) => b.addEventListener('click', () => {
  state.settings.layout = b.dataset.layout;
  document.querySelectorAll('.layout-switch [data-layout]').forEach((x) => x.classList.toggle('on', x === b));
  layoutPanes(); requestRender();
}));
$('btn-fit').addEventListener('click', fitViews);

// ---------------------------------------------------------------- files, buttons
const drop = $('drop');
$('file-input').addEventListener('change', (e) => { loadFiles([...e.target.files]); e.target.value = ''; });
for (const t of [drop, document.body]) {
  t.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  t.addEventListener('dragleave', (e) => { if (e.target === drop || e.target === document.body) drop.classList.remove('over'); });
  t.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); loadFiles([...e.dataTransfer.files]); });
}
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

function camListOf(root) {
  const list = root.cameras ?? root;
  if (Array.isArray(list)) return list;
  return Object.values(list).filter((v) => v && typeof v === 'object');
}

$('btn-export').addEventListener('click', () => {
  if (!state.calibRootText) return;
  const root = JSON.parse(state.calibRootText);
  const list = camListOf(root);
  state.cams.forEach((c, i) => {
    if (!isNudged(c.cam) || !list[i]) return;
    const raw = list[i];
    const ext = { type: c.cam.extMeta.type, camera_frame: c.cam.extMeta.frame, matrix: exportExtrinsics(c.cam) };
    if (raw.extrinsics) raw.extrinsics = ext;
    else if (raw.pose) raw.pose = ext;
    else {
      for (const k of ['matrix', 'T', 'transform', 'translation', 't', 'position', 'tvec', 'rotation', 'rotation_matrix', 'R', 'quaternion_wxyz', 'quaternion_xyzw', 'rpy_deg', 'rpy_rad', 'rpy', 'ypr_deg', 'rotation_vector', 'rvec', 'type']) delete raw[k];
      raw.extrinsics = ext;
    }
  });
  download('calibration_corrected.json', root);
});
$('btn-save-lines').addEventListener('click', () => download('ground_lines.json', { lines: state.lines }));
$('btn-newlabel').addEventListener('click', () => { const l = nextLabel(); $('line-label').value = l; state.selectedLabel = l; state.selectedLine = null; updateResults(); drawImage(); requestRender(); });
$('btn-clearcam').addEventListener('click', () => {
  const c = activeEntry();
  if (!c) return;
  const n = state.lines.filter((l) => l.camera === c.cam.name).length;
  if (n && confirm(`Delete ${n} line(s) in ${c.cam.name}?`)) { state.lines = state.lines.filter((l) => l.camera !== c.cam.name); onLinesChanged(true); }
});
$('btn-help').addEventListener('click', () => $('help').showModal());

$('btn-demo').addEventListener('click', async () => {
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
});

// ---------------------------------------------------------------- startup
(function init() {
  layoutPanes();
  let saved = null, savedLines = null;
  try { saved = localStorage.getItem('projekt.calib'); savedLines = JSON.parse(localStorage.getItem('projekt.lines') || 'null'); } catch {}
  if (Array.isArray(savedLines)) state.lines = savedLines;
  if (saved) { $('calib').value = saved; applyCalibration({ refit: true }); }
  else { updateAll({ refit: true }); }
  if (new URLSearchParams(location.search).has('demo')) $('btn-demo').click();
  requestRender();
})();

// debugging handle
window.projekt = { state, render: requestRender };
