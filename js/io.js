// Input/output helpers: zip reading, base64url, deflate, URL bundles.

export const IMAGE_RE = /\.(png|jpe?g|webp|bmp|gif|avif)$/i;

export function mimeOf(name) {
  const ext = String(name).toLowerCase().split('.').pop();
  return { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', bmp: 'image/bmp', gif: 'image/gif', avif: 'image/avif', json: 'application/json', zip: 'application/zip' }[ext] || '';
}

// ---------------------------------------------------------------- compression
async function pipe(u8, stream) {
  return new Uint8Array(await new Response(new Blob([u8]).stream().pipeThrough(stream)).arrayBuffer());
}
export const deflateRaw = (u8) => pipe(u8, new CompressionStream('deflate-raw'));
export const inflateRaw = (u8) => pipe(u8, new DecompressionStream('deflate-raw'));

export function bytesToB64url(u8) {
  let s = '';
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}
export function b64urlToBytes(s) {
  s = s.replace(/\s/g, '').replace(/-/g, '+').replace(/_/g, '/');
  while (s.length % 4) s += '=';
  const bin = atob(s);
  const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return u;
}

// bundle object  <->  base64url(deflate-raw(UTF-8 JSON))
export async function encodeBundle(obj) {
  return bytesToB64url(await deflateRaw(new TextEncoder().encode(JSON.stringify(obj))));
}
export async function decodeBundle(str) {
  const bytes = b64urlToBytes(decodeURIComponent(str));
  let text;
  try { text = new TextDecoder().decode(await inflateRaw(bytes)); } catch { text = new TextDecoder().decode(bytes); } // also accept uncompressed base64url JSON
  return JSON.parse(text);
}

// ---------------------------------------------------------------- zip
export async function readZip(buf) {
  const dv = new DataView(buf), u8 = new Uint8Array(buf);
  let e = -1;
  for (let i = buf.byteLength - 22; i >= Math.max(0, buf.byteLength - 65557); i--) {
    if (dv.getUint32(i, true) === 0x06054b50) { e = i; break; }
  }
  if (e < 0) throw new Error('not a zip file (or a ZIP64 archive, which is not supported)');
  const n = dv.getUint16(e + 10, true);
  let p = dv.getUint32(e + 16, true);
  const out = [];
  const dec = new TextDecoder();
  for (let k = 0; k < n; k++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error('corrupt zip directory');
    const method = dv.getUint16(p + 10, true);
    const csize = dv.getUint32(p + 20, true);
    const nameLen = dv.getUint16(p + 28, true), extraLen = dv.getUint16(p + 30, true), commentLen = dv.getUint16(p + 32, true);
    const lho = dv.getUint32(p + 42, true);
    const name = dec.decode(u8.subarray(p + 46, p + 46 + nameLen));
    p += 46 + nameLen + extraLen + commentLen;
    const base = name.split('/').pop();
    if (!base || name.startsWith('__MACOSX/') || base.startsWith('.')) continue;
    const start = lho + 30 + dv.getUint16(lho + 26, true) + dv.getUint16(lho + 28, true);
    const data = u8.subarray(start, start + csize);
    let bytes;
    if (method === 0) bytes = data;
    else if (method === 8) bytes = await inflateRaw(data);
    else continue;
    out.push({ name, blob: new Blob([bytes], { type: mimeOf(name) }) });
  }
  return out;
}

// ---------------------------------------------------------------- drag & drop folders
export async function filesFromDataTransfer(dt) {
  const entries = [...(dt.items || [])].map((it) => it.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.length) return [...dt.files].map((f) => ({ name: f.name, blob: f }));
  const out = [];
  const walk = async (entry, path) => {
    if (entry.isFile) {
      const f = await new Promise((res, rej) => entry.file(res, rej));
      out.push({ name: path + f.name, blob: f });
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      let batch;
      do {
        batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        for (const ch of batch) await walk(ch, path + entry.name + '/');
      } while (batch.length);
    }
  };
  for (const en of entries) await walk(en, '');
  return out;
}

// ---------------------------------------------------------------- images
export function blobToDataURL(blob) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result);
    r.onerror = rej;
    r.readAsDataURL(blob);
  });
}

// Re-encode an image source to a smaller blob.
export async function compressImage(source, { maxWidth, format, quality, gray }) {
  const w0 = source.naturalWidth || source.width, h0 = source.naturalHeight || source.height;
  const s = maxWidth && w0 > maxWidth ? maxWidth / w0 : 1;
  const w = Math.max(1, Math.round(w0 * s)), h = Math.max(1, Math.round(h0 * s));
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, 0, 0, w, h);
  if (gray) {
    const d = ctx.getImageData(0, 0, w, h);
    for (let i = 0; i < d.data.length; i += 4) {
      const l = 0.299 * d.data[i] + 0.587 * d.data[i + 1] + 0.114 * d.data[i + 2];
      d.data[i] = d.data[i + 1] = d.data[i + 2] = l;
    }
    ctx.putImageData(d, 0, 0);
  }
  const blob = await new Promise((res) => c.toBlob(res, format, quality));
  if (!blob) throw new Error(`this browser cannot encode ${format}`);
  // browsers without WebP encoding silently return PNG
  // width and height are rounded separately, so x and y scale slightly differently
  return { blob, width: w, height: h, scale: w / w0, scaleY: h / h0, actualType: blob.type };
}
