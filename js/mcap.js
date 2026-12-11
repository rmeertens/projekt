// MCAP recordings (https://mcap.dev/spec) → a Projekt calibration with frames + images.
// Reads only what it needs from a Blob/File (summary, chunk index, the chunks around the chosen
// moments); falls back to one pass over the file when it has no index. Chunks: zstd
// (vendor/fzstd.js), lz4 frames or none. Messages: ROS 1 (ros1msg), ROS 2 (ros2msg / CDR),
// protobuf (FileDescriptorSet schemas, e.g. Foxglove) and JSON. Understood: CompressedImage /
// Image / RawImage / CompressedVideo (h264, h265, vp9, av1), CameraInfo / CameraCalibration,
// TFMessage / FrameTransform(s).
// No DOM: raw images come back as RGBA, video as the encoded frames from the last keyframe up to
// the chosen one, for the caller to decode (WebCodecs) and encode; runs in Node.

const MAGIC = [0x89, 0x4d, 0x43, 0x41, 0x50, 0x30, 0x0d, 0x0a];
const OP = { header: 1, footer: 2, schema: 3, channel: 4, message: 5, chunk: 6, messageIndex: 7, chunkIndex: 8, attachment: 9, statistics: 11, dataEnd: 15 };
const utf8 = new TextDecoder();

// ---------------------------------------------------------------- byte reading
class Rd {
  constructor(u8, pos = 0) { this.u8 = u8; this.v = new DataView(u8.buffer, u8.byteOffset, u8.byteLength); this.p = pos; }
  u8_() { return this.u8[this.p++]; }
  u16() { const x = this.v.getUint16(this.p, true); this.p += 2; return x; }
  u32() { const x = this.v.getUint32(this.p, true); this.p += 4; return x; }
  u64() { const x = this.v.getUint32(this.p, true) + this.v.getUint32(this.p + 4, true) * 4294967296; this.p += 8; return x; }
  str() { const n = this.u32(); const s = utf8.decode(this.u8.subarray(this.p, this.p + n)); this.p += n; return s; }
  bytes(n) { const b = this.u8.subarray(this.p, this.p + n); this.p += n; return b; }
  map(key, val) { const end = this.u32() + this.p, m = new Map(); while (this.p < end) { const k = key(); m.set(k, val()); } return m; }
}

function parseRecord(op, r, end) {
  switch (op) {
    case OP.schema: return { id: r.u16(), name: r.str(), encoding: r.str(), data: r.bytes(r.u32()) };
    case OP.channel: return { id: r.u16(), schemaId: r.u16(), topic: r.str(), messageEncoding: r.str(), metadata: r.map(() => r.str(), () => r.str()) };
    case OP.message: { const channelId = r.u16(); r.u32(); const logTime = r.u64(); r.u64(); return { channelId, logTime, data: r.bytes(end - r.p) }; }
    case OP.chunk: {
      const start = r.u64(), endT = r.u64(), size = r.u64(); r.u32();
      const compression = r.str(), n = r.u64();
      return { start, end: endT, size, compression, records: r.bytes(n) };
    }
    case OP.chunkIndex: {
      const start = r.u64(), endT = r.u64(), offset = r.u64(), length = r.u64();
      const channels = r.map(() => r.u16(), () => r.u64());
      r.u64(); const compression = r.str(); r.u64(); const size = r.u64();
      return { start, end: endT, offset, length, channels, compression, size };
    }
    case OP.statistics: {
      r.u64(); r.u16(); r.u32(); r.u32(); r.u32(); r.u32();
      const start = r.u64(), endT = r.u64();
      return { start, end: endT, counts: r.map(() => r.u16(), () => r.u64()) };
    }
    case OP.footer: return { summaryStart: r.u64() };
    default: return null;
  }
}

// records in a buffer: [op, record] (only the kinds parseRecord knows)
function* records(u8) {
  const r = new Rd(u8);
  while (r.p + 9 <= u8.length) {
    const op = r.u8_(), len = r.u64(), end = r.p + len;
    if (end > u8.length) throw new Error('truncated MCAP record');
    const rec = parseRecord(op, new Rd(u8, r.p), end);
    if (rec) yield [op, rec];
    r.p = end;
  }
}

// ---------------------------------------------------------------- decompression
let zstd = null;
async function decompress(compression, data, size) {
  if (!compression) return data;
  if (compression === 'zstd') {
    zstd ||= await import('../vendor/fzstd.js');
    return zstd.decompress(data, new Uint8Array(size));
  }
  if (compression === 'lz4') return lz4Frame(data, size);
  throw new Error(`chunk compression "${compression}" is not supported`);
}

export function lz4Frame(src, size) {
  const out = new Uint8Array(size), dv = new DataView(src.buffer, src.byteOffset, src.byteLength);
  let i = 0, o = 0;
  while (i + 4 <= src.length) {
    const magic = dv.getUint32(i, true);
    if ((magic & 0xfffffff0) >>> 0 === 0x184d2a50) { i += 8 + dv.getUint32(i + 4, true); continue; } // skippable frame
    if (magic !== 0x184d2204) throw new Error('not an LZ4 frame');
    const flg = src[i + 4];
    i += 7 + (flg & 0x08 ? 8 : 0) + (flg & 0x01 ? 4 : 0);
    for (;;) {
      const bs = dv.getUint32(i, true); i += 4;
      if (bs === 0) break;
      const n = bs & 0x7fffffff;
      if (bs & 0x80000000) { out.set(src.subarray(i, i + n), o); o += n; } else o = lz4Block(src, i, i + n, out, o);
      i += n + (flg & 0x10 ? 4 : 0);
    }
    if (flg & 0x04) i += 4;
  }
  return o === size ? out : out.subarray(0, o);
}
function lz4Block(src, i, end, out, o) {
  while (i < end) {
    const tok = src[i++];
    let lit = tok >> 4;
    if (lit === 15) { let b; do { b = src[i++]; lit += b; } while (b === 255); }
    out.set(src.subarray(i, i + lit), o); i += lit; o += lit;
    if (i >= end) break;
    const off = src[i] | (src[i + 1] << 8); i += 2;
    let ml = tok & 15;
    if (ml === 15) { let b; do { b = src[i++]; ml += b; } while (b === 255); }
    ml += 4;
    for (let m = o - off, k = 0; k < ml; k++) out[o++] = out[m++];
  }
  return o;
}

// ---------------------------------------------------------------- reader
const slice = async (blob, a, b) => new Uint8Array(await blob.slice(a, b).arrayBuffer());
const isMagic = (u8) => MAGIC.every((v, i) => u8[i] === v);
export const looksLikeMcap = async (blob) => blob.size >= 8 && isMagic(await slice(blob, 0, 8));

// times are nanoseconds as Numbers (sub-microsecond rounding is fine here)
export async function openMcap(blob) {
  if (!(await looksLikeMcap(blob))) throw new Error('not an MCAP file');
  const R = { blob, schemas: new Map(), channels: new Map(), chunks: [], counts: new Map(), start: Infinity, end: -Infinity, indexed: false, seqInfo: null };
  if (blob.size >= 8 + 37) {
    const tail = await slice(blob, blob.size - 37, blob.size);
    if (tail[0] === OP.footer && isMagic(tail.subarray(29))) {
      const { summaryStart } = parseRecord(OP.footer, new Rd(tail, 9));
      if (summaryStart > 0) {
        for (const [op, rec] of records(await slice(blob, summaryStart, blob.size - 37))) {
          if (op === OP.schema) R.schemas.set(rec.id, rec);
          else if (op === OP.channel) R.channels.set(rec.id, rec);
          else if (op === OP.chunkIndex) R.chunks.push(rec);
          else if (op === OP.statistics) { R.counts = rec.counts; R.start = rec.start; R.end = rec.end; }
        }
      }
    }
  }
  R.indexed = R.chunks.length > 0 && R.channels.size > 0;
  if (R.indexed) {
    R.chunks.sort((a, b) => a.start - b.start);
    for (const c of R.chunks) { R.start = Math.min(R.start, c.start); R.end = Math.max(R.end, c.end); }
  } else {
    // no index: one pass for the channels, their message times and counts
    const times = new Map();
    for await (const m of scan(R, () => true)) {
      R.start = Math.min(R.start, m.logTime); R.end = Math.max(R.end, m.logTime);
      let t = times.get(m.channelId); if (!t) times.set(m.channelId, (t = []));
      t.push(m.logTime);
    }
    R.counts = new Map([...times].map(([k, v]) => [k, v.length]));
    R.seqInfo = { times };
  }
  return R;
}

// every message of the file in order (no index needed); chunks whose time range fails `keepChunk`
// are not decompressed. Records come from slices of the file, never the whole file at once.
async function* scan(R, wantChannel, keepChunk = () => true) {
  const { blob } = R;
  let pos = 8, buf = new Uint8Array(0), bufAt = 8;
  const need = async (a, n) => { // bytes [a, a+n) of the file
    if (a >= bufAt && a + n <= bufAt + buf.length) return buf.subarray(a - bufAt, a - bufAt + n);
    buf = await slice(blob, a, Math.min(blob.size, a + Math.max(n, 8 << 20))); bufAt = a;
    return buf.subarray(0, n);
  };
  while (pos + 9 <= blob.size) {
    const h = await need(pos, 9), op = h[0];
    const len = new DataView(h.buffer, h.byteOffset, 9).getUint32(1, true) + new DataView(h.buffer, h.byteOffset, 9).getUint32(5, true) * 4294967296;
    if (op === OP.footer || op === OP.dataEnd) break;
    if ([OP.schema, OP.channel, OP.message, OP.chunk].includes(op)) {
      if (op === OP.chunk) {
        const head = new Rd(await need(pos + 9, 24));
        const start = head.u64(), end = head.u64();
        if (!keepChunk({ start, end })) { pos += 9 + len; continue; }
      }
      const body = await need(pos + 9, len);
      const rec = parseRecord(op, new Rd(body), len);
      if (op === OP.chunk) yield* chunkMessages(R, rec, wantChannel);
      else if (op === OP.message) { if (wantChannel(rec.channelId)) yield { ...rec, data: rec.data.slice() }; }
      else (op === OP.schema ? R.schemas : R.channels).set(rec.id, rec);
    }
    pos += 9 + len;
  }
}

async function* chunkMessages(R, chunk, wantChannel) {
  const u8 = await decompress(chunk.compression, chunk.records, chunk.size);
  for (const [op, rec] of records(u8)) {
    if (op === OP.schema) { if (!R.schemas.has(rec.id)) R.schemas.set(rec.id, { ...rec, data: rec.data.slice() }); }
    else if (op === OP.channel) { if (!R.channels.has(rec.id)) R.channels.set(rec.id, rec); }
    else if (op === OP.message && wantChannel(rec.channelId)) yield rec;
  }
}

// messages on `channelIds` in the indexed chunks picked by `pick(chunkIndex)`
async function* readChunks(R, list, channelIds) {
  for (const ci of list) {
    const u8 = await slice(R.blob, ci.offset, ci.offset + ci.length);
    const r = new Rd(u8); r.p = 9;
    const rec = parseRecord(OP.chunk, r, u8.length);
    yield* chunkMessages(R, rec, (id) => channelIds.has(id));
  }
}

// ---------------------------------------------------------------- message decoding
export function decoderFor(R, channel) {
  const schema = R.schemas.get(channel.schemaId);
  const enc = channel.messageEncoding;
  if (enc === 'json') return (u8) => JSON.parse(utf8.decode(u8));
  if (!schema) throw new Error(`${channel.topic}: no schema`);
  if (enc === 'cdr' && schema.encoding === 'ros2msg') return rosDecoder(schema.name, utf8.decode(schema.data), false);
  if (enc === 'ros1' && schema.encoding === 'ros1msg') return rosDecoder(schema.name, utf8.decode(schema.data), true);
  if (enc === 'protobuf' && schema.encoding === 'protobuf') return protoDecoder(schema.name, schema.data);
  throw new Error(`${channel.topic}: message encoding "${enc}" (${schema.encoding}) is not supported`);
}

// ROS .msg definitions (main type, then "MSG: pkg/Type" sections) → field lists
const ROS_PRIM = new Set(['bool', 'byte', 'char', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64', 'float32', 'float64', 'string', 'wstring', 'time', 'duration']);
const normType = (t) => t.replace(/\/msg\//, '/');
function parseRosDefs(rootName, text, ros1) {
  const defs = new Map();
  const sections = text.split(/^={10,}\s*$/m);
  sections.forEach((sec, i) => {
    let name = normType(rootName), body = sec;
    if (i > 0) {
      const m = sec.match(/^\s*MSG:\s*(\S+)/m);
      if (!m) return;
      name = normType(m[1]); body = sec.slice(sec.indexOf(m[0]) + m[0].length);
    }
    const pkg = name.includes('/') ? name.split('/')[0] : '';
    const fields = [];
    for (let line of body.split('\n')) {
      line = line.replace(/#.*/, '').trim();
      if (!line) continue;
      const tok = line.split(/\s+/);
      if (tok.length < 2 || tok[1].includes('=') || (tok[2] || '').startsWith('=')) continue; // constant
      const m = tok[0].match(/^([\w/]+)(?:<=\d+)?(\[(?:<=)?(\d*)\])?$/);
      if (!m) throw new Error(`cannot read field "${line}"`);
      let type = normType(m[1]);
      if (!ROS_PRIM.has(type)) {
        if (type === 'Header' && ros1) type = 'std_msgs/Header';
        else if (!type.includes('/')) type = `${pkg}/${type}`;
      }
      fields.push({ name: tok[1], type, array: !!m[2], len: m[3] ? +m[3] : null });
    }
    defs.set(name, fields);
  });
  return defs;
}

// well-known types a schema may leave out
const ROS_BUILTIN = {
  'builtin_interfaces/Time': [{ name: 'sec', type: 'int32' }, { name: 'nanosec', type: 'uint32' }],
  'builtin_interfaces/Duration': [{ name: 'sec', type: 'int32' }, { name: 'nanosec', type: 'uint32' }],
};
function rosDecoder(rootName, text, ros1) {
  const defs = parseRosDefs(rootName, text, ros1), root = normType(rootName);
  for (const [k, v] of Object.entries(ROS_BUILTIN)) if (!defs.has(k)) defs.set(k, v);
  return (u8) => {
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    let p = 0, le = true, base = 0, maxAlign = 8;
    if (!ros1) {
      const kind = u8[1];
      if (kind === 0 || kind === 1) maxAlign = 8; else if (kind === 6 || kind === 7) maxAlign = 4;
      else throw new Error(`CDR encapsulation ${kind} is not supported`);
      le = kind & 1; p = 4; base = 4;
    }
    const align = (n) => { if (!ros1) { n = Math.min(n, maxAlign); p += (n - ((p - base) % n)) % n; } };
    const prim = (t) => {
      switch (t) {
        case 'bool': return !!u8[p++];
        case 'byte': case 'uint8': case 'char': return u8[p++];
        case 'int8': return dv.getInt8(p++);
        case 'int16': align(2); p += 2; return dv.getInt16(p - 2, le);
        case 'uint16': align(2); p += 2; return dv.getUint16(p - 2, le);
        case 'int32': align(4); p += 4; return dv.getInt32(p - 4, le);
        case 'uint32': align(4); p += 4; return dv.getUint32(p - 4, le);
        case 'float32': align(4); p += 4; return dv.getFloat32(p - 4, le);
        case 'float64': align(8); p += 8; return dv.getFloat64(p - 8, le);
        case 'int64': align(8); p += 8; return Number(dv.getBigInt64(p - 8, le));
        case 'uint64': align(8); p += 8; return Number(dv.getBigUint64(p - 8, le));
        case 'string': {
          align(4); const n = dv.getUint32(p, le); p += 4;
          const s = utf8.decode(u8.subarray(p, p + (ros1 ? n : Math.max(0, n - 1)))); p += n; return s;
        }
        case 'time': case 'duration': { const sec = t === 'time' ? dv.getUint32(p, true) : dv.getInt32(p, true); const nsec = t === 'time' ? dv.getUint32(p + 4, true) : dv.getInt32(p + 4, true); p += 8; return { sec, nsec }; }
        default: throw new Error(`type ${t} is not supported`);
      }
    };
    const one = (t) => (ROS_PRIM.has(t) ? prim(t) : msg(t));
    const msg = (t) => {
      const fields = defs.get(t);
      if (!fields) throw new Error(`no definition for ${t}`);
      const o = {};
      for (const f of fields) {
        if (!f.array) { o[f.name] = one(f.type); continue; }
        let n = f.len;
        if (n == null) { align(4); n = dv.getUint32(p, le); p += 4; }
        if (['uint8', 'byte', 'char', 'int8'].includes(f.type)) { o[f.name] = u8.subarray(p, p + n); p += n; continue; }
        const a = new Array(n);
        for (let i = 0; i < n; i++) a[i] = one(f.type);
        o[f.name] = a;
      }
      return o;
    };
    return msg(root);
  };
}

// protobuf: the schema is a FileDescriptorSet; decode generically by field number
function pbFields(u8) { // [fieldNumber, wireType, value]: varints as BigInt, len-delimited as bytes
  const out = []; const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let p = 0;
  const varint = () => { let x = 0n, s = 0n, b; do { b = u8[p++]; x |= BigInt(b & 0x7f) << s; s += 7n; } while (b & 0x80); return x; };
  while (p < u8.length) {
    const key = Number(varint()), f = key >>> 3, wt = key & 7;
    if (wt === 0) out.push([f, wt, varint()]);
    else if (wt === 1) { out.push([f, wt, u8.subarray(p, p + 8)]); p += 8; }
    else if (wt === 2) { const n = Number(varint()); out.push([f, wt, u8.subarray(p, p + n)]); p += n; }
    else if (wt === 5) { out.push([f, wt, u8.subarray(p, p + 4)]); p += 4; }
    else throw new Error('unsupported protobuf wire type ' + wt);
  }
  void dv;
  return out;
}
function protoDecoder(rootName, fdsBytes) {
  const types = new Map(); // full name -> Map(number -> {name, type, typeName, repeated})
  const str = (b) => utf8.decode(b);
  const addMsg = (prefix, bytes) => {
    let name = '', fields = new Map(), nested = [];
    for (const [f, , v] of pbFields(bytes)) {
      if (f === 1) name = str(v);
      else if (f === 2) {
        const fd = {};
        for (const [g, , w] of pbFields(v)) {
          if (g === 1) fd.name = str(w); else if (g === 3) fd.number = Number(w); else if (g === 4) fd.repeated = Number(w) === 3;
          else if (g === 5) fd.type = Number(w); else if (g === 6) fd.typeName = str(w).replace(/^\./, '');
        }
        fields.set(fd.number, fd);
      } else if (f === 3) nested.push(v);
    }
    const full = prefix ? `${prefix}.${name}` : name;
    types.set(full, fields);
    for (const n of nested) addMsg(full, n);
  };
  for (const [f, , file] of pbFields(fdsBytes)) {
    if (f !== 1) continue;
    let pkg = ''; const msgs = [];
    for (const [g, , v] of pbFields(file)) { if (g === 2) pkg = str(v); else if (g === 4) msgs.push(v); }
    for (const m of msgs) addMsg(pkg, m);
  }
  const scalar = (type, wt, v) => {
    if (wt === 0) {
      if (type === 8) return v !== 0n;
      if (type === 17 || type === 18) return Number((v >> 1n) ^ -(v & 1n));
      if (type === 5 || type === 3 || type === 14) return Number(BigInt.asIntN(64, v));
      return Number(v);
    }
    const dv = new DataView(v.buffer, v.byteOffset, v.byteLength);
    if (wt === 1) return type === 1 ? dv.getFloat64(0, true) : type === 16 ? Number(dv.getBigInt64(0, true)) : Number(dv.getBigUint64(0, true));
    return type === 2 ? dv.getFloat32(0, true) : type === 15 ? dv.getInt32(0, true) : dv.getUint32(0, true);
  };
  const decode = (name, bytes) => {
    const fields = types.get(name);
    if (!fields) throw new Error(`no protobuf definition for ${name}`);
    const o = {};
    for (const fd of fields.values()) if (fd.repeated) o[fd.name] = [];
    for (const [num, wt, v] of pbFields(bytes)) {
      const fd = fields.get(num);
      if (!fd) continue;
      let val;
      if (fd.type === 11) val = decode(fd.typeName, v);
      else if (fd.type === 9) val = str(v);
      else if (fd.type === 12) val = v;
      else if (wt === 2) { // packed repeated scalars
        const sub = []; const sz = { 1: 8, 6: 8, 16: 8, 2: 4, 7: 4, 15: 4 }[fd.type];
        if (sz) for (let i = 0; i < v.length; i += sz) sub.push(scalar(fd.type, sz === 8 ? 1 : 5, v.subarray(i, i + sz)));
        else for (const [, , x] of pbFields(packedAsFields(v))) sub.push(scalar(fd.type, 0, x));
        o[fd.name].push(...sub); continue;
      } else val = scalar(fd.type, wt, v);
      if (fd.repeated) o[fd.name].push(val); else o[fd.name] = val;
    }
    return o;
  };
  return (u8) => decode(rootName, u8);
}
// packed varints → re-tag them as field 1 so pbFields can read them
function packedAsFields(u8) {
  const out = [];
  for (let i = 0; i < u8.length;) { out.push(8); do { out.push(u8[i]); } while (u8[i++] & 0x80); }
  return new Uint8Array(out);
}

// ---------------------------------------------------------------- normalised message views
const KINDS = [
  ['tf', /(^|[/.])(TFMessage|FrameTransforms?)$/],
  ['info', /(^|[/.])(CameraInfo|CameraCalibration)$/],
  ['image', /(^|[/.])(CompressedImage|Image|RawImage|CompressedVideo)$/],
];
export function channelKind(R, ch) {
  const name = R.schemas.get(ch.schemaId)?.name || '';
  for (const [k, re] of KINDS) if (re.test(name)) return k;
  return null;
}
const secOf = (s) => (s ? (s.sec ?? s.seconds ?? 0) + (s.nanosec ?? s.nsec ?? s.nanos ?? 0) / 1e9 : 0);
export const stampOf = (m) => secOf(m.header?.stamp ?? m.timestamp);
export const frameIdOf = (m) => m.header?.frame_id ?? m.frame_id ?? '';
const b64 = (s) => (typeof s === 'string' ? Uint8Array.from(atob(s), (c) => c.charCodeAt(0)) : s);

export function tfList(m) {
  return (m.transforms ?? [m]).map((t) => ({
    parent: t.header?.frame_id ?? t.parent_frame_id, child: t.child_frame_id, stamp: stampOf(t),
    t: vec(t.transform?.translation ?? t.translation), q: quat(t.transform?.rotation ?? t.rotation),
  })).filter((x) => x.parent && x.child);
}
const vec = (v) => [v?.x ?? 0, v?.y ?? 0, v?.z ?? 0];
const quat = (q) => { const r = [q?.x ?? 0, q?.y ?? 0, q?.z ?? 0, q?.w ?? 1], n = Math.hypot(...r) || 1; return r.map((x) => x / n); };

export function infoOf(m) {
  const K = m.k ?? m.K, D = [...(m.d ?? m.D ?? [])];
  return { width: m.width, height: m.height, model: String(m.distortion_model || '').toLowerCase(), K: [...(K || [])], D, frameId: frameIdOf(m) };
}

// image message → { mime, bytes } (compressed), { width, height, rgba } (raw) or
// { video: { format, frames: [bytes] } } (one CompressedVideo frame; extractRig puts the frames
// from the last keyframe in front of it)
export function imageOf(m) {
  const data = b64(m.data);
  if (isVideoFormat(m.format)) return { video: { format: videoFormat(m.format), frames: [data] } };
  if (m.format != null && m.encoding == null) {
    const mime = data[0] === 0xff && data[1] === 0xd8 ? 'image/jpeg' : data[0] === 0x89 && data[1] === 0x50 ? 'image/png'
      : data[0] === 0x52 && data[8] === 0x57 ? 'image/webp' : /png/i.test(m.format) ? 'image/png' : 'image/jpeg';
    return { mime, bytes: data };
  }
  return { ...rawToRGBA(m.width, m.height, String(m.encoding).toLowerCase(), m.step, data, m.is_bigendian) };
}

export function rawToRGBA(w, h, enc, step, d, bigEndian = false) {
  const out = new Uint8ClampedArray(w * h * 4);
  const px = (i, r, g, b) => { out[i] = r; out[i + 1] = g; out[i + 2] = b; out[i + 3] = 255; };
  const bayer = enc.match(/^bayer_(rggb|bggr|gbrg|grbg)(8|16)$/);
  for (let y = 0; y < h; y++) {
    const row = y * step;
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      if (enc === 'rgb8') px(o, d[row + 3 * x], d[row + 3 * x + 1], d[row + 3 * x + 2]);
      else if (enc === 'bgr8' || enc === '8uc3') px(o, d[row + 3 * x + 2], d[row + 3 * x + 1], d[row + 3 * x]);
      else if (enc === 'rgba8') px(o, d[row + 4 * x], d[row + 4 * x + 1], d[row + 4 * x + 2]);
      else if (enc === 'bgra8' || enc === '8uc4') px(o, d[row + 4 * x + 2], d[row + 4 * x + 1], d[row + 4 * x]);
      else if (enc === 'mono8' || enc === '8uc1') { const v = d[row + x]; px(o, v, v, v); }
      else if (enc === 'mono16' || enc === '16uc1') { const v = d[row + 2 * x + (bigEndian ? 0 : 1)]; px(o, v, v, v); }
      else if (enc === 'yuv422' || enc === 'uyvy' || enc === 'yuv422_yuy2' || enc === 'yuyv') {
        const q = row + 4 * (x >> 1), yuy2 = enc === 'yuv422_yuy2' || enc === 'yuyv';
        const Y = d[q + (yuy2 ? (x & 1) * 2 : 1 + (x & 1) * 2)], U = d[q + (yuy2 ? 1 : 0)] - 128, V = d[q + (yuy2 ? 3 : 2)] - 128;
        px(o, Y + 1.402 * V, Y - 0.344 * U - 0.714 * V, Y + 1.772 * U);
      } else if (bayer) {
        // the 2x2 cell's colours on every pixel of the cell
        const b = bayer[2] === '16' ? 2 : 1, cx = x & ~1, cy = y & ~1;
        const at = (xx, yy) => d[yy * step + xx * b + (b === 2 && !bigEndian ? 1 : 0)];
        const cell = [at(cx, cy), at(cx + 1, cy), at(cx, cy + 1), at(cx + 1, cy + 1)];
        const pat = bayer[1], ri = pat.indexOf('r'), bi = pat.indexOf('b'), g = (cell[pat.indexOf('g')] + cell[pat.lastIndexOf('g')]) / 2;
        px(o, cell[ri], g, cell[bi]);
      } else throw new Error(`image encoding "${enc}" is not supported`);
    }
  }
  return { width: w, height: h, rgba: out };
}

// ---------------------------------------------------------------- compressed video
// foxglove.CompressedVideo: one frame per message, h264 / h265 as Annex B, vp9 frames, av1 as
// low-overhead OBUs, no B-frames. A frame decodes only after everything since the last keyframe.
export const isVideoFormat = (f) => /^(h264|avc|h265|hevc|vp9|av1)$/i.test(String(f ?? ''));
export const videoFormat = (f) => { f = String(f).toLowerCase(); return f === 'avc' ? 'h264' : f === 'hevc' ? 'h265' : f; };
function annexB(u8) { // NAL units (without start codes)
  const out = [];
  let i = 0, start = -1;
  while (i + 2 < u8.length) {
    if (u8[i] === 0 && u8[i + 1] === 0 && (u8[i + 2] === 1 || (u8[i + 2] === 0 && u8[i + 3] === 1))) {
      if (start >= 0) out.push(u8.subarray(start, i));
      i += u8[i + 2] === 1 ? 3 : 4; start = i;
    } else i++;
  }
  if (start >= 0) out.push(u8.subarray(start));
  return out;
}
const h264Type = (n) => n[0] & 0x1f, h265Type = (n) => (n[0] >> 1) & 0x3f;
const bitAt = (u8, k) => (u8[k >> 3] >> (7 - (k & 7))) & 1;
function av1Obus(u8) { // [{ type, payload }]
  const out = [];
  for (let i = 0; i < u8.length;) {
    const h = u8[i++], type = (h >> 3) & 15;
    if (h & 4) i++; // extension header
    let size = u8.length - i;
    if (h & 2) { size = 0; for (let k = 0; k < 8; k++) { const b = u8[i++]; size |= (b & 0x7f) << (7 * k); if (!(b & 0x80)) break; } }
    out.push({ type, payload: u8.subarray(i, i + size) }); i += size;
  }
  return out;
}
export function isKeyFrame(format, u8) {
  const f = videoFormat(format);
  if (f === 'h264') return annexB(u8).some((n) => h264Type(n) === 5);
  if (f === 'h265') return annexB(u8).some((n) => { const t = h265Type(n); return t >= 16 && t <= 23; });
  if (f === 'vp9') {
    if (u8[0] >> 6 !== 2) return false;
    const pos = (u8[0] & 0x30) === 0x30 ? 5 : 4; // profile 3 has a reserved bit
    return !bitAt(u8, pos) && !bitAt(u8, pos + 1); // not show_existing_frame, frame_type KEY_FRAME
  }
  if (f === 'av1') return av1Obus(u8).some((o) => o.type === 1); // a sequence header comes with every keyframe
  return true;
}
// WebCodecs codec string from the stream's own headers
export function videoCodec(format, u8) {
  const f = videoFormat(format), hx = (x) => x.toString(16).toUpperCase().padStart(2, '0');
  if (f === 'h264') { const s = annexB(u8).find((n) => h264Type(n) === 7); return s ? `avc1.${hx(s[1])}${hx(s[2])}${hx(s[3])}` : 'avc1.640033'; }
  if (f === 'h265') {
    const n = annexB(u8).find((x) => h265Type(x) === 33);
    if (!n) return 'hev1.1.6.L153.B0';
    const s = []; // drop emulation prevention bytes
    for (let i = 0; i < Math.min(n.length, 40); i++) { if (i >= 2 && n[i] === 3 && n[i - 1] === 0 && n[i - 2] === 0) continue; s.push(n[i]); }
    const space = s[3] >> 6, tier = (s[3] >> 5) & 1, prof = s[3] & 31;
    let compat = (s[4] << 24 | s[5] << 16 | s[6] << 8 | s[7]) >>> 0, rev = 0;
    for (let i = 0; i < 32; i++) { rev = (rev << 1 | (compat & 1)) >>> 0; compat >>>= 1; }
    const cons = s.slice(8, 14); while (cons.length > 1 && !cons[cons.length - 1]) cons.pop();
    return `hev1.${['', 'A', 'B', 'C'][space]}${prof}.${rev.toString(16).toUpperCase()}.${tier ? 'H' : 'L'}${s[14]}.${cons.map((b) => b.toString(16).toUpperCase()).join('.')}`;
  }
  if (f === 'vp9') { const prof = ((u8[0] >> 5) & 1) | ((u8[0] >> 3) & 2); return `vp09.0${prof}.41.${prof >= 2 ? '10' : '08'}`; }
  if (f === 'av1') {
    const sh = av1Obus(u8).find((o) => o.type === 1), prof = sh ? sh.payload[0] >> 5 : 0;
    const depth = sh && prof === 2 ? '10' : '08';
    return `av01.${prof}.08M.${depth}`;
  }
  return f;
}

// ---------------------------------------------------------------- transforms
const qmul = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const qinv = (q) => [-q[0], -q[1], -q[2], q[3]];
const qrot = (q, v) => { const r = qmul(qmul(q, [...v, 0]), qinv(q)); return [r[0], r[1], r[2]]; };
const compose = (A, B) => ({ q: qmul(A.q, B.q), t: qrot(A.q, B.t).map((x, i) => x + A.t[i]) }); // A ∘ B
const invert = (A) => { const q = qinv(A.q); return { q, t: qrot(q, A.t).map((x) => -x) }; };
function slerp(a, b, u) {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  if (d < 0) { b = b.map((x) => -x); d = -d; }
  if (d > 0.9995) { const r = a.map((x, i) => x + u * (b[i] - x)), n = Math.hypot(...r); return r.map((x) => x / n); }
  const th = Math.acos(d), s = Math.sin(th);
  return a.map((x, i) => (Math.sin((1 - u) * th) * x + Math.sin(u * th) * b[i]) / s);
}

// a tf tree: static edges and timed edges (child → parent), looked up at a time
export class TfBuffer {
  constructor() { this.edges = new Map(); this.maxGap = 0; }
  add({ parent, child, stamp, t, q }, isStatic) {
    let e = this.edges.get(child);
    if (!e || e.parent !== parent) { e = { parent, isStatic, list: [] }; this.edges.set(child, e); }
    if (isStatic) { e.isStatic = true; e.list = [{ stamp, t, q }]; return; }
    const L = e.list;
    if (!L.length || stamp > L[L.length - 1].stamp) L.push({ stamp, t, q });
    else { let i = L.findIndex((x) => x.stamp >= stamp); if (L[i].stamp === stamp) L[i] = { stamp, t, q }; else L.splice(i, 0, { stamp, t, q }); }
  }
  frames() { const s = new Set(); for (const [c, e] of this.edges) { s.add(c); s.add(e.parent); } return [...s].sort(); }
  chain(f) { const out = [f]; const seen = new Set([f]); while (this.edges.has(f)) { f = this.edges.get(f).parent; if (seen.has(f)) break; seen.add(f); out.push(f); } return out; }
  connected(a, b) { const A = new Set(this.chain(a)); return this.chain(b).some((f) => A.has(f)); }
  dynamicBetween(a, b) { // does the path between two frames have a timed edge?
    const A = this.chain(a), B = this.chain(b), common = A.find((f) => B.includes(f));
    if (common == null) return false;
    const walk = (C) => C.slice(0, C.indexOf(common)).some((f) => !this.edges.get(f).isStatic);
    return walk(A) || walk(B);
  }
  edgeAt(e, time) {
    const L = e.list;
    if (e.isStatic || L.length === 1) { if (!e.isStatic) this.maxGap = Math.max(this.maxGap, Math.abs(L[0].stamp - time)); return L[0]; }
    let lo = 0, hi = L.length - 1;
    if (time <= L[0].stamp) { this.maxGap = Math.max(this.maxGap, L[0].stamp - time); return L[0]; }
    if (time >= L[hi].stamp) { this.maxGap = Math.max(this.maxGap, time - L[hi].stamp); return L[hi]; }
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (L[m].stamp <= time) lo = m; else hi = m; }
    const a = L[lo], b = L[hi], u = (time - a.stamp) / (b.stamp - a.stamp);
    this.maxGap = Math.max(this.maxGap, Math.min(time - a.stamp, b.stamp - time));
    return { t: a.t.map((x, i) => x + u * (b.t[i] - x)), q: slerp(a.q, b.q, u) };
  }
  // pose of `source` in `target` (maps source coordinates to target coordinates)
  lookup(target, source, time) {
    const A = this.chain(target), B = this.chain(source), common = A.find((f) => B.includes(f));
    if (common == null) return null;
    const up = (C) => { let T = { q: [0, 0, 0, 1], t: [0, 0, 0] }; for (const f of C.slice(0, C.indexOf(common))) T = compose(this.edgeAt(this.edges.get(f), time), T); return T; };
    return compose(invert(up(A)), up(B));
  }
}

// ---------------------------------------------------------------- topic picking and extraction
const GENERIC = /^(image|img|video)(_\w+)?$|^compressed\w*$|^raw$|^theora$|^(h264|h265|hevc|vp9|av1)$/i;
function topicParts(topic) {
  const seg = topic.split('/').filter(Boolean);
  while (seg.length > 1 && GENERIC.test(seg[seg.length - 1])) seg.pop();
  return seg;
}
export function cameraNameOf(topic) {
  let seg = topicParts(topic);
  if (seg.length > 1 && /^(cameras?|sensors?|cam)$/i.test(seg[0])) seg = seg.slice(1);
  return seg.join('_').replace(/[^\w.-]+/g, '_') || 'camera';
}

const RIG_NAMES = ['base_link', 'base_footprint', 'vehicle', 'ego_vehicle', 'ego', 'base', 'body', 'rig'];
const WORLD_NAMES = ['map', 'odom', 'world', 'earth'];

// what is in the file: camera topics with their calibration topic, the tf frames, and guesses
export async function inspectMcap(R) {
  const chans = [...R.channels.values()].map((ch) => ({
    id: ch.id, topic: ch.topic, schema: R.schemas.get(ch.schemaId)?.name || '', encoding: ch.messageEncoding,
    count: R.counts.get(ch.id) ?? null, kind: channelKind(R, ch),
  })).sort((a, b) => a.topic.localeCompare(b.topic));
  const images = chans.filter((c) => c.kind === 'image'), infos = chans.filter((c) => c.kind === 'info'), tfs = chans.filter((c) => c.kind === 'tf');
  const tf = new TfBuffer(), first = new Map(); // channel id -> first decoded message
  const dec = new Map(chans.map((c) => [c.id, null]));
  const decode = (m) => { let d = dec.get(m.channelId); if (!d) dec.set(m.channelId, (d = decoderFor(R, R.channels.get(m.channelId)))); return d(m.data); };
  const want = new Set([...infos, ...tfs, ...images].map((c) => c.id));
  const errors = [];
  const take = (m) => {
    const c = chans.find((x) => x.id === m.channelId);
    try {
      const msg = decode(m);
      if (c.kind === 'tf') for (const t of tfList(msg)) tf.add(t, /tf_static/.test(c.topic));
      else if (!first.has(c.id)) first.set(c.id, c.kind === 'info' ? infoOf(msg) : { frameId: frameIdOf(msg), stamp: stampOf(msg), format: msg.format ?? msg.encoding });
    } catch (e) { if (!errors.some((x) => x.startsWith(c.topic))) errors.push(`${c.topic}: ${e.message}`); }
  };
  if (R.indexed) {
    // static tf (all of it), and the first chunk of every other channel we care about
    const pick = new Set();
    for (const c of chans) {
      if (!want.has(c.id)) continue;
      const isStatic = c.kind === 'tf' && /tf_static/.test(c.topic);
      for (const ci of R.chunks) if (ci.channels.has(c.id)) { pick.add(ci); if (!isStatic) break; }
    }
    for await (const m of readChunks(R, R.chunks.filter((ci) => pick.has(ci)), want)) take(m);
  } else {
    for await (const m of scan(R, (id) => want.has(id))) {
      const c = chans.find((x) => x.id === m.channelId);
      if (c.kind === 'image' && first.has(c.id)) continue;
      take(m);
    }
  }
  // camera_info topic for each image topic: the longest shared topic prefix, else the same frame id
  const cams = images.map((c) => {
    const parts = topicParts(c.topic);
    let best = null, bestN = 0;
    for (const i of infos) {
      const ip = i.topic.split('/').filter(Boolean);
      let n = 0; while (n < parts.length && n < ip.length && parts[n] === ip[n]) n++;
      if (n > bestN) { bestN = n; best = i; }
    }
    const fid = first.get(c.id)?.frameId;
    if (!best && fid) best = infos.find((i) => first.get(i.id)?.frameId === fid) || null;
    const depth = /depth|disparity|thermal|ir\b|infra/i.test(c.topic) || /16uc1|32fc1|compresseddepth/i.test(first.get(c.id)?.format || '');
    return { ...c, name: cameraNameOf(c.topic), info: best?.id ?? null, frameId: fid || first.get(best?.id)?.frameId || '', use: !depth };
  });
  const seen = new Map();
  for (const c of cams) { const n = seen.get(c.name) || 0; seen.set(c.name, n + 1); if (n) c.name += `_${n + 1}`; }
  const frames = tf.frames();
  const camFrames = cams.filter((c) => c.use && c.frameId).map((c) => c.frameId);
  const reaches = (f) => camFrames.every((cf) => tf.connected(f, cf));
  let rig = RIG_NAMES.find((n) => frames.includes(n) && reaches(n));
  if (!rig && camFrames.length) { // lowest frame above every camera
    const ch = tf.chain(camFrames[0]);
    rig = ch.find((f) => camFrames.every((cf) => tf.chain(cf).includes(f)) && !camFrames.includes(f)) || ch[ch.length - 1];
  }
  const world = pickWorld(tf, rig);
  return { chans, cams, infos, tfs, tf, frames, first, rig: rig || '', world, errors, ground: groundGuess(tf, rig) };
}
export function pickWorld(tf, rig) {
  if (!rig) return '';
  const frames = tf.frames();
  return WORLD_NAMES.find((n) => frames.includes(n) && tf.connected(n, rig) && tf.dynamicBetween(n, rig))
    || tf.chain(rig).slice(1).find((f) => tf.dynamicBetween(f, rig)) || '';
}
// ground height in the rig frame: from a base_footprint frame (on the ground by convention)
export function groundGuess(tf, rig) {
  if (!rig || rig === 'base_footprint' || !tf.frames().includes('base_footprint') || !tf.connected(rig, 'base_footprint') || tf.dynamicBetween(rig, 'base_footprint')) return null;
  return tf.lookup(rig, 'base_footprint', 0).t[2];
}

// nanoseconds of a camera's messages: [first, last]
function channelSpan(R, id) {
  if (R.seqInfo) { const t = R.seqInfo.times.get(id) || []; return t.length ? [Math.min(...t), Math.max(...t)] : null; }
  const cs = R.chunks.filter((ci) => ci.channels.has(id));
  return cs.length ? [Math.min(...cs.map((c) => c.start)), Math.max(...cs.map((c) => c.end))] : null;
}
export function cameraSpan(R, cams) {
  let a = Infinity, b = -Infinity;
  for (const c of cams) { const s = channelSpan(R, c.id); if (s) { a = Math.min(a, s[0]); b = Math.max(b, s[1]); } }
  return isFinite(a) ? [a, b] : [R.start, R.end];
}

const r6 = (x) => Math.round(x * 1e6) / 1e6, r9 = (x) => Math.round(x * 1e9) / 1e9;
const poseJson = (T) => ({ position: T.t.map(r6), quaternion_wxyz: [T.q[3], T.q[0], T.q[1], T.q[2]].map(r9) });

// opts: { cams: [{id, name, info, frameId}], rig, world, ground, axes: 'opencv'|'ros', count, from, to (ns) }
// → { calibration, files: [{ name, image }] } where image is { mime, bytes } or { width, height, rgba }
export async function extractRig(R, ins, opts, progress = () => {}) {
  const cams = opts.cams;
  if (!cams.length) throw new Error('pick at least one camera topic');
  const warnings = [];
  const n = Math.max(1, Math.round(opts.count) || 1);
  const from = opts.from ?? R.start, to = opts.to ?? R.end;
  const targets = Array.from({ length: n }, (_, k) => (n === 1 ? from : from + (k * (to - from)) / (n - 1)));
  const tf = ins.tf;
  const tfIds = new Set(ins.tfs.map((c) => c.id)), camIds = new Set(cams.map((c) => c.id));
  const infoOfCam = new Map(cams.map((c) => [c.id, ins.first.get(c.info)]));
  for (const c of cams) if (!infoOfCam.get(c.id)) throw new Error(`${c.name}: no calibration (camera_info) topic`);
  const best = targets.map(() => new Map()); // frame k: camera id -> {dt, m}
  const offer = (m) => {
    for (let k = 0; k < n; k++) {
      const dt = Math.abs(m.logTime - targets[k]), cur = best[k].get(m.channelId);
      if (!cur || dt < cur.dt) best[k].set(m.channelId, { dt, m: { ...m, data: m.data.slice() } });
    }
  };
  const decoders = new Map();
  const decode = (m) => { let d = decoders.get(m.channelId); if (!d) decoders.set(m.channelId, (d = decoderFor(R, R.channels.get(m.channelId)))); return d(m.data); };
  const takeTf = (m) => { const c = ins.tfs.find((x) => x.id === m.channelId); for (const t of tfList(decode(m))) tf.add(t, /tf_static/.test(c.topic)); };
  const want = new Set([...tfIds, ...camIds]);
  // video topics: a frame needs every frame since the last keyframe
  const videoIds = new Set(cams.filter((c) => isVideoFormat(ins.first.get(c.id)?.format)).map((c) => c.id));
  const videoData = (m) => { const v = decode(m); return { format: videoFormat(v.format), data: b64(v.data).slice() }; };
  if (R.indexed) {
    const pick = new Set();
    const W = 0.5e9;
    for (const T of targets) {
      for (const c of cams) {
        const cs = R.chunks.filter((ci) => ci.channels.has(c.id));
        const over = cs.filter((ci) => ci.start <= T && ci.end >= T);
        const before = cs.filter((ci) => ci.end < T).pop(), after = cs.find((ci) => ci.start > T);
        for (const ci of over.length ? over : [before, after]) if (ci) pick.add(ci);
      }
      for (const ci of R.chunks) if (ci.start <= T + W && ci.end >= T - W && [...tfIds].some((id) => ci.channels.has(id))) pick.add(ci);
    }
    const list = R.chunks.filter((ci) => pick.has(ci));
    let i = 0;
    for (const ci of list) {
      progress(i++ / list.length);
      for await (const m of readChunks(R, [ci], want)) {
        if (tfIds.has(m.channelId)) takeTf(m); else offer(m);
      }
    }
  } else {
    // keep only the messages nearest to the targets: their times are known from the first pass
    const keep = new Set();
    for (const c of cams) {
      const ts = R.seqInfo.times.get(c.id) || [];
      for (const T of targets) { let bi = -1, bd = Infinity; ts.forEach((t, i) => { if (Math.abs(t - T) < bd) { bd = Math.abs(t - T); bi = i; } }); if (bi >= 0) keep.add(`${c.id}:${ts[bi]}`); }
    }
    let i = 0;
    const gop = new Map(); // video channel -> frames since its last keyframe
    for await (const m of scan(R, (id) => want.has(id))) {
      if (++i % 200 === 0) progress(Math.min(0.99, (m.logTime - R.start) / Math.max(1, R.end - R.start)));
      if (tfIds.has(m.channelId)) { takeTf(m); continue; }
      const kept = keep.has(`${m.channelId}:${m.logTime}`);
      if (videoIds.has(m.channelId)) {
        const { format, data } = videoData(m);
        if (isKeyFrame(format, data) || !gop.has(m.channelId)) gop.set(m.channelId, []);
        gop.get(m.channelId).push(data);
        if (kept) offer({ ...m, run: gop.get(m.channelId).slice() });
      } else if (kept) offer(m);
    }
  }
  progress(1);

  // the frames from the last keyframe up to a chosen video message: read further back until one is found
  const videoRun = async (id, tEnd) => {
    const cs = R.chunks.filter((ci) => ci.channels.has(id));
    for (let L = 2e9; ; L *= 4) {
      const lo = tEnd - L, msgs = [];
      for await (const m of readChunks(R, cs.filter((ci) => ci.end >= lo && ci.start <= tEnd), new Set([id]))) if (m.logTime >= lo && m.logTime <= tEnd) msgs.push(m);
      msgs.sort((a, b) => a.logTime - b.logTime);
      const fr = msgs.map(videoData);
      for (let i = fr.length - 1; i >= 0; i--) if (isKeyFrame(fr[i].format, fr[i].data)) return fr.slice(i).map((x) => x.data);
      if (lo <= cs[0].start) return fr.map((x) => x.data); // no keyframe before it: from the start
    }
  };

  // decode the chosen images, then poses
  const frames = [], files = [];
  const rig = opts.rig, world = opts.world;
  const ext = (img) => (img.mime === 'image/png' ? 'png' : img.mime === 'image/webp' ? 'webp' : 'jpg'); // raw images become JPEGs
  const pose = (stamp) => (world ? tf.lookup(world, rig, stamp) : { q: [0, 0, 0, 1], t: [0, 0, 0] });
  tf.maxGap = 0;
  const camRows = new Map();
  for (let k = 0; k < n; k++) {
    const fname = `t${k}`, images = {}, stamps = {};
    for (const c of cams) {
      const hit = best[k].get(c.id);
      if (!hit) { warnings.push(`${c.name}: no image near frame ${k}`); continue; }
      const msg = decode(hit.m);
      const st = stampOf(msg) || hit.m.logTime / 1e9;
      const img = imageOf(msg);
      if (img.video) {
        img.video.frames = hit.m.run || await videoRun(c.id, hit.m.logTime);
        if (img.video.frames.length > 600) warnings.push(`${c.name}: frame ${k} needs ${img.video.frames.length} video frames decoded (keyframes are far apart)`);
      }
      const path = `images/${fname}/${c.name}.${ext(img)}`;
      files.push({ name: path, image: img });
      images[c.name] = path; stamps[c.name] = st;
      if (!camRows.has(c.name)) {
        const fid = frameIdOf(msg) || c.frameId;
        const T = tf.lookup(rig, fid, st);
        if (!T) throw new Error(`${c.name}: no transform from "${fid}" to "${rig}" in the tf topics`);
        const I = infoOfCam.get(c.id);
        camRows.set(c.name, { c, T, I, fid });
      }
    }
    if (!Object.keys(images).length) continue;
    const ref = stamps[cams.find((c) => stamps[c.name] != null).name];
    const P = pose(ref);
    if (!P) throw new Error(`no transform from "${rig}" to "${world}" in the tf topics`);
    const f = { name: fname, time: r6(ref), pose: poseJson(P), images };
    if (world) {
      const cp = {};
      for (const [name, st] of Object.entries(stamps)) if (Math.abs(st - ref) > 1e-3) cp[name] = poseJson(pose(st));
      if (Object.keys(cp).length) f.camera_poses = cp;
    }
    frames.push(f);
  }
  if (!frames.length) throw new Error('no images found for the chosen topics');
  if (world && tf.maxGap > 0.25) warnings.push(`the vehicle pose (tf ${world} → ${rig}) is up to ${tf.maxGap.toFixed(2)} s away from an image; poses are held at the nearest one`);

  const cameras = [...camRows.values()].map(({ c, T, I }) => {
    const K = I.K, model = /equidistant|fisheye|kannala/.test(I.model) ? 'fisheye' : 'pinhole';
    if (!K || K.length < 9 || !(K[0] > 0)) throw new Error(`${c.name}: the camera_info has no intrinsics (K)`);
    const D = model === 'fisheye' ? I.D.slice(0, 4) : I.D;
    return {
      name: c.name, image: frames[0].images[c.name] || Object.values(frames.find((f) => f.images[c.name])?.images || {})[0],
      width: I.width, height: I.height,
      intrinsics: { model, fx: K[0], fy: K[4], cx: K[2], cy: K[5], distortion: D.length ? D : [0, 0, 0, 0, 0] },
      extrinsics: { type: 'camera_to_world', camera_frame: opts.axes === 'ros' ? 'ros' : 'opencv', translation: T.t.map(r6), quaternion_wxyz: [T.q[3], T.q[0], T.q[1], T.q[2]].map(r9) },
      source: { topic: c.topic, frame_id: c.frameId },
    };
  });
  const calibration = {
    world_up: 'z', ground_height: r6(opts.ground || 0),
    source: { mcap: opts.fileName || 'recording.mcap', rig_frame: rig, world_frame: world || null },
    cameras,
  };
  if (n > 1 || world) calibration.frames = frames;
  if (!world && n > 1) warnings.push('no odometry frame: every frame uses the same vehicle pose (fine only if the vehicle stands still)');
  return { calibration, files, warnings };
}
