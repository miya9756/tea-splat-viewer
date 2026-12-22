// A Zstandard decompressor (RFC 8878): frames without dictionaries, every block type, Huffman and FSE.
//
// It is written for the packets of a .tgs file, which TEA compresses with python-zstandard, but it reads any frame
// without a dictionary. Skippable frames are skipped; a content checksum is not verified (a .tgs part carries its
// own SHA-256 and a TEA packet its own CRC-32 over the compressed bytes).
//
// decompress(bytes, maxSize) -> Uint8Array
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

const MAGIC = 0xfd2fb528;
const BLOCK_MAX = 1 << 17;

class ZstdError extends Error {}
function fail(message) { throw new ZstdError('zstd: ' + message); }

function highBit(v) { return 31 - Math.clz32(v); }

// ---- forward bit reader (FSE table descriptions) -----------------------------------------------------------------------
class ForwardBits {
  constructor(src, start, end) { this.src = src; this.pos = start * 8; this.end = end * 8; }
  peek(n) {               // n <= 24
    let v = 0;
    const p = this.pos, b = p >> 3;
    for (let i = 0; i < 4; i++) v |= (b + i < this.end / 8 ? this.src[b + i] : 0) << (8 * i);
    return (v >>> (p & 7)) & ((1 << n) - 1);
  }
  skip(n) { this.pos += n; }
}

// ---- backward bit reader (Huffman and FSE streams) ---------------------------------------------------------------------
// Bits are read from the end of the stream, most significant first, after the padding up to and including the
// highest set bit of the last byte. Reading past the start yields zero bits; ``left`` turns negative.
class BackwardBits {
  constructor(src, start, end) {
    if (end <= start) fail('empty bitstream');
    const last = src[end - 1];
    if (last === 0) fail('bitstream without its end marker');
    this.src = src; this.start = start;
    this.left = (end - start - 1) * 8 + highBit(last);
  }
  // the n bits below ``left`` (n <= 24), zero-filled below the start
  bitsAt(left, n) {
    const from = left - n;
    if (left <= 0) return 0;
    if (from < 0) return this.bitsAt(left, left) << -from;
    const b = this.start + (from >> 3), s = this.src;
    const v = s[b] | (s[b + 1] << 8) | (s[b + 2] << 16) | (s[b + 3] << 24);
    return (v >>> (from & 7)) & ((1 << n) - 1);
  }
  read(n) {
    if (n === 0) return 0;
    if (n > 24) { const hi = this.read(n - 16); return hi * 65536 + this.read(16); }
    const v = this.bitsAt(this.left, n);
    this.left -= n;
    return v;
  }
  peek(n) { return this.bitsAt(this.left, n); }
}

// ---- FSE ---------------------------------------------------------------------------------------------------------------
// The normalized counts of an FSE table description; returns {norm, log, bytes}.
function readCounts(src, start, end, maxSymbol, maxLog) {
  const r = new ForwardBits(src, start, end + 4);
  const log = r.peek(4) + 5;
  r.skip(4);
  if (log > maxLog) fail('FSE accuracy too large');
  let remaining = (1 << log) + 1, threshold = 1 << log, bits = log + 1, symbol = 0, previousZero = false;
  const norm = new Int16Array(maxSymbol + 1);
  while (remaining > 1 && symbol <= maxSymbol) {
    if (previousZero) {
      let n = symbol;
      for (;;) {
        const repeat = r.peek(2);
        r.skip(2);
        n += repeat;
        if (repeat !== 3) break;
      }
      if (n > maxSymbol + 1) fail('FSE zero run too long');
      symbol = n;
      if (symbol > maxSymbol) break;
    }
    const max = 2 * threshold - 1 - remaining;
    let count;
    const low = r.peek(bits - 1);
    if (low < max) { count = low; r.skip(bits - 1); }
    else {
      count = r.peek(bits);
      if (count >= threshold) count -= max;
      r.skip(bits);
    }
    count -= 1;
    remaining -= count < 0 ? -count : count;
    norm[symbol++] = count;
    previousZero = count === 0;
    while (remaining < threshold) { bits--; threshold >>= 1; }
  }
  if (remaining !== 1) fail('FSE counts do not sum to the table');
  const bytes = ((r.pos - start * 8) + 7) >> 3;
  if (start + bytes > end) fail('FSE table description overruns its section');
  return { norm: norm.subarray(0, symbol), log, bytes };
}

// Decoding table: per state the symbol, the bits to read and the base of the next state.
function buildTable(norm, log) {
  const size = 1 << log, symbol = new Uint8Array(size), nbBits = new Uint8Array(size), base = new Uint16Array(size);
  const next = new Uint16Array(norm.length);
  let high = size - 1;
  for (let s = 0; s < norm.length; s++) {
    if (norm[s] === -1) { symbol[high--] = s; next[s] = 1; } else next[s] = norm[s];
  }
  const step = (size >> 1) + (size >> 3) + 3, mask = size - 1;
  let pos = 0;
  for (let s = 0; s < norm.length; s++) {
    for (let i = 0; i < norm[s]; i++) {
      symbol[pos] = s;
      do pos = (pos + step) & mask; while (pos > high);
    }
  }
  if (pos !== 0) fail('FSE table spread is inconsistent');
  for (let u = 0; u < size; u++) {
    const s = symbol[u], n = next[s]++;
    const b = log - highBit(n);
    nbBits[u] = b;
    base[u] = (n << b) - size;
  }
  return { symbol, nbBits, base, log };
}

function rleTable(s) {
  return { symbol: Uint8Array.of(s), nbBits: Uint8Array.of(0), base: Uint16Array.of(0), log: 0 };
}

// ---- Huffman -----------------------------------------------------------------------------------------------------------
// Reads a Huffman tree description; returns {table: {symbol, nbBits}, log, bytes}.
function readHuffman(src, start, end) {
  const header = src[start];
  let weights, bytes;
  if (header < 128) {
    bytes = 1 + header;
    if (start + bytes > end) fail('Huffman weights overrun the literals');
    const { norm, log, bytes: used } = readCounts(src, start + 1, start + bytes, 255, 6);
    const table = buildTable(norm, log);
    const bits = new BackwardBits(src, start + 1 + used, start + bytes);
    const out = [];
    let s1 = bits.read(log), s2 = bits.read(log);
    const decode = (state) => {
      const sym = table.symbol[state];
      return [sym, table.base[state] + bits.read(table.nbBits[state])];
    };
    for (;;) {
      if (out.length > 255) fail('too many Huffman weights');
      let sym;
      [sym, s1] = decode(s1); out.push(sym);
      if (bits.left < 0) { out.push(table.symbol[s2]); break; }
      [sym, s2] = decode(s2); out.push(sym);
      if (bits.left < 0) { out.push(table.symbol[s1]); break; }
    }
    weights = out;
  } else {
    const count = header - 127;
    bytes = 1 + ((count + 1) >> 1);
    if (start + bytes > end) fail('Huffman weights overrun the literals');
    weights = [];
    for (let i = 0; i < count; i++) {
      const b = src[start + 1 + (i >> 1)];
      weights.push(i & 1 ? b & 15 : b >> 4);
    }
  }
  let total = 0;
  for (const w of weights) { if (w > 11) fail('Huffman weight too large'); if (w) total += 1 << (w - 1); }
  if (total === 0) fail('Huffman weights are all zero');
  const log = highBit(total) + 1;
  const rest = (1 << log) - total;
  if (rest & (rest - 1)) fail('Huffman weights do not complete a tree');
  weights.push(highBit(rest) + 1);
  if (log > 11) fail('Huffman table too deep');
  const counts = new Uint32Array(log + 2);
  for (const w of weights) counts[w]++;
  const start2 = new Uint32Array(log + 2);
  let next = 0;
  for (let w = 1; w <= log; w++) { start2[w] = next; next += counts[w] << (w - 1); }
  const size = 1 << log, symbol = new Uint8Array(size), nbBits = new Uint8Array(size);
  for (let s = 0; s < weights.length; s++) {
    const w = weights[s];
    if (!w) continue;
    const length = 1 << (w - 1), at = start2[w];
    symbol.fill(s, at, at + length);
    nbBits.fill(log + 1 - w, at, at + length);
    start2[w] += length;
  }
  return { table: { symbol, nbBits }, log, bytes };
}

function huffmanStream(src, start, end, huf, out, at, count) {
  const bits = new BackwardBits(src, start, end), { symbol, nbBits } = huf.table, log = huf.log;
  for (let i = 0; i < count; i++) {
    const v = bits.peek(log);
    out[at + i] = symbol[v];
    bits.left -= nbBits[v];
  }
  if (bits.left !== 0) fail('Huffman stream not consumed exactly');
}

// ---- sequences ---------------------------------------------------------------------------------------------------------
const LL_BASE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256,
  512, 1024, 2048, 4096, 8192, 16384, 32768, 65536];
const LL_BITS = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13,
  14, 15, 16];
const ML_BASE = [];
const ML_BITS = [];
for (let c = 0; c < 32; c++) { ML_BASE.push(c + 3); ML_BITS.push(0); }
[[35, 1], [37, 1], [39, 1], [41, 1], [43, 2], [47, 2], [51, 3], [59, 3], [67, 4], [83, 4], [99, 5], [131, 7], [259, 8],
  [515, 9], [1027, 10], [2051, 11], [4099, 12], [8195, 13], [16387, 14], [32771, 15], [65539, 16]].forEach(([b, n]) => {
  ML_BASE.push(b); ML_BITS.push(n);
});
const LL_DEFAULT = buildTable(Int16Array.from([4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2,
  2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1]), 6);
const ML_DEFAULT = buildTable(Int16Array.from([1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1]), 6);
const OF_DEFAULT = buildTable(Int16Array.from([1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  -1, -1, -1, -1, -1]), 5);

function readTable(src, at, end, mode, defaults, maxSymbol, maxLog, previous, name) {
  if (mode === 0) return { table: defaults, bytes: 0 };
  if (mode === 1) {
    if (at >= end) fail('truncated RLE table');
    if (src[at] > maxSymbol) fail(name + ' RLE symbol out of range');
    return { table: rleTable(src[at]), bytes: 1 };
  }
  if (mode === 2) {
    const { norm, log, bytes } = readCounts(src, at, end, maxSymbol, maxLog);
    return { table: buildTable(norm, log), bytes };
  }
  if (!previous) fail(name + ' table repeated before it was defined');
  return { table: previous, bytes: 0 };
}

// ---- one frame ---------------------------------------------------------------------------------------------------------
function decodeFrame(src, at, out, written, maxSize) {
  const fhd = src[at++];
  const fcsFlag = fhd >> 6, single = (fhd >> 5) & 1, checksum = (fhd >> 2) & 1, dictFlag = fhd & 3;
  if (fhd & 8) fail('reserved frame header bit set');
  if (!single) at++;                                   // window descriptor: the whole frame is kept, so unused
  const dictBytes = [0, 1, 2, 4][dictFlag];
  let dict = 0;
  for (let i = 0; i < dictBytes; i++) dict += src[at + i] * 2 ** (8 * i);
  if (dict) fail('frames with a dictionary are not supported');
  at += dictBytes;
  const fcsBytes = [single ? 1 : 0, 2, 4, 8][fcsFlag];
  let content = -1;
  if (fcsBytes) {
    content = 0;
    for (let i = 0; i < fcsBytes; i++) content += src[at + i] * 2 ** (8 * i);
    if (fcsBytes === 2) content += 256;
    at += fcsBytes;
  }
  const begin = written;
  const state = { huf: null, ll: null, of: null, ml: null, rep: [1, 4, 8] };
  for (;;) {
    if (at + 3 > src.length) fail('truncated block header');
    const h = src[at] | (src[at + 1] << 8) | (src[at + 2] << 16);
    at += 3;
    const last = h & 1, type = (h >> 1) & 3, size = h >>> 3;
    if (type === 0) {
      if (at + size > src.length) fail('truncated raw block');
      out = ensure(out, written + size, maxSize);
      out.set(src.subarray(at, at + size), written);
      written += size; at += size;
    } else if (type === 1) {
      if (at >= src.length) fail('truncated RLE block');
      out = ensure(out, written + size, maxSize);
      out.fill(src[at], written, written + size);
      written += size; at += 1;
    } else if (type === 2) {
      if (size > BLOCK_MAX || at + size > src.length) fail('compressed block too large or truncated');
      [out, written] = decodeBlock(src, at, at + size, out, written, begin, state, maxSize);
      at += size;
    } else fail('reserved block type');
    if (last) break;
  }
  if (checksum) at += 4;
  if (content >= 0 && written - begin !== content) fail('frame content size differs from the decoded size');
  return [out, written, at];
}

function ensure(out, need, maxSize) {
  if (need > maxSize) fail('decompressed size exceeds the limit');
  if (need <= out.length) return out;
  const grown = new Uint8Array(Math.min(maxSize, Math.max(need, out.length * 2, 1 << 16)));
  grown.set(out);
  return grown;
}

function decodeBlock(src, at, end, out, written, begin, state, maxSize) {
  // literals section
  const b0 = src[at], ltype = b0 & 3, sf = (b0 >> 2) & 3;
  let regen, csize = 0, streams = 1, header;
  if (ltype < 2) {
    if (sf === 0 || sf === 2) { regen = b0 >> 3; header = 1; }
    else if (sf === 1) { regen = (b0 >> 4) | (src[at + 1] << 4); header = 2; }
    else { regen = (b0 >> 4) | (src[at + 1] << 4) | (src[at + 2] << 12); header = 3; }
  } else {
    const b1 = src[at + 1], b2 = src[at + 2];
    if (sf <= 1) {
      streams = sf === 0 ? 1 : 4; header = 3;
      regen = (b0 >> 4) | ((b1 & 0x3f) << 4); csize = (b1 >> 6) | (b2 << 2);
    } else if (sf === 2) {
      streams = 4; header = 4;
      regen = (b0 >> 4) | (b1 << 4) | ((b2 & 3) << 12); csize = (b2 >> 2) | (src[at + 3] << 6);
    } else {
      streams = 4; header = 5;
      regen = (b0 >> 4) | (b1 << 4) | ((b2 & 0x3f) << 12); csize = (b2 >> 6) | (src[at + 3] << 2) | (src[at + 4] << 10);
    }
  }
  if (regen > BLOCK_MAX) fail('literals exceed a block');
  at += header;
  let literals;
  if (ltype === 0) {
    if (at + regen > end) fail('truncated raw literals');
    literals = src.subarray(at, at + regen); at += regen;
  } else if (ltype === 1) {
    if (at >= end) fail('truncated RLE literals');
    literals = new Uint8Array(regen).fill(src[at]); at += 1;
  } else {
    if (at + csize > end) fail('truncated compressed literals');
    let p = at;
    if (ltype === 2) {
      const huf = readHuffman(src, p, at + csize);
      state.huf = huf; p += huf.bytes;
    } else if (!state.huf) fail('treeless literals before any Huffman table');
    literals = new Uint8Array(regen);
    const stop = at + csize;
    if (streams === 1) huffmanStream(src, p, stop, state.huf, literals, 0, regen);
    else {
      if (p + 6 > stop) fail('truncated jump table');
      const s1 = src[p] | (src[p + 1] << 8), s2 = src[p + 2] | (src[p + 3] << 8), s3 = src[p + 4] | (src[p + 5] << 8);
      p += 6;
      const s4 = stop - p - s1 - s2 - s3;
      if (s4 < 1) fail('jump table exceeds the literals');
      const part = (regen + 3) >> 2;
      if (3 * part > regen) fail('literals too few for four streams');
      let q = p, o = 0;
      for (const [len, n] of [[s1, part], [s2, part], [s3, part], [s4, regen - 3 * part]]) {
        huffmanStream(src, q, q + len, state.huf, literals, o, n);
        q += len; o += n;
      }
    }
    at = stop;
  }
  // sequences section
  if (at >= end) fail('missing sequences section');
  let nb = src[at++];
  if (nb >= 128) {
    if (nb < 255) nb = ((nb - 128) << 8) + src[at++];
    else { nb = src[at] + (src[at + 1] << 8) + 0x7f00; at += 2; }
  }
  if (nb === 0) {
    if (at !== end) fail('bytes after an empty sequences section');
    out = ensure(out, written + literals.length, maxSize);
    out.set(literals, written);
    return [out, written + literals.length];
  }
  const modes = src[at++];
  if (modes & 3) fail('reserved sequence mode bits');
  let t = readTable(src, at, end, modes >> 6, LL_DEFAULT, 35, 9, state.ll, 'literal length');
  state.ll = t.table; at += t.bytes;
  t = readTable(src, at, end, (modes >> 4) & 3, OF_DEFAULT, 31, 8, state.of, 'offset');
  state.of = t.table; at += t.bytes;
  t = readTable(src, at, end, (modes >> 2) & 3, ML_DEFAULT, 52, 9, state.ml, 'match length');
  state.ml = t.table; at += t.bytes;
  const LL = state.ll, OF = state.of, ML = state.ml, rep = state.rep;
  const bits = new BackwardBits(src, at, end);
  let sll = bits.read(LL.log), sof = bits.read(OF.log), sml = bits.read(ML.log);
  let lit = 0;
  for (let i = 0; i < nb; i++) {
    const ofCode = OF.symbol[sof], mlCode = ML.symbol[sml], llCode = LL.symbol[sll];
    if (ofCode > 31 || mlCode > 52 || llCode > 35) fail('sequence code out of range');
    const ofValue = 2 ** ofCode + bits.read(ofCode);
    const ml = ML_BASE[mlCode] + bits.read(ML_BITS[mlCode]);
    const ll = LL_BASE[llCode] + bits.read(LL_BITS[llCode]);
    let offset;
    if (ofValue > 3) { offset = ofValue - 3; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = offset; }
    else {
      let idx = ofValue - 1 + (ll === 0 ? 1 : 0);
      if (idx === 0) offset = rep[0];
      else {
        offset = idx === 3 ? rep[0] - 1 : rep[idx];
        if (offset === 0) fail('zero repeat offset');
        if (idx > 1) rep[2] = rep[1];
        rep[1] = rep[0]; rep[0] = offset;
      }
    }
    if (i < nb - 1) {
      sll = LL.base[sll] + bits.read(LL.nbBits[sll]);
      sml = ML.base[sml] + bits.read(ML.nbBits[sml]);
      sof = OF.base[sof] + bits.read(OF.nbBits[sof]);
    }
    if (lit + ll > literals.length) fail('a sequence reads past the literals');
    out = ensure(out, written + ll + ml, maxSize);
    out.set(literals.subarray(lit, lit + ll), written);
    written += ll; lit += ll;
    if (offset > written - begin) fail('a match reaches before the frame');
    let from = written - offset;
    if (offset >= ml) { out.copyWithin(written, from, from + ml); written += ml; }
    else for (let k = 0; k < ml; k++) out[written++] = out[from++];
  }
  if (bits.left !== 0) fail('sequence bitstream not consumed exactly');
  const tail = literals.length - lit;
  out = ensure(out, written + tail, maxSize);
  out.set(literals.subarray(lit), written);
  return [out, written + tail];
}

export function decompress(src, maxSize = 1 << 30) {
  if (!(src instanceof Uint8Array)) src = new Uint8Array(src);
  let out = new Uint8Array(0), written = 0, at = 0;
  while (at < src.length) {
    if (at + 4 > src.length) fail('truncated frame magic');
    const magic = (src[at] | (src[at + 1] << 8) | (src[at + 2] << 16) | (src[at + 3] << 24)) >>> 0;
    at += 4;
    if ((magic & 0xfffffff0) >>> 0 === 0x184d2a50) {   // skippable frame
      const n = src[at] | (src[at + 1] << 8) | (src[at + 2] << 16) | (src[at + 3] << 24);
      at += 4 + n;
      continue;
    }
    if (magic !== MAGIC) fail('not a zstd frame');
    [out, written, at] = decodeFrame(src, at, out, written, maxSize);
  }
  return out.length === written ? out : out.slice(0, written);
}

// The content size a frame declares, or -1.
export function contentSize(src) {
  if (src.length < 6) return -1;
  const fhd = src[4], fcsFlag = fhd >> 6, single = (fhd >> 5) & 1;
  let at = 5 + (single ? 0 : 1) + [0, 1, 2, 4][fhd & 3];
  const n = [single ? 1 : 0, 2, 4, 8][fcsFlag];
  if (!n) return -1;
  let v = 0;
  for (let i = 0; i < n; i++) v += src[at + i] * 2 ** (8 * i);
  return n === 2 ? v + 256 : v;
}

export { ZstdError };
