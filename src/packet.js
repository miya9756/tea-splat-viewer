// TEA packets (TRCODEC1): a CRC-checked JSON header describing little-endian arrays, then the payload, raw or zstd.
//
// parsePacket(bytes, {maxBytes}) -> {metadata, arrays: {name: {dtype, shape, data}}, compression}
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import { decompress } from './zstd.js';

const MAGIC = 'TRCODEC1';
const DTYPES = {
  '|u1': Uint8Array, '<u1': Uint8Array, '|i1': Int8Array, '<i1': Int8Array, '<u2': Uint16Array, '<i2': Int16Array,
  '<u4': Uint32Array, '<i4': Int32Array, '<f4': Float32Array, '<f8': Float64Array,
};

export class FormatError extends Error {}
export function fail(message) { throw new FormatError(message); }

let CRC_TABLE = null;
export function crc32(bytes, crc = 0) {
  if (!CRC_TABLE) {
    CRC_TABLE = new Int32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      CRC_TABLE[n] = c;
    }
  }
  let c = ~crc;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return ~c >>> 0;
}

const decoder = new TextDecoder();

export function packetHeader(bytes) {
  if (bytes.length < 16) fail('truncated TEA packet');
  for (let i = 0; i < 8; i++) if (bytes[i] !== MAGIC.charCodeAt(i)) fail('not a TEA packet');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const size = view.getUint32(8, true), checksum = view.getUint32(12, true);
  if (size < 2 || 16 + size > bytes.length) fail('invalid TEA packet header');
  const headerBytes = bytes.subarray(16, 16 + size);
  return { header: JSON.parse(decoder.decode(headerBytes)), headerBytes, payload: bytes.subarray(16 + size), checksum };
}

export function parsePacket(bytes, { maxBytes = 1 << 30, check = true } = {}) {
  const { header, headerBytes, payload, checksum } = packetHeader(bytes);
  if (check && crc32(payload, crc32(headerBytes)) !== checksum) fail('TEA packet checksum mismatch');
  if (header.version !== 1 || !Array.isArray(header.arrays) || typeof header.metadata !== 'object') {
    fail('malformed TEA packet framing');
  }
  const raw = header.raw_bytes;
  if (!Number.isInteger(raw) || raw < 0 || raw > maxBytes) fail('TEA packet exceeds its size limit');
  let data;
  if (header.compression === 'zstd') data = decompress(payload, raw);
  else if (header.compression === 'none') data = payload;
  else fail('unknown TEA packet compression');
  if (data.length !== raw) fail('TEA packet payload size mismatch');
  const arrays = {};
  let offset = 0;
  for (const row of header.arrays) {
    const Type = DTYPES[row.dtype];
    if (!Type) fail('unsupported array dtype ' + row.dtype);
    const count = row.shape.reduce((a, b) => a * b, 1);
    if (row.offset !== offset || row.bytes !== count * Type.BYTES_PER_ELEMENT || offset + row.bytes > raw) {
      fail('inconsistent TEA array offsets');
    }
    const at = data.byteOffset + offset;
    // A view when aligned, else a copy.
    const array = at % Type.BYTES_PER_ELEMENT === 0
      ? new Type(data.buffer, at, count)
      : new Type(data.buffer.slice(at, at + row.bytes));
    arrays[row.name] = { dtype: row.dtype, shape: row.shape, data: array };
    offset += row.bytes;
  }
  if (offset !== raw) fail('TEA packet holds undescribed bytes');
  return { metadata: header.metadata, arrays, compression: header.compression };
}

// Byte planes of zigzag integers (trajectory_codec.integer_planes): uint8 [width, count] -> Float64Array of integers.
export function byteplanes(array) {
  const [width, count] = array.shape, s = array.data;
  if (![1, 2, 4].includes(width)) fail('byte-plane width ' + width + ' is not supported');
  const out = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    let z = 0, m = 1;
    for (let b = 0; b < width; b++, m *= 256) z += s[b * count + i] * m;
    out[i] = z % 2 ? -(z + 1) / 2 : z / 2;
  }
  return out;
}
