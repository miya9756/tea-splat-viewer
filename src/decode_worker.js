// A decode worker: it owns every K-th tile of each block field, decodes those tiles once per block and forms any frame
// of them on request (positions as float32 xyz, rotations as unit quaternions w, x, y, z).
//
// Work runs one unit at a time (one tile, or one frame), frames first, so a block decoding ahead never holds up the
// frames being played: a frame waits at most for the one tile in progress.
//
// Messages in:  {type: 'init', worker, workers, moving, epsilon, fields}
//               {type: 'block', id, start, stop, position: Uint8Array, rotvec: Uint8Array}
//               {type: 'frame', id, t, frame}     t is the frame inside block id, frame the global frame (echoed)
//               {type: 'drop', id}
// Messages out: {type: 'block', id, ms}
//               {type: 'frame', id, t, frame, ms, pos: {rows: [[row, count]...], data}, quat: {rows, data}, scale?, dc?}
//               {type: 'error', request, id, frame, message}
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import { decodeTile, evalFrame, fieldTiles } from './tea.js';

let FIELDS = ['position', 'rotvec'];
let config = null;
const blocks = new Map();     // id -> {frames, pending, ms, fields: {position: [{row, count, bytes, model}], rotvec: [...]}}
let jobs = [];                // tile decodes: {id, name, k}
let frames = [];              // frame requests in arrival order
let scheduled = false;
const tick = new MessageChannel();
tick.port1.onmessage = () => { scheduled = false; step(); };
function schedule() { if (!scheduled) { scheduled = true; tick.port2.postMessage(0); } }

function addBlock(msg) {
  const fields = {}, T = msg.stop - msg.start;
  for (const name of FIELDS) {
    const tiles = fieldTiles(msg[name], name, msg.start, msg.stop, config.moving, config.epsilon[name]);
    const mine = [];
    let row = 0;
    tiles.forEach((tile, j) => {
      if (j % config.workers === config.worker) mine.push({ row, count: tile.count, bytes: tile.bytes, model: null });
      row += tile.count;
    });
    fields[name] = mine;
    mine.forEach((_, k) => jobs.push({ id: msg.id, name, k }));
  }
  const pending = FIELDS.reduce((a, name) => a + fields[name].length, 0);
  blocks.set(msg.id, { frames: T, pending, ms: 0, fields });
  if (!pending) self.postMessage({ type: 'block', id: msg.id, ms: 0 });
}

function decodeJob(job) {
  const block = blocks.get(job.id);
  if (!block) return;
  const t0 = performance.now(), tile = block.fields[job.name][job.k];
  tile.model = decodeTile(tile.bytes, tile.count, block.frames, config.epsilon[job.name]);
  tile.bytes = null;
  block.ms += performance.now() - t0;
  if (--block.pending === 0) self.postMessage({ type: 'block', id: job.id, ms: block.ms });
}

function serve(request) {
  const t0 = performance.now(), block = blocks.get(request.id), out = {};
  for (const name of FIELDS) {
    const tiles = block.fields[name], total = tiles.reduce((a, x) => a + x.count, 0);
    const xyz = new Float32Array(total * 3);
    let at = 0;
    for (const x of tiles) { evalFrame(x.model, request.t, xyz, at); at += x.count; }
    const rows = tiles.map((x) => [x.row, x.count]);
    if (name === 'position') out.pos = { rows, data: xyz };
    else if (name === 'scale') out.scale = { rows, data: xyz };
    else if (name === 'dc') out.dc = { rows, data: xyz };
    else {
      const q = new Float32Array(total * 4);
      for (let i = 0; i < total; i++) {
        const vx = xyz[3 * i], vy = xyz[3 * i + 1], vz = xyz[3 * i + 2];
        const a = Math.sqrt(vx * vx + vy * vy + vz * vz);
        const s = a < 1e-4 ? 0.5 - (a * a) / 48 : Math.sin(a / 2) / a;
        q[4 * i] = Math.cos(a / 2); q[4 * i + 1] = vx * s; q[4 * i + 2] = vy * s; q[4 * i + 3] = vz * s;
      }
      out.quat = { rows, data: q };
    }
  }
  self.postMessage({ type: 'frame', id: request.id, t: request.t, frame: request.frame, serial: request.serial, ms: performance.now() - t0, ...out },
    [out.pos.data.buffer, out.quat.data.buffer, ...[out.scale, out.dc].filter(Boolean).map((x) => x.data.buffer)]);
}

function step() {
  let request = null, kind = null;
  try {
    // A frame whose tiles are decoded, else the next tile, preferring the block the oldest waiting frame needs.
    const ready = frames.findIndex((f) => blocks.get(f.id)?.pending === 0);
    if (ready >= 0) {
      kind = 'frame';
      request = frames.splice(ready, 1)[0];
      serve(request);
    } else if (jobs.length) {
      kind = 'block';
      const need = frames.length ? frames[0].id : null;
      let pick = need === null ? 0 : jobs.findIndex((j) => j.id === need);
      if (pick < 0) pick = 0;
      request = jobs.splice(pick, 1)[0];
      decodeJob(request);
    }
  } catch (error) {
    if (kind === 'block') {
      blocks.delete(request.id);
      jobs = jobs.filter((j) => j.id !== request.id);
    }
    self.postMessage({ type: 'error', request: kind, id: request?.id, frame: request?.frame,
      message: String((error && error.message) || error) });
  }
  if (frames.some((f) => blocks.get(f.id)?.pending === 0) || jobs.length) schedule();
}

self.onmessage = (event) => {
  const msg = event.data;
  try {
    if (msg.type === 'init') { config = msg; FIELDS = msg.fields || FIELDS; blocks.clear(); jobs = []; frames = []; }
    else if (msg.type === 'block') addBlock(msg);
    else if (msg.type === 'frame') {
      if (!blocks.has(msg.id)) throw new Error('block ' + msg.id + ' is not held by this worker');
      frames.push(msg);
    } else if (msg.type === 'drop') {
      blocks.delete(msg.id);
      jobs = jobs.filter((j) => j.id !== msg.id);
      frames = frames.filter((f) => f.id !== msg.id);
    }
  } catch (error) {
    self.postMessage({ type: 'error', request: msg.type, id: msg.id, frame: msg.frame, message: String((error && error.message) || error) });
  }
  schedule();
};
