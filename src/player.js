// The player: streams the blocks of a .tgs file through a pool of decode workers, forms frames ahead of the clock,
// sorts them off the main thread and shows them in time.
//
//   const player = new Player(canvas);
//   await player.load(url, {up: [0, 0, 1]});
//   player.stats()   // fps, frame times, block decode against block duration, stalls after preroll
//   player.setTracks(true, {length: 30})   // trails of a sample of the moving Gaussians over the last 30 frames
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import { TgsFile, blockFields } from './tgs.js';
import { decodeAttributes, decodeStatic, rotvecToQuat } from './reference.js';
import { Renderer, TW } from './renderer.js';
import { OrbitCamera } from './camera.js';
import { TrackHistory, TrackLayer, chooseTracks, MAX_TRACKS, TRACK_BYTES } from './tracks.js';

const AHEAD_BLOCKS = 2;
const AHEAD_FRAMES = 6;
const WINDOW_MS = 2000;

function percentile(values, p) {
  if (!values.length) return null;
  const s = values.slice().sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
}
const round = (v, d = 1) => (v === null ? null : Math.round(v * 10 ** d) / 10 ** d);

export class Player {
  constructor(canvas, { workers, onStatus } = {}) {
    this.canvas = canvas;
    this.renderer = new Renderer(canvas);
    this.onStatus = onStatus || (() => {});
    this.workerCount = workers ?? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 4) - 2));
    this.playing = true;
    this.speed = 1;
    // Trajectories: a trail of ``length`` frames (2 to the whole sequence) for at most ``count`` moving Gaussians, those
    // whose positions over the trail's blocks span at least ``minMove`` times the file's position bound.
    this.trackOptions = { length: 30, count: MAX_TRACKS, minMove: 16 };
    this.tracks = null;
  }

  // hide: an optional preview filter {drop: [[x0, y0, z0, x1, y1, z1], ...], keep: [x0, ..., z1] | null, maxScale: s | null}
  // applied to the static rows' positions and every row's scale (a file's moving rows are not tested by position).
  // patch: an optional URL of exact appearance for some stored rows ({rows, log_scale, dc}), swapped in by setPatch(true)
  // to compare the coded appearance with the source's; capture() returns the rendered pixels.
  // tracks: trail options (see setTracks) to show trails from the first frame on.
  async load(url, { up = [0, 0, 1], view = null, background = [0, 0, 0], hide = null, patch = null, tracks = null } = {}) {
    const t0 = performance.now();
    this.onStatus('loading index');
    const file = (this.file = await TgsFile.open(url));
    const index = (this.index = file.index);
    const rows = index.rows, S = index.static_rows, M = rows - S;
    Object.assign(this, { rows, S, M, F: index.frames, fps: index.fps || 30 });
    this.onStatus('loading appearance');
    const attributes = (this.attributes = decodeAttributes(await file.part(index.reference.attributes), rows));
    this.fields = blockFields(index);
    this.hasScale = this.fields.includes('scale');
    this.hasDc = this.fields.includes('dc');
    let staticPos = new Float32Array(0), staticQuat = new Float32Array(0), staticScale = null, staticDc = null;
    if (S) {
      const st = decodeStatic(await file.part(index.reference.static), S);
      staticPos = st.position;
      staticQuat = rotvecToQuat(st.rotvec);
      staticScale = st.scale || null;
      staticDc = st.dc || null;
    }
    this.movingOffset = Math.ceil(S / TW) * TW;
    this.hidden = hide ? this.hideRows(hide, attributes, staticPos, staticScale) : 0;
    this.renderer.background = background;
    this.renderer.init({ rows, staticRows: S, movingOffset: this.movingOffset, moving: M, attributes, staticPos, staticQuat, staticScale,
      staticDc });
    if (patch) {
      const p = await (await fetch(patch)).json();
      const coded = { log: [], dc: [] };
      if (!attributes.logScale || !attributes.dc) throw new Error('patch needs a file whose scale and base colour are coded once');
      for (const row of p.rows) for (let e = 0; e < 3; e++) { coded.log.push(attributes.logScale[3 * row + e]); coded.dc.push(attributes.dc[3 * row + e]); }
      this.patch = { rows: p.rows, exact: { log: p.log_scale, dc: p.dc }, coded, on: false, counts: p.counts };
    }
    const opening = view || (index.camera && index.camera.eye ? index.camera : OrbitCamera.framing(index.bounds, up));
    this.camera = new OrbitCamera(opening);
    this.camera.attach(this.canvas);
    this.home = opening;

    this.sorter = new Worker(new URL('./sort_worker.js', import.meta.url), { type: 'module' });
    this.sorter.onmessage = (e) => this.onSorted(e.data);
    this.sorter.postMessage({ type: 'static', positions: staticPos, movingOffset: this.movingOffset });
    this.workers = [];
    for (let k = 0; k < this.workerCount; k++) {
      const w = new Worker(new URL('./decode_worker.js', import.meta.url), { type: 'module' });
      w.onmessage = (e) => this.onWorker(k, e.data);
      w.onerror = (e) => this.fail(new Error('decode worker: ' + (e.message || 'failed')));
      w.postMessage({ type: 'init', worker: k, workers: this.workerCount, moving: M, epsilon: index.epsilon, fields: this.fields });
      this.workers.push(w);
    }

    this.blocks = index.blocks.map((b, id) => ({ ...b, id, state: 'idle', ready: 0, ms: [], fetchMs: 0 }));
    this.blockOfFrame = new Int32Array(this.F);
    for (const b of this.blocks) this.blockOfFrame.fill(b.id, b.start, b.stop);
    this.forming = new Map();     // frame -> {replies, pos, quat, ms}
    this.ready = new Map();       // frame -> {pos, quat, order, version}
    this.frame = -1;
    this.clock = 0;
    this.shown = null;
    this.prerolled = false;
    this.viewSort = false;
    this.sortedVersion = -1;
    this.log = { ticks: [], shows: [], evalMs: [], sortMs: [], stalls: 0, late: 0, preroll: null, loadMs: 0, stallTicks: 0 };
    this.t0 = t0;
    this.lastTick = performance.now();
    this.onStatus('buffering');
    if (tracks) {
      try { this.setTracks(true, tracks); } catch (error) { this.onStatus('trails: ' + error.message); }
    }
    if (!M) this.prerolled = true;
    this.pump();
    const loop = (now) => { if (this.dead) return; this.tick(now); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
    await new Promise((resolve, reject) => { this.whenPrerolled = resolve; this.failed = reject; if (this.prerolled) resolve(); });
    return this;
  }

  hideRows(rule, attributes, staticPos, staticScale) {
    const inside = (b, x, y, z) => x > b[0] && x < b[3] && y > b[1] && y < b[4] && z > b[2] && z < b[5];
    let count = 0;
    for (let i = 0; i < this.rows; i++) {
      let hide = false;
      if (rule.maxScale != null) {
        const sc = attributes.logScale ? [0, 1, 2].map((e) => Math.exp(attributes.logScale[3 * i + e]))
          : i < this.S && staticScale ? [0, 1, 2].map((e) => Math.abs(staticScale[3 * i + e])) : [0];
        hide = Math.max(...sc) > rule.maxScale;
      }
      if (!hide && i < this.S) {
        const x = staticPos[3 * i], y = staticPos[3 * i + 1], z = staticPos[3 * i + 2];
        hide = (rule.drop || []).some((b) => inside(b, x, y, z)) || (rule.keep ? !inside(rule.keep, x, y, z) : false);
      }
      if (hide) { attributes.opacity[i] = 0; count++; }
    }
    return count;
  }

  fail(error) {
    this.error = error;
    this.onStatus('error: ' + error.message);
    if (this.failed) this.failed(error);
  }

  // -- blocks ---------------------------------------------------------------------------------------------------------

  async fetchBlock(block) {
    block.state = 'fetching';
    const t0 = performance.now();
    try {
      const bytes = await Promise.all(this.fields.map((name) => this.file.part(block[name])));
      if (block.state !== 'fetching') return;     // dropped meanwhile
      block.fetchMs = performance.now() - t0;
      block.sentAt = performance.now();
      for (const w of this.workers) {
        const msg = { type: 'block', id: block.id, start: block.start, stop: block.stop };
        this.fields.forEach((name, i) => { msg[name] = bytes[i].slice(); });
        w.postMessage(msg);
      }
      block.state = 'sent';
      block.ready = 0;
      block.ms = [];
      this.pump();
    } catch (error) {
      this.fail(error);
    }
  }

  dropBlock(block) {
    if (block.state === 'idle') return;
    if (block.state !== 'fetching') for (const w of this.workers) w.postMessage({ type: 'drop', id: block.id });
    block.state = 'idle';
  }

  onWorker(k, msg) {
    if (msg.type === 'error') { this.fail(new Error(`decode worker ${k} (${msg.request} ${msg.id}): ${msg.message}`)); return; }
    if (msg.type === 'block') {
      const block = this.blocks[msg.id];
      if (block.state !== 'sent') return;
      block.ms.push(msg.ms);
      if (++block.ready === this.workerCount) {
        block.state = 'ready';
        block.decodeMs = Math.max(...block.ms);
        block.wallMs = performance.now() - block.sentAt;
        if (!this.prerolled) this.checkPreroll();
      }
      return;
    }
    if (msg.type === 'frame') {
      const f = this.forming.get(msg.frame);
      if (!f || f.serial !== msg.serial) return;
      const pieces = [[msg.pos, 3, f.pos], [msg.quat, 4, f.quat]];
      if (f.scale) pieces.push([msg.scale, 3, f.scale]);
      if (f.dc) pieces.push([msg.dc, 3, f.dc]);
      for (const [part, width, into] of pieces) {
        let at = 0;
        for (const [row, count] of part.rows) {
          into.set(part.data.subarray(at * width, (at + count) * width), row * width);
          at += count;
        }
      }
      f.ms = Math.max(f.ms, msg.ms);
      if (++f.replies === this.workerCount) {
        this.log.evalMs.push(f.ms);
        if (this.tracks) this.tracks.history.recordFrame(msg.frame, f.pos);
        f.version = this.camera.version;
        this.sorter.postMessage({ type: 'sort', id: { frame: msg.frame, serial: f.serial }, view: this.camera.matrices(this.canvas.width, this.canvas.height).view, moving: f.pos.slice() });
      }
    }
  }

  onSorted(msg) {
    this.log.sortMs.push(msg.ms);
    if (msg.id === 'view') {
      this.viewSort = false;
      if (this.shown && this.shown.frame === this.viewSortFrame) this.renderer.setOrder(msg.order);
      return;
    }
    const f = this.forming.get(msg.id.frame);
    if (!f || f.serial !== msg.id.serial) return;
    this.forming.delete(msg.id.frame);
    this.ready.set(msg.id.frame, { pos: f.pos, quat: f.quat, scale: f.scale, dc: f.dc, order: msg.order, version: f.version });
    if (!this.prerolled) this.checkPreroll();
  }

  checkPreroll() {
    const need = Math.min(AHEAD_FRAMES, this.F);
    for (let k = 0; k < need; k++) if (!this.ready.has(k % this.F)) return;
    const b1 = this.blocks[Math.min(1, this.blocks.length - 1)];
    if (this.blocks[0].state !== 'ready' || b1.state !== 'ready') return;
    this.prerolled = true;
    this.log.preroll = performance.now() - this.t0;
    this.lastTick = performance.now();
    this.onStatus('');
    if (this.whenPrerolled) this.whenPrerolled();
  }

  // -- scheduling -----------------------------------------------------------------------------------------------------

  pump() {
    if (!this.M || this.error) return;
    const nb = this.blocks.length, base = Math.max(0, this.frame), cur = this.blockOfFrame[base];
    for (const b of this.blocks) {
      const d = (b.id - cur + nb) % nb;
      const keep = d <= AHEAD_BLOCKS || d === nb - 1;
      if (!keep) this.dropBlock(b);
    }
    for (let d = 0; d <= Math.min(AHEAD_BLOCKS, nb - 1); d++) {
      const b = this.blocks[(cur + d) % nb];
      if (b.state === 'idle') this.fetchBlock(b);
    }
    const start = this.frame < 0 ? 0 : this.frame + 1;
    for (let k = 0; k < AHEAD_FRAMES; k++) {
      const f = (start + k) % this.F;
      if (this.ready.has(f) || this.forming.has(f) || f === this.frame) continue;
      const b = this.blocks[this.blockOfFrame[f]];
      if (b.state !== 'sent' && b.state !== 'ready') break;   // in order: never form a frame past one that waits
      const serial = (this.serial = (this.serial || 0) + 1);
      this.forming.set(f, { serial, replies: 0, pos: new Float32Array(this.M * 3), quat: new Float32Array(this.M * 4),
        scale: this.hasScale ? new Float32Array(this.M * 3) : null, dc: this.hasDc ? new Float32Array(this.M * 3) : null, ms: 0 });
      for (const w of this.workers) w.postMessage({ type: 'frame', id: b.id, t: f - b.start, frame: f, serial });
    }
  }

  show(f) {
    const r = this.ready.get(f);
    this.renderer.setMoving(r.pos, r.quat, r.scale, r.dc);
    this.renderer.setOrder(r.order);
    this.sortedVersion = r.version;
    this.shown = { frame: f, pos: r.pos };
    this.frame = f;
    for (const key of [...this.ready.keys()]) {
      const d = (key - f + this.F) % this.F;
      if (d === 0 || d > AHEAD_FRAMES * 2) this.ready.delete(key);
    }
    this.log.shows.push(performance.now());
    this.pump();
  }

  seek(frame) {
    frame = ((Math.floor(frame) % this.F) + this.F) % this.F;
    this.clock = frame;
    this.ready.clear();
    this.forming.clear();
    this.frame = frame - 1;          // so that pump forms ``frame`` first
    if (this.frame < 0) this.frame = this.F - 1;
    this.shown && (this.shown.frame = -1);
    this.pump();
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, this.maxPixelRatio || 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr)), h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.camera.version++;
    }
  }

  tick(now) {
    this.resize();
    const dt = Math.min(0.1, (now - this.lastTick) / 1000);
    this.lastTick = now;
    this.log.ticks.push(now);
    if (this.M && this.prerolled) {
      let next = this.clock;
      if (this.playing) next += dt * this.fps * this.speed;
      const want = Math.floor(next) % this.F;
      if (this.shown && want === this.shown.frame) this.clock = next % this.F;
      else {
        // the furthest frame ready between the one shown and the one due, in play order
        let got = null;
        const from = this.shown && this.shown.frame >= 0 ? this.shown.frame : (want - 1 + this.F) % this.F;
        const span = (want - from + this.F) % this.F || this.F;
        for (let d = 1; d <= span; d++) if (this.ready.has((from + d) % this.F)) got = (from + d) % this.F;
        if (got === want) { this.show(want); this.clock = next % this.F; this.stalling = false; }
        else if (got !== null) { this.show(got); this.clock = got; this.log.late++; }
        else {
          this.log.stallTicks++;
          if (!this.stalling && this.playing) { this.stalling = true; this.log.stalls++; }
        }
      }
    }
    const cam = this.camera.matrices(this.canvas.width, this.canvas.height);
    if (this.camera.version !== this.sortedVersion && !this.viewSort && (this.shown || !this.M)) {
      this.viewSort = true;
      this.viewSortFrame = this.shown ? this.shown.frame : -1;
      this.sortedVersion = this.camera.version;
      this.sorter.postMessage({ type: 'sort', id: 'view', view: cam.view, moving: this.shown ? this.shown.pos.slice() : new Float32Array(0) });
    }
    this.drawFrame(cam);
  }

  drawFrame(cam) {
    this.renderer.draw(cam);
    if (this.tracks && this.tracks.on) this.drawTracks(cam);
  }

  // -- trajectories ---------------------------------------------------------------------------------------------------

  // Shows or hides the trails; options as in trackOptions. The sample of rows is chosen once, on first use.
  setTracks(on, options = {}) {
    Object.assign(this.trackOptions, options);
    const o = this.trackOptions;
    o.length = Math.max(2, Math.min(this.F, Math.round(o.length)));
    if (on && !this.tracks && this.M) {
      const gl = this.renderer.gl, max = TrackLayer.maxSize(gl);
      if (this.F > max) throw new Error(`trails need at most ${max} frames`);
      const count = Math.max(1, Math.min(o.count, Math.floor(TRACK_BYTES / (this.F * 12)), max));
      const rows = chooseTracks(this.attributes.opacity, this.S, this.M, count);
      const layer = new TrackLayer(gl);
      layer.init(rows.length, this.F);
      const worker = new Worker(new URL('./track_worker.js', import.meta.url), { type: 'module' });
      worker.onmessage = (e) => this.onTrackWorker(e.data);
      worker.onerror = (e) => this.onTrackWorker({ type: 'error', message: e.message || 'failed' });
      this.tracks = { history: new TrackHistory(rows, this.F, this.blocks), layer, worker, busy: null, ms: [], visibleKey: '',
        visibleAt: 0, error: null };
    }
    if (this.tracks) { this.tracks.on = on; this.tracks.visibleKey = ''; }
  }

  async fillTracks(b) {
    const tr = this.tracks, block = this.blocks[b];
    tr.busy = b;
    try {
      const position = (await this.file.part(block.position)).slice();
      tr.worker.postMessage({ type: 'block', id: b, start: block.start, stop: block.stop, moving: this.M,
        epsilon: this.index.epsilon.position, position, rows: tr.history.rows }, [position.buffer]);
    } catch (error) {
      this.onTrackWorker({ type: 'error', id: b, message: error.message });
    }
  }

  onTrackWorker(msg) {
    const tr = this.tracks;
    tr.busy = null;
    if (msg.type === 'error') { tr.error = msg.message; this.onStatus('trails: ' + msg.message); return; }
    tr.history.fillFrames(msg.start, msg.stop, msg.data);
    tr.ms.push(Math.round(msg.ms));
  }

  drawTracks(cam) {
    const tr = this.tracks, h = tr.history, o = this.trackOptions, t = this.shown ? this.shown.frame : this.frame;
    if (tr.busy === null && !tr.error) {
      const need = h.missing(t, o.length);
      if (need.length) this.fillTracks(need[0]);
    }
    tr.layer.upload(h);
    const span = h.span(t, o.length);
    if (!span) return;
    const key = `${h.blockOf[span[0]]} ${h.blockOf[span[1]]} ${o.minMove}`, now = performance.now();
    if (key !== tr.visibleKey || (tr.visibleVersion !== h.version && now - tr.visibleAt > 300)) {
      tr.layer.setVisible(h.visible(span[0], span[1], o.minMove * this.index.epsilon.position));
      Object.assign(tr, { visibleKey: key, visibleAt: now, visibleVersion: h.version });
    }
    const ratio = this.canvas.width / Math.max(1, this.canvas.clientWidth);
    tr.layer.draw(cam, [this.canvas.width, this.canvas.height], span, o.length, ratio);
    tr.span = span;
  }

  setPatch(on) {
    if (!this.patch) throw new Error('no patch loaded');
    const v = on ? this.patch.exact : this.patch.coded;
    this.renderer.patchRows(this.patch.rows, v.log, v.dc);
    this.patch.on = on;
  }

  // The frame on screen, drawn now with the current order and read back: {width, height, pixels (RGBA, bottom row first)}.
  capture() {
    const cam = this.camera.matrices(this.canvas.width, this.canvas.height);
    this.drawFrame(cam);
    const gl = this.renderer.gl, w = this.canvas.width, h = this.canvas.height, pixels = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    return { width: w, height: h, pixels };
  }

  stats() {
    const now = performance.now(), recent = (list) => list.filter((t) => t > now - WINDOW_MS);
    const ticks = recent(this.log.ticks), shows = recent(this.log.shows);
    const intervals = ticks.slice(1).map((t, i) => t - ticks[i]);
    this.log.ticks = ticks;
    this.log.shows = shows;
    const blockRows = this.blocks.filter((b) => b.decodeMs !== undefined).map((b) => ({
      block: b.id, frames: b.stop - b.start, decodeMs: round(b.decodeMs), wallMs: round(b.wallMs),
      durationMs: round(((b.stop - b.start) / this.fps) * 1000), share: round(b.decodeMs / (((b.stop - b.start) / this.fps) * 1000), 3),
    }));
    const keep = (list) => list.splice(0, Math.max(0, list.length - 600));
    keep(this.log.evalMs); keep(this.log.sortMs);
    return {
      rows: this.rows, moving: this.M, frames: this.F, fps: this.fps, workers: this.workerCount, frame: this.frame,
      playing: this.playing, prerolled: this.prerolled, prerollMs: round(this.log.preroll),
      shownFps: round(shows.length > 1 ? ((shows.length - 1) * 1000) / (shows[shows.length - 1] - shows[0]) : 0),
      tickMsP50: round(percentile(intervals, 0.5), 2), tickMsP95: round(percentile(intervals, 0.95), 2),
      evalMsP50: round(percentile(this.log.evalMs, 0.5), 2), evalMsP95: round(percentile(this.log.evalMs, 0.95), 2),
      sortMsP50: round(percentile(this.log.sortMs, 0.5), 2), sortMsP95: round(percentile(this.log.sortMs, 0.95), 2),
      stalls: this.log.stalls, stallTicks: this.log.stallTicks, lateFrames: this.log.late,
      bytesFetched: this.file.bytesFetched, blocks: blockRows, error: this.error ? this.error.message : null,
      tracks: this.tracks ? { on: !!this.tracks.on, rows: this.tracks.history.K, visible: this.tracks.layer.visibleCount,
        length: this.trackOptions.length, span: this.tracks.span || null, framesRecorded: this.tracks.history.filled,
        fillMs: this.tracks.ms.slice(-8), error: this.tracks.error } : null,
    };
  }

  resetStats() {
    Object.assign(this.log, { stalls: 0, stallTicks: 0, late: 0, evalMs: [], sortMs: [] });
  }

  destroy() {
    this.dead = true;
    for (const w of this.workers || []) w.terminate();
    if (this.tracks) this.tracks.worker.terminate();
    if (this.sorter) this.sorter.terminate();
  }
}
