// Trajectories: the paths of a sample of the moving Gaussians, drawn as trails over the last N frames.
//
// TrackHistory keeps the positions of the sampled rows at every frame seen so far, frame-major, and for each block and
// row the bounding box of its positions there, so that rows that hardly move in a window are left out of the drawing.
// Frames come from playback as they are formed, and from a track worker for the frames playback has not formed.
// TrackLayer holds the history on the GPU (RGB32F, one texel per row and frame) and draws each visible row's trail as
// a screen-space strip, fading towards its oldest frame; a long trail is drawn every few frames, so that all trails
// together have at most a fixed number of points.
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import { compile } from './renderer.js';

export const TRACK_BYTES = 48e6;       // the history's budget: rows x frames x 12 bytes
export const MAX_TRACKS = 4096;
const MAX_POINTS = 400;                // per trail: a longer window is drawn every stride-th frame
const POINT_BUDGET = 480000;           // over all trails drawn, so that many long trails draw no slower than a few
const IDS_W = 2048;

// The moving rows to follow: evenly spaced in stored order (which is spatial order) among the rows at least
// ``minOpacity`` opaque (all moving rows when too few are), at most ``count``. Indices are moving-row indices, ascending.
export function chooseTracks(opacity, staticRows, moving, count, minOpacity = 0.3) {
  let pool = [];
  for (let i = 0; i < moving; i++) if (opacity[staticRows + i] >= minOpacity) pool.push(i);
  if (pool.length < Math.min(count, moving)) pool = Array.from({ length: moving }, (_, i) => i).filter((i) => opacity[staticRows + i] > 0);
  const K = Math.min(count, pool.length), out = new Int32Array(K);
  for (let k = 0; k < K; k++) out[k] = pool[Math.floor(((k + 0.5) * pool.length) / K)];
  return out;
}

export class TrackHistory {
  // rows: moving-row indices (ascending); blocks: [{start, stop}] covering every frame
  constructor(rows, frames, blocks) {
    const K = rows.length;
    Object.assign(this, { rows, K, F: frames, blocks });
    this.data = new Float32Array(frames * K * 3);
    this.recorded = new Uint8Array(frames);
    this.blockOf = new Int32Array(frames);
    blocks.forEach((b, i) => this.blockOf.fill(i, b.start, b.stop));
    this.lo = new Float32Array(blocks.length * K * 3).fill(Infinity);
    this.hi = new Float32Array(blocks.length * K * 3).fill(-Infinity);
    this.dirty = [];
    this.version = 0;
    this.filled = 0;
  }

  // One frame of every moving row (pos [3M]).
  recordFrame(f, pos) {
    const { rows, K } = this, at = f * K * 3, d = this.data;
    for (let k = 0; k < K; k++) {
      const s = 3 * rows[k], o = at + 3 * k;
      d[o] = pos[s]; d[o + 1] = pos[s + 1]; d[o + 2] = pos[s + 2];
    }
    this.mark(f, f + 1);
  }

  // Frames [start, stop) of the sampled rows ([frames][K][3]).
  fillFrames(start, stop, data) {
    this.data.set(data, start * this.K * 3);
    this.mark(start, stop);
  }

  mark(start, stop) {
    const { K, data, lo, hi } = this;
    for (let f = start; f < stop; f++) {
      if (!this.recorded[f]) this.filled++;
      this.recorded[f] = 1;
      const b = this.blockOf[f], base = b * K * 3, at = f * K * 3;
      for (let i = 0; i < K * 3; i++) {
        const v = data[at + i];
        if (v < lo[base + i]) lo[base + i] = v;
        if (v > hi[base + i]) hi[base + i] = v;
      }
    }
    this.dirty.push([start, stop]);
    this.version++;
  }

  // The frames to draw for a trail of ``length`` frames ending at frame t: [a, t], the longest run of recorded frames
  // ending there, or null when t is not recorded. Trails do not wrap from the last frame to the first.
  span(t, length) {
    if (t < 0 || !this.recorded[t]) return null;
    const first = Math.max(0, t - length + 1);
    let a = t;
    while (a > first && this.recorded[a - 1]) a--;
    return [a, t];
  }

  // Blocks that hold a frame of the window [t - length + 1, t] not yet recorded, nearest to t first.
  missing(t, length) {
    const out = [];
    if (t < 0) return out;
    const first = Math.max(0, t - length + 1);
    for (let b = this.blockOf[t]; b >= 0 && this.blocks[b].stop > first; b--) {
      const { start, stop } = this.blocks[b];
      for (let f = Math.max(start, first); f < Math.min(stop, t + 1); f++) if (!this.recorded[f]) { out.push(b); break; }
    }
    return out;
  }

  // The rows whose positions over the blocks of frames [a, t] span a box of diagonal at least ``threshold``.
  visible(a, t, threshold) {
    const { K, lo, hi } = this, b0 = this.blockOf[a], b1 = this.blockOf[t], out = [], t2 = threshold * threshold;
    for (let k = 0; k < K; k++) {
      let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
      for (let b = b0; b <= b1; b++) {
        const o = (b * K + k) * 3;
        if (lo[o] < x0) x0 = lo[o]; if (lo[o + 1] < y0) y0 = lo[o + 1]; if (lo[o + 2] < z0) z0 = lo[o + 2];
        if (hi[o] > x1) x1 = hi[o]; if (hi[o + 1] > y1) y1 = hi[o + 1]; if (hi[o + 2] > z1) z1 = hi[o + 2];
      }
      const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
      if (dx * dx + dy * dy + dz * dz >= t2) out.push(k);
    }
    return Uint32Array.from(out);
  }

  takeDirty() {
    const d = this.dirty;
    this.dirty = [];
    return d;
  }
}

// The vertices of a trail [a, t] drawn every ``stride``-th frame: a, the multiples of stride after a and before t, then
// t; anchored to multiples of the stride so that a trail does not shimmer as it moves on.
export function trailVertices(a, t, maxPoints = MAX_POINTS) {
  const stride = Math.max(1, Math.ceil((t - a) / Math.max(2, maxPoints - 2)));
  const c = Math.ceil((a + 1) / stride) * stride;      // the first multiple after a
  const inner = c < t ? Math.floor((t - 1 - c) / stride) + 1 : 0;
  return { stride, c, count: 2 + inner };
}

const TRAIL_VS = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp usampler2D;
uniform sampler2D u_history;
uniform usampler2D u_ids;
uniform mat4 u_view, u_proj;
uniform vec2 u_viewport;
uniform int u_a, u_t, u_c, u_stride, u_count;
uniform float u_width, u_span, u_tracks;
out vec4 v_color;
out float v_across;
const float NEAR = 0.02;
int frameOf(int k) { return k <= 0 ? u_a : (k >= u_count - 1 ? u_t : u_c + (k - 1) * u_stride); }
vec4 clipAt(int track, int k) { return u_proj * (u_view * vec4(texelFetch(u_history, ivec2(track, frameOf(k)), 0).xyz, 1.0)); }
vec3 hue(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }
// One strip per trail, two vertices per point. A point behind the camera is drawn transparent at the centre of a
// neighbour in front of it, so that the strip ends there instead of folding through the camera.
void main() {
  int track = int(texelFetch(u_ids, ivec2(gl_InstanceID % ${IDS_W}, gl_InstanceID / ${IDS_W}), 0).r);
  int k = gl_VertexID >> 1;
  float side = (gl_VertexID & 1) == 0 ? -1.0 : 1.0;
  vec4 cp = clipAt(track, k - 1), cc = clipAt(track, k), cn = clipAt(track, min(k + 1, u_count - 1));
  bool fp = cp.w > NEAR, fn = cn.w > NEAR;
  if (cc.w <= NEAR) {
    v_color = vec4(0.0);
    v_across = 0.0;
    gl_Position = fp ? vec4(cp.xy / cp.w, 0.0, 1.0) : fn ? vec4(cn.xy / cn.w, 0.0, 1.0) : vec4(2.0, 2.0, 0.0, 1.0);
    return;
  }
  vec2 h = 0.5 * u_viewport, sc = cc.xy / cc.w * h;
  vec2 d = (fn ? cn.xy / cn.w * h : sc) - (fp ? cp.xy / cp.w * h : sc);
  float len = length(d);
  vec2 dir = len > 1e-3 ? d / len : vec2(1.0, 0.0);
  float hw = 0.5 * u_width + 1.0;
  gl_Position = vec4((sc + vec2(-dir.y, dir.x) * side * hw) / h, 0.0, 1.0);
  float age = float(u_t - frameOf(k)) / u_span;
  float alpha = mix(0.95, 0.08, clamp(age, 0.0, 1.0));
  v_color = vec4(mix(hue(float(track) / u_tracks), vec3(1.0), 0.15) * alpha, alpha);
  v_across = side * hw;
}`;

const TRAIL_FS = `#version 300 es
precision highp float;
uniform float u_width;
in vec4 v_color;
in float v_across;
out vec4 o_color;
void main() {
  float cover = clamp(0.5 * u_width + 0.5 - abs(v_across), 0.0, 1.0);
  if (cover <= 0.0) discard;
  o_color = v_color * cover;
}`;

export class TrackLayer {
  constructor(gl) {
    this.gl = gl;
    this.program = compile(gl, TRAIL_VS, TRAIL_FS);
    this.visibleCount = 0;
    this.width = 1.5;
    this.maxPoints = MAX_POINTS;
    this.pointBudget = POINT_BUDGET;
  }

  static maxSize(gl) { return gl.getParameter(gl.MAX_TEXTURE_SIZE); }

  init(K, F) {
    const gl = this.gl;
    const texture = (internal, format, type, w, h) => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
      gl.texStorage2D(gl.TEXTURE_2D, 1, internal, w, h);
      return t;
    };
    this.K = K; this.F = F;
    this.history = texture(gl.RGB32F, gl.RGB, gl.FLOAT, K, F);
    this.idsH = Math.max(1, Math.ceil(K / IDS_W));
    this.ids = texture(gl.R32UI, gl.RED_INTEGER, gl.UNSIGNED_INT, IDS_W, this.idsH);
    this.idsData = new Uint32Array(IDS_W * this.idsH);
  }

  upload(history) {
    const gl = this.gl, K = this.K;
    gl.bindTexture(gl.TEXTURE_2D, this.history);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    for (const [start, stop] of history.takeDirty()) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, start, K, stop - start, gl.RGB, gl.FLOAT, history.data.subarray(start * K * 3, stop * K * 3));
    }
  }

  setVisible(ids) {
    const gl = this.gl;
    this.idsData.fill(0);
    this.idsData.set(ids);
    gl.bindTexture(gl.TEXTURE_2D, this.ids);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, IDS_W, this.idsH, gl.RED_INTEGER, gl.UNSIGNED_INT, this.idsData);
    this.visibleCount = ids.length;
  }

  // camera: {view, proj}; span [a, t]; length: the trail's length in frames (for the fade); pixelRatio scales the width.
  draw(camera, viewport, [a, t], length, pixelRatio = 1) {
    if (!this.visibleCount || t <= a) return;
    const points = Math.max(24, Math.min(this.maxPoints, Math.floor(this.pointBudget / this.visibleCount)));
    const gl = this.gl, p = this.program, { stride, c, count } = trailVertices(a, t, points);
    this.points = count;
    gl.useProgram(p.program);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.history); gl.uniform1i(p.loc.u_history, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.ids); gl.uniform1i(p.loc.u_ids, 1);
    gl.uniformMatrix4fv(p.loc.u_view, false, camera.view);
    gl.uniformMatrix4fv(p.loc.u_proj, false, camera.proj);
    gl.uniform2f(p.loc.u_viewport, viewport[0], viewport[1]);
    gl.uniform1i(p.loc.u_a, a); gl.uniform1i(p.loc.u_t, t); gl.uniform1i(p.loc.u_c, c);
    gl.uniform1i(p.loc.u_stride, stride); gl.uniform1i(p.loc.u_count, count);
    gl.uniform1f(p.loc.u_width, this.width * pixelRatio);
    gl.uniform1f(p.loc.u_span, Math.max(1, length - 1));
    gl.uniform1f(p.loc.u_tracks, this.K);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 2 * count, this.visibleCount);
  }
}
