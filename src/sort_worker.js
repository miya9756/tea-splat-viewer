// Depth sort off the main thread: a 16-bit counting sort of view depth between the 0.5th and 99.5th percentile of a
// sample, far to near, the clamped ends ordered exactly. Returns texture indices for back-to-front blending.
//
// Messages in:  {type: 'static', positions Float32Array [3S], movingOffset}   the static rows, once
//               {type: 'sort', id, view Float32Array(16), moving Float32Array [3M] | null}
// Messages out: {type: 'sorted', id, order Uint32Array, count, ms}
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

let staticPos = new Float32Array(0), movingPos = new Float32Array(0), movingOffset = 0;
let depth = new Float32Array(0), keys = new Uint16Array(0), counts = new Uint32Array(65536);

function sort(view) {
  const S = staticPos.length / 3, M = movingPos.length / 3, N = S + M;
  if (depth.length < N) { depth = new Float32Array(N); keys = new Uint16Array(N); }
  // OpenGL view space looks down -z: depth = -(row 2 of the view matrix) . (x, y, z, 1)
  const a = -view[2], b = -view[6], c = -view[10], d = -view[14];
  for (let i = 0; i < S; i++) depth[i] = a * staticPos[3 * i] + b * staticPos[3 * i + 1] + c * staticPos[3 * i + 2] + d;
  for (let i = 0; i < M; i++) depth[S + i] = a * movingPos[3 * i] + b * movingPos[3 * i + 1] + c * movingPos[3 * i + 2] + d;
  const sample = Math.min(N, 8192), picks = new Float32Array(sample);
  for (let i = 0; i < sample; i++) picks[i] = depth[Math.floor((i * N) / sample)];
  picks.sort();
  let lo = picks[Math.floor(sample * 0.005)], hi = picks[Math.min(sample - 1, Math.floor(sample * 0.995))];
  if (!(hi > lo)) hi = lo + 1e-6;
  const scale = 65535 / (hi - lo);
  counts.fill(0);
  for (let i = 0; i < N; i++) {
    let k = (depth[i] - lo) * scale;
    k = k < 0 ? 0 : k > 65535 ? 65535 : k;
    keys[i] = 65535 - (k | 0);                      // far first
    counts[keys[i]]++;
  }
  let sum = 0;
  for (let k = 0; k < 65536; k++) { const n = counts[k]; counts[k] = sum; sum += n; }
  const order = new Uint32Array(N);
  for (let i = 0; i < N; i++) order[counts[keys[i]]++] = i < S ? i : i - S + movingOffset;
  // The clamped end buckets, ordered exactly (far first).
  const exact = (from, to) => {
    if (to - from < 2) return;
    const idx = Array.from(order.subarray(from, to));
    const dep = (t) => depth[t < movingOffset ? t : S + t - movingOffset];
    idx.sort((u, v) => dep(v) - dep(u));
    order.set(idx, from);
  };
  let first = 0;
  while (first < N && keys[order[first] < movingOffset ? order[first] : S + order[first] - movingOffset] === 0) first++;
  exact(0, first);
  let last = N;
  while (last > 0 && keys[order[last - 1] < movingOffset ? order[last - 1] : S + order[last - 1] - movingOffset] === 65535) last--;
  exact(last, N);
  return order;
}

self.onmessage = (event) => {
  const msg = event.data;
  if (msg.type === 'static') { staticPos = msg.positions; movingOffset = msg.movingOffset; return; }
  if (msg.type === 'sort') {
    if (msg.moving) movingPos = msg.moving;
    const t0 = performance.now();
    const order = sort(msg.view);
    self.postMessage({ type: 'sorted', id: msg.id, order, count: order.length, ms: performance.now() - t0 }, [order.buffer]);
  }
};
