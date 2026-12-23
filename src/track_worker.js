// A track worker: the positions of some moving rows at every frame of one block, decoded from the block's position
// field alone (only the tiles that hold one of those rows).
//
// Messages in:  {type: 'block', id, start, stop, moving, epsilon, position: Uint8Array, rows: Int32Array (ascending)}
// Messages out: {type: 'block', id, start, stop, ms, data: Float32Array [frames][rows][3]}
//               {type: 'error', id, message}
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import { decodeTile, evalRows, fieldTiles } from './tea.js';

self.onmessage = (event) => {
  const msg = event.data;
  try {
    const t0 = performance.now(), T = msg.stop - msg.start, rows = msg.rows, K = rows.length;
    const data = new Float32Array(T * K * 3);
    let first = 0, j = 0;
    for (const tile of fieldTiles(msg.position, 'position', msg.start, msg.stop, msg.moving, msg.epsilon)) {
      const end = first + tile.count;
      let k = j;
      while (k < K && rows[k] < end) k++;
      if (k > j) {
        const model = decodeTile(tile.bytes, tile.count, T, msg.epsilon);
        const local = rows.subarray(j, k).map((r) => r - first);
        for (let t = 0; t < T; t++) evalRows(model, t, local, data.subarray((t * K + j) * 3, (t * K + k) * 3), 0);
      }
      first = end;
      j = k;
    }
    self.postMessage({ type: 'block', id: msg.id, start: msg.start, stop: msg.stop, ms: performance.now() - t0, data }, [data.buffer]);
  } catch (error) {
    self.postMessage({ type: 'error', id: msg.id, message: String((error && error.message) || error) });
  }
};
