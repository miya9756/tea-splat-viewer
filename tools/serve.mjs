// A static file server with HTTP range requests, for trying the viewer locally.
//
//   node tools/serve.mjs [--port 8780] [--root .] [--mount scenes=/path/to/tgs/files]
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
let port = 8780, root = process.cwd();
const mounts = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--port') port = Number(args[++i]);
  else if (args[i] === '--root') root = path.resolve(args[++i]);
  else if (args[i] === '--mount') {
    const [prefix, dir] = args[++i].split('=');
    mounts.push(['/' + prefix.replace(/^\/|\/$/g, '') + '/', path.resolve(dir)]);
  }
}
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json',
  '.css': 'text/css', '.tgs': 'application/octet-stream', '.png': 'image/png', '.svg': 'image/svg+xml' };

function resolve(url) {
  const pathname = decodeURIComponent(new URL(url, 'http://x').pathname);
  for (const [prefix, dir] of mounts) {
    if (pathname.startsWith(prefix)) return safe(dir, pathname.slice(prefix.length));
  }
  return safe(root, pathname.slice(1) || 'index.html');
}
function safe(dir, rel) {
  const full = path.resolve(dir, rel);
  return full === dir || full.startsWith(dir + path.sep) ? full : null;
}

http.createServer((req, res) => {
  let file = resolve(req.url);
  try {
    if (file && fs.statSync(file).isDirectory()) file = path.join(file, 'index.html');
  } catch { file = null; }
  let stat;
  try { stat = file && fs.statSync(file); } catch { stat = null; }
  if (!stat || !stat.isFile()) { res.writeHead(404); res.end('not found'); return; }
  const headers = { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream', 'Accept-Ranges': 'bytes',
    'Cache-Control': 'no-cache' };
  const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || '');
  if (range && (range[1] || range[2])) {
    let start = range[1] ? Number(range[1]) : stat.size - Number(range[2]);
    let end = range[1] && range[2] ? Number(range[2]) : stat.size - 1;
    start = Math.max(0, start); end = Math.min(stat.size - 1, end);
    if (start > end) { res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` }); res.end(); return; }
    res.writeHead(206, { ...headers, 'Content-Range': `bytes ${start}-${end}/${stat.size}`, 'Content-Length': end - start + 1 });
    fs.createReadStream(file, { start, end }).pipe(res);
  } else {
    res.writeHead(200, { ...headers, 'Content-Length': stat.size });
    fs.createReadStream(file).pipe(res);
  }
}).listen(port, '127.0.0.1', () => console.log(`serving ${root} on http://127.0.0.1:${port}/`));
