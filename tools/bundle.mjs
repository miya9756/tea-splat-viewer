// Writes the viewer as one self-contained HTML page: every module inlined, the workers started from blob URLs.
//
//   node tools/bundle.mjs [--out dist/viewer.html]
//
// The page then makes no request of its own except for the .tgs file (and a preview patch, when one is named). A host
// that admits a request only when the referring page's URL carries a token, as a private Hugging Face Space does with
// `__sign`, serves the page and the file, where it would refuse the separate modules and workers: their requests refer
// to a module's URL, which carries no token.
//
// The transform knows only the forms this repository uses: one-line `import { a, b as c } from './x.js'`, `export`
// before a function, class, const or let, and `export { a, b }`. Anything else stops it.
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const out = path.resolve(args.includes('--out') ? args[args.indexOf('--out') + 1] : path.join(root, 'dist', 'viewer.html'));

const IMPORT = /^import\s*\{([^}]*)\}\s*from\s*'(\.\/[\w./-]+\.js)';\s*$/;
const EXPORT_DECL = /^export\s+(?:async\s+)?(function\*?|class|const|let)\s+([A-Za-z_$][\w$]*)/;
const EXPORT_LIST = /^export\s*\{([^}]*)\};?\s*$/;
const WORKER = /new Worker\(new URL\('\.\/([\w-]+\.js)', import\.meta\.url\), \{ type: 'module' \}\)/;

// The modules reachable from `entries` (paths relative to root), dependencies first, each as code that sets __m[key].
function bundle(entries) {
  const order = [], seen = new Set();
  function visit(file, chain) {
    if (seen.has(file)) return;
    if (chain.includes(file)) throw new Error('import cycle: ' + [...chain, file].join(' -> '));
    const text = fs.readFileSync(path.join(root, file), 'utf8');
    const deps = [];
    for (const line of text.split('\n')) {
      if (/^\s*import\b/.test(line)) {
        const m = IMPORT.exec(line);
        if (!m) throw new Error(`${file}: an import form the bundler does not know: ${line}`);
        deps.push(path.posix.join(path.posix.dirname(file), m[2]));
      }
    }
    for (const d of deps) visit(d, [...chain, file]);
    seen.add(file);
    order.push(file);
  }
  for (const e of entries) visit(e, []);
  return order.map((file) => {
    const names = [];
    const lines = fs.readFileSync(path.join(root, file), 'utf8').split('\n').map((line) => {
      let m = IMPORT.exec(line);
      if (m) {
        const dep = path.posix.join(path.posix.dirname(file), m[2]);
        const bindings = m[1].split(',').map((s) => s.trim()).filter(Boolean).map((s) => s.replace(/\s+as\s+/, ': '));
        return `const { ${bindings.join(', ')} } = __m[${JSON.stringify(dep)}];`;
      }
      if ((m = EXPORT_DECL.exec(line))) { names.push(m[2]); return line.replace(/^export\s+/, ''); }
      if ((m = EXPORT_LIST.exec(line))) { names.push(...m[1].split(',').map((s) => s.trim()).filter(Boolean)); return ''; }
      if (/^\s*export\b/.test(line)) throw new Error(`${file}: an export form the bundler does not know: ${line}`);
      const replaced = line.replace(new RegExp(WORKER.source, 'g'), (_, name) => `new Worker(__workerUrl(${JSON.stringify(name)}))`);
      if (/import\.meta/.test(replaced)) throw new Error(`${file}: import.meta outside a worker start: ${line}`);
      return replaced;
    });
    return `__m[${JSON.stringify(file)}] = (() => {\n${lines.join('\n')}\nreturn { ${names.join(', ')} };\n})();`;
  }).join('\n\n');
}
// Each worker as one classic script.
const workers = {};
for (const name of ['decode_worker.js', 'sort_worker.js', 'track_worker.js']) {
  workers[name] = `'use strict';\nconst __m = {};\n${bundle(['src/' + name])}\n`;
}

const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
const start = html.indexOf('<script type="module">'), end = html.indexOf('</script>', start);
if (start < 0 || end < 0 || html.split('<script').length !== 2) throw new Error('index.html: expected one module script and no other');
const page = html.slice(start + '<script type="module">'.length, end);
const entryImports = page.split('\n').filter((l) => /^\s*import\b/.test(l));
for (const line of entryImports) if (!IMPORT.test(line)) throw new Error('index.html: an import form the bundler does not know: ' + line);
const entries = entryImports.map((l) => path.posix.normalize(IMPORT.exec(l)[2]));
const pageBody = page.split('\n').map((line) => {
  const m = IMPORT.exec(line);
  if (!m) return line;
  const bindings = m[1].split(',').map((s) => s.trim()).filter(Boolean).map((s) => s.replace(/\s+as\s+/, ': '));
  return `const { ${bindings.join(', ')} } = __m[${JSON.stringify(path.posix.normalize(m[2]))}];`;
}).join('\n');

const script = [
  '// Bundled by tools/bundle.mjs from the modules under src/; edit those, not this.',
  'const __m = {};',
  `const __workerCode = ${JSON.stringify(workers)};`,
  'const __workerUrls = {};',
  'function __workerUrl(name) {',
  "  return __workerUrls[name] || (__workerUrls[name] = URL.createObjectURL(new Blob([__workerCode[name]], { type: 'text/javascript' })));",
  '}',
  bundle(entries),
  pageBody,
].join('\n').replace(/<\/script/gi, '<\\/script');

fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, html.slice(0, start) + '<script type="module">\n' + script + '\n' + html.slice(end));
console.log(`${path.relative(process.cwd(), out)}: ${fs.statSync(out).size} bytes`);
