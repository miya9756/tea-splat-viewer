// WebGL2 Gaussian splat renderer.
//
// Per splat, in textures of width TW (static rows first, moving rows from row ``movingOffset``, a multiple of TW):
//   pos   RGBA32F  centre xyz
//   rot   RGBA32F  unit quaternion (w, x, y, z)
//   attr  RGBA32F  scale xyz (exp of the log-scale, or the linear scale of a scale field; its sign is squared away), opacity
//   dc    RGBA32F  SH DC rgb (coded once, or the static rows' and, every frame, the moving rows' of a dc field), SH palette label
//   color RGBA8    written by the colour pass: SH evaluated toward the camera, and opacity
// A colour pass evaluates the SH once per splat whenever the camera or the frame changes; the splat pass draws one
// instanced quad per splat in the order of the latest depth sort, back to front, premultiplied alpha.
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

export const TW = 2048;

const COLOR_VS = `#version 300 es
in vec2 a_corner;
void main() { gl_Position = vec4(a_corner, 0.0, 1.0); }`;

const COLOR_FS = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D u_pos, u_dc, u_attr, u_palette;
uniform vec3 u_eye;
uniform int u_degree, u_coeffs, u_count;
out vec4 o_color;
const float C0 = 0.28209479177387814, C1 = 0.4886025119029199;
vec3 coef(int label, int j) {
  int t = label * 16 + j;
  return texelFetch(u_palette, ivec2(t % ${TW}, t / ${TW}), 0).rgb;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 dc = texelFetch(u_dc, p, 0);
  vec3 c = C0 * dc.rgb;
  if (u_degree > 0) {
    vec3 d = normalize(texelFetch(u_pos, p, 0).xyz - u_eye);
    float x = d.x, y = d.y, z = d.z;
    int l = int(dc.a + 0.5);
    c += -C1 * y * coef(l, 0) + C1 * z * coef(l, 1) - C1 * x * coef(l, 2);
    if (u_degree > 1) {
      float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
      c += 1.0925484305920792 * xy * coef(l, 3) - 1.0925484305920792 * yz * coef(l, 4)
         + 0.31539156525252005 * (2.0 * zz - xx - yy) * coef(l, 5) - 1.0925484305920792 * xz * coef(l, 6)
         + 0.5462742152960396 * (xx - yy) * coef(l, 7);
      if (u_degree > 2) {
        c += -0.5900435899266435 * y * (3.0 * xx - yy) * coef(l, 8) + 2.890611442640554 * xy * z * coef(l, 9)
           - 0.4570457994644658 * y * (4.0 * zz - xx - yy) * coef(l, 10)
           + 0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * coef(l, 11)
           - 0.4570457994644658 * x * (4.0 * zz - xx - yy) * coef(l, 12) + 1.445305721320277 * z * (xx - yy) * coef(l, 13)
           - 0.5900435899266435 * x * (xx - 3.0 * yy) * coef(l, 14);
      }
    }
  }
  o_color = vec4(clamp(c + 0.5, 0.0, 1.0), texelFetch(u_attr, p, 0).a);
}`;

const SPLAT_VS = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
in vec2 a_corner;
in uint a_index;
uniform sampler2D u_pos, u_rot, u_attr, u_color;
uniform mat4 u_view, u_proj;
uniform vec2 u_focal, u_viewport;
uniform float u_scale;
out vec4 v_color;
out vec2 v_xy;
void main() {
  ivec2 tc = ivec2(int(a_index % ${TW}u), int(a_index / ${TW}u));
  vec3 p = texelFetch(u_pos, tc, 0).xyz;
  vec4 cam = u_view * vec4(p, 1.0);
  vec4 clip = u_proj * cam;
  float w = clip.w;
  if (cam.z > -0.02 || any(greaterThan(abs(clip.xy), vec2(1.3 * w)))) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  vec4 q = normalize(texelFetch(u_rot, tc, 0));
  vec4 attr = texelFetch(u_attr, tc, 0);
  float r = q.x, x = q.y, y = q.z, z = q.w;
  mat3 R = mat3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y),
                2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x),
                2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y));
  mat3 M = R * mat3(attr.x * u_scale, 0.0, 0.0, 0.0, attr.y * u_scale, 0.0, 0.0, 0.0, attr.z * u_scale);
  mat3 W = mat3(u_view);
  mat3 T = W * M;
  mat3 V = T * transpose(T);
  float iz = 1.0 / cam.z;
  mat3 J = mat3(-u_focal.x * iz, 0.0, 0.0,
                0.0, -u_focal.y * iz, 0.0,
                u_focal.x * cam.x * iz * iz, u_focal.y * cam.y * iz * iz, 0.0);
  mat3 C = J * V * transpose(J);
  float a = C[0][0] + 0.3, b = C[0][1], c = C[1][1] + 0.3;
  float mid = 0.5 * (a + c), rad = length(vec2(0.5 * (a - c), b));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  vec2 v1 = abs(b) < 1e-9 ? (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(vec2(b, l1 - a));
  vec2 v2 = vec2(-v1.y, v1.x);
  vec2 major = min(3.0 * sqrt(l1), 1024.0) * v1, minor = min(3.0 * sqrt(l2), 1024.0) * v2;
  vec2 offset = a_corner.x * major + a_corner.y * minor;
  gl_Position = vec4(clip.xy / w + offset * 2.0 / u_viewport, 0.0, 1.0);
  v_xy = 3.0 * a_corner;
  v_color = texelFetch(u_color, tc, 0);
}`;

const SPLAT_FS = `#version 300 es
precision highp float;
in vec4 v_color;
in vec2 v_xy;
out vec4 o_color;
void main() {
  float r2 = dot(v_xy, v_xy);
  if (r2 > 9.0) discard;
  float alpha = min(0.99, v_color.a * exp(-0.5 * r2));
  if (alpha < 1.0 / 255.0) discard;
  o_color = vec4(v_color.rgb * alpha, alpha);
}`;

export function compile(gl, vs, fs) {
  const program = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(program, s);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  const loc = {};
  const n = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) { const u = gl.getActiveUniform(program, i); loc[u.name] = gl.getUniformLocation(program, u.name); }
  return { program, loc };
}

export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, premultipliedAlpha: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 is not available');
    if (!gl.getExtension('EXT_color_buffer_float')) { /* RGBA32F is only sampled, not rendered to */ }
    this.gl = gl; this.canvas = canvas;
    this.colorProgram = compile(gl, COLOR_VS, COLOR_FS);
    this.splatProgram = compile(gl, SPLAT_VS, SPLAT_FS);
    this.quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    this.order = gl.createBuffer();
    this.background = [0, 0, 0];
    this.splatScale = 1;
    this.count = 0;
  }

  texture(width, height, internal, format, type, data) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, data);
    return t;
  }

  // scene: {rows, staticRows, movingOffset, moving, attributes (reference.js), staticPos, staticQuat, staticScale | null,
  //         staticDc | null}
  init(scene) {
    const gl = this.gl, { rows, staticRows: S, movingOffset, moving: M, attributes: a } = scene;
    const texels = movingOffset + M, height = Math.max(1, Math.ceil(texels / TW));
    this.height = height; this.movingOffset = movingOffset; this.moving = M; this.staticRows = S; this.rows = rows;
    const size = TW * height * 4;
    const pos = new Float32Array(size), rot = new Float32Array(size), attr = new Float32Array(size), dc = new Float32Array(size);
    const tex = (i) => (i < S ? i : i - S + movingOffset);
    for (let i = 0; i < rows; i++) {
      const o = tex(i) * 4;
      if (a.logScale) {
        attr[o] = Math.exp(a.logScale[3 * i]); attr[o + 1] = Math.exp(a.logScale[3 * i + 1]); attr[o + 2] = Math.exp(a.logScale[3 * i + 2]);
      } else if (i < S) {
        attr[o] = scene.staticScale[3 * i]; attr[o + 1] = scene.staticScale[3 * i + 1]; attr[o + 2] = scene.staticScale[3 * i + 2];
      }
      attr[o + 3] = a.opacity[i];
      if (a.dc) { dc[o] = a.dc[3 * i]; dc[o + 1] = a.dc[3 * i + 1]; dc[o + 2] = a.dc[3 * i + 2]; }
      else if (i < S) { dc[o] = scene.staticDc[3 * i]; dc[o + 1] = scene.staticDc[3 * i + 1]; dc[o + 2] = scene.staticDc[3 * i + 2]; }
      dc[o + 3] = a.shLabel ? a.shLabel[i] : 0;
      rot[o] = 1;
    }
    for (let i = 0; i < S; i++) {
      pos.set(scene.staticPos.subarray(3 * i, 3 * i + 3), 4 * i);
      rot.set(scene.staticQuat.subarray(4 * i, 4 * i + 4), 4 * i);
    }
    this.attrData = attr; this.dcData = dc; this.texelOf = tex;
    this.pos = this.texture(TW, height, gl.RGBA32F, gl.RGBA, gl.FLOAT, pos);
    this.rot = this.texture(TW, height, gl.RGBA32F, gl.RGBA, gl.FLOAT, rot);
    this.attr = this.texture(TW, height, gl.RGBA32F, gl.RGBA, gl.FLOAT, attr);
    this.dc = this.texture(TW, height, gl.RGBA32F, gl.RGBA, gl.FLOAT, dc);
    this.color = this.texture(TW, height, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null);
    this.colorFb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.colorFb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.color, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.degree = a.shDegree;
    const K = Math.max(1, a.entries), prow = Math.ceil((K * 16) / TW), pal = new Float32Array(TW * prow * 4);
    if (a.palette) {
      const C = a.coefficients, n = C / 3;
      for (let k = 0; k < K; k++) for (let j = 0; j < n; j++) {
        const o = (k * 16 + j) * 4;
        pal[o] = a.palette[k * C + j]; pal[o + 1] = a.palette[k * C + n + j]; pal[o + 2] = a.palette[k * C + 2 * n + j];
      }
    }
    this.palette = this.texture(TW, prow, gl.RGBA32F, gl.RGBA, gl.FLOAT, pal);
    this.movePos = new Float32Array(TW * Math.ceil(Math.max(M, 1) / TW) * 4);
    this.moveRot = new Float32Array(this.movePos.length);
    this.moveAttr = a.logScale ? null : attr.slice(movingOffset * 4, movingOffset * 4 + this.movePos.length);
    this.moveDc = a.dc ? null : dc.slice(movingOffset * 4, movingOffset * 4 + this.movePos.length);   // keeps the labels
    const order = new Uint32Array(rows);
    for (let i = 0; i < rows; i++) order[i] = tex(i);
    this.setOrder(order);
    this.colorDirty = true;
  }

  // A few rows' appearance replaced in place (stored rows; log-scales [3n] and base colours [3n]): opacity and SH
  // label kept. For comparing a file's coded appearance with exact values; not used in playback.
  patchRows(rows, logScale, dc) {
    const gl = this.gl;
    rows.forEach((row, n) => {
      const t = this.texelOf(row), o = t * 4, x = t % TW, y = Math.floor(t / TW);
      for (let e = 0; e < 3; e++) { this.attrData[o + e] = Math.exp(logScale[3 * n + e]); this.dcData[o + e] = dc[3 * n + e]; }
      gl.bindTexture(gl.TEXTURE_2D, this.attr);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, 1, 1, gl.RGBA, gl.FLOAT, this.attrData.subarray(o, o + 4));
      gl.bindTexture(gl.TEXTURE_2D, this.dc);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, 1, 1, gl.RGBA, gl.FLOAT, this.dcData.subarray(o, o + 4));
    });
    this.colorDirty = true;
  }

  // Moving rows of one frame: pos [3M], quat [4M] and, for a file with a scale or dc field, scale [3M] and dc [3M], laid
  // out by moving row.
  setMoving(pos, quat, scale = null, dc = null) {
    const gl = this.gl, M = this.moving;
    if (!M) return;
    const mp = this.movePos, mr = this.moveRot;
    for (let i = 0; i < M; i++) { mp[4 * i] = pos[3 * i]; mp[4 * i + 1] = pos[3 * i + 1]; mp[4 * i + 2] = pos[3 * i + 2]; }
    mr.set(quat.subarray(0, 4 * M));
    const y0 = this.movingOffset / TW, h = Math.ceil(M / TW);
    gl.bindTexture(gl.TEXTURE_2D, this.pos);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, y0, TW, h, gl.RGBA, gl.FLOAT, mp);
    gl.bindTexture(gl.TEXTURE_2D, this.rot);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, y0, TW, h, gl.RGBA, gl.FLOAT, mr);
    if (scale && this.moveAttr) {
      const ma = this.moveAttr;
      for (let i = 0; i < M; i++) { ma[4 * i] = scale[3 * i]; ma[4 * i + 1] = scale[3 * i + 1]; ma[4 * i + 2] = scale[3 * i + 2]; }
      gl.bindTexture(gl.TEXTURE_2D, this.attr);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, y0, TW, h, gl.RGBA, gl.FLOAT, ma);
    }
    if (dc && this.moveDc) {
      const md = this.moveDc;
      for (let i = 0; i < M; i++) { md[4 * i] = dc[3 * i]; md[4 * i + 1] = dc[3 * i + 1]; md[4 * i + 2] = dc[3 * i + 2]; }
      gl.bindTexture(gl.TEXTURE_2D, this.dc);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, y0, TW, h, gl.RGBA, gl.FLOAT, md);
    }
    this.colorDirty = true;
  }

  setOrder(order) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.order);
    gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);
    this.count = order.length;
  }

  bind(program, names) {
    const gl = this.gl;
    names.forEach(([uniform, texture], unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.uniform1i(program.loc[uniform], unit);
    });
  }

  // camera: {view Float32Array(16), proj, eye [3], focal [fx, fy]}
  draw(camera) {
    const gl = this.gl, canvas = this.canvas;
    if (this.colorDirty || this.lastEye?.some((v, i) => v !== camera.eye[i])) {
      const p = this.colorProgram;
      gl.useProgram(p.program);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.colorFb);
      gl.viewport(0, 0, TW, this.height);
      gl.disable(gl.BLEND);
      this.bind(p, [['u_pos', this.pos], ['u_dc', this.dc], ['u_attr', this.attr], ['u_palette', this.palette]]);
      gl.uniform3fv(p.loc.u_eye, camera.eye);
      gl.uniform1i(p.loc.u_degree, this.degree);
      const loc = gl.getAttribLocation(p.program, 'a_corner');
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(loc, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.colorDirty = false;
      this.lastEye = camera.eye.slice();
    }
    const p = this.splatProgram;
    gl.useProgram(p.program);
    gl.viewport(0, 0, canvas.width, canvas.height);
    const [r, g, b] = this.background;
    gl.clearColor(r, g, b, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.bind(p, [['u_pos', this.pos], ['u_rot', this.rot], ['u_attr', this.attr], ['u_color', this.color]]);
    gl.uniformMatrix4fv(p.loc.u_view, false, camera.view);
    gl.uniformMatrix4fv(p.loc.u_proj, false, camera.proj);
    gl.uniform2fv(p.loc.u_focal, camera.focal);
    gl.uniform2f(p.loc.u_viewport, canvas.width, canvas.height);
    gl.uniform1f(p.loc.u_scale, this.splatScale);
    const corner = gl.getAttribLocation(p.program, 'a_corner');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.enableVertexAttribArray(corner);
    gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(corner, 0);
    const index = gl.getAttribLocation(p.program, 'a_index');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.order);
    gl.enableVertexAttribArray(index);
    gl.vertexAttribIPointer(index, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(index, 1);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
    gl.vertexAttribDivisor(index, 0);
    gl.disableVertexAttribArray(index);
  }
}
