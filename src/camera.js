// An orbit camera: drag to orbit, right- or shift-drag to pan, wheel or pinch to dolly.
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => mul(a, 1 / Math.hypot(a[0], a[1], a[2]));

export const UPS = { z: [0, 0, 1], '-z': [0, 0, -1], y: [0, 1, 0], '-y': [0, -1, 0], x: [1, 0, 0], '-x': [-1, 0, 0] };

export class OrbitCamera {
  // view: {target, eye, up, fovY (degrees)}
  constructor(view) {
    this.fovY = (view.fovY ?? 50) * Math.PI / 180;
    this.set(view);
    this.version = 0;
  }

  set({ target, eye, up }) {
    this.up = norm(up);
    this.target = target.slice();
    const d = sub(eye, target);
    this.distance = Math.hypot(d[0], d[1], d[2]);
    // a frame (e1, e2, up): yaw about up from e1, pitch toward up
    const helper = Math.abs(this.up[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    this.e1 = norm(cross(helper, this.up));
    this.e2 = cross(this.up, this.e1);
    const u = dot(d, this.up) / this.distance;
    this.pitch = Math.asin(Math.max(-1, Math.min(1, u)));
    this.yaw = Math.atan2(dot(d, this.e2), dot(d, this.e1));
    this.version = (this.version || 0) + 1;
  }

  static framing(bounds, up, fovY = 50) {
    const lo = bounds.min, hi = bounds.max, target = mul(add(lo, hi), 0.5);
    const radius = 0.5 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const distance = radius / Math.sin((fovY * Math.PI) / 360) * 0.9;
    const u = norm(up), helper = Math.abs(u[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const side = norm(cross(helper, u)), front = cross(u, side);
    const dir = norm(add(add(mul(front, -Math.cos(0.3)), mul(side, 0.35)), mul(u, Math.sin(0.3))));
    return { target, eye: add(target, mul(dir, distance)), up: u, fovY };
  }

  eye() {
    const c = Math.cos(this.pitch), d = this.distance;
    const dir = add(add(mul(this.e1, c * Math.cos(this.yaw)), mul(this.e2, c * Math.sin(this.yaw))), mul(this.up, Math.sin(this.pitch)));
    return add(this.target, mul(dir, d));
  }

  // -> {view, proj (column-major Float32Array(16)), eye, focal [fx, fy] in pixels}
  matrices(width, height) {
    const eye = this.eye(), f = norm(sub(this.target, eye));
    let s = cross(f, this.up);
    if (Math.hypot(...s) < 1e-9) s = this.e1;
    s = norm(s);
    const u = cross(s, f);
    const view = new Float32Array([s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0,
      -dot(s, eye), -dot(u, eye), dot(f, eye), 1]);
    const near = this.distance * 0.01, far = this.distance * 100, t = 1 / Math.tan(this.fovY / 2), aspect = width / height;
    const proj = new Float32Array([t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, (2 * far * near) / (near - far), 0]);
    return { view, proj, eye, focal: [(t / aspect) * width / 2, t * height / 2] };
  }

  orbit(dx, dy) {
    this.yaw -= dx * 0.005;
    this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * 0.005));
    this.version++;
  }

  pan(dx, dy, height) {
    const eye = this.eye(), f = norm(sub(this.target, eye)), s = norm(cross(f, this.up)), u = cross(s, f);
    const k = (2 * this.distance * Math.tan(this.fovY / 2)) / height;
    this.target = add(this.target, add(mul(s, -dx * k), mul(u, dy * k)));
    this.version++;
  }

  dolly(factor) {
    this.distance = Math.max(1e-4, this.distance * factor);
    this.version++;
  }

  attach(element) {
    let last = null, mode = null;
    const pointers = new Map();
    element.addEventListener('contextmenu', (e) => e.preventDefault());
    element.addEventListener('pointerdown', (e) => {
      element.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      mode = e.button === 2 || e.shiftKey ? 'pan' : 'orbit';
      last = [e.clientX, e.clientY];
    });
    element.addEventListener('pointermove', (e) => {
      if (!pointers.has(e.pointerId)) return;
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()], before = Math.hypot(a[0] - b[0], a[1] - b[1]);
        pointers.set(e.pointerId, [e.clientX, e.clientY]);
        const [c, d] = [...pointers.values()], after = Math.hypot(c[0] - d[0], c[1] - d[1]);
        if (before > 0 && after > 0) this.dolly(before / after);
        return;
      }
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      const dx = e.clientX - last[0], dy = e.clientY - last[1];
      last = [e.clientX, e.clientY];
      if (mode === 'pan') this.pan(dx, dy, element.clientHeight);
      else this.orbit(dx, dy);
    });
    const end = (e) => { pointers.delete(e.pointerId); if (pointers.size === 1) last = [...pointers.values()][0]; };
    element.addEventListener('pointerup', end);
    element.addEventListener('pointercancel', end);
    element.addEventListener('wheel', (e) => { e.preventDefault(); this.dolly(Math.exp(e.deltaY * 0.001)); }, { passive: false });
  }
}
