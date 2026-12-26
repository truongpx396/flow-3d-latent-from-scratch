// A small viewer for Gaussian splats: about 100 lines, no other library, works offline.
// It follows chapter 17: flatten each blob to the picture, sort by depth, blend back to front.
"use strict";
(() => {
  const canvas = document.getElementById("splats");
  const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true });
  if (!gl) return; // the page shows pictures below as well
  const NUMBERS = 13; // center 3, covariance 6, color 3, opacity 1
  const bytes = Uint8Array.from(atob(document.getElementById("data").textContent.trim()), (c) =>
    c.charCodeAt(0));
  const splats = new Float32Array(bytes.buffer);
  const count = splats.length / NUMBERS;

  const VERTEX = `#version 300 es
  in vec2 corner; in vec3 center; in vec3 spreadA; in vec3 spreadB; in vec4 paint;
  uniform mat3 axes; uniform float away, zoom; uniform vec2 size;
  out vec2 at; out vec4 color;
  void main() {
    vec3 seen = axes * center;
    float deep = away - seen.z;
    if (deep < 0.05) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    float f = zoom * size.y;
    mat3 spread = mat3(spreadA.x, spreadA.y, spreadA.z, spreadA.y, spreadB.x, spreadB.y,
                       spreadA.z, spreadB.y, spreadB.z);
    mat3 turned = axes * spread * transpose(axes);
    vec3 u = vec3(f / deep, 0.0, f * seen.x / (deep * deep));
    vec3 v = vec3(0.0, f / deep, f * seen.y / (deep * deep));
    float a = dot(u, turned * u) + 0.3, b = dot(u, turned * v), c = dot(v, turned * v) + 0.3;
    float middle = (a + c) / 2.0, half_ = sqrt(max((a - c) * (a - c) / 4.0 + b * b, 1e-9));
    vec2 first = abs(b) > 1e-6 ? normalize(vec2(b, middle + half_ - a))
                               : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
    vec2 second = vec2(-first.y, first.x);
    at = corner * 3.0;
    vec2 pixels = first * at.x * sqrt(middle + half_)
                + second * at.y * sqrt(max(middle - half_, 0.05));
    gl_Position = vec4((seen.xy / deep * f + pixels) / size * 2.0, 0.0, 1.0);
    color = paint;
  }`;
  const FRAGMENT = `#version 300 es
  precision highp float;
  in vec2 at; in vec4 color; out vec4 result;
  void main() {
    float alpha = color.a * exp(-dot(at, at) / 2.0);
    result = vec4(color.rgb * alpha, alpha);
  }`;
  const program = gl.createProgram();
  for (const [kind, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, text);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  gl.useProgram(program);
  const place = (name) => gl.getUniformLocation(program, name);

  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const corner = gl.getAttribLocation(program, "corner");
  gl.enableVertexAttribArray(corner);
  gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  [["center", 3, 0], ["spreadA", 3, 3], ["spreadB", 3, 6], ["paint", 4, 9]].forEach(
    ([name, wide, start]) => {
      const where = gl.getAttribLocation(program, name);
      gl.enableVertexAttribArray(where);
      gl.vertexAttribPointer(where, wide, gl.FLOAT, false, 4 * NUMBERS, 4 * start);
      gl.vertexAttribDivisor(where, 1);
    });
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  let turn = 35, tilt = 25, away = 2.6, spinning = true, last = 0;
  const depth = new Float32Array(count), sorted = new Float32Array(splats.length);
  const order = Uint32Array.from({ length: count }, (_, i) => i);

  function draw() {
    const wide = canvas.clientWidth * devicePixelRatio, high = canvas.clientHeight * devicePixelRatio;
    if (canvas.width !== wide || canvas.height !== high) [canvas.width, canvas.height] = [wide, high];
    const t = turn * Math.PI / 180, e = tilt * Math.PI / 180;
    const right = [Math.cos(t), 0, -Math.sin(t)];
    const toward = [Math.sin(t) * Math.cos(e), Math.sin(e), Math.cos(t) * Math.cos(e)];
    const up = [toward[1] * right[2] - toward[2] * right[1], toward[2] * right[0] - toward[0] * right[2],
                toward[0] * right[1] - toward[1] * right[0]];
    for (let i = 0; i < count; i++) {
      const j = i * NUMBERS;
      depth[i] = splats[j] * toward[0] + splats[j + 1] * toward[1] + splats[j + 2] * toward[2];
    }
    order.sort((a, b) => depth[a] - depth[b]); // the farthest first
    for (let i = 0; i < count; i++) {
      const j = order[i] * NUMBERS;
      sorted.set(splats.subarray(j, j + NUMBERS), i * NUMBERS);
    }
    gl.bufferData(gl.ARRAY_BUFFER, sorted, gl.DYNAMIC_DRAW);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(1, 1, 1, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniformMatrix3fv(place("axes"), true, [...right, ...up, ...toward]);
    gl.uniform1f(place("away"), away);
    gl.uniform1f(place("zoom"), 0.5 / Math.tan(20 * Math.PI / 180));
    gl.uniform2f(place("size"), canvas.width, canvas.height);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
  }

  function spin(now) {
    if (!spinning) return;
    turn += Math.min(now - last, 100) * 0.012;
    last = now;
    draw();
    requestAnimationFrame(spin);
  }
  canvas.addEventListener("pointerdown", (e) => {
    spinning = false;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!e.buttons) return;
    turn -= e.movementX * 0.4;
    tilt = Math.max(-89, Math.min(89, tilt + e.movementY * 0.4));
    draw();
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    spinning = false;
    away = Math.max(0.8, Math.min(8, away * Math.exp(e.deltaY * 0.001)));
    draw();
  }, { passive: false });
  addEventListener("resize", draw);
  draw();
  requestAnimationFrame((now) => { last = now; spin(now); });
})();
