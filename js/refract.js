// Hibiscus through its glass sphere, live: a real-time approximation of VITRO's renderer (threedgrut_r/renderer.py) in
// plain WebGL2, from the lab/refract/ prototype with the same shader. Per pixel: hit the analytic sphere, add its Fresnel
// reflection of the environment, refract in (Snell), march the baked Gaussian volume and the homogeneous medium along the
// straight inner segment, refract out (total internal reflection bounces back in), and light what is left with the
// environment, dimmed by the medium. Assets: assets/refract/ from tools/bake_refract.py.
// mountRefract(box, canDrag) fetches them, puts a canvas in the box and returns {canvas, start, stop, setIor, setSpin, reset, az, setAz}.
// It draws only while started and only when the view changed. Drag orbits like OrbitControls, the wheel zooms.
const BASE = 'assets/refract/';

export async function mountRefract(box, canDrag) {
const canvas = document.createElement('canvas');
const gl = canvas.getContext('webgl2', { antialias: false });
if (!gl) throw new Error('WebGL2 is not available');

const meta = await (await fetch(BASE + 'meta.json')).json();
const [volume, envLo, envHi] = await Promise.all([
  fetch(BASE + 'volume.bin.gz').then(r => new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()),
  fetch(BASE + 'env.jpg').then(r => r.blob()).then(b => createImageBitmap(b, { colorSpaceConversion: 'none' })),
  fetch(BASE + 'env_hi.jpg').then(r => r.blob()).then(b => createImageBitmap(b, { colorSpaceConversion: 'none' })),
]);

const [X, Y, Z] = meta.grid.dims;
const MAX_STEPS = Math.ceil(Math.hypot(X, Y, Z)) + 2; // one voxel per step

function texture(target, setup) {
  const t = gl.createTexture();
  gl.bindTexture(target, t);
  setup();
  gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  for (const w of [gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(target, w, gl.CLAMP_TO_EDGE);
  gl.texParameteri(target, gl.TEXTURE_WRAP_S, target === gl.TEXTURE_3D ? gl.CLAMP_TO_EDGE : gl.REPEAT); // longitude wraps
  return t;
}
gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
const volTex = texture(gl.TEXTURE_3D, () =>
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, X, Y, Z, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(volume)));
// sRGB textures: the hardware linearises before filtering, as the renderer interpolates radiance
const envTex = [envLo, envHi].map(img => texture(gl.TEXTURE_2D, () =>
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, img)));

const vs = `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }`;

const fs = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D uVol;
uniform sampler2D uEnv, uEnvHi;
uniform mat3 uRot;          // camera to world, OpenGL axes (x right, y up, z back)
uniform vec3 uEye;
uniform float uFocal;       // pixels
uniform vec2 uRes;
uniform float uIor;
uniform vec4 uSphere;       // centre, radius
uniform vec3 uLo, uSize;    // grid box
uniform float uVoxel, uDensity;
uniform vec3 uMedColor, uSigAttn, uSigBs;
uniform bool uObjectOnly;   // the object alone on black: straight rays, no medium, no environment
uniform vec2 uEnvSize, uEnvHiSize;
uniform float uEnvHiScale;
out vec4 outColor;
const float PI = 3.14159265358979;

vec3 toSrgb(vec3 c) { c = clamp(c, 0.0, 1.0); return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
vec3 toLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }

// threedgrut_r/environment.py _sample_equirect: Blender z-up layout, row 0 is +z, rows at i / (Eh - 1)
vec2 equirect(vec3 d, vec2 size) {
  float u = -atan(d.y, d.x) / (2.0 * PI) + 0.5;
  float v = 0.5 - asin(clamp(d.z, -1.0, 1.0)) / PI;
  return vec2(u, (v * (size.y - 1.0) + 0.5) / size.y);
}
vec3 env(vec3 d) {
  d = normalize(d);
  vec3 c = texture(uEnv, equirect(d, uEnvSize)).rgb;
  if (max(c.r, max(c.g, c.b)) > 0.95) c = max(c, uEnvHiScale * texture(uEnvHi, equirect(d, uEnvHiSize)).rgb); // above 1
  return c;
}

// threedgrut_r/container.py SphereContainer.intersect: nearest root beyond tMin, the far one from inside
float hitSphere(vec3 o, vec3 d, out vec3 n) {
  vec3 oc = o - uSphere.xyz;
  float b = dot(d, oc), c = dot(oc, oc) - uSphere.w * uSphere.w, disc = b * b - c;
  if (disc < 0.0) return -1.0;
  float r = sqrt(disc), t = -b - r > 1e-6 ? -b - r : -b + r;
  n = (o + t * d - uSphere.xyz) / uSphere.w;
  return t > 1e-6 ? t : -1.0;
}

// threedgrut_r/snell.py, eta = n1 / n2, n against the ray
vec3 refractOrReflect(vec3 d, vec3 n, float eta, out bool tir) {
  float ci = -dot(d, n), s2 = eta * eta * (1.0 - ci * ci);
  tir = s2 >= 1.0;
  return tir ? reflect(d, n) : normalize(eta * d + (eta * ci - sqrt(1.0 - s2)) * n);
}
float fresnel(vec3 d, vec3 n, float eta) {
  float ci = clamp(-dot(d, n), 0.0, 1.0), ct = sqrt(max(0.0, 1.0 - eta * eta * (1.0 - ci * ci)));
  float rs = (eta * ci - ct) / (eta * ci + ct + 1e-8), rp = (eta * ct - ci) / (eta * ct + ci + 1e-8);
  return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

vec3 B(float s) { return exp(-uSigBs * s); }

// one straight segment inside the container: the medium (renderer's medium.cuh) and the Gaussians, front to back
void segment(vec3 o, vec3 d, float len, inout float depth, inout vec3 rgb, inout float T) {
  vec3 inv = 1.0 / d, a = (uLo - o) * inv, b = (uLo + uSize - o) * inv;
  vec3 tn = min(a, b), tf = max(a, b);
  float t0 = clamp(max(max(tn.x, tn.y), tn.z), 0.0, len), t1 = clamp(min(min(tf.x, tf.y), tf.z), t0, len);
  rgb += T * uMedColor * (B(depth) - B(depth + t0));
  float dt = uVoxel;
  // jittered start (interleaved gradient noise) turns step banding into fine noise
  float t = t0 + dt * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  float tPrev = t0;
  for (int i = 0; i < ${MAX_STEPS}; i++) {
    if (t >= t1 || T < 0.001) break;
    vec4 v = texture(uVol, (o + t * d - uLo) / uSize);
    float h = min(t + 0.5 * dt, t1) - tPrev;   // the length this sample stands for
    float alpha = 1.0 - pow(1.0 - min(v.a, 0.999), uDensity * h / uVoxel);
    rgb += T * uMedColor * (B(depth + tPrev) - B(depth + tPrev + h));
    rgb += T * alpha * v.rgb * exp(-uSigAttn * (depth + t));
    T *= 1.0 - alpha;
    tPrev += h;
    t += dt;
  }
  rgb += T * uMedColor * (B(depth + tPrev) - B(depth + len));
  depth += len;
}

void main() {
  vec2 p = gl_FragCoord.xy - 0.5 * uRes;
  vec3 d = normalize(uRot * vec3(p / uFocal, -1.0));
  vec3 o = uEye, n;
  float tHit = hitSphere(o, d, n);
  if (tHit < 0.0) { outColor = vec4(uObjectOnly ? vec3(0.0) : toSrgb(env(d)), 1.0); return; }

  float ior = uObjectOnly ? 1.0 : uIor;
  vec3 rgb = vec3(0.0);
  float T = 1.0, depth = 0.0;
  bool tir;
  o += tHit * d;
  float R = fresnel(d, n, 1.0 / ior);
  vec3 mirrored = env(reflect(d, n));
  d = refractOrReflect(d, n, 1.0 / ior, tir);
  bool inside = !tir;
  for (int bounce = 1; bounce < ${meta.max_bounces} && inside; bounce++) {  // as renderer.py's max_bounces
    float len = hitSphere(o + 1e-4 * d, d, n) + 1e-4;
    segment(o, d, len, depth, rgb, T);
    o += len * d;
    d = refractOrReflect(d, -n, ior, tir);
    inside = tir;
  }
  if (uObjectOnly) { outColor = vec4(rgb, 1.0); return; }
  rgb += T * toSrgb(exp(-uSigAttn * depth) * env(d));
  outColor = vec4(${meta.front_reflection ? 'toSrgb((1.0 - R) * toLinear(rgb) + R * mirrored)' : 'rgb'}, 1.0);
}`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);
const U = name => gl.getUniformLocation(prog, name);
const m = meta.medium, size = meta.grid.dims.map(k => k * meta.grid.voxel);
gl.uniform1i(U('uVol'), 0);
gl.uniform1i(U('uEnv'), 1);
gl.uniform1i(U('uEnvHi'), 2);
gl.uniform4f(U('uSphere'), ...meta.sphere.centre, meta.sphere.radius);
gl.uniform3fv(U('uLo'), meta.grid.lo);
gl.uniform3fv(U('uSize'), size);
gl.uniform1f(U('uVoxel'), meta.grid.voxel);
gl.uniform2f(U('uEnvSize'), envLo.width, envLo.height);
gl.uniform2f(U('uEnvHiSize'), envHi.width, envHi.height);
gl.uniform1f(U('uEnvHiScale'), meta.env.hi_scale);
gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, volTex);
gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, envTex[0]);
gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, envTex[1]);

// camera: orbit about the sphere, z up (the dataset's world); start where video frame 0 does
const centre = meta.sphere.centre;
const home = { az: 0, el: 0.2997, dist: 2.9 }, state = { ...home, fovy: 2 * Math.atan(256 / 1187.4469), ior: 1.47, spin: 0 };

const sub = (a, b) => a.map((v, i) => v - b[i]);
const norm = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function camera() {
  const { az, el, dist } = state;
  const eye = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)].map((v, i) => centre[i] + dist * v);
  const back = norm(sub(eye, centre)), right = norm(cross([0, 0, 1], back)), up = cross(back, right);
  return { rot: [...right, ...up, ...back], eye };
}

// a drag across the box's height turns the scene once, as OrbitControls does in Object only; dragging right turns it right
let drag = null, dirty = true, raf = 0;
canvas.onpointerdown = e => { if (canDrag()) { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); } };
canvas.onpointerup = canvas.onpointercancel = () => { drag = null; };
canvas.onpointermove = e => {
  if (!drag) return;
  const k = 2 * Math.PI / canvas.clientHeight;
  state.az -= (e.clientX - drag[0]) * k;
  // touch: sideways only, as the frames; the page keeps the vertical swipe (touch-action pan-y, js/splat.js)
  if (e.pointerType !== 'touch') state.el = Math.max(-1.45, Math.min(1.45, state.el + (e.clientY - drag[1]) * k));
  drag = [e.clientX, e.clientY]; dirty = true;
};
canvas.addEventListener('wheel', e => {
  if (!canDrag()) return;
  e.preventDefault();
  state.dist = Math.max(meta.sphere.radius * 1.6, Math.min(8, state.dist * Math.exp(e.deltaY * 0.001)));
  dirty = true;
}, { passive: false });

function draw() {
  const dpr = Math.min(devicePixelRatio, 1.5);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; dirty = true; }
  if (!dirty || !w || !h) return;
  dirty = false;
  const { rot, eye } = camera();
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.uniformMatrix3fv(U('uRot'), false, rot);
  gl.uniform3fv(U('uEye'), eye);
  // the field of view spans the box's shorter side, so the sphere fits a tall phone box too
  gl.uniform1f(U('uFocal'), Math.min(canvas.width, canvas.height) / 2 / Math.tan(state.fovy / 2));
  gl.uniform2f(U('uRes'), canvas.width, canvas.height);
  gl.uniform1f(U('uIor'), state.ior);
  gl.uniform1f(U('uDensity'), meta.density_scale);
  gl.uniform1i(U('uObjectOnly'), false);
  gl.uniform3fv(U('uMedColor'), m.color);
  gl.uniform3fv(U('uSigAttn'), m.sigma_attn);
  gl.uniform3fv(U('uSigBs'), m.sigma_bs);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}
const loop = () => { if (state.spin && !drag) { state.az += state.spin; dirty = true; } draw(); raf = requestAnimationFrame(loop); };

canvas.hidden = true;
box.prepend(canvas);
return {
  canvas,
  start() { cancelAnimationFrame(raf); dirty = true; raf = requestAnimationFrame(loop); },
  stop() { cancelAnimationFrame(raf); },
  setIor(v) { state.ior = v; dirty = true; },
  setSpin(v) { state.spin = v; },   // radians per frame, 0 stops the auto-rotation
  reset() { Object.assign(state, home); dirty = true; },
  get az() { return state.az; },   // the orbit angle, radians; 0 is video frame 0, + turns as the frames do
  setAz(v) { state.az = v; dirty = true; },
};
}
