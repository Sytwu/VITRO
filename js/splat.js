// Interactive viewer, three columns: the scene picker (left), the view (centre), the options and the scene's facts (right).
// Object only: three + Spark show the extracted Gaussians, straight rays only. Each object is an spz (tools/ply_to_spz.js)
// with a json beside it holding its up, Gaussian count and spz size. It loads the first time it is shown, then stays in the
// scene and is switched with `visible`.
// Through the glass: the full scene from our renderer, a 180-frame orbit (tools/make_glass.py) scrubbed by dragging.
// Its frames load coarse to fine (every 12th, then every 6th, 3rd, all), so the view turns within a second; until a
// frame is in, the nearest loaded one stands in for it. Only the current scene and view fetch, so a switch takes the
// connection over at once.
// No container: the object and the room with the container and its liquid taken away, the same orbit (nc/ frames), shown
// the same way; switching between the two keeps the frame, so the angle does not jump. Its frames are opaque (the real
// room), so Background and Compare do not apply there.
// Geometry: the object's shell, a grey mesh (tools/make_geom.py: marching cubes of the same Gaussians' density) in the
// same three scene, placed and framed as Object only (the json's up and the box of the Gaussian centres); loaded on first show.
// Compare splits that orbit with a draggable divider: the glass frames left, the extracted object alone (obj/ frames,
// same cameras) right, drawn over the chosen background.
// Nothing heavy loads before the click on "Load the 3D scene"; until then the box shows the object's first glass frame.
// Hibiscus through the glass refracts live instead (js/refract.js, WebGL2), with an IOR slider, and falls back to its frames;
// its compare uses the frames.
// The render loop runs only while the figure is on screen, and only the one of the current view.
// How the controls go together (12/10):
//   Auto-rotate is one setting for every view and scene, off at the start when the system asks for reduced motion; a drag
//     on the view (or the press that starts it) turns it off, and its switch shows that; only the button turns it on.
//   Reset view puts the current view back to its starting angle (frame 0, the live view's home, the 3D start view) and
//     leaves Auto-rotate as it is: when on, it turns on from there.
//   A new scene starts at its starting angle; Through the glass and No container share one frame (and the live Hibiscus
//     its angle); Object only and Geometry open at their start view.
//   Compare belongs to Through the glass: it is disabled in the other views, and leaving Through the glass turns it off.
//   Background applies where the object is shown alone (Object only, Geometry, Compare's right side), else disabled and
//     a line under the swatches says why. The IOR slider shows only with the live Hibiscus.
//   Every click shows the latest request only: a load that finishes after another click is kept for later, not shown;
//     a failed load says so and the same click tries again. A frame that fails is tried again after 0.5, 1 and 2 s (a
//     CDN hiccup passes); the frames say they could not load only while none is in, else the nearest one stands in.
//   Touch screens (12/10): Through the glass and No container (the frames, and the live Hibiscus) turn only sideways, so
//     they take a sideways drag at once and leave a vertical swipe to the page (touch-action pan-y): no tap first. The
//     3D views (Object only, Geometry) take every gesture (turn, pinch to zoom), so there a one-finger drag scrolls the
//     page until a tap on the view hands it over ("Tap to interact"); the view gives it back once scrolled away. With a
//     mouse nothing waits.
import {playButton} from "./shared.js";
const fig = document.getElementById("splat"), box = fig.querySelector(".view"), msg = box.querySelector(".msg");
// Scene facts, all from the data, not the paper:
//   container / medium / ior of Synthetic: VITRO datagen/specs/synthetic/<scene>.json (medium.shape, .preset, .ior, glass);
//     the ior matches the scene's refraction.json medium_ior.
//   Controlled and Wild: refraction.json (medium_ior, container_prompt) of 3dgrut-R/data/ours_{controllable,real_uncontrollable}_v1;
//     "water" confirmed by the user (12/08), the dye colours are seen in the photos.
//   Wild (ReNeuS), the ReNeuS real scenes: refraction.json (container_shape cube, medium_ior 1.45); the photos show a clear solid block, no file names
//     its material. Its medium, and that of Wild, shows "Unknown" for now (user, 12/08).
// arc: ReNeuS captured the front only, so its glass frames stay within ±arc frames (±30°); wider shows floaters.
const OBJS = [
  {name: "Dragonfly", scene: "Blob-LesserEmperorDragonfly", group: "Synthetic", detail: "Amber blob", medium: "Amber", ior: 1.55},
  {name: "Octopus", scene: "Cube-LongArmOctopus", group: "Synthetic", detail: "Glass box", medium: "Formalin", ior: 1.335},
  {name: "Hibiscus", scene: "Sphere-HibiscusRed", group: "Synthetic", detail: "Glass sphere", medium: "Glycerin", ior: 1.47, live: true},
  {name: "Pisa Tower", scene: "Leaning-Tower-of-Pisa-60", group: "Controlled", detail: "Glass jar", medium: "Water, dyed yellow", ior: 1.333},
  {name: "Burj Al Arab", scene: "Burj-Al-Arab-60", group: "Controlled", detail: "Glass tank", medium: "Water", ior: 1.333},
  {name: "Pirate Ship", scene: "Pirate-Ship-60", group: "Controlled", detail: "Glass tank", medium: "Water, dyed green", ior: 1.333},
  {name: "Lanternfly", scene: "sample01", group: "Wild (ReNeuS)", detail: "Clear block", medium: "Unknown", ior: 1.45, arc: 15},
  {name: "Cricket", scene: "sample03", group: "Wild (ReNeuS)", detail: "Clear block", medium: "Unknown", ior: 1.45, arc: 15},
  {name: "Beetle", scene: "sample07", group: "Wild (ReNeuS)", detail: "Clear block", medium: "Unknown", ior: 1.45, arc: 15},
  {name: "Seahorse", scene: "HippocampusTrimaculatus-60", group: "Wild", detail: "Specimen jar", medium: "Unknown", ior: 1.36},
  {name: "Lobster", scene: "MetanephropsThomsoni-60", group: "Wild", detail: "Specimen jar", medium: "Unknown", ior: 1.36},
  {name: "Sturgeon", scene: "AcipenserSinensis-60", group: "Wild", detail: "Specimen jar", medium: "Unknown", ior: 1.36},
];
const N = 180, num = k => String(k).padStart(3, "0");
// frame k of a scene's orbit of a kind: glass (through the glass), obj (the object alone, RGBA), nc (no container)
const url = (o, kind, k) => `assets/glass/${o.scene}/${kind === "glass" ? "" : kind + "/"}${num(k)}.webp`;
const say = t => { msg.textContent = t; msg.hidden = !t; };
let visible = false, started = false, ctx = null, initing = null, cur = 0, mode = "glass", live = null, liveLoading = null, liveOK = true;
let cmp = false, split = .5, bg = "theme", spin = !matchMedia("(prefers-reduced-motion: reduce)").matches;   // compare on, divider position (0-1), background, auto-rotate
let seq = 0;   // counts show() calls: a load whose call is no longer the latest shows nothing

// left: the picker, one row per scene (thumbnail, name, container) under its dataset
const pick = fig.querySelector(".pick");
const btns = OBJS.map((o, i) => {
  let g = pick.querySelector(`[data-g="${o.group}"]`);
  if (!g) { g = pick.appendChild(document.createElement("div")); g.className = "grp"; g.dataset.g = o.group; g.append(Object.assign(document.createElement("h3"), {textContent: o.group})); }
  const b = g.appendChild(document.createElement("button"));
  b.innerHTML = `<img src="assets/glass/thumbs/${o.scene}.webp" alt="" width="48" height="36" loading="lazy"><span><b>${o.name}</b>${o.detail}</span>`;
  b.onclick = () => show(i);
  return b;
});

// right: the options (index.html), wired here
const opts = fig.querySelector(".opts"), $ = s => opts.querySelector(s);
const mbtns = [...opts.querySelectorAll("[data-m]")], bbtns = [...opts.querySelectorAll("[data-bg]")];
const cmpBtn = $(".cmpb"), autoBtn = $(".auto"), ior = $(".ior"), info = $(".info dl");
const why = opts.querySelector(".why");
mbtns.forEach(b => b.onclick = () => setMode(b.dataset.m));
bbtns.forEach(b => b.onclick = () => { bg = b.dataset.bg; paintBg(); });
cmpBtn.onclick = () => { cmp = !cmp; show(cur); };
autoBtn.onclick = () => setSpin(!spin);
$(".reset").onclick = () => {   // the current view back to its starting angle; auto-rotate keeps its state
  if (!frameMode()) { const x = cur3d(OBJS[cur]); return x && frameCam(x); }
  pos = pend = 0; sdir = 1; live?.reset();
};
const [iorIn, iorOut] = [ior.querySelector("input"), ior.querySelector("output")];
iorIn.oninput = () => { iorOut.textContent = (+iorIn.value).toFixed(2); live?.setIor(+iorIn.value); };
function setSpin(on) {
  spin = on; autoBtn.setAttribute("aria-pressed", on);   // the switch always shows the real state
  if (ctx) ctx.controls.autoRotate = on;
  live?.setSpin(on ? 2 * Math.PI / 1800 : 0);   // all views turn once in 30 s at 60 fps
}
// the scene card: dataset and container facts from OBJS, count and download size from the splat's json (a few bytes)
const meta = o => o.meta ??= fetch(`assets/splat/${o.scene}.json`).then(r => r.json()).catch(() => ({}));
async function card(o) {
  const row = (k, v) => v == null ? "" : `<dt>${k}</dt><dd>${v}</dd>`;
  const facts = [["Dataset", o.group], ["Container", o.detail], ["Medium", o.medium], ["IOR", o.ior?.toFixed(o.ior * 100 % 1 ? 3 : 2)]];
  info.innerHTML = facts.map(f => row(...f)).join("");
  info.dataset.name = o.name;   // phones show it before the facts (css), as their picker has no names
  const m = await meta(o);
  if (OBJS[cur] !== o) return;
  info.innerHTML += row("Gaussians", m.count?.toLocaleString("en")) + row("Download", m.bytes && `${(m.bytes / 2 ** 20).toFixed(1)} MB`)
    + row("Mesh", m.geom && `${m.geom.tris.toLocaleString("en")} triangles`);
}

// before loading: a poster and the button that starts everything
const poster = box.appendChild(Object.assign(document.createElement("img"), {className: "poster", alt: ""}));
const loadBtn = box.appendChild(playButton("Load the 3D scene", e => {
  e.stopPropagation();   // on touch screens the viewer still waits for its own tap
  started = true; poster.remove(); loadBtn.remove();
  activate(false); show(cur);
}));

// glass mode draws its frames on a 2D canvas; the box's background (var(--bg)) shows around the square frame
const glass = box.appendChild(document.createElement("canvas")), g2 = glass.getContext("2d");
glass.hidden = true;
// the compare divider: a bar over the canvas, dragged on its own (its events never reach the canvas, so it does not turn)
const wipe = box.appendChild(document.createElement("div")), bar = document.createElement("b");
wipe.className = "wipe"; wipe.hidden = true;
wipe.innerHTML = `<i>Through the glass</i><i>Object only</i>`; wipe.append(bar);
const setSplit = x => { split = x; wipe.style.setProperty("--x", x); };
setSplit(split);
bar.addEventListener("pointerdown", e => { bar.setPointerCapture(e.pointerId); e.stopPropagation(); });
bar.addEventListener("pointermove", e => {
  if (!bar.hasPointerCapture(e.pointerId)) return;
  const r = glass.getBoundingClientRect(), side = Math.min(r.width, r.height);
  setSplit(Math.max(0, Math.min(1, (e.clientX - r.left - (r.width - side) / 2) / side)));
});

// touch screens: the frame views always turn on a sideways drag and scroll on a vertical one; in the 3D views a one-finger
// drag scrolls the page until a tap hands it to the viewer (active)
const touch = matchMedia("(pointer: coarse)").matches, hint = document.createElement("p");
let active = !touch;
hint.className = "hint"; hint.textContent = "Tap to interact"; hint.hidden = true;
box.append(hint);
const touchUI = () => {   // the hint, and which canvas takes which gesture; view() calls it on every change of view
  if (!touch) return;
  hint.hidden = !started || active || !is3d();
  for (const c of [glass, live?.canvas]) if (c) c.style.touchAction = "pan-y";
  if (ctx) { ctx.renderer.domElement.style.touchAction = active ? "none" : "pan-y"; ctx.controls.enabled = active; }
};
const activate = on => {
  if (!touch || !started) return;
  active = on; touchUI();
};
box.addEventListener("click", () => is3d() && activate(true));

// the backgrounds: the page's (var(--bg) of the box), white, black, or a checkerboard of the page's colours;
// one paint for both the Spark scene and the object side of the compare wipe, repainted on a theme switch
const CELL = 12;   // checker square, CSS px
function checker(r) {   // a 2x2-cell tile at r device pixels per CSS px
  const c = Object.assign(document.createElement("canvas"), {width: 2 * CELL * r, height: 2 * CELL * r}), x = c.getContext("2d"), cs = getComputedStyle(box);
  x.fillStyle = cs.backgroundColor; x.fillRect(0, 0, c.width, c.height);
  x.fillStyle = cs.getPropertyValue("--rule"); x.fillRect(0, 0, CELL * r, CELL * r); x.fillRect(CELL * r, CELL * r, CELL * r, CELL * r);
  return c;
}
const bgColor = () => ({white: "#fff", black: "#000"})[bg] ?? getComputedStyle(box).backgroundColor;
function paintBg() {
  bbtns.forEach(b => { b.classList.toggle("on", b.dataset.bg === bg); b.setAttribute("aria-pressed", b.dataset.bg === bg); });
  drawn = "";
  if (!ctx) return;
  const {THREE, scene, renderer} = ctx;
  scene.background?.dispose?.();
  if (bg !== "checker") return void (scene.background = new THREE.Color(bgColor()));
  const t = scene.background = new THREE.CanvasTexture(checker(1));
  Object.assign(t, {magFilter: THREE.NearestFilter, minFilter: THREE.NearestFilter, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, colorSpace: THREE.SRGBColorSpace});
  const s = renderer.getSize(new THREE.Vector2());
  t.repeat.set(s.x / (2 * CELL), s.y / (2 * CELL));
}
new MutationObserver(paintBg).observe(document.documentElement, {attributeFilter: ["data-theme"]});

// drag like OrbitControls: a drag across the box's height is one full turn, dragging right turns the scene right
// (the frames run with the camera moving to its right, so that is backwards), and the same damping gives the inertia
let pos = 0, pend = 0, px = null, drawn = "", raf = 0, sdir = 1, shown = -1;   // shown: the frame on the canvas, -1 none
let held = -1;   // the scene whose frame is on the canvas, -1 none: a 3D view of that scene keeps it on screen while it loads
const at = () => ((Math.round(pos) % N) + N) % N;   // the frame asked for
glass.addEventListener("pointerdown", e => { px = e.clientX; glass.setPointerCapture(e.pointerId); setSpin(false); });
glass.addEventListener("pointermove", e => { if (px !== null) { pend -= (e.clientX - px) * N / glass.clientHeight; px = e.clientX; } });
for (const t of ["pointerup", "pointercancel"]) glass.addEventListener(t, () => px = null);
const tick = () => {
  const o = OBJS[cur], arc = o.arc;
  if (spin && near(o, 0) >= 0) {   // auto-rotate, once there is a frame: one turn in 30 s; inside a front arc it swings back at each end
    if (arc && Math.abs(pos + pend) >= arc - .5) sdir = -Math.sign(pos + pend);
    pend += N / 1800 * sdir;
  }
  if (arc) pend = Math.max(-arc, Math.min(arc, pos + pend)) - pos;   // the target stays inside the arc: a soft stop, no wrap
  const s = pend * .05; pos += s; pend -= s;   // OrbitControls' dampingFactor
  const w = glass.clientWidth, h = glass.clientHeight, r = Math.min(devicePixelRatio, 2);
  const k = near(o, at()), [fr, ob] = need().map(kind => o.f?.[kind]?.imgs);
  const key = `${cur} ${mode} ${k} ${w} ${h} ${ob ? split : ""}`;
  if (key !== drawn) {   // until a frame is in, the canvas stays clear under the loading message
    if (glass.width !== Math.round(w * r) || glass.height !== Math.round(h * r)) { glass.width = Math.round(w * r); glass.height = Math.round(h * r); }
    const side = Math.min(glass.width, glass.height), x0 = (glass.width - side) / 2, y0 = (glass.height - side) / 2;
    g2.clearRect(0, 0, glass.width, glass.height);
    if (k >= 0) g2.drawImage(fr[k], x0, y0, side, side);
    if (k >= 0 && ob) {   // right of the divider: the background, then the object alone
      const sx = x0 + side * split;
      g2.save(); g2.beginPath(); g2.rect(sx, y0, x0 + side - sx, side); g2.clip();
      g2.fillStyle = bg === "checker" ? g2.createPattern(checker(r), "repeat") : bgColor();
      g2.fillRect(sx, y0, x0 + side - sx, side); g2.drawImage(ob[k], x0, y0, side, side);
      g2.restore();
    }
    drawn = k >= 0 ? key : ""; shown = k; held = k >= 0 ? cur : -1;
    if (k >= 0 && ["Loading", ERR].includes(msg.textContent)) say("");
  }
  raf = requestAnimationFrame(tick);
};

// a frame set (the orbit, or only its arc) of a scene and kind: o.f[kind] = {imgs, todo, busy, err}, imgs[k] once frame k
// is in. Coarse to fine (every 12th frame first), 12 at a time, and only while the current view needs it: an old
// scene's or view's frames wait for its next show(). A frame that failed every try is left out until then.
const STEPS = [12, 6, 3, 1], ERR = "The frames could not load. Click the view again to retry.";
function frames(o, kind) {
  let f = (o.f ??= {})[kind];
  if (!f) {
    const js = o.arc ? Array.from({length: 2 * o.arc + 1}, (_, j) => j - o.arc) : [...Array(N).keys()];   // an arc: its frames only
    const lvl = j => STEPS.findIndex(s => j % s === 0);
    f = o.f[kind] = {imgs: [], todo: js.sort((a, b) => lvl(a) - lvl(b)).map(j => (j + N) % N), busy: 0, tries: [], miss: []};
  }
  f.todo.unshift(...f.miss.splice(0));   // the frames that failed every try get another round
  const wanted = () => o === OBJS[cur] && need().includes(kind);
  const pump = () => {
    while (f.busy < 12 && f.todo.length && wanted()) {
      const k = f.todo.shift(), im = new Image();
      f.busy++;
      im.onload = () => { f.busy--; f.imgs[k] = im; pump(); };
      im.onerror = () => {   // the rest go on; this one again after 0.5, 1, 2 s, then it waits for the next round
        f.busy--; pump();
        const n = f.tries[k] = (f.tries[k] ?? 0) + 1;
        if (n <= 3) return setTimeout(() => { f.todo.unshift(k); pump(); }, 250 * 2 ** n);
        f.tries[k] = 0; f.miss.push(k);
        if (wanted() && near(o, 0) < 0) say(ERR);   // only with nothing to draw
      };
      im.src = url(o, kind, k);
    }
  };
  pump();
}
// the frame sets the current view draws: none for the 3D views and the live Hibiscus
const need = () => mode === "nc" ? ["nc"] : mode === "glass" && !liveOn() ? (cmp ? ["glass", "obj"] : ["glass"]) : [];
// the loaded frame nearest to frame k in every set the view needs (Compare draws both sides at one angle), -1 for none
function near(o, k) {
  const sets = need().map(kind => o.f?.[kind]?.imgs);
  if (!sets.length || !sets.every(Boolean)) return -1;
  for (let d = 0; d <= N / 2; d++) for (const j of [(k - d + N) % N, (k + d) % N]) if (sets.every(s => s[j])) return j;
  return -1;
}

function showFrames() {   // the frames load on their own; tick() takes "Loading" away at the first one drawn
  const o = OBJS[cur];
  need().forEach(kind => frames(o, kind));
  if (near(o, 0) < 0) say("Loading");
}

async function showLive(t) {
  if (!live) say("Loading");
  try {
    live = await (liveLoading ??= import("./refract.js").then(m => {
      const l = m.mountRefract(box, () => true);   // a frame view: it takes its drags at once, on touch too
      return l.then(l => { l.canvas.addEventListener("pointerdown", () => setSpin(false)); return l; });
    }));
  } catch (err) {
    console.warn(err); liveOK = false; liveLoading = null;   // no WebGL 2 (or its assets failed): the pre-rendered frames instead
    if (t === seq) { view(); showFrames(); }
    return;
  }
  if (t !== seq) return;
  live.setIor(+iorIn.value); setSpin(spin); activate(active); view();
  say("");
}

async function init() {   // throws with the message to show; show() says it only if a 3D view is still asked for
  if (!document.createElement("canvas").getContext("webgl2")) throw Object.assign(new Error("no WebGL 2"), {say: "This view needs WebGL 2, which this browser does not offer. Through the glass and No container still work."});
  const [THREE, {OrbitControls}, {SparkRenderer, SplatMesh}] = await Promise.all([
    import("three"), import("three/addons/controls/OrbitControls.js"), import("@sparkjsdev/spark")]);
  const renderer = new THREE.WebGLRenderer({antialias: false});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  renderer.domElement.hidden = !is3d();
  box.prepend(renderer.domElement);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(35, 1, .01, 100);
  scene.add(new SparkRenderer({renderer}));
  // Geometry's lights: a soft sky/ground fill and a key light above-left of the camera, moving with it
  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(-1, 1.5, 1); camera.add(key, key.target);
  scene.add(camera, new THREE.HemisphereLight(0xffffff, 0x7a808a, 1.1));
  const controls = new OrbitControls(camera, renderer.domElement);
  Object.assign(controls, {enableDamping: true, enablePan: false, autoRotate: spin, autoRotateSpeed: -2});   // a turn in 30 s; negative: the camera moves to its right, as the glass frames and the live view do (positive is a drag to the right)
  controls.addEventListener("start", () => setSpin(false));   // a drag stops the auto-rotation, the button starts it again (same as the frames)
  ctx = {THREE, SplatMesh, renderer, scene, camera, controls,
    shellMat: new THREE.MeshStandardMaterial({color: 0xc9ccd1, roughness: .8, side: THREE.DoubleSide})};
  new ResizeObserver(() => {
    const {clientWidth: w, clientHeight: h} = box;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    paintBg();   // the checker keeps its square size
  }).observe(box);
  if (touch) activate(active);
  view();
  await show(cur);
}

async function load(o) {
  const {THREE, SplatMesh, scene} = ctx;
  const m = await meta(o), mesh = new SplatMesh({url: `assets/splat/${o.scene}.spz`});
  await mesh.initialized;
  return place(mesh, m.up, mesh.getBoundingBox());
}
// the data is in the scene's world frame: turn its up to three's +y, then centre the box of its Gaussian centres
// (the json centre is a median that sits low on tall objects, so only its up is used)
function place(x, up, box) {
  const {THREE, scene} = ctx;
  const q = x.quaternion.setFromUnitVectors(new THREE.Vector3(...up).normalize(), new THREE.Vector3(0, 1, 0));
  const bb = box.applyMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(q));
  x.position.copy(bb.getCenter(new THREE.Vector3()).negate());
  x.userData.size = bb.getSize(new THREE.Vector3());
  x.visible = false;
  scene.add(x);
  return x;
}
// Geometry: the glb holds the mesh in the spz's frame; the json's box is the splat's getBoundingBox, so both sit alike
async function loadShell(o) {
  const {THREE, shellMat} = ctx;
  const [{GLTFLoader}, m] = await Promise.all([import("three/addons/loaders/GLTFLoader.js"), meta(o)]);
  const g = (await new GLTFLoader().loadAsync(`assets/geom/${o.scene}.glb`)).scene;
  g.traverse(c => { if (c.isMesh) { c.geometry.computeVertexNormals(); c.material = shellMat; } });
  return place(g, m.up, new THREE.Box3(new THREE.Vector3(...m.box[0]), new THREE.Vector3(...m.box[1])));
}
const cur3d = o => mode === "splat" ? o.mesh : mode === "geom" ? o.shell : null;
const frameMode = () => mode === "glass" || mode === "nc", is3d = () => !frameMode();

// the object's start view: the whole box in frame, looking along its thinner horizontal axis so a flat object starts face-on
function frameCam(x) {
  const {camera, controls} = ctx, size = x.userData.size;
  const h = size.y / 2, w = Math.hypot(size.x, size.z) / 2, t = Math.tan(camera.fov * Math.PI / 360);
  const d = Math.max(h / t, w / (t * camera.aspect)) * 1.05 + w / 2;
  controls._sphericalDelta.set(0, 0, 0);   // drop the damping's leftover turn, or it carries on past the reset
  camera.position.set(size.x < size.z ? d : 0, d * .15, size.x < size.z ? 0 : d); controls.target.set(0, 0, 0); controls.update();
}

function setMode(m) {
  if (m !== "glass") cmp = false;   // Compare belongs to Through the glass
  mode = m;
  mbtns.forEach(b => { b.classList.toggle("on", b.dataset.m === m); b.setAttribute("aria-pressed", b.dataset.m === m); });
  show(cur);
}

async function show(i) {
  const t = ++seq;
  if (cur !== i) { pos = pend = 0; sdir = 1; live?.reset(); }   // a new scene starts at its frame 0
  cur = i;
  btns.forEach((b, j) => { b.classList.toggle("on", j === i); b.setAttribute("aria-current", j === i); });
  const o = OBJS[i];
  say(""); card(o); view();
  if (!started) return void (poster.src = url(o, mode === "nc" ? "nc" : "glass", 0));
  if (frameMode()) return liveOn() ? showLive(t) : showFrames();
  const m = mode, [k, kl, fn] = m === "splat" ? ["mesh", "loading", load] : ["shell", "sloading", loadShell];
  // nothing of another scene or view stays on screen while this one loads
  OBJS.forEach(p => { if (p.mesh) p.mesh.visible = false; if (p.shell) p.shell.visible = false; });
  if (!ctx) {   // init shows `cur` when it is done
    say("Loading");
    initing ??= init().catch(err => { console.warn(err); if (is3d()) say(err.say ?? "The 3D viewer could not load. Click the view again to retry."); }).finally(() => initing = null);
    return;
  }
  if (!o[k]) say("Loading");
  try {
    o[k] = await (o[kl] ??= fn(o));
  } catch (err) {
    o[kl] = null; console.warn(err);
    if (t === seq) say("The 3D view could not load. Click the view again to retry.");
    return;
  }
  if (t !== seq) return;   // another button was clicked while this one loaded
  o[k].visible = true;
  frameCam(o[k]);
  say(""); view();   // the 3D view takes the place of the frame held while it loaded
}
// which canvas shows: three's (Object only, Geometry), the live refraction (Hibiscus through the glass, not comparing), or the
// frames (Through the glass, No container); one loop at most. The live view and the frames hand their angle to each other.
// A 3D view that is still loading (or failed) shows the scene's last frame under its message instead of a blank box; a
// new scene or a view without frames drops it.
const liveOn = () => mode === "glass" && OBJS[cur].live && liveOK && !cmp;
function view() {
  const lv = liveOn() && !!live;
  if (live && lv === live.canvas.hidden) lv ? live.setAz(pos * 2 * Math.PI / N) : (pos = live.az * N / (2 * Math.PI), pend = 0);
  const hold = is3d() && held === cur && !cur3d(OBJS[cur])?.visible;
  glass.hidden = !started || (!frameMode() || liveOn()) && !hold;   // while the live view loads, only its message shows
  if (glass.hidden) held = -1;
  box.classList.toggle("held", hold);   // css dims the frame under the message
  wipe.hidden = !started || mode !== "glass" || !cmp;
  if (ctx) ctx.renderer.domElement.hidden = !started || !is3d() || hold;
  if (live) live.canvas.hidden = !lv;
  ior.hidden = !lv;
  cmpBtn.disabled = mode !== "glass"; cmpBtn.setAttribute("aria-pressed", cmp);
  cmpBtn.title = mode === "glass" ? "Split the view: through the glass on the left, the object alone on the right. Drag the divider."
    : "Compare is for Through the glass.";
  const bgOn = is3d() || (mode === "glass" && cmp);   // the background shows only behind the object alone
  bbtns.forEach(b => b.disabled = !bgOn);
  why.hidden = bgOn;
  why.textContent = mode === "nc" ? "This view keeps the real room." : "Only when the object is alone.";
  drawn = ""; shown = -1; loop(); touchUI();
}
const loop = () => {
  ctx?.renderer.setAnimationLoop(visible && started && is3d() ? () => { ctx.controls.update(); ctx.renderer.render(ctx.scene, ctx.camera); } : null);
  cancelAnimationFrame(raf); raf = 0; live?.stop();
  if (visible && started && frameMode()) liveOn() && live ? live.start() : raf = requestAnimationFrame(tick);
};
// for tools/test_viewer.py: what the viewer shows
fig.state = () => ({mode, cur, cmp, spin, bg, started, shown, at: at(), pos, az: live?.az, liveOK, scene: OBJS[cur].scene, live: OBJS[cur].live,
  obj3d: !!cur3d(OBJS[cur])?.visible, cam: ctx?.camera.position.toArray(), els: {glass, three: ctx?.renderer.domElement, live: live?.canvas}});

setSpin(spin); paintBg(); setMode(mode);
new IntersectionObserver(([e]) => {
  visible = e.isIntersecting; loop();
  if (!visible) activate(false);
}, {rootMargin: "200px"}).observe(fig);
