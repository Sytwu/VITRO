import {playButton} from "./shared.js";
import {alpha} from "./alpha.js";

// Results: mode tabs (object only | through the glass) times dataset tabs. Each pair is ONE atlas video
// (tools/make_cmp.py -> assets/cmp2): rows = scenes, columns = methods, all tiles one size. Every card is a canvas that
// draws its tile from that video, so a view decodes once and its columns stay in sync. Object atlases are stacked alpha
// (alpha.js), so the object sits on the page colour. Posters only until "Play the comparison". ONE video element plays
// every view: a tab switch swaps its src and keeps the clock, so only one atlas is ever decoding; once the shown view is
// all in (its buffered end reaches its end), the views one click away (its other mode, the next dataset) are fetched into
// the cache, so the switch need not wait, and the shown one does not share its bandwidth with them; not on phones or
// with Save-Data, where that is 2-4 MB nobody asked for. Phones (css: max-width 600px) show one scene at a
// time, its methods as a 3 x 2 grid of cards that carry their own labels: a third tab row picks the scene.
const sec = document.getElementById("results"), box = sec.querySelector(".cmp"), A = "assets/cmp2/";
sec.querySelector(".tabs").insertAdjacentHTML("beforeend", '<div class="seg" data-k="row" hidden></div>');   // phones: the scene
const segs = Object.fromEntries([...sec.querySelectorAll(".seg")].map(s => [s.dataset.k, s]));
const cur = {mode: "obj", tab: "", row: "0"}, views = {};
const phone = matchMedia("(max-width:600px)"), light = () => phone.matches || navigator.connection?.saveData;
let M, shown, started = false, inView = false;

// a view's grid: header row, then a row name and a card per column; a cell without frames yet shows its note
const build = (t, v) => {
  const [tw, th] = M.tile, R = t.rows.length, C = v.cols.length;
  const el = Object.assign(document.createElement("div"), {className: "grid"});
  el.style.setProperty("--n", C);
  el.innerHTML = "<div></div>" + v.cols.map(([l, c]) => `<div class="ch ${c}">${l}</div>`).join("") +
    t.rows.map((name, r) => `<div class="rh" data-r="${r}">${name}</div>` + v.cols.map(([l, c], k) => v.wait[r][k]
      ? `<div class="card wait ${c}" data-r="${r}"><span>${v.wait[r][k]}</span></div>`
      : `<div class="card ${c}" data-r="${r}"><i class="lab">${l}</i><canvas data-r="${r}" data-k="${k}" style="background-image:url(${A + v.poster});` +
        `background-size:${C * 100}% ${R * 100}%;background-position:${k / (C - 1) * 100}% ${r / (R - 1) * 100}%"></canvas></div>`).join("")).join("");
  const cs = [...el.querySelectorAll("canvas")];
  cs.forEach(x => x.rect = [x.dataset.k * tw, x.dataset.r * th, tw, th]);
  return {el, cs, v};
};

// the one video: stacked views are drawn by alpha.js into vid.targets, opaque views (through the glass) by plain 2D
// copies of each tile here; each loop draws only when the shown view is its kind
const vid = Object.assign(document.createElement("video"), {muted: true, loop: true, playsInline: true});
vid.targets = [];
alpha(vid);
const opaque = () => {
  if (vid.readyState >= 2 && shown && !shown.v.stacked) for (const x of shown.cs) {
    const [sx, sy, sw, sh] = x.rect;
    if (x.width !== sw || x.height !== sh) { Object.assign(x, {width: sw, height: sh}); x.style.backgroundImage = "none"; }
    x.getContext("2d").drawImage(vid, sx, sy, sw, sh, 0, 0, sw, sh);
  }
  vid.requestVideoFrameCallback ? vid.requestVideoFrameCallback(opaque) : requestAnimationFrame(opaque);
};
opaque();

const fetched = new Set(), prefetch = src => fetched.has(src) || (fetched.add(src), fetch(A + src).catch(() => fetched.delete(src)));
const ahead = srcs => {   // prefetch srcs once the video now in vid is buffered to its end; nothing if another took its place
  const url = vid.src, go = () => {
    const b = vid.buffered, done = b.length && b.end(b.length - 1) >= vid.duration - .1;
    if (vid.src === url && !done) return;
    for (const e of ["progress", "suspend"]) vid.removeEventListener(e, go);
    if (vid.src === url) srcs.forEach(prefetch);
  };
  for (const e of ["progress", "suspend"]) vid.addEventListener(e, go);
  go();
};
const play = w => {
  vid.targets = w.v.stacked ? w.cs : [];
  const url = new URL(A + w.v.src, location.href).href;
  if (vid.src !== url) {
    const t0 = vid.currentTime;   // the new atlas starts where the last one was: the orbits stay in step
    vid.src = url;
    if (t0) vid.addEventListener("loadedmetadata", () => vid.currentTime = t0 % vid.duration, {once: true});
  }
  if (inView) vid.play().catch(() => {});
  const t = M.tabs.find(t => t.key === cur.tab), next = M.tabs[(M.tabs.indexOf(t) + 1) % M.tabs.length];
  if (!light()) ahead([t[cur.mode === "obj" ? "glass" : "obj"].src, next[cur.mode].src]);
};

const veil = Object.assign(document.createElement("div"), {className: "veil"});   // dims the posters under the button
veil.append(playButton("Play the comparison", () => { started = true; veil.remove(); fetched.add(shown.v.src); play(shown); }));

const show = () => {
  const t = M.tabs.find(t => t.key === cur.tab), prev = shown;
  shown = views[cur.tab + cur.mode] ||= build(t, t[cur.mode]);
  segs.row.innerHTML = t.rows.map((n, r) => `<button type="button" data-v="${r}">${n}</button>`).join("");
  segs.row.hidden = !phone.matches;
  shown.el.querySelectorAll(":scope > [data-r]").forEach(e => e.hidden = phone.matches && e.dataset.r !== cur.row);   // phones: one scene
  for (const [k, s] of Object.entries(segs)) s.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === cur[k]));
  box.replaceChildren(shown.el, ...(started ? [] : [veil]));
  if (started && prev !== shown) play(shown);
};

for (const [k, s] of Object.entries(segs)) s.onclick = e => {
  const b = e.target.closest("button");
  if (b && M && b.dataset.v !== cur[k]) { cur[k] = b.dataset.v; show(); }
};
new IntersectionObserver(([e]) => {   // decode only while the section is on screen
  inView = e.isIntersecting;
  if (started) inView ? vid.play().catch(() => {}) : vid.pause();
}).observe(sec);
phone.addEventListener("change", () => M && show());
fetch(A + "manifest.json").then(r => r.json()).then(m => {
  M = m; cur.tab = m.tabs[0].key;
  segs.tab.innerHTML = m.tabs.map(t => `<button type="button" data-v="${t.key}">${t.label}</button>`).join("");
  show();
});
