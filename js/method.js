// Method: one tab per topic over one slide (drafts/method-v2/page.py writes the markup, css/method.css the slides' look).
// Each slide is laid out at its own size and scaled to fit the box. Showing a slide restarts its CSS animation and the
// current tab's bar, which fills over the slide's data-t (its beats + a hold to read); when the bar is full the next topic
// shows. A click on the slide (a button over it) pauses or resumes both where they are; out of view they wait too. A tab
// restarts its topic and plays on. Reduced motion: finished slides, and it starts paused (a click on the slide plays).
const fig = document.getElementById("mp"), stage = fig.querySelector(".stage"), pz = stage.querySelector(".pz");
const tabs = [...fig.querySelectorAll(".tabs button")], slides = [...stage.querySelectorAll(".sl")], caps = [...fig.querySelectorAll("figcaption p")];
const n = slides.length;
let k = 0, seen = false;

// one scale for all slides, so the same render is the same size in every topic: the widest slide fits the column. The box
// is as tall as the tallest slide at that scale, phones too, so nothing below moves when the topic changes (one-screen
// layout, and short landscape phones by a CSS max-height: it shrinks to the room left, and the scale with it).
const fit = () => {
  const W = stage.clientWidth, w = Math.max(...slides.map(s => s.offsetWidth)), sW = Math.min(1, W / w);
  const h = Math.max(...slides.map(s => s.offsetHeight));
  stage.style.height = h * sW + "px";
  fig.style.setProperty("--s", Math.min(sW, stage.clientHeight / h));
};
const go = i => {
  k = (i + n) % n;
  tabs.forEach((b, j) => { b.setAttribute("aria-selected", j === k); b.tabIndex = j === k ? 0 : -1; b.classList.toggle("done", j < k); });
  slides.forEach((s, j) => s.classList.toggle("on", j === k)); caps.forEach((c, j) => c.hidden = j !== k);
  fig.style.setProperty("--dur", slides[k].dataset.t + "s");
  fig.classList.add("rs"); void fig.offsetWidth; fig.classList.remove("rs");   // restart the slide's animation and the bar
};
const pause = p => { fig.classList.toggle("paused", p); pz.setAttribute("aria-pressed", p); };
fig.addEventListener("animationend", e => e.animationName === "fill" && go(k + 1));   // the bar is the clock
tabs.forEach((b, j) => b.onclick = () => { pause(false); go(j); });
fig.querySelector(".tabs").onkeydown = e => {   // arrow keys move between the tabs, like a click
  const d = {ArrowLeft: -1, ArrowRight: 1}[e.key]; if (!d) return;
  const t = tabs[(k + d + n) % n]; t.click(); t.focus(); e.preventDefault();
};
pz.onclick = () => pause(!fig.classList.contains("paused"));
// out of view everything waits (.away); the first time in view the topic starts over, as it has run unseen since load
new IntersectionObserver(([e]) => {
  fig.classList.toggle("away", !e.isIntersecting);
  if (e.isIntersecting && !seen) { seen = true; go(k); }
}, {threshold: .35}).observe(fig);
addEventListener("resize", fit); document.fonts.ready.then(fit);
pause(matchMedia("(prefers-reduced-motion: reduce)").matches);
fit(); go(0);
