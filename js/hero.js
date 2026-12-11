import {wrap} from "./shared.js";
import {alpha} from "./alpha.js";

// hero strip: resting on a tile plays the object shrinking into its full frame, then the same orbit through the container.
// Sweeping across the strip starts nothing (hover delay), and videos pause once their leave animation is over.
// Both hover videos are locked to the strip: seek ahead of it, wait for the seek, start when the strip gets there,
// then hold the lock by nudging playbackRate (a seek while visible would stutter).
// The strip and the hover objects are stacked-alpha videos drawn into canvases (alpha.js): no background, any theme.
const strip = document.querySelector(".hero .strip video");
alpha(strip, ...document.querySelectorAll(".hero canvas.obj"));
document.querySelectorAll(".hero .hov span").forEach(sp => {
  let vids, timer;
  const ready = v => v.readyState >= 2 || new Promise(r => v.addEventListener("loadeddata", r, {once: true}));
  const seek = (v, t) => new Promise(r => { v.addEventListener("seeked", r, {once: true}); v.currentTime = t; });
  const lock = () => strip.readyState && vids.forEach(v => v.playbackRate = 1 + Math.max(-.2, Math.min(.2, 2 * wrap(strip.currentTime - v.currentTime, strip.duration))));
  sp.onmouseenter = () => { clearTimeout(timer); timer = setTimeout(async () => {
    if (!vids) {
      // the object video stays hidden (css), its canvas .o is what moves; .s is the scene through the container
      vids = ["obj", "scene"].map(k => Object.assign(document.createElement("video"), {className: k === "scene" ? "s" : "", muted: true,
        loop: true, playsInline: true, src: `assets/hero/${k}/${sp.dataset.s}.mp4`}));
      const c = Object.assign(document.createElement("canvas"), {className: "o"});
      vids[0].ontimeupdate = lock;
      sp.append(vids[0], c, vids[1]);
      alpha(vids[0], c);
    }
    await Promise.all(vids.map(ready));
    if (vids[0].paused) {
      const d = strip.duration, t = (strip.currentTime + .1) % d;
      await Promise.all(vids.map(v => seek(v, t)));
      await new Promise(r => (function wait() { wrap(strip.currentTime - t, d) >= 0 ? r() : requestAnimationFrame(wait); })());
      if (!sp.matches(":hover")) return;
      vids.forEach(v => v.play().catch(() => {}));
    }
    if (sp.matches(":hover")) sp.classList.add("on");
  }, 90); };
  sp.onmouseleave = () => { clearTimeout(timer); sp.classList.remove("on");
    timer = setTimeout(() => vids?.forEach(v => v.pause()), 1000); };
});
