import {playButton} from "./shared.js";

// teaser: a 16:9 poster area and a play pill. Set data-src (and a poster) on the video in index.html to wire it.
const v = document.querySelector("#teaser video");
const btn = playButton("Play the teaser", () => {
  if (!v.dataset.src) return;   // no teaser cut yet
  btn.remove(); v.src = v.dataset.src; v.controls = true; v.play().catch(() => {});
});
v.after(btn);
