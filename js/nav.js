// top nav: active section, brand after the hero, reading progress
const nav = document.querySelector("nav.top"), hero = document.querySelector(".hero");
const links = [...nav.querySelectorAll(".links a")];
const io = new IntersectionObserver(es => es.forEach(e => {
  if (e.isIntersecting) links.forEach(a => a.classList.toggle("on", a.hash === "#" + e.target.id));
}), {rootMargin: "-40% 0px -55% 0px"});
document.querySelectorAll("main section").forEach(s => io.observe(s));
const onScroll = () => {
  const y = scrollY, max = document.documentElement.scrollHeight - innerHeight;
  nav.classList.toggle("past", y > hero.offsetHeight - 120);
  if (y < hero.offsetHeight / 2) links.forEach(a => a.classList.remove("on"));
  nav.style.setProperty("--p", max > 0 ? y / max : 0);
};
addEventListener("scroll", onScroll, {passive: true}); onScroll();
