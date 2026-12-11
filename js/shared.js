// Small helpers shared by the page's interactive pieces.

export const wrap = (x, d) => ((x % d) + d * 1.5) % d - d / 2;   // signed time difference on a loop of length d

// runs f on every theme switch (lab/method uses it; the page's object videos have no background, see alpha.js)
const root = document.documentElement;
export const onTheme = f => new MutationObserver(f).observe(root, {attributes: true, attributeFilter: ["data-theme"]});

// click to load: a centred play pill (css button.load) over a poster; heavy media is fetched only from its onclick
export const playButton = (label, onclick) => Object.assign(document.createElement("button"), {className: "load", type: "button", onclick,
  innerHTML: `<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M3 1.5v9l7.5-4.5Z"/></svg>${label}`});
