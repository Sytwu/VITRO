// Stacked-alpha videos (tools/make_strip.py encode): each frame has the colour on top and the alpha as grey below.
// WebGL puts them back together and the result is copied into 2D canvases, so the object sits on whatever is behind
// it and one file serves both themes. One shared context: a context per canvas would hit Chrome's limit of 16
// (24 hover tiles, the viewer). A canvas keeps the video's own resolution and CSS sizes it, as it
// did the video; its inline background-image is the poster until the first frame.
let gl;
const setup = () => {
  gl = document.createElement("canvas").getContext("webgl", {antialias: false, depth: false});   // premultiplied, as 2D canvases are
  if (!gl) return;
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, "attribute vec2 p; varying vec2 uv; void main() { uv = vec2(p.x + 1., 1. - p.y) * .5; gl_Position = vec4(p, 0, 1); }"],
    // highp: mediump (fp16 on phones) cannot address the 3600 px wide strip. Straight colour times alpha: premultiplied out.
    [gl.FRAGMENT_SHADER, `precision highp float; uniform sampler2D t; varying vec2 uv;
      void main() { float a = texture2D(t, vec2(uv.x, .5 + uv.y * .5)).g; gl_FragColor = vec4(texture2D(t, vec2(uv.x, uv.y * .5)).rgb * a, a); }`]]) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s);
  }
  gl.bindAttribLocation(p, 0, "p"); gl.linkProgram(p); gl.useProgram(p);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);   // one triangle over the viewport
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);   // video sizes are not powers of 2
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
};

// draw video v into canvases cs on every new frame (the strip's hidden video feeds both copies of the marquee);
// v.targets, when set, replaces cs: the results grid swaps it as one video plays one tab after another
export const alpha = (v, ...cs) => {
  if (gl === undefined) setup();
  if (!gl) return;   // no WebGL: the canvases keep their posters
  const draw = () => {
    const w = v.videoWidth, h = v.videoHeight / 2, c = gl.canvas;
    const ts = v.targets ?? cs;
    if (v.readyState >= 2 && w && ts.length) {
      if (c.width < w || c.height < h) Object.assign(c, {width: Math.max(c.width, w), height: Math.max(c.height, h)});
      gl.viewport(0, c.height - h, w, h);   // GL counts from the bottom: this is the top left, where drawImage reads
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, v);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      for (const x of ts) {
        const [sx, sy, sw, sh] = x.rect || [0, 0, w, h];   // x.rect: draw only that tile of the video (the results atlas)
        if (x.width !== sw || x.height !== sh) { Object.assign(x, {width: sw, height: sh}); x.style.backgroundImage = "none"; }
        const g = x.getContext("2d");
        g.globalCompositeOperation = "copy";   // replace, not paint over the last frame
        g.drawImage(c, sx, sy, sw, sh, 0, 0, sw, sh);   // same task as the GL draw, so its buffer is still there
      }
    }
    v.requestVideoFrameCallback ? v.requestVideoFrameCallback(draw) : requestAnimationFrame(draw);
  };
  draw();
};
