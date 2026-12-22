"use strict";
// The speech line on the big button. It draws real sound, never decoration:
//   live   the loudness of the microphone, newest on the right (about 5 seconds)
//   work   the sentence just heard, recoloured from the speaker's colour to the listener's
//   speak  the translation being spoken, filling up as it plays
//   load   a pulse that travels while the models load
//   idle   a row of dots; nothing moves and nothing is drawn again until something happens
class SpeechLine {
  constructor(canvas, onLoud) {
    this.c = canvas;
    this.g = canvas.getContext("2d");
    this.onLoud = onLoud || (() => {});
    this.mode = "idle";
    this.hist = [];            // {v, who}
    this.shown = [];           // heights on screen, eased towards the wanted ones
    this.loud = 0;
    this.who = "any";
    this.from = this.to = "any";
    this.env = [];
    this.t0 = 0;
    this.last = 0;
    this.raf = 0;
    this.still = matchMedia("(prefers-reduced-motion: reduce)");
    new ResizeObserver(() => { this.size(); this.wake(); }).observe(canvas);
    document.addEventListener("visibilitychange", () => this.wake());
    this.size();
  }
  size() {
    const r = this.c.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    this.w = r.width; this.h = r.height;
    this.c.width = Math.max(1, Math.round(r.width * d));
    this.c.height = Math.max(1, Math.round(r.height * d));
    this.g.setTransform(d, 0, 0, d, 0, 0);
    this.n = Math.max(8, Math.floor(r.width / 6));
  }
  colours() {
    const s = getComputedStyle(this.c);
    return { any: s.getPropertyValue("--glow"), me: s.getPropertyValue("--me"), them: s.getPropertyValue("--them") };
  }
  set(mode) {
    if (mode === this.mode) return;
    if (mode === "live" && this.mode !== "live") this.hist = [];
    if (mode === "work") { this.from = this.to = "any"; }
    this.mode = mode;
    this.t0 = performance.now();
    this.wake();
  }
  level(loud, who) { this.loud = Math.max(this.loud, loud); this.who = who || "any"; this.wake(); }
  people(from, to) { this.from = from; this.to = to; }
  speak(env, seconds, who) { this.env = env; this.seconds = seconds || 1; this.to = who; this.t0 = performance.now(); this.wake(); }
  wake() { if (!this.raf && !document.hidden) this.raf = requestAnimationFrame((t) => this.frame(t)); }

  frame(now) {
    this.raf = 0;
    const { n } = this, still = this.still.matches;
    const t = (now - this.t0) / 1000;
    let slide = 0;
    const want = new Array(n).fill(0), who = new Array(n).fill("any"), alpha = new Array(n).fill(1);

    if (this.mode === "live") {
      if (now - this.last > 400) this.last = now - 50;
      while (now - this.last >= 50) {           // one bar every 50 ms
        this.last += 50;
        this.hist.push({ v: this.loud, who: this.who });
        this.loud *= 0.6;
        if (this.hist.length > n + 1) this.hist.shift();
      }
      if (!still) slide = (now - this.last) / 50;
      this.onLoud(this.hist.length ? this.hist[this.hist.length - 1].v : 0);
      const off = n - this.hist.length;
      this.hist.forEach((b, i) => { if (i + off >= 0) { want[i + off] = b.v; who[i + off] = b.who; } });
    } else if (this.mode === "work") {
      const p = still ? 2 : (t / 1.3 % 1) * 1.3 - 0.15, off = n - this.hist.length;
      for (let i = 0; i < n; i++) {
        const b = this.hist[i - off], x = i / n, near = Math.exp(-(((x - p) / 0.06) ** 2));
        want[i] = Math.max(b ? b.v * 0.75 : 0.06, near * 0.6);
        who[i] = x < p ? this.to : this.from;
      }
    } else if (this.mode === "speak") {
      const done = Math.min(1, t / (this.seconds || 1));
      for (let i = 0; i < n; i++) {
        const e = this.env[Math.floor((i / n) * this.env.length)] || 0;
        want[i] = e * 0.9;
        who[i] = this.to;
        alpha[i] = i / n <= done ? 1 : 0.35;
      }
    } else if (this.mode === "load") {
      const p = still ? 0.5 : (t / 1.6 % 1) * 1.4 - 0.2;
      for (let i = 0; i < n; i++) { want[i] = Math.exp(-(((i / n - p) / 0.08) ** 2)) * 0.45; alpha[i] = 0.7; }
    } else alpha.fill(0.45);

    let moving = this.mode !== "idle";
    const k = this.mode === "live" || still ? 1 : 0.22, col = this.colours(), g = this.g, mid = this.h / 2;
    g.clearRect(0, 0, this.w, this.h);
    const step = this.w / n;
    for (let i = 0; i < n; i++) {
      const prev = this.shown[i] || 0, v = prev + (want[i] - prev) * k;
      if (Math.abs(v - want[i]) > 0.004) moving = true;
      this.shown[i] = v;
      const hh = Math.max(3, v * (this.h - 4)), x = (i + 0.5 - slide) * step - 1.5;
      g.globalAlpha = alpha[i] * (v < 0.05 ? 0.5 : 1);
      g.fillStyle = col[who[i]] || col.any;
      g.beginPath();
      g.roundRect(x, mid - hh / 2, 3, hh, 1.5);
      g.fill();
    }
    this.shown.length = n;
    if (moving) this.wake();
  }
}
