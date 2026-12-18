import { useEffect, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";
const pts = [
  [239, 388, 39, 35],
  [341, 295, 45, 37],
  [498, 266, 32, 26],
  [633, 274, 44, 39],
  [755, 370, 48, 40],
  [773, 495, 33, 31],
  [637, 537, 54, 44],
  [492, 565, 40, 30],
  [339, 536, 55, 39],
  [454, 418, 48, 39],
  [595, 403, 27, 27],
];
const edges = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [4, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [8, 0],
  [0, 9],
  [1, 9],
  [2, 9],
  [2, 10],
  [3, 10],
  [4, 10],
  [5, 10],
  [6, 10],
  [6, 9],
  [9, 10],
  [7, 9],
  [8, 9],
];

const fan = "M411 13 Q500 88 589 13 L1087 452 A782 782 0 0 1 -87 452Z";

export function LayerExplorer() {
  const [mode, choose] = useState(1);
  const [amount, adjust] = useState(90);
  const layers = ["Scan", "Markers", "Connections"];
  return (
    <figure className="explorer">
      <figcaption>
        <small>Synthetic illustration</small>
        <span>2D</span>
      </figcaption>
      <svg
        viewBox="-130 -10 1260 790"
        role="img"
        aria-label={`Synthetic scan · ${layers[mode]}`}
      >
        <clipPath id="illustration">
          <path d={fan} />
        </clipPath>
        <image
          href="/echo.webp"
          x="-100"
          width="1200"
          height="800"
          clipPath="url(#illustration)"
        />
        <path d={fan} fill="none" stroke="#82d9d9" strokeWidth="2" />
        {mode > 0 && (
          <g opacity={amount / 100}>
            {mode === 2 &&
              edges.map(([a, b]) => (
                <line
                  key={a + "-" + b}
                  x1={pts[a][0]}
                  y1={pts[a][1]}
                  x2={pts[b][0]}
                  y2={pts[b][1]}
                  stroke="var(--aqua)"
                  strokeWidth="5"
                />
              ))}
            {pts.map(([x, y, w, h]) =>
              mode === 1 ? (
                <ellipse
                  key={x}
                  cx={x}
                  cy={y}
                  rx={w + 5}
                  ry={h + 5}
                  transform={`rotate(-9 ${x} ${y})`}
                  fill="none"
                  stroke="var(--lime)"
                  strokeWidth="5"
                />
              ) : (
                <circle key={x} cx={x} cy={y} r="12" fill="var(--lime)" />
              ),
            )}
          </g>
        )}
      </svg>
      <div role="group" aria-label="Illustration layer">
        {layers.map((label, i) => (
          <button
            key={label}
            aria-pressed={mode === i}
            onClick={() => choose(i)}
          >
            {label}
          </button>
        ))}
      </div>
      <label>
        Overlay
        <input
          type="range"
          disabled={!mode}
          value={amount}
          onChange={(e) => adjust(+e.target.value)}
        />
        <span>{mode ? amount + "%" : "Off"}</span>
      </label>
    </figure>
  );
}
const ramp = (t: number, a: number, b: number) => {
  const u = Math.max(0, Math.min(1, (t - a) / (b - a)));
  return u * u * (3 - 2 * u);
};
const ticks = Array.from({ length: 97 }, (_, i) => (
  <path
    key={i}
    transform={`rotate(${i * 1.01 - 48.48} 500 -65)`}
    d={`M500 726v${i % 6 ? 9 : 24}`}
  />
));
function Plane({ index }: { index: number }) {
  return (
    <svg className="plane" viewBox="-100 0 1200 800">
      {index === 0 ? (
        <>
          <defs>
            <clipPath id="sector">
              <path d={fan} />
            </clipPath>
            <linearGradient id="trail">
              <stop stopColor="#4de8dc" stopOpacity="0" />
              <stop offset="1" stopColor="#4de8dc" stopOpacity=".56" />
            </linearGradient>
            <linearGradient id="glass" x2="1" y2="1">
              <stop stopColor="#ceffff" stopOpacity=".48" />
              <stop offset=".32" stopColor="#4de8dc" stopOpacity=".08" />
              <stop offset=".75" stopColor="#008e9c" stopOpacity=".27" />
              <stop offset="1" stopColor="white" stopOpacity=".47" />
            </linearGradient>
          </defs>
          <g clipPath="url(#sector)">
            <path d={fan} fill="#06161b" />
            <image href="/echo.webp" x="-100" width="1200" height="800" />
            <g className="beam">
              <path d="M500 -65L252 730H500Z" fill="url(#trail)" />
              <path d="M500 0V750" stroke="#adfff7" strokeWidth="6" />
            </g>
          </g>
          <g fill="none" stroke="#91e8ef" strokeWidth="2" opacity=".75">
            {ticks}
            <path d="M-105 474A810 810 0 0 0 1105 474" />
          </g>
        </>
      ) : (
        <path
          className="glass"
          d={fan}
          fill="url(#glass)"
          stroke="#76f5f0"
          strokeWidth="3"
        />
      )}
      {index === 0 && (
        <path d={fan} stroke="#acffff" strokeWidth="3" fill="none" />
      )}
      {index === 1 &&
        pts.map(([x, y, w, h], i) => (
          <ellipse
            className="marker"
            key={i}
            cx={x}
            cy={y}
            rx={w + 6}
            ry={h + 6}
            style={{ rotate: "-9deg" }}
            fill="#d4ff7812"
            stroke="#d4ff78"
            strokeWidth="5"
          />
        ))}
      {index === 2 && (
        <>
          {edges.map(([a, b], i) => (
            <line
              className="edge"
              key={i}
              x1={pts[a][0]}
              y1={pts[a][1]}
              x2={pts[b][0]}
              y2={pts[b][1]}
              stroke="#b5ffef"
              pathLength="1"
              strokeDasharray="1"
              strokeWidth="4"
            />
          ))}
          {pts.map(([x, y], i) => (
            <g key={i} className="node" transform={`translate(${x} ${y})`}>
              <circle r="23" fill="#d4ff7833" />
              <circle r="11" fill="#d4ff78" stroke="#154341" strokeWidth="2" />
            </g>
          ))}
        </>
      )}
    </svg>
  );
}
const phases = [
  "Source image",
  "Acoustic sweep",
  "Candidate detection",
  "Spatial graph",
  "Layer separation",
  "Three layers",
];
export function Echo() {
  if (
    !("IntersectionObserver" in window) ||
    !("ResizeObserver" in window) ||
    !CSS.supports("transform-style", "preserve-3d")
  ) {
    return (
      <div className="echo paused">
        <img
          width="95%"
          src="/echo.webp"
          alt="Synthetic ultrasound illustration"
        />
      </div>
    );
  }
  return <AnimatedEcho />;
}
function AnimatedEcho() {
  const root = useRef<HTMLDivElement>(null);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const [paused, setPaused] = useState(reduced.matches);
  const clock = useRef(reduced.matches ? 13.8 : 0);
  useEffect(() => {
    const m = matchMedia("(prefers-reduced-motion: reduce)");
    const change = () => {
      if (m.matches) {
        clock.current = 13.8;
        setPaused(true);
      }
    };
    m.addEventListener("change", change);
    return () => m.removeEventListener("change", change);
  }, []);
  useEffect(() => {
    const host = root.current!;
    const scene = host.querySelector<HTMLElement>(".scene")!;
    const all = (selector: string) => [
      ...host.querySelectorAll<SVGElement>(selector),
    ];
    const planes = all(".plane"),
      beam = all(".beam")[0],
      markers = all(".marker"),
      nodes = all(".node"),
      edges = all(".edge"),
      glass = all(".glass");
    const caption = host.querySelector("output")!,
      progress = host.querySelector<HTMLElement>(".track i")!;
    let frame = 0,
      last = 0,
      visible = false,
      dx = 0,
      dy = 0,
      rx = 0,
      ry = 0;
    function render(now: number) {
      const dt = last ? Math.min(60, now - last) : 0;
      last = now;
      const t = (clock.current = (clock.current + dt / 1000) % 16);
      const split = ramp(t, 10, 13) * (1 - ramp(t, 14.4, 16)),
        fade = 1 - ramp(t, 15.35, 16);
      const sway = Math.sin((t * Math.PI) / 8);
      rx += (dx - rx) * 0.06;
      ry += (dy - ry) * 0.06;
      scene.style.transform = `translateY(${split * 3 + sway * 2}%) rotateX(${36 + split * 19 + ry + 3 * sway}deg) rotateZ(${22 + rx + sway * 5 - split * 8}deg) scale(${0.96 - split * 0.13})`;
      planes.forEach(
        (p, i) =>
          (p.style.transform =
            "translateZ(" +
            (i - 1) * split * scene.clientWidth * 0.205 +
            "px)"),
      );
      glass.forEach((g) => (g.style.opacity = String(split)));
      beam.style.opacity = String(ramp(t, 1.8, 2.3) * (1 - ramp(t, 4.7, 5.1)));
      beam.setAttribute(
        "transform",
        `rotate(${49 - 104 * ramp(t, 1.8, 5.1)} 500 -65)`,
      );
      markers.forEach((m, i) => {
        const v = ramp(t, 5 + i * 0.218, 5.48 + i * 0.218);
        m.style.opacity = String(v * fade);
        m.style.scale = String(1 + 0.28 * (1 - v));
      });
      nodes.forEach(
        (m, i) =>
          (m.style.opacity = String(
            ramp(t, 7.85 + i * 0.085, 8.3 + i * 0.085) * fade,
          )),
      );
      edges.forEach(
        (m, i) =>
          (m.style.strokeDashoffset = String(
            1 - fade * ramp(t, 8.2 + i * 0.06, 8.8 + i * 0.06),
          )),
      );
      const stage = phases[[2, 5, 8, 10, 13, 16].findIndex((n) => t < n)];
      if (caption.textContent !== stage) caption.textContent = stage;
      progress.style.transform = "scaleX(" + t / 16 + ")";
      if (visible && !paused) frame = requestAnimationFrame(render);
    }
    const resize = new ResizeObserver(() => {
      if (paused) render(performance.now());
    });
    resize.observe(scene);
    let onScreen = false;
    const syncVisibility = () => {
      visible = onScreen && !document.hidden;
      host.classList.toggle("offscreen", !visible);
      last = 0;
      cancelAnimationFrame(frame);
      if (visible) render(performance.now());
    };
    document.addEventListener("visibilitychange", syncVisibility);
    const observer = new IntersectionObserver(([e]) => {
      onScreen = e.isIntersecting;
      syncVisibility();
    });
    observer.observe(host);
    let idle = 0;
    const move = (e: PointerEvent) => {
      clearTimeout(idle);
      idle = window.setTimeout(reset, 1800);
      const r = host.getBoundingClientRect();
      dx = ((e.clientX - r.x) / r.width - 0.5) * (e.buttons ? 44 : 10);
      dy = ((e.clientY - r.y) / r.height - 0.5) * (e.buttons ? 26 : 6);
    };
    const reset = () => {
      dx = dy = 0;
    };
    host.addEventListener("pointermove", move);
    host.addEventListener("pointerleave", reset);
    host.addEventListener("pointerup", reset);
    return () => {
      cancelAnimationFrame(frame);
      clearTimeout(idle);
      observer.disconnect();
      document.removeEventListener("visibilitychange", syncVisibility);
      resize.disconnect();
      host.removeEventListener("pointermove", move);
      host.removeEventListener("pointerleave", reset);
      host.removeEventListener("pointerup", reset);
    };
  }, [paused]);
  return (
    <div className={"echo " + (paused ? "paused" : "")} ref={root}>
      <svg
        className="waves"
        viewBox="0 0 1600 750"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {Array.from({ length: 36 }, (_, i) => (
          <path
            key={i}
            d={`M-50 ${614 + i * 6} C600 ${405 + i * 18} 840 ${980 - i * 25} 1710 ${24 + i * 8}`}
            fill="none"
            stroke="#4de8dc"
            strokeOpacity={0.07 + (i % 5) * 0.016}
          />
        ))}
        {Array.from({ length: 30 }, (_, i) => (
          <circle
            key={i}
            cx={735 + ((i * 317) % 860)}
            cy={69 + ((i * 113) % 610)}
            r={(i % 3) * 0.55 + 0.6}
            fill="#a4fff9"
            opacity=".30"
          />
        ))}
      </svg>
      <div
        className="scene"
        role="img"
        aria-label="Synthetic scan, candidate markers and spatial links separated into three illustrative planes"
      >
        {[0, 1, 2].map((i) => (
          <Plane key={i} index={i} />
        ))}
      </div>
      <div className="playback">
        <button
          aria-label={paused ? "Resume animation" : "Pause animation"}
          onClick={() => setPaused(!paused)}
        >
          {paused ? <Play /> : <Pause />}
        </button>
        <span>Illustrative analysis</span>
        <div className="track">
          <i />
        </div>
        <output aria-live="off">Source image</output>
      </div>
    </div>
  );
}
