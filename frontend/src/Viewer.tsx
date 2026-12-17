import { useRef, useState } from "react";
import { Maximize, Minus, Plus, Scan, Focus } from "lucide-react";
import { type Detail, fmt, date } from "./api";
export function Viewer({ detail }: { detail: Detail }) {
  const { images, views, record } = detail;
  const [layer, setLayer] = useState("original"),
    [alpha, opacity] = useState(100),
    [split, slide] = useState(0);
  const [zoom, magnify] = useState(1),
    [xy, pan] = useState([0, 0]),
    [focus, focusMode] = useState(false);
  const root = useRef<HTMLDivElement>(null),
    drag = useRef([0, 0]);
  const focusButton = useRef<HTMLButtonElement>(null);
  const reset = () => {
    magnify(1);
    pan([0, 0]);
  };
  const plate = useRef<HTMLDivElement>(null);
  const shift = (x: number, y: number) => {
    const { width, height } = plate.current!.getBoundingClientRect();
    pan(
      [x, y].map(
        (v, i) => Math.sign(v) * Math.min(Math.abs(v), [width, height][i] / 2),
      ),
    );
  };
  if (!images.original)
    return (
      <div className="panel">
        <h3>Images unavailable</h3>
        <p>
          This snapshot contains measurements only. Its original views cannot be
          recreated.
        </p>
      </div>
    );
  return (
    <div
      className={"viewer " + (focus ? "focus" : "")}
      ref={root}
      role={focus ? "dialog" : undefined}
      aria-modal={focus || undefined}
      aria-label={focus ? "Scan inspection" : undefined}
      onKeyDown={(e) => {
        if (!focus) return;
        if (e.key === "Escape") {
          focusMode(false);
          focusButton.current?.focus();
        }
        if (e.key !== "Tab") return;
        const controls = e.currentTarget.querySelectorAll<HTMLElement>(
          "button:enabled, input:enabled, summary, [tabindex='0']",
        );
        const first = controls[0],
          last = controls[controls.length - 1];
        if (e.target === (e.shiftKey ? first : last)) {
          e.preventDefault();
          (e.shiftKey ? last : first).focus();
        }
      }}
    >
      <div className="tools">
        {Object.keys(views)
          .filter((k) => images[k])
          .map((k) => (
            <button
              key={k}
              aria-pressed={layer === k}
              onClick={() => setLayer(k)}
            >
              {k === "original"
                ? "Original"
                : k === "enhanced"
                  ? "Enhanced"
                  : k === "region"
                    ? "Region"
                    : k === "candidates"
                      ? "Candidates"
                      : k === "scoring"
                        ? "Scoring"
                        : "Graph"}
            </button>
          ))}
      </div>
      <div
        className="viewport"
        tabIndex={0}
        aria-label="Scan. Drag or use arrow keys to pan. Fit resets the view."
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = [e.clientX - xy[0], e.clientY - xy[1]];
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId))
            shift(e.clientX - drag.current[0], e.clientY - drag.current[1]);
        }}
        onKeyDown={(e) => {
          const d: Record<string, number[]> = {
            ArrowLeft: [-20, 0],
            ArrowRight: [20, 0],
            ArrowDown: [0, 20],
            ArrowUp: [0, -20],
          };
          if (d[e.key]) {
            e.preventDefault();
            shift(xy[0] + d[e.key][0], xy[1] + d[e.key][1]);
          }
        }}
      >
        <div
          className="plate"
          ref={plate}
          style={{
            transform: `translate(${xy[0]}px,${xy[1]}px) scale(${zoom})`,
          }}
        >
          <img src={images.original} alt="Original ultrasound" />
          {layer !== "original" && (
            <>
              <img
                className="overlay"
                alt={views[layer][0]}
                src={images[layer]}
                style={{
                  opacity: alpha / 100,
                  clipPath: `inset(0 0 0 ${split}%)`,
                }}
              />
              {split > 0 && split < 100 && <i style={{ left: split + "%" }} />}
            </>
          )}
        </div>
      </div>
      <div className="tools">
        <button
          aria-label="Zoom out"
          disabled={zoom <= 1}
          onClick={() => magnify(zoom - 0.25)}
        >
          <Minus />
        </button>
        <span>{zoom * 100}%</span>
        <button
          aria-label="Zoom in"
          disabled={zoom >= 5}
          onClick={() => magnify(zoom + 0.25)}
        >
          <Plus />
        </button>
        <button onClick={reset}>
          <Scan />
          Fit
        </button>
        <button
          ref={focusButton}
          aria-pressed={focus}
          onClick={() => focusMode(!focus)}
        >
          <Focus />
          {focus ? "Exit" : "Focus"}
        </button>
        {document.fullscreenEnabled && (
          <button
            aria-label="Toggle fullscreen"
            onClick={() =>
              document.fullscreenElement
                ? document.exitFullscreen()
                : root.current?.requestFullscreen()
            }
          >
            <Maximize />
          </button>
        )}
      </div>
      {layer !== "original" && (
        <div className="sliders">
          <label>
            Opacity
            <input
              type="range"
              value={alpha}
              onChange={(e) => opacity(+e.target.value)}
            />
          </label>
          <label>
            Before / after
            <input
              type="range"
              value={split}
              onChange={(e) => slide(+e.target.value)}
            />
          </label>
        </div>
      )}
      <p>
        {views[layer][1]}{" "}
        {layer !== "original" &&
          "Overlay fitted back to the source aspect ratio."}
      </p>
      {layer === "candidates" && (
        <details>
          <summary>Inspect candidate coordinates</summary>
          <p>Values are on the 256 × 256 processing grid.</p>
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>X</th>
                <th>Y</th>
                <th>Area px²</th>
              </tr>
            </thead>
            <tbody>
              {record.candidates.map((c) => (
                <tr key={c.id}>
                  <td>{c.id}</td>
                  <td>{fmt(c.cx)}</td>
                  <td>{fmt(c.cy)}</td>
                  <td>{fmt(c.area_px)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </div>
  );
}
export function Results({ detail }: { detail: Detail }) {
  const { record: r, labels } = detail;
  const warnings = [...new Set([...r.warnings, ...r.quality.reasons])];
  return (
    <div className="workspace">
      <Viewer detail={detail} />
      <div className="panel summary">
        <small>{r.ref}</small>
        <p>{date(r.created)}</p>
        <div className="score">
          <strong>{+r.score.toFixed(2)}</strong> / 100 <b>{r.band}</b>
        </div>
        <h3>Experimental score</h3>
        <p>
          Similarity to training labels. The score cannot diagnose PCOS or
          estimate its probability. A moderate result is inconclusive.
        </p>
        <div className="facts">
          <div>
            <small>Quality check</small>
            <h3>{r.quality.ok ? "Passed" : "Review"}</h3>
          </div>
          <div>
            <small>Viewer spots</small>
            <h3>{r.measures["Viewer candidates"] ?? "—"}</h3>
          </div>
        </div>
        <p>
          Passing image checks does not confirm ovarian anatomy. Ignore scores
          for unrelated images.
        </p>
        {warnings.map((w) => (
          <p className="warning" key={w}>
            {w}
          </p>
        ))}
        <p>
          The scoring detector used {r.scoring_count} candidates. The viewer
          uses different thresholds and checks local contrast. These spots are
          unverified.
        </p>
        <details>
          <summary>Measurements</summary>
          {Object.entries(r.measures).map(([k, v]) => (
            <p className="between" key={k}>
              {k}
              <b>{fmt(v)}</b>
            </p>
          ))}
        </details>
        <details>
          <summary>Explain the score</summary>
          <p>
            Positive terms raise the model output. Negative terms lower it.
            These associations do not establish cause.
          </p>
          <table>
            <thead>
              <tr>
                <th>Input</th>
                <th>Value</th>
                <th>Term</th>
              </tr>
            </thead>
            <tbody>
              {r.inputs.map(([k, v, t]) => (
                <tr key={k}>
                  <td>{labels[k] || k}</td>
                  <td>{fmt(v)}</td>
                  <td>{fmt(t)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
        <details>
          <summary>Model and limitations</summary>
          <p>
            {r.model} · {r.preprocessing}
          </p>
          <p>
            Scoring {r.scoring} · Viewer {r.viewer}
          </p>
          {r.limitations.map((l) => (
            <p key={l}>{l}</p>
          ))}
        </details>
        {r.clinical && (
          <details>
            <summary>Saved clinical checklist</summary>
            {Object.entries(r.clinical.fields).map(([k, v]) => (
              <p key={k}>
                {k} · {v ?? "Unknown"}
              </p>
            ))}
            {r.clinical.notes.map((n) => (
              <p key={n}>{n}</p>
            ))}
          </details>
        )}
      </div>
    </div>
  );
}
