import { useRef, useState } from "react";
import { Maximize, Minus, Plus, Scan, Focus } from "lucide-react";
import { type Detail, fmt, date } from "./api";
export function Viewer({ detail }: { detail: Detail }) {
  const { images, views, record } = detail;
  const [selected, select] = useState<number | null>(null);
  const start = useRef([0, 0]);
  const [layer, setLayer] = useState("original"),
    [alpha, opacity] = useState(100),
    [split, slide] = useState(0);
  const tracing = layer === "outlines";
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
        <h2>Images unavailable</h2>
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
          "button:enabled, input:enabled, select:enabled, summary, [tabindex='0']",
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
        {detail.outlines && (
          <button
            aria-pressed={tracing}
            onClick={() => {
              setLayer("outlines");
              select(null);
              slide(0);
              opacity(100);
            }}
          >
            Outlines
          </button>
        )}
      </div>
      <div
        className="viewport"
        role="group"
        tabIndex={0}
        aria-label="Scan. Drag or use arrow keys to pan. Fit resets the view."
        onPointerDown={(e) => {
          start.current = [e.clientX, e.clientY];
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = [e.clientX - xy[0], e.clientY - xy[1]];
        }}
        onPointerUp={(e) => {
          if (
            !tracing ||
            Math.hypot(
              e.clientX - start.current[0],
              e.clientY - start.current[1],
            ) > 4
          )
            return;
          const svg = plate.current?.querySelector("svg");
          const matrix = svg?.getScreenCTM();
          if (!svg || !matrix) return;
          const point = new DOMPoint(e.clientX, e.clientY).matrixTransform(
            matrix.inverse(),
          );
          if (!alpha || point.x < (256 * split) / 100) return;
          const i = Array.from(svg.querySelectorAll("polygon")).findIndex((p) =>
            p.isPointInFill(point),
          );
          select(i < 0 ? null : i);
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
              {tracing ? (
                <svg
                  className="outline-grid"
                  aria-hidden="true"
                  viewBox="0 0 256 256"
                  preserveAspectRatio="none"
                  style={{
                    opacity: alpha / 100,
                    clipPath: `inset(0 0 0 ${split}%)`,
                  }}
                >
                  {detail.outlines?.map((item, i) => (
                    <polygon
                      key={i}
                      points={item.points
                        .map(([x, y]) => [x + 0.5, y + 0.5].join(","))
                        .join(" ")}
                      stroke={selected === i ? "var(--lime)" : "var(--aqua)"}
                      strokeWidth={selected === i ? 1.6 : 0.85}
                      fill={selected === i ? "#d4ff7833" : "transparent"}
                    />
                  ))}
                </svg>
              ) : (
                <img
                  className="overlay"
                  alt={views[layer][0]}
                  src={images[layer]}
                  style={{
                    opacity: alpha / 100,
                    clipPath: `inset(0 0 0 ${split}%)`,
                  }}
                />
              )}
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
            Opacity <span aria-hidden="true">{alpha}%</span>
            <input
              aria-valuetext={alpha + "%"}
              type="range"
              value={alpha}
              onChange={(e) => opacity(+e.target.value)}
            />
          </label>
          <label>
            Before / after <span aria-hidden="true">{split}%</span>
            <input
              aria-valuetext={split + "%"}
              type="range"
              value={split}
              onChange={(e) => slide(+e.target.value)}
            />
          </label>
        </div>
      )}
      {tracing && detail.outlines && (
        <div className="trace-help">
          <small>Experimental · Live only</small>
          <p>
            These outlines follow dark patches. They can miss follicles and mark
            unrelated tissue. They do not affect scoring, saved records or PDFs.
          </p>
          {detail.outlines.length ? (
            <label>
              Tap inside a boundary or select a region
              <select
                value={selected ?? ""}
                onChange={(e) =>
                  select(e.target.value === "" ? null : Number(e.target.value))
                }
              >
                <option value="">All outlines</option>
                {detail.outlines.map((item, i) => (
                  <option value={i} key={i}>
                    Region {i + 1} · {item.pixels} pixels on the 256 × 256 grid
                  </option>
                ))}
              </select>
            </label>
          ) : (
            <p>
              No enclosed dark regions found. This does not rule out follicles.
            </p>
          )}
        </div>
      )}
      {!tracing && (
        <p>
          {views[layer][1]}{" "}
          {layer !== "original" &&
            "Overlay fitted back to the source aspect ratio."}
        </p>
      )}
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
        <h2 tabIndex={-1}>Experimental score</h2>
        {r.model.startsWith("fusion-v2") && (
          <p className="warning">
            Fusion V2 returned HIGH for 34 of 41 scans labelled Normal in a
            separate hospital dataset. A high score can be misleading.
          </p>
        )}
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
