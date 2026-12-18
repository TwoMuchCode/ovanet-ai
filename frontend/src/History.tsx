import { Loading } from "./Brand";
import { useEffect, useState } from "react";
import { api, pdf, date, message, type Detail, type Row } from "./api";
import { Results } from "./Viewer";
import { Comparison } from "./Comparison";
export function History() {
  const [rows, list] = useState<Row[]>(),
    [picked, select] = useState<string[]>([]),
    [details, show] = useState<Detail[]>([]);
  const [text, find] = useState(""),
    [band, filter] = useState(""),
    [model, version] = useState(""),
    [reverse, sort] = useState(false),
    [start, from] = useState(""),
    [end, to] = useState("");
  const [error, warn] = useState(""),
    [busy, wait] = useState(false);
  async function refresh() {
    list(await api<Row[]>("history"));
  }
  useEffect(() => {
    refresh().catch((e) => warn(message(e)));
  }, []);
  async function task(fn: () => Promise<unknown>) {
    warn("");
    wait(true);
    try {
      await fn();
    } catch (e) {
      warn(message(e));
    } finally {
      wait(false);
    }
  }
  function open(ids: string[]) {
    task(async () => {
      const records = await Promise.all(
        ids.map((id) => api<Detail>("history/" + id)),
      );
      show(records);
      window.scrollTo(0, 0);
    });
  }
  function remove(r?: Row) {
    if (
      r
        ? !confirm("Permanently delete " + r.ref + " and any stored images?")
        : prompt(
            "This permanently deletes every local assessment and image, including hidden results. Type DELETE ALL to confirm.",
          ) !== "DELETE ALL"
    )
      return;
    task(async () => {
      await api(
        "history" + (r ? "/" + r.id : "?confirm=DELETE%20ALL"),
        undefined,
        "DELETE",
      );
      select([]);
      show([]);
      await refresh();
    });
  }
  const results = rows?.filter(
    (r) =>
      r.ref.includes(text.trim().toUpperCase()) &&
      (!band || r.band === band) &&
      (!model || r.model === model) &&
      (!start || r.created.slice(0, 10) >= start) &&
      (!end || r.created.slice(0, 10) <= end),
  );
  if (reverse) results?.reverse();
  return (
    <section className="wrap page">
      <small>History · Local storage</small>
      <h1>Saved assessments</h1>
      {error && <p role="alert">{error}</p>}
      {busy && <Loading>Working…</Loading>}
      {details.length ? (
        <>
          <div className="tools">
            <button onClick={() => show([])}>Back to history</button>
            {details.length === 1 && (
              <button
                onClick={() =>
                  task(() => pdf("history/" + details[0].record.id + "/pdf"))
                }
              >
                Download PDF
              </button>
            )}
          </div>
          {details.length === 1 ? (
            <Results detail={details[0]} />
          ) : (
            <Comparison a={details[0]} b={details[1]} source="history" />
          )}
        </>
      ) : !rows ? (
        !error && <Loading>Loading history…</Loading>
      ) : !rows.length ? (
        <div className="panel">
          <h2>No saved assessments</h2>
          <p>
            Choose Save assessment after reviewing a scan. Images are optional.
          </p>
          <a className="primary" href="#analyze">
            Start analysis
          </a>
        </div>
      ) : (
        <>
          <p>
            These snapshots preserve their original results. Select two records
            in the order you want to compare them.
          </p>
          <div className="tools filters">
            <label>
              Reference
              <input
                placeholder="OVA-…"
                value={text}
                onChange={(e) => find(e.target.value)}
              />
            </label>
            <label>
              Band
              <select value={band} onChange={(e) => filter(e.target.value)}>
                <option value="">All bands</option>
                {[...new Set(rows.map((r) => r.band))].map((v) => (
                  <option key={v}>{v}</option>
                ))}
              </select>
            </label>
            <label>
              Model
              <select value={model} onChange={(e) => version(e.target.value)}>
                <option value="">All versions</option>
                {[...new Set(rows.map((r) => r.model))].map((v) => (
                  <option key={v}>{v}</option>
                ))}
              </select>
            </label>
            <label>
              From (UTC)
              <input
                type="date"
                value={start}
                onChange={(e) => from(e.target.value)}
              />
            </label>
            <label>
              To (UTC)
              <input
                type="date"
                value={end}
                onChange={(e) => to(e.target.value)}
              />
            </label>
            <button onClick={() => sort(!reverse)}>
              {reverse ? "Oldest" : "Newest"} first
            </button>
          </div>
          <div className="filter-info">
            <span role="status">
              {start && end && start > end
                ? "Choose an end date on or after the start date."
                : `${results?.length ?? 0} of ${rows.length} records`}
            </span>
            {(text || band || model || start || end) && (
              <button
                onClick={() => {
                  find("");
                  filter("");
                  version("");
                  from("");
                  to("");
                }}
              >
                Reset filters
              </button>
            )}
          </div>
          <div className="tools selection">
            {picked.map((id, i) => {
              const ref = rows.find((r) => r.id === id)?.ref;
              return (
                <button
                  className="chosen"
                  key={id}
                  aria-label={`Remove ${ref} from comparison`}
                  onClick={() => select(picked.filter((x) => x !== id))}
                >
                  <b>{i ? "B" : "A"}</b>
                  {ref}
                  <span aria-hidden="true">&times;</span>
                </button>
              );
            })}
            <button
              className="primary"
              disabled={busy || picked.length !== 2}
              onClick={() => open(picked)}
            >
              Compare ({picked.length}/2)
            </button>
            {picked.length > 0 && (
              <button onClick={() => select([])}>Clear selection</button>
            )}
          </div>
          {!results?.length && <p>No matching assessments.</p>}
          {results?.map((r) => (
            <div
              className={
                picked.includes(r.id) ? "history-row picked" : "history-row"
              }
              key={r.id}
            >
              <label>
                <input
                  type="checkbox"
                  checked={picked.includes(r.id)}
                  disabled={picked.length === 2 && !picked.includes(r.id)}
                  onChange={() =>
                    select(
                      picked.includes(r.id)
                        ? picked.filter((x) => x !== r.id)
                        : [...picked, r.id],
                    )
                  }
                />
                {r.ref}
              </label>
              <div>
                {date(r.created)}
                <p>{r.model}</p>
              </div>
              <div>
                {r.band} · {+r.score.toFixed(2)}
                <p>
                  {r.quality_ok ? "Quality passed" : "Review quality"} ·{" "}
                  {r.has_images ? "Images" : "No images"}
                </p>
              </div>
              <div className="tools">
                <button disabled={busy} onClick={() => open([r.id])}>
                  Details
                </button>
                <button
                  disabled={busy}
                  onClick={() => task(() => pdf("history/" + r.id + "/pdf"))}
                >
                  PDF
                </button>
                <button
                  disabled={busy}
                  className="danger"
                  onClick={() => remove(r)}
                >
                  Delete
                </button>
              </div>
            </div>
          ))}
          <button className="danger" disabled={busy} onClick={() => remove()}>
            Delete all records
          </button>
        </>
      )}
    </section>
  );
}
