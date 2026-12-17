import { Loading } from "./Brand";
import { useState, useEffect } from "react";
import { type Detail, fmt, date, api, pdf, message } from "./api";
type Changes = {
  mismatch: string[];
  rows: [string, number | null, number | null, number | null][];
};
export function Comparison({
  a,
  b,
  source,
}: {
  a: Detail;
  b: Detail;
  source: "history" | "live";
}) {
  const [data, set] = useState<Changes>(),
    [error, warn] = useState(""),
    [layer, view] = useState("original");
  const first = a.record.id,
    second = b.record.id;
  useEffect(() => {
    let active = true;
    api<Changes>("compare", { first, second, source })
      .then((d) => {
        if (active) set(d);
      })
      .catch((e) => warn(message(e)));
    return () => {
      active = false;
    };
  }, [first, second, source]);
  return (
    <div className="comparison">
      <h3>Compare assessments</h3>
      <p>
        Differences describe model outputs. They cannot show clinical
        improvement or deterioration.
      </p>
      <select
        aria-label="Comparison view"
        value={layer}
        onChange={(e) => view(e.target.value)}
      >
        {Object.entries(a.views).map(([k, [name]]) => (
          <option value={k} key={k}>
            {name}
          </option>
        ))}
      </select>
      <div className="duo">
        {[a, b].map(({ record: r, images }, i) => (
          <div key={r.id}>
            <small>
              {i ? "B" : "A"} · {r.ref}
            </small>
            <p>
              {date(r.created)} · {r.model}
            </p>
            {images[layer] ? (
              <img src={images[layer]} alt={"Assessment " + (i ? "B" : "A")} />
            ) : (
              <p>Image unavailable</p>
            )}
          </div>
        ))}
      </div>
      {error && <p role="alert">{error}</p>}
      {data ? (
        <>
          {data.mismatch.length > 0 && (
            <p className="warning">
              Differences hidden due to incompatible {data.mismatch.join(", ")}.
            </p>
          )}
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Measurement</th>
                  <th>A</th>
                  <th>B</th>
                  <th>B − A</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.map(([k, ...values]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    {values.map((v, i) => (
                      <td key={i}>{fmt(v)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <button
            onClick={() =>
              pdf("compare/pdf", { first, second, source }).catch((e) =>
                warn(message(e)),
              )
            }
          >
            Comparison PDF
          </button>
        </>
      ) : (
        !error && <Loading>Comparing records…</Loading>
      )}
    </div>
  );
}
