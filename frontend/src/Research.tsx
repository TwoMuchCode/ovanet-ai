import { Loading } from "./Brand";
import { useEffect, useState } from "react";
import { api, message } from "./api";
import "./lab.css";

const models: Record<string, string> = {
  border: "Borders only",
  metadata: "Metadata only",
  majority: "Majority class",
  clahe: "CLAHE texture",
  forest: "Random forest",
  svm: "SVM",
  efficientnet_b0: "EfficientNet-B0",
  resnet18: "ResNet18",
  raw: "Raw texture",
  standard: "Standard texture",
};
type Metric = "accuracy" | "balanced" | "auc" | "recall" | "specificity";
type Experiment = Record<Metric, number> & {
  model: string;
  study: string;
  n: number;
  groups: number;
  TN: number;
  FP: number;
  FN: number;
  TP: number;
  precision: number | null;
  brier: number;
  calibration: { n: number; estimate: number; observed: number }[];
};
const metrics: Record<Metric, string> = {
  balanced: "Balanced accuracy",
  accuracy: "Accuracy",
  recall: "Sensitivity",
  specificity: "Specificity",
  auc: "AUROC",
};
const pct = (n: number | null) =>
  n === null ? "Undefined" : (n * 100).toFixed(1) + "%";
function Coverage() {
  const [decisive, choose] = useState(false);
  return (
    <div className="panel coverage">
      <div>
        <small>01 / Active model · Fusion V2</small>
        <h3 id="coverage" tabIndex={-1}>
          Which scans count?
        </h3>
        <p>
          One dot per distinct image in the original Kaggle internal test split.
          Switch the denominator to see how much uncertainty the headline leaves
          out.
        </p>
        <div className="tools">
          <button aria-pressed={!decisive} onClick={() => choose(false)}>
            All 287 images
          </button>
          <button aria-pressed={decisive} onClick={() => choose(true)}>
            182 decisive
          </button>
        </div>
        <div aria-live="polite">
          <strong>{pct(166 / (decisive ? 182 : 287))}</strong>
          <p>
            {decisive
              ? "Agreement among decisive outputs only. This excludes 105 moderate scores."
              : "Share of all images with a decisive, matching prediction. This is yield, not accuracy."}
          </p>
        </div>
      </div>
      <div>
        <div className={"dots " + (decisive ? "dim" : "")} aria-hidden="true">
          {Array.from({ length: 287 }, (_, i) => (
            <i
              key={i}
              className={i < 166 ? "match" : i < 182 ? "miss" : "unknown"}
            />
          ))}
        </div>
        <div className="legend">
          <span>166 matched</span>
          <span>16 errors</span>
          <span>105 moderate</span>
        </div>
        <p>
          63.4% decisive coverage. All 16 errors were false positives against
          folder labels. Image dimensions alone separated labels in this
          dataset. These labels lack clinical verification.
        </p>
      </div>
    </div>
  );
}
function Explorer({ data }: { data: Experiment[] }) {
  const [stress, change] = useState(false),
    [model, choose] = useState("efficientnet_b0"),
    [metric, setMetric] = useState<Metric>("balanced");
  const rows = data.filter(
    (r) => r.study === (stress ? "stress-v1" : "development-v2"),
  );
  const row = rows.find((r) => r.model === model);
  if (!row) return <p>Experiment unavailable</p>;
  return (
    <div className="panel">
      <small>02 / Experimental models · PCOSGen</small>
      <h3 id="transfer" tabIndex={-1}>
        How well do patterns transfer?
      </h3>
      <p>
        Predicting source labels for visible polycystic appearance. This is a
        different task from Fusion V2. Results below use forced binary decisions
        on every selected image.
      </p>
      <div className="tools">
        <button aria-pressed={!stress} onClick={() => change(false)}>
          Grouped development
        </button>
        <button aria-pressed={stress} onClick={() => change(true)}>
          Reserved stress split
        </button>
        <select
          aria-label="Chart metric"
          value={metric}
          onChange={(e) => setMetric(e.target.value as Metric)}
        >
          {Object.entries(metrics).map(([k, v]) => (
            <option value={k} key={k}>
              {v}
            </option>
          ))}
        </select>
      </div>
      <p>
        {row.n} scans · {row.groups} similarity groups · {row.TP + row.FN}{" "}
        visible · {row.TN + row.FP} not visible
      </p>
      <p>
        {stress
          ? "Only two groups contain positive labels. A small number of related frames can strongly influence these results."
          : "Three outer folds kept similar frames together. Training and calibration used inner groups. Only nine groups contained positive labels."}{" "}
        Patient independence is unknown.
      </p>
      <div className="explore">
        <div>
          <small>{metrics[metric]} · select a model</small>
          {rows.map((r) => (
            <button
              className="model"
              key={r.model}
              aria-pressed={model === r.model}
              onClick={() => choose(r.model)}
            >
              {models[r.model]}
              <span>
                <i style={{ width: r[metric] * 100 + "%" }} />
              </span>
              {metric === "auc" ? r.auc.toFixed(3) : pct(r[metric])}
            </button>
          ))}
        </div>
        <div aria-live="polite">
          <h3>{models[model]}</h3>
          <div className="matrix">
            {[
              ["True positive", row.TP],
              ["False negative", row.FN],
              ["False positive", row.FP],
              ["True negative", row.TN],
            ].map(([title, v]) => (
              <div key={title}>
                {title}
                <b>{v}</b>
              </div>
            ))}
          </div>
          <p>
            Sensitivity {pct(row.recall)} · Specificity {pct(row.specificity)} ·
            Precision {pct(row.precision)} · AUROC {row.auc.toFixed(3)}
          </p>
          <details>
            <summary>Calibration · Brier loss {row.brier.toFixed(3)}</summary>
            <p>
              Lower loss is better. Compare the mean estimate in each populated
              bin with how often the source marked appearance visible.
            </p>
            <table>
              <thead>
                <tr>
                  <th>Scans</th>
                  <th>Estimate</th>
                  <th>Observed</th>
                </tr>
              </thead>
              <tbody>
                {row.calibration.map((b, i) => (
                  <tr key={i}>
                    <td>{b.n}</td>
                    <td>{pct(b.estimate)}</td>
                    <td>{pct(b.observed)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        </div>
      </div>
      <p>
        Try AUROC on the stress split. A model using only metadata can rank
        these labels exceptionally well. That raises concern about scanner
        shortcuts even when the image models seem promising.
      </p>
    </div>
  );
}
export function Research() {
  const [data, set] = useState<Experiment[]>(),
    [error, warn] = useState("");
  useEffect(() => {
    api<Experiment[]>("research")
      .then(set)
      .catch((e) => warn(message(e)));
  }, []);
  return (
    <section className="wrap page lab">
      <small>Research Lab</small>
      <h2>Behind the numbers.</h2>
      <div className="lab-guide">
        <div role="group" aria-label="Research sections">
          {Object.entries({
            coverage: "Coverage",
            transfer: "Model comparison",
            sources: "Dataset audit",
          }).map(([id, label], i) => (
            <button
              key={id}
              disabled={id === "transfer" && !data}
              onClick={() => {
                const heading = document.getElementById(id);
                heading?.focus({ preventScroll: true });
                heading?.closest(".panel")?.scrollIntoView({ block: "start" });
              }}
            >
              <span aria-hidden="true">0{i + 1}</span>
              {label}
            </button>
          ))}
        </div>
        <p>
          <strong>Transfer warning</strong> Fusion V2 scored 34 of 41 scans
          labelled Normal as HIGH in a separate hospital dataset. Scores cannot
          establish a diagnosis.
        </p>
      </div>
      <Coverage />
      {error ? (
        <p role="alert">{error}</p>
      ) : data ? (
        <Explorer data={data} />
      ) : (
        <Loading>Loading recorded experiments…</Loading>
      )}
      <div className="panel">
        <small>03 / Dataset audit</small>
        <h3 id="sources" tabIndex={-1}>
          Where did the images come from?
        </h3>
        <p>
          21,171 readable source entries, including reference copies,
          represented 8,048 distinct files. Repeated scans and uncertain labels
          limit what we can learn. Only 396 PCOSGen images entered the
          appearance experiments.
        </p>
        {[
          [
            "Original Kaggle · 3,846 readable",
            "1,921 distinct files. The active model learned associations with original folder labels. Their clinical meaning is unverified.",
          ],
          [
            "PCOSGen · 4,668 images",
            "4,569 distinct files. After grouping and filtering, 72 visible and 324 not-visible images remained in 172 similarity groups. These labels describe appearance.",
          ],
          [
            "PCOS-XAI · 11,784 images",
            "3,996 distinct files. Thousands of exact matches to original data and reported rotations make this unsuitable as an independent benchmark.",
          ],
          [
            "Telkom · 54 images",
            "All 54 have close matches in PCOSGen. Counting them separately would overstate independence.",
          ],
          [
            "UDDMD · 804 supported images",
            "Hospital records include phone photographs with uncertain anatomy and possible identifying text. Excluded from supervised training.",
          ],
        ].map(([name, body]) => (
          <details key={name}>
            <summary>{name}</summary>
            <p>{body}</p>
          </details>
        ))}
      </div>
    </section>
  );
}
