import { useState } from "react";
import { api, message, type Answers } from "./api";
const empty: Answers = {
  age: null,
  years_since_menarche: null,
  reproductive_age: null,
  cycle_irregular: null,
  hyperandrogenism: null,
  professional_pcom: null,
};
type Review = {
  summary: string;
  notes: string[];
  disclaimer: string;
  criteria_met: string[];
  criteria_unknown: string[];
  reported_absent: string[];
};
function adult(a: Answers) {
  return (
    a.age != null &&
    a.age >= 20 &&
    a.years_since_menarche != null &&
    a.years_since_menarche > 8 &&
    a.years_since_menarche < a.age &&
    a.reproductive_age
  );
}
export function Checklist({
  onChange,
}: {
  onChange: (v: Answers | null) => void;
}) {
  const [a, set] = useState(empty),
    [review, show] = useState<Review>(),
    [error, warn] = useState(""),
    [busy, wait] = useState(false);
  function update(next: Answers) {
    set(adult(next) ? next : { ...next, professional_pcom: null });
    show(undefined);
    onChange(null);
    warn("");
  }
  function question(key: keyof Answers, title: string) {
    return (
      <label>
        {title}
        <select
          value={String(a[key])}
          onChange={(e) =>
            update({
              ...a,
              [key]:
                e.target.value === "null" ? null : e.target.value === "true",
            })
          }
        >
          <option value="null">Unknown</option>
          <option value="true">Yes</option>
          <option value="false">No</option>
        </select>
      </label>
    );
  }
  return (
    <details className="panel">
      <summary>Clinical checklist</summary>
      <p>
        Optional history review, independent of the image score. Leave uncertain
        answers unknown. Discuss symptoms with a qualified clinician.
      </p>
      <details>
        <summary>How to answer</summary>
        <p>
          Use completed years for age. Leave timing unknown if periods have not
          started. Choose Unknown for findings you cannot verify. Only use an
          existing professional report for the ultrasound question.
        </p>
        <p>
          The scoring model never receives these answers. To include them in an
          assessment, evaluate the checklist first and select the separate
          inclusion option before saving or downloading.
        </p>
      </details>
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          wait(true);
          warn("");
          try {
            show(await api<Review>("checklist", a));
            onChange(a);
          } catch (e) {
            warn(message(e));
          } finally {
            wait(false);
          }
        }}
      >
        <fieldset disabled={busy} className="fields">
          <label>
            Age in completed years
            <input
              type="number"
              min="1"
              max="120"
              placeholder="Unknown"
              value={a.age ?? ""}
              onChange={(e) =>
                update({ ...a, age: e.target.value ? +e.target.value : null })
              }
            />
          </label>
          <label>
            Years since first period
            <input
              type="number"
              min="0"
              step=".5"
              max="100"
              placeholder="Unknown"
              value={a.years_since_menarche ?? ""}
              onChange={(e) =>
                update({
                  ...a,
                  years_since_menarche: e.target.value ? +e.target.value : null,
                })
              }
            />
          </label>
          {question(
            "reproductive_age",
            "In reproductive years, before perimenopause?",
          )}
          {question("cycle_irregular", "Irregular cycles reported?")}
          {question(
            "hyperandrogenism",
            "Clinician identified androgen excess?",
          )}
          {adult(a) ? (
            question(
              "professional_pcom",
              "Professional ultrasound report of polycystic ovarian morphology? Never infer this from OvaNet. ",
            )
          ) : (
            <p>
              Adult ultrasound findings are excluded for adolescents and when
              eligibility is uncertain.
            </p>
          )}
          <div className="tools">
            <button>Evaluate checklist</button>
            <button type="button" onClick={() => update(empty)}>
              Clear
            </button>
          </div>
        </fieldset>
      </form>
      {error && <p role="alert">{error}</p>}
      {review && (
        <div role="status">
          <h3>{review.summary}</h3>
          {Object.entries({
            Reported: review.criteria_met,
            Absent: review.reported_absent,
            Unknown: review.criteria_unknown,
          }).map(([k, v]) => (
            <p key={k}>
              {k} · {v.join(", ") || "—"}
            </p>
          ))}
          {review.notes.map((n) => (
            <p key={n}>{n}</p>
          ))}
          <p>{review.disclaimer}</p>
        </div>
      )}
    </details>
  );
}
