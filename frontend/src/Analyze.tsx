import { Loading } from "./Brand";
import { useEffect, useRef, useState } from "react";
import {
  UploadCloud,
  FileDown,
  Save,
  ArrowRight,
  ShieldCheck,
} from "lucide-react";
import { api, discard, message, pdf, type Answers, type Detail } from "./api";
import { Checklist } from "./Checklist";
import { Results } from "./Viewer";
import { Comparison } from "./Comparison";
function Upload({ onResult }: { onResult: (d: Detail) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [file, set] = useState<File>(),
    [preview, show] = useState(""),
    [error, warn] = useState(""),
    [busy, wait] = useState(false),
    [drag, over] = useState(false);
  const active = useRef(true);
  useEffect(
    () => () => {
      active.current = false;
    },
    [],
  );
  useEffect(() => {
    if (!file) {
      show("");
      return;
    }
    const url = URL.createObjectURL(file);
    show(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  function choose(f?: File) {
    if (busy) return;
    const issue =
      f &&
      (f.size > 10485760
        ? "File exceeds 10 MiB."
        : !["image/jpeg", "image/png"].includes(f.type)
          ? "Choose a PNG or JPEG image."
          : "");
    warn(issue || "");
    set(issue ? undefined : f);
    over(false);
  }
  async function run() {
    if (!file) return;
    wait(true);
    warn("");
    try {
      const d = await api<Detail>("analyze", file);
      if (active.current) onResult(d);
      else discard(d.record.id);
    } catch (e) {
      warn(message(e));
    } finally {
      wait(false);
    }
  }
  return (
    <div
      className={"drop " + (drag ? "drag" : "")}
      onDragOver={(e) => {
        e.preventDefault();
        over(true);
      }}
      onDragLeave={() => over(false)}
      onDrop={(e) => {
        e.preventDefault();
        choose(e.dataTransfer.files[0]);
      }}
    >
      <input
        hidden
        ref={input}
        type="file"
        accept="image/png,image/jpeg"
        aria-label="Ultrasound file"
        onChange={(e) => {
          choose(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
      {preview ? (
        <img
          alt="Selected scan preview"
          src={preview}
          onError={() => {
            show("");
            warn("Preview unavailable. Check the image or run validation.");
          }}
        />
      ) : (
        <>
          <UploadCloud size={48} />
          <h3>Drop a scan here</h3>
        </>
      )}
      <p>PNG or JPEG · 10 MiB maximum · 128–8192 px per side · up to 12 MP</p>
      <div className="tools">
        <button
          className={file ? "" : "primary"}
          disabled={busy}
          onClick={() => input.current?.click()}
        >
          {file ? "Replace" : "Choose image"}
        </button>
        {file && (
          <>
            <button disabled={busy} onClick={() => choose()}>
              Remove
            </button>
            <button className="primary" disabled={busy} onClick={run}>
              {busy ? "Analyzing…" : "Analyze scan"}
              <ArrowRight />
            </button>
          </>
        )}
      </div>
      {busy && <Loading>Validating image and running Fusion V2…</Loading>}
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
function LiveCompare({ first }: { first: Detail }) {
  const [second, set] = useState<Detail>();
  useEffect(
    () => () => {
      if (second) discard(second.record.id);
    },
    [second],
  );
  return (
    <details className="panel">
      <summary>Compare a second scan</summary>
      {second ? (
        <>
          <Comparison a={first} b={second} source="live" />
          <button onClick={() => set(undefined)}>Remove second scan</button>
        </>
      ) : (
        <Upload onResult={set} />
      )}
    </details>
  );
}
export function Analyze() {
  const [session, renew] = useState(0);
  const [detail, set] = useState<Detail>(),
    [answers, clinical] = useState<Answers | null>(null),
    [consent, store] = useState(false),
    [include, attach] = useState(false);
  const [busy, wait] = useState(false),
    [saved, mark] = useState(false),
    [error, warn] = useState("");
  useEffect(
    () => () => {
      if (detail) discard(detail.record.id);
    },
    [detail],
  );
  function reset() {
    renew((s) => s + 1);
    set(undefined);
    store(false);
    mark(false);
    warn("");
    clinical(null);
    attach(false);
  }
  async function action(save: boolean) {
    if (!detail) return;
    wait(true);
    warn("");
    const path = "live/" + detail.record.id,
      options = { consent, clinical: include ? answers : null };
    try {
      if (save) {
        await api(path + "/save", options);
        mark(true);
      } else await pdf(path + "/pdf", options);
    } catch (e) {
      warn(message(e));
    } finally {
      wait(false);
    }
  }
  return (
    <section className="wrap page">
      <small>Analyze · Fusion V2</small>
      <div className="between">
        <h2>{detail ? "Scan review" : "Ultrasound workspace"}</h2>
        {detail && (
          <button disabled={busy} onClick={reset}>
            New scan
          </button>
        )}
      </div>
      {detail ? (
        <Results detail={detail} />
      ) : (
        <div className="workspace">
          <Upload onResult={set} />
          <div className="panel">
            <ShieldCheck color="var(--aqua)" size={30} />
            <h3>Before you begin</h3>
            <p>
              Use a single grayscale ovarian ultrasound frame. Remove names,
              dates and identifying overlays first.
            </p>
            <p>
              Checks can miss photos and scans of other organs. Verify the
              source before uploading. This experimental model cannot diagnose
              PCOS.
            </p>
            <p>
              Processing stays local. Up to four results stay in server memory
              for 30 minutes. Only explicitly saved records enter history.
            </p>
          </div>
        </div>
      )}
      <Checklist
        key={session}
        onChange={(v) => {
          clinical(v);
          attach(false);
        }}
      />
      {detail && (
        <>
          <div className="panel">
            <h3>Save or export</h3>
            <p>
              History is shared on this computer and stored unencrypted. A live
              PDF includes images. Save before leaving this page to retain the
              result.
            </p>
            {answers && (
              <label>
                <input
                  type="checkbox"
                  checked={include}
                  onChange={(e) => attach(e.target.checked)}
                />{" "}
                Include reviewed checklist in future exports and saves
              </label>
            )}
            {!saved && (
              <label>
                <input
                  type="checkbox"
                  checked={consent}
                  onChange={(e) => store(e.target.checked)}
                />{" "}
                I consent to storing this scan and its overlays in local history
              </label>
            )}
            <div className="tools">
              <button disabled={busy || saved} onClick={() => action(true)}>
                <Save />
                {saved ? "Saved locally" : "Save assessment"}
              </button>
              <button
                className="primary"
                disabled={busy}
                onClick={() => action(false)}
              >
                <FileDown />
                Download PDF
              </button>
              {saved && (
                <a href="#history">
                  Open history <ArrowRight />
                </a>
              )}
            </div>
            {error && <p role="alert">{error}</p>}
          </div>
          <LiveCompare first={detail} />
        </>
      )}
    </section>
  );
}
