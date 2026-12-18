import { Loading } from "./Brand";
import { useEffect, useRef, useState } from "react";
import {
  ChartNoAxesColumn,
  UploadCloud,
  FileDown,
  Save,
  ArrowRight,
  ShieldCheck,
  ImageUp,
  Files,
  ListChecks,
  Columns2,
  HardDrive,
  ScanLine,
  Eye,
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
  const [size, dimensions] = useState("");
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
    dimensions("");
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
      aria-busy={busy}
      className={"drop " + (drag ? "drag" : "")}
      onDragOver={(e) => {
        e.preventDefault();
        over(true);
      }}
      onDragLeave={() => over(false)}
      onDrop={(e) => {
        e.preventDefault();
        if (e.dataTransfer.files.length !== 1) {
          over(false);
          if (!busy) {
            choose(undefined);
            warn(
              "Drop one scan at a time. You can compare a second scan after review.",
            );
          }
          return;
        }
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
          onLoad={(e) =>
            dimensions(
              e.currentTarget.naturalWidth +
                " × " +
                e.currentTarget.naturalHeight +
                " px",
            )
          }
          onError={() => {
            show("");
            warn("Preview unavailable. Check the image or run validation.");
          }}
        />
      ) : (
        <>
          <div className="upload-symbol">
            <UploadCloud size={42} />
          </div>
          <h3>{drag ? "Release to preview" : "Drop a scan here"}</h3>
        </>
      )}
      {file && size && (
        <small className="file-data">
          {file.type.slice(6)} · {size} · {(file.size / 1048576).toFixed(2)} MiB
        </small>
      )}
      {!file && (
        <p>
          PNG or JPEG · 10 MiB maximum
          <br />
          128–8192 px per side · up to 12 MP
        </p>
      )}
      <div className="tools">
        <button
          className={file ? "" : "primary"}
          disabled={busy}
          onClick={() => input.current?.click()}
        >
          <ImageUp />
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
  const workspace = useRef<HTMLElement>(null);
  function jump(target: string) {
    const panel = workspace.current?.querySelector<HTMLElement>(target);
    if (!panel) return;
    if (panel instanceof HTMLDetailsElement) panel.open = true;
    (panel.querySelector<HTMLElement>("summary, h3") ?? panel).focus({
      preventScroll: true,
    });
    panel.scrollIntoView({ block: "start" });
  }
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
  useEffect(() => {
    if (detail || session) {
      window.scrollTo(0, 0);
      workspace.current?.querySelector("h2")?.focus({ preventScroll: true });
    }
  }, [detail, session]);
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
    <section className="wrap page analysis" ref={workspace}>
      <small>Analyze · Fusion V2</small>
      <div className="between">
        <h2 tabIndex={-1}>{detail ? "Scan review" : "Ultrasound workspace"}</h2>
        {detail && (
          <button disabled={busy} onClick={reset}>
            New scan
          </button>
        )}
      </div>
      {detail && (
        <div className="quick" role="group" aria-label="Review shortcuts">
          <button onClick={() => jump(".summary")}>
            <ChartNoAxesColumn />
            Score
          </button>
          <button onClick={() => jump(":scope > details:first-of-type")}>
            <ListChecks />
            Checklist
          </button>
          <button onClick={() => jump(".export")}>
            <Files />
            Save or export
          </button>
          <button onClick={() => jump(":scope > details:last-of-type")}>
            <Columns2 />
            Compare
          </button>
          <span role="status">
            {saved ? "In local history" : "Unsaved · Local session"}
          </span>
        </div>
      )}
      {detail ? (
        <Results detail={detail} />
      ) : (
        <div className="workspace">
          <Upload onResult={set} />
          <div className="panel guide">
            <h3>
              <ShieldCheck color="var(--aqua)" size={26} />
              Before you begin
            </h3>
            <div>
              <ScanLine />
              <p>
                <b>Prepare one frame</b>
                Use a single grayscale ovarian ultrasound frame. Remove names,
                dates and identifying overlays first.
              </p>
            </div>
            <div>
              <Eye />
              <p>
                <b>Verify the source</b>
                Checks can miss photos and scans of other organs. This
                experimental model cannot diagnose PCOS.
              </p>
            </div>
            <div>
              <HardDrive />
              <p>
                <b>Keep control of your data</b>
                Processing stays local. Up to four results stay in server memory
                for 30 minutes. Only explicitly saved records enter history.
              </p>
            </div>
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
          <div className="panel export">
            <h3 tabIndex={-1}>Save or export</h3>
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
