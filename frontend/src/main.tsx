import { createRoot } from "react-dom/client";
import { useEffect, useState } from "react";
import "@fontsource-variable/dm-sans/wght.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import "./style.css";
import "./workspace.css";
import "./refine.css";
import { Analyze } from "./Analyze";
import { History } from "./History";
import { Research } from "./Research";
import { Menu, X, ArrowUpRight, ArrowRight, AudioLines } from "lucide-react";
import { Brand } from "./Brand";
import { Echo, LayerExplorer } from "./Echo";
const steps = [
  [
    "Choose a frame",
    "Start with one de-identified ovarian ultrasound. Keep the original in view as you inspect each layer.",
  ],
  [
    "Check image quality",
    "File, contrast and texture checks flag obvious problems. They cannot confirm anatomy.",
  ],
  [
    "Prepare the scan",
    "Compare the enhanced image and estimated scan region against the source.",
  ],
  [
    "Inspect candidates",
    "Markers outline dark regions that resemble follicles. They can miss structures or include artifacts.",
  ],
  [
    "Map the connections",
    "Nearby candidates form a graph. Its links describe distances and spatial arrangement.",
  ],
  [
    "Examine the score",
    "Fusion V2 combines texture and spatial measurements. Its score describes an experimental image pattern.",
  ],
  [
    "Review and report",
    "Read the limitations, complete a separate clinical checklist or download a PDF. Saving is optional.",
  ],
];
function Home() {
  return (
    <>
      <section className="hero">
        <div className="wrap intro">
          <div className="copy">
            <div className="eyebrow">
              <AudioLines size={22} /> Ovarian ultrasound research
            </div>
            <h1>
              One scan.
              <br />
              <em>Three layers.</em>
            </h1>
            <p>
              Explore ovarian ultrasound through follicle candidates, spatial
              connections and explainable machine learning.
            </p>
            <div className="actions">
              <a className="primary" href="#analyze">
                Start analysis <ArrowUpRight />
              </a>
              <a href="#research">
                Explore research <ArrowRight />
              </a>
            </div>
          </div>
          <Echo />
        </div>
      </section>
      <section className="wrap story">
        <div>
          <small>Inside OvaNet</small>
          <h2>Inside a scan.</h2>
          <p>
            Switch layers to see how a single 2D image becomes a set of
            measurements. This illustration does not reconstruct anatomy.
          </p>
          <LayerExplorer />
          <a href="#research">
            Review the evidence <ArrowUpRight />
          </a>
        </div>
        <div>
          {steps.map(([title, body], i) => (
            <article key={title}>
              <small>0{i + 1}</small>
              <div>
                <h3>{title}</h3>
                <p>{body}</p>
              </div>
            </article>
          ))}
        </div>
      </section>
    </>
  );
}
const pages = {
  home: "Overview",
  analyze: "Analyze",
  history: "History",
  research: "Research Lab",
};
function App() {
  const [page, setPage] = useState(location.hash.slice(1) || "home"),
    [menu, setMenu] = useState(false);
  useEffect(() => {
    document.title =
      (pages[page as keyof typeof pages] || pages.home) + " · OvaNet";
  }, [page]);
  useEffect(() => {
    const change = () => {
      setPage(location.hash.slice(1) || "home");
      setMenu(false);
      window.scrollTo(0, 0);
      document.querySelector("main")?.focus();
    };
    const outside = (e: Event) => {
      if (e.target instanceof Element && !e.target.closest("header"))
        setMenu(false);
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    window.addEventListener("hashchange", change);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
      window.removeEventListener("hashchange", change);
    };
  }, []);
  return (
    <>
      <a
        className="skip"
        href="#content"
        onClick={(e) => {
          e.preventDefault();
          document.querySelector("main")?.focus();
        }}
      >
        Skip to content
      </a>
      <header
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            setMenu(false);
            document.querySelector<HTMLButtonElement>(".toggle")?.focus();
          }
        }}
      >
        <div className="wrap bar">
          <div onClickCapture={() => setMenu(false)}>
            <Brand />
          </div>
          <button
            aria-label="Menu"
            aria-expanded={menu}
            aria-controls="navigation"
            className="toggle"
            onClick={() => setMenu(!menu)}
          >
            {menu ? <X /> : <Menu />}
          </button>
          <nav id="navigation" aria-label="Main" className={menu ? "open" : ""}>
            {Object.entries(pages).map(([id, label]) => (
              <a
                key={id}
                onClick={() => setMenu(false)}
                href={"#" + id}
                aria-current={page === id ? "page" : undefined}
              >
                {label}
              </a>
            ))}
          </nav>
        </div>
      </header>
      <main id="content" tabIndex={-1}>
        {page === "analyze" ? (
          <Analyze />
        ) : page === "history" ? (
          <History />
        ) : page === "research" ? (
          <Research />
        ) : (
          <Home />
        )}
      </main>
      <footer className="wrap">
        <Brand decorative />
        <span>Experimental research only · No clinical diagnosis</span>
        <a href="#analyze">
          Start analysis <ArrowUpRight />
        </a>
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
