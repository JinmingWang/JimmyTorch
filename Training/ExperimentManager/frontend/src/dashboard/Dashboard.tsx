import { LanguageToggle } from "../components/LanguageToggle";
import { useLanguage } from "../language";
import { TrainingPanels } from "./TrainingPanels";
import { usePollRuns } from "../state/runData";
import { attempt } from "../state/saves";
import { useEffect, useRef, useState } from "react";
import { Link } from "wouter";
import { Comparison } from "../comparison/Comparison";
import { useLiveStore } from "../state/liveStore";
import { keyOf, useUIStore } from "../state/uiStore";
import { TreeView } from "../section2_manage/tree/TreeView";
import { CurveGrid } from "../section2_manage/curves/CurveGrid";
import { SummaryPanel } from "../section2_manage/summary/SummaryPanel";
import { ThemeToggle } from "../components/ThemeToggle";

export function Dashboard({ comparison = false }: { comparison?: boolean }) {
  const { tr } = useLanguage();
  usePollRuns();
  useEffect(() => {
    document.title = "JimmyTorch · " + (comparison ? tr("Model comparison") : tr("Experiment Manager"));
  }, [comparison, tr]);
  const runTag = useLiveStore(s => {
    const run = s.snapshot?.run;
    return run && [run.dataset ?? "?", run.model ?? "?", run.run_name ?? "?"].join(" / ");
  });
  const selectedKey = useUIStore((s) => s.selectedKey);
  const tree = useUIStore((s) => s.tree);
  const loadTree = useUIStore((s) => s.loadTree);
  const select = useUIStore((s) => s.select);
  const [highlighted, setHighlighted] = useState(selectedKey);
  const [reveal, setReveal] = useState<{ key: string } | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [infoOpen, setInfoOpen] = useState(false);
  const treePane = useRef<HTMLDivElement>(null);
  const pointer = useRef<HTMLSpanElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const showInfo = infoOpen && !!selectedKey && !sidebarCollapsed;

  useEffect(() => {
    if (!selectedKey) setInfoOpen(false);
  }, [selectedKey]);

  useEffect(() => {
    if (showInfo) closeButton.current?.focus({ preventScroll: true });
  }, [showInfo]);

  function closeInfo() {
    setInfoOpen(false);
    requestAnimationFrame(() => {
      const tree = treePane.current;
      const target = tree?.querySelector<HTMLElement>(".tree-run.selected .tree-run-name")
        ?? tree?.querySelector("input[type=search]");
      target?.focus({ preventScroll: true });
    });
  }

  useEffect(() => {
    void attempt(loadTree);
  }, [loadTree]);

  // Support deep-linking: ?dataset=…&model=…&run=… selects that run once on mount.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const dataset = params.get("dataset");
    const model = params.get("model");
    const run = params.get("run");
    if (dataset && model && run) {
      select(keyOf({ dataset, model, run_name: run }));
      setInfoOpen(true);
    }
  }, [select]);

  return (
    <div className={comparison ? "app comparison-page" : "app"}>
      <header className="app-header">
        <div className="brand">
          <img className="brand-mark" src="/jimmytorch-mark.svg" alt="" aria-hidden="true" />
          <div>
            <div className="brand-eyebrow">JimmyTorch</div>
            <div className="brand-title">{comparison ? tr("Model comparison") : tr("Experiment Manager")}</div>
          </div>
        </div>
        <div className="app-header-right">
          {!comparison && runTag && <div className="run-tag" title={runTag}>{runTag}</div>}
          <Link className={comparison ? "comparison-link" : "comparison-link comparison-entry"} href={comparison ? "/" : "/compare"}>
            {!comparison && <svg width="19" height="19" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
              <rect x="2" y="9" width="4" height="9" rx="1" />
              <rect x="8" y="2" width="4" height="16" rx="1" />
              <rect x="14" y="6" width="4" height="12" rx="1" />
            </svg>}
            {comparison ? tr("← Dashboard") : tr("Compare models →")}
          </Link>
          <ThemeToggle />
          <LanguageToggle />
        </div>
      </header>

      {!comparison && <TrainingPanels />}
      <section className="section section-manage">
        {!comparison && <h2 className="section-heading">{tr("Experiment Management")}</h2>}
        <div className={`manage-layout${showInfo ? " info-open" : ""}`}>
          <aside className={`manage-sidebar${sidebarCollapsed ? " is-collapsed" : ""}`}
            onKeyDown={e => {
              // Dialogs rendered in portals handle their own keyboard events.
              if (showInfo && e.key === "Escape" && !e.defaultPrevented && e.currentTarget.contains(e.target as Node)) {
                closeInfo();
              }
            }}>
            <div className="manage-pane tree-pane" ref={treePane}>
              <button
                type="button"
                className="manage-pane-toggle"
                aria-expanded={!sidebarCollapsed}
                onClick={() => setSidebarCollapsed((collapsed) => !collapsed)}
                title={sidebarCollapsed ? tr("Expand run panels") : tr("Collapse run panels")}
                aria-label={sidebarCollapsed ? tr("Expand run panels") : tr("Collapse run panels")}
              >
                <span className="manage-pane-toggle-label">{tr("Run Tree")}</span>
                <span className="manage-pane-toggle-icon" aria-hidden="true">{sidebarCollapsed ? "›" : "‹"}</span>
              </button>
              <div className="manage-tree" hidden={sidebarCollapsed}>
                <TreeView tree={tree} reveal={comparison ? reveal : null} onSelectRun={comparison ? setHighlighted : undefined}
                  onOpenInfo={() => setInfoOpen(true)} infoPointer={showInfo ? pointer : null} />
              </div>
            </div>
            <section className="manage-pane info-pane" id="run-info" hidden={!showInfo} aria-label={tr("Run Info")}>
              <span className="info-pointer" ref={pointer} aria-hidden="true" hidden />
              <button type="button" className="manage-info-close" ref={closeButton}
                onClick={closeInfo} aria-label={tr("Close Run Info")} title={tr("Close Run Info")}>
                <span>{tr("Run Info")}</span>
                <span className="manage-pane-toggle-icon" aria-hidden="true">×</span>
              </button>
              <div className="manage-summary">
                <SummaryPanel open={showInfo} />
              </div>
            </section>
          </aside>
          {comparison ? (
            <Comparison highlighted={highlighted === selectedKey ? highlighted : null} onClear={() => setHighlighted(null)} onPick={(key) => {
              setHighlighted(key);
              select(key);
              setSidebarCollapsed(false);
              setInfoOpen(true);
              setReveal({ key });
            }} />
          ) : <div className="manage-curves"><CurveGrid /></div>}
        </div>
      </section>
    </div>
  );
}
