import { LanguageToggle } from "../components/LanguageToggle";
import { useLanguage } from "../language";
import { TrainingPanels } from "./TrainingPanels";
import { usePollRuns } from "../state/runData";
import { attempt } from "../state/saves";
import { useEffect, useState } from "react";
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
        <div className={`manage-layout${sidebarCollapsed ? " sidebar-collapsed" : ""}`}>
          <aside className={`manage-sidebar${sidebarCollapsed ? " is-collapsed" : ""}`}>
            <button
              type="button"
              className="manage-pane-toggle"
              onClick={() => setSidebarCollapsed((collapsed) => !collapsed)}
              title={sidebarCollapsed ? tr("Expand run panels") : tr("Collapse run panels")}
              aria-label={sidebarCollapsed ? tr("Expand run panels") : tr("Collapse run panels")}
            >
              <span className="manage-pane-toggle-label">{tr("Run tree & summary")}</span>
              <span className="manage-pane-toggle-icon" aria-hidden="true">{sidebarCollapsed ? "›" : "‹"}</span>
            </button>
            {!sidebarCollapsed && (
              <>
                <div className="manage-tree">
                  <TreeView tree={tree} reveal={comparison ? reveal : null} onSelectRun={comparison ? setHighlighted : undefined} />
                </div>
                <div className="manage-summary">
                  <SummaryPanel key={selectedKey} />
                </div>
              </>
            )}
          </aside>
          {comparison ? (
            <Comparison highlighted={highlighted === selectedKey ? highlighted : null} onClear={() => setHighlighted(null)} onPick={(key) => {
              setHighlighted(key);
              select(key);
              setSidebarCollapsed(false);
              setReveal({ key });
            }} />
          ) : <div className="manage-curves"><CurveGrid /></div>}
        </div>
      </section>
    </div>
  );
}
