import { useLanguage, type Message } from "../../language";
import { NotesSection } from "../NotesSection";
import { FigureComparison } from "./FigureComparison";
import { useEffect, useMemo, useState } from "react";
import { summaryFor, useRevision } from "../../state/runData";
import type { RunNode } from "../../api/rest";
import { findRun, keyOf, useUIStore } from "../../state/uiStore";
import { CurveCard } from "./CurveCard";
import { FigureCard } from "./FigureCard";
import { FigurePopup } from "./FigurePopup";

/** Groups scalar tags by prefix into named sections. */
function classifyTag(tag: string): "train" | "eval" | "lr" | "other" {
  const t = tag.toLowerCase();
  if (t === "lr" || t.startsWith("lr/") || t.endsWith("/lr")) return "lr";
  if (t.startsWith("train/") || t.startsWith("training/")) return "train";
  if (t.startsWith("eval/") || t.startsWith("val/") || t.startsWith("validation/")) return "eval";
  return "other";
}

const SECTIONS: Array<{ key: "train" | "eval" | "lr" | "other"; label: Message; id: string }> = [
  { key: "train", label: "Train losses", id: "curves-train" },
  { key: "eval", label: "Eval losses", id: "curves-eval" },
  { key: "lr", label: "Learning rate", id: "curves-lr" },
  { key: "other", label: "Other scalars", id: "curves-other" },
];

export function CurveGrid() {
  const { tr, zh } = useLanguage();
  const tree = useUIStore((s) => s.tree);
  const checkedKeys = useUIStore((s) => s.checkedKeys);
  const bumpRefresh = useUIStore((s) => s.bumpRefresh);
  const loadedTree = useUIStore((s) => s.loadedTree);
  const runKeys = useMemo(() => Array.from(checkedKeys), [checkedKeys]);
  const revision = useRevision(runKeys, true);
  const figureNodes = runKeys.map((k) => findRun(tree, k)).filter((n): n is RunNode => !!n);

  const [scalarTags, setScalarTags] = useState<string[]>([]);
  const [figureTags, setFigureTags] = useState<string[]>([]);
  const [comparison, setComparison] = useState<{ nodes: RunNode[]; tags: string[] } | null>(null);
  const [fullscreenFigure, setFullscreenFigure] = useState<{ tag: string; node: RunNode } | null>(null);

  useEffect(() => {
    if (!loadedTree) return;
    let cancelled = false;
    async function loadTags() {
      const currentTree = useUIStore.getState().tree;
      const nodes = runKeys.map((k) => findRun(currentTree, k)).filter(Boolean) as RunNode[];
      const results = await Promise.all(
        nodes.map((n) => summaryFor(keyOf(n)).catch(() => null)),
      );
      if (cancelled) return;
      const sTags = new Set<string>();
      const fTags = new Set<string>();
      for (const s of results) {
        if (!s) continue;
        s.scalar_tags.forEach((t) => sTags.add(t));
        s.figure_tags.forEach((t) => fTags.add(t));
      }
      setScalarTags(Array.from(sTags).sort());
      setFigureTags(Array.from(fTags).sort());
    }
    void loadTags();
    return () => { cancelled = true; };
  }, [revision, loadedTree]);

  const grouped = useMemo(() => {
    const map: Record<string, string[]> = { train: [], eval: [], lr: [], other: [] };
    for (const t of scalarTags) map[classifyTag(t)].push(t);
    return map;
  }, [scalarTags]);

  const sectionCollapsed = useUIStore((s) => s.sectionCollapsed);
  const toggleSection = useUIStore((s) => s.toggleSection);

  if (runKeys.length === 0) {
    return (
      <div className="curve-grid-empty">
        {tr("Check runs in the tree to display their curves and figures here.")}
      </div>
    );
  }

  return (
    <div className="curve-grid-wrap">
      <div className="curves-toolbar">
        <div className="curves-toolbar-summary">
          {zh ? `${runKeys.length} 次运行 · ${scalarTags.length} 个标量` :
            `${runKeys.length} run${runKeys.length === 1 ? "" : "s"} · ${scalarTags.length} scalar${scalarTags.length === 1 ? "" : "s"}`}
          {figureTags.length > 0 && (zh ? ` · ${figureTags.length} 个图像标签` :
            ` · ${figureTags.length} figure tag${figureTags.length === 1 ? "" : "s"}`)}
        </div>
        <button
          type="button"
          className="curve-btn"
          onClick={() => bumpRefresh()}
          title={tr("Refresh scalars and figures")}
          aria-label={tr("Refresh")}
        >
          {tr("↻ Refresh")}
        </button>
      </div>

      {SECTIONS.map((sec) => {
        const tags = grouped[sec.key];
        if (tags.length === 0) return null;
        const collapsed = !!sectionCollapsed[sec.id];
        return (
          <section key={sec.key} id={sec.id} className={`curve-section curve-section-${sec.key}${collapsed ? " collapsed" : ""}`}>
            <button
              type="button"
              className="curve-section-header curve-section-toggle"
              aria-expanded={!collapsed}
              onClick={() => toggleSection(sec.id)}
            >
              <span className="curve-section-caret">{collapsed ? "▸" : "▾"}</span>
              <span className="curve-section-label">{tr(sec.label)}</span>
              <span className="curve-section-count">{tags.length}</span>
            </button>
            {!collapsed && (
              <div className="curve-grid">
                {tags.map((tag) => (
                  <CurveCard key={tag} tag={tag} runKeys={runKeys} />
                ))}
              </div>
            )}
          </section>
        );
      })}

      {(() => {
        const collapsed = !!sectionCollapsed["figures"];
        return (
          <section
            id="figures"
            className={`curve-section curve-section-figures${figureTags.length === 0 ? " is-empty" : ""}${collapsed ? " collapsed" : ""}`}
          >
            <button
              type="button"
              className="curve-section-header curve-section-toggle"
              aria-expanded={!collapsed}
              onClick={() => toggleSection("figures")}
            >
              <span className="curve-section-caret">{collapsed ? "▸" : "▾"}</span>
              <span className="curve-section-label">{tr("Figures")}</span>
              {figureTags.length > 0 && <span className="curve-section-count">{figureTags.length}</span>}
            </button>
            {!collapsed && (
              figureTags.length === 0 ? (
                <div className="curve-grid-empty">
                  {tr("No figures logged for the selected runs.")}
                </div>
              ) : (
                <>
                  {figureNodes.length > 1 && <div className="figure-compare">
                    <button type="button" className="curve-btn"
                      onClick={() => setComparison({ nodes: figureNodes, tags: figureTags })}>
                      {tr("Compare figures")}
                    </button>
                  </div>}
                  <div className="figure-grid">
                    {figureTags.flatMap((tag) => figureNodes.map((node) => (
                      <FigureCard
                        key={`${tag}::${node.dataset}/${node.model}/${node.run_name}`}
                        tag={tag}
                        node={node}
                        onFullscreen={() => setFullscreenFigure({ tag, node })}
                      />
                    )))}
                  </div>
                </>
              )
            )}
          </section>
        );
      })()}

      {comparison && <FigureComparison {...comparison} close={() => setComparison(null)} />}
      <NotesSection />

      {fullscreenFigure && (
        <FigurePopup
          tag={fullscreenFigure.tag}
          node={fullscreenFigure.node}
          onClose={() => setFullscreenFigure(null)}
        />
      )}
    </div>
  );
}
