import { useLanguage, type Message } from "../../language";
import { useLayoutEffect, useMemo, useReducer, useRef, useState, type RefObject } from "react";
import { createPortal } from "react-dom";
import type { RunNode, TreeResponse } from "../../api/rest";
import {
  iterRuns,
  parseKey,
  keyOf,
  useUIStore,
} from "../../state/uiStore";
import { useLiveStore } from "../../state/liveStore";
import { selectRunStyles, type RunStyle } from "../../state/runMarkers";
import { RunMarker } from "../RunMarker";
import { useRunHighlight } from "../runHighlight";
import { compileRunFilter } from "./runFilter";

interface Props {
  tree: TreeResponse | null;
  reveal?: { key: string } | null;
  onSelectRun?: (key: string) => void;
  onOpenInfo: () => void;
  infoPointer: RefObject<HTMLSpanElement> | null;
}

type CheckState = "unchecked" | "partial" | "checked";

interface TreeViewState {
  query: string;
  collapsed: Set<string>;
  filteredCollapsed: Set<string>;
}

type TreeViewAction =
  | { type: "filter"; query: string }
  | { type: "toggle"; group: string }
  | { type: "reveal"; key: string };

const normalize = (query: string) => query.trim().toLowerCase();

// Each new search starts expanded, without losing the unfiltered tree layout.
export function treeViewReducer(state: TreeViewState, action: TreeViewAction): TreeViewState {
  const q = normalize(state.query);
  if (action.type === "filter") {
    return {
      ...state, query: action.query,
      filteredCollapsed: normalize(action.query) === q ? state.filteredCollapsed : new Set(),
    };
  }
  if (action.type === "toggle") {
    const field = q ? "filteredCollapsed" : "collapsed";
    const next = new Set(state[field]);
    if (!next.delete(action.group)) next.add(action.group);
    return { ...state, [field]: next };
  }

  // Picking a comparison point only clears the filter if it hides the target.
  const run = parseKey(action.key);
  const keepFilter = q && compileRunFilter(q).matches(run);
  const field = keepFilter ? "filteredCollapsed" : "collapsed";
  const next = new Set(state[field]);
  next.delete(`dataset:${run.dataset}`);
  next.delete(`model:${run.dataset}\u0000${run.model}`);
  return { ...state, query: keepFilter ? state.query : "", [field]: next };
}

interface RunTooltip {
  name: string;
  createdAt: number | null;
  x: number;
  y: number;
}

function runsByStartTime(runs: Record<string, RunNode>): [string, RunNode][] {
  return Object.entries(runs).sort(([nameA, runA], [nameB, runB]) => {
    if (runA.created_at == null && runB.created_at == null) {
      return nameA.localeCompare(nameB);
    }
    if (runA.created_at == null) return 1;
    if (runB.created_at == null) return -1;
    return runB.created_at - runA.created_at || nameA.localeCompare(nameB);
  });
}

function computeGroupState(memberKeys: string[], checked: Set<string>): CheckState {
  let on = 0;
  for (const k of memberKeys) if (checked.has(k)) on++;
  if (on === 0) return "unchecked";
  if (on === memberKeys.length) return "checked";
  return "partial";
}

export function TreeView({ tree, reveal, onSelectRun, onOpenInfo, infoPointer }: Props) {
  const { tr } = useLanguage();
  const selectedKey = useUIStore((s) => s.selectedKey);
  const checkedKeys = useUIStore((s) => s.checkedKeys);
  const styles = useUIStore(selectRunStyles);
  const select = useUIStore((s) => s.select);
  const setChecked = useUIStore((s) => s.setChecked);
  const toggleChecked = useUIStore((s) => s.toggleChecked);
  const liveRun = useLiveStore((s) => s.wsState === "open" && s.snapshot?.connected ? s.snapshot.run : null);
  const liveStatus = useLiveStore((s) => s.snapshot?.status);
  const [view, dispatch] = useReducer(treeViewReducer, {
    query: "", collapsed: new Set<string>(), filteredCollapsed: new Set<string>(),
  });
  const [runTooltip, setRunTooltip] = useState<RunTooltip | null>(null);
  const highlight = useRunHighlight();

  const root = useRef<HTMLDivElement>(null);
  // The pointer belongs to the neighboring pane, outside the scrolling list.
  // Measure only the selected row and avoid rendering the tree on each scroll.
  useLayoutEffect(() => {
    const tip = infoPointer?.current;
    const pane = tip?.parentElement;
    const list = root.current;
    const scroller = list?.closest(".manage-tree");
    const filter = list?.querySelector(".tree-filter");
    const row = list?.querySelector(".tree-run.selected");
    if (!tip || !pane || !list || !scroller || !filter || !row) return;
    const align = () => {
      const rect = row.getBoundingClientRect();
      const center = rect.top + rect.height / 2;
      const panel = pane.getBoundingClientRect();
      tip.hidden = !rect.height || center < filter.getBoundingClientRect().bottom ||
        center > scroller.getBoundingClientRect().bottom || center > panel.bottom - 14;
      if (!tip.hidden) tip.style.top = `${center - panel.top}px`;
    };
    align();
    const observer = new ResizeObserver(align);
    for (const el of [scroller, list, filter, row, pane]) observer.observe(el);
    scroller.addEventListener("scroll", align);
    return () => {
      observer.disconnect();
      scroller.removeEventListener("scroll", align);
      tip.hidden = true;
    };
  }, [infoPointer, selectedKey, tree, view]);

  useLayoutEffect(() => {
    if (!reveal) return;
    dispatch({ type: "reveal", key: reveal.key });
    const frame = requestAnimationFrame(() => {
      const panel = root.current?.closest(".manage-tree");
      const row = root.current?.querySelector(".tree-run.selected");
      if (panel && row) {
        const box = panel.getBoundingClientRect();
        const top = panel.querySelector(".tree-filter")?.getBoundingClientRect().bottom ?? box.top;
        const item = row.getBoundingClientRect();
        if (item.top < top) panel.scrollTop += item.top - top;
        else if (item.bottom > box.bottom) panel.scrollTop += item.bottom - box.bottom;
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [reveal]);

  const allRuns = useMemo(() => iterRuns(tree), [tree]);
  const q = normalize(view.query);
  const collapsedGroups = q ? view.filteredCollapsed : view.collapsed;
  const filter = useMemo(() => compileRunFilter(q), [q]);
  const matches = useMemo(() => q
    ? new Set(allRuns.filter(filter.matches).map(keyOf))
    : null, [allRuns, q, filter]);

  if (!tree || Object.keys(tree.datasets).length === 0) {
    return (
      <div className="tree-empty">
        {tr("No runs yet. Start a training and it will appear here.")}
      </div>
    );
  }

  return (
    <div className="tree-view" ref={root}>
      <TreeFilter query={view.query} count={matches?.size} total={allRuns.length} error={filter.error}
        onChange={query => {
          const panel = root.current?.closest(".manage-tree");
          if (panel && normalize(query) !== q) panel.scrollTop = 0;
          dispatch({ type: "filter", query });
        }} />
      {!filter.error && matches?.size === 0 && <div className="tree-empty">{tr("No matching runs.")}</div>}
      <ul className="tree-root">
        {Object.entries(tree.datasets).map(([dataset, models]) => {
          const dsRuns: string[] = [];
          for (const [m, runs] of Object.entries(models)) {
            for (const r of Object.keys(runs)) {
              dsRuns.push(keyOf({ dataset, model: m, run_name: r }));
            }
          }
          if (matches && !dsRuns.some(key => matches.has(key))) return null;
          const dsState = computeGroupState(dsRuns, checkedKeys);
          const datasetGroupKey = `dataset:${dataset}`;
          const datasetCollapsed = collapsedGroups.has(datasetGroupKey);
          return (
            <li key={dataset} className="tree-node tree-dataset">
              <NodeRow
                label={dataset}
                collapsed={datasetCollapsed}
                checkState={dsState}
                onCheck={() => setChecked(dsRuns, dsState !== "checked")}
                onToggle={() => dispatch({ type: "toggle", group: datasetGroupKey })}
              />
              {!datasetCollapsed && <ul>
                {Object.entries(models).map(([model, runs]) => {
                  const mRuns = Object.keys(runs).map((r) =>
                    keyOf({ dataset, model, run_name: r }),
                  );
                  if (matches && !mRuns.some(key => matches.has(key))) return null;
                  const mState = computeGroupState(mRuns, checkedKeys);
                  const modelGroupKey = `model:${dataset}\u0000${model}`;
                  const modelCollapsed = collapsedGroups.has(modelGroupKey);
                  return (
                    <li key={model} className="tree-node tree-model">
                      <NodeRow
                        label={model}
                        collapsed={modelCollapsed}
                        checkState={mState}
                        onCheck={() => setChecked(mRuns, mState !== "checked")}
                        onToggle={() => dispatch({ type: "toggle", group: modelGroupKey })}
                      />
                      {!modelCollapsed && <ul>
                        {runsByStartTime(runs).map(([runName, node]) => {
                          const key = keyOf({ dataset, model, run_name: runName });
                          if (matches && !matches.has(key)) return null;
                          const isSelected = selectedKey === key;
                          const isLive =
                            !!liveRun &&
                            liveRun.dataset === dataset &&
                            liveRun.model === model &&
                            liveRun.run_name === runName &&
                            liveStatus !== "done" &&
                            liveStatus !== "error";
                          return (
                            <li key={runName} {...highlight(key)}
                              className={`tree-node tree-run${isSelected ? " selected" : ""}${isLive ? " live" : ""}${node.starred ? " starred" : ""}`}>
                              <div className="tree-row tree-row-leaf">
                                <button
                                  type="button"
                                  className="tree-run-name"
                                  aria-current={isSelected}
                                  aria-controls="run-info"
                                  aria-expanded={isSelected && !!infoPointer}
                                  aria-label={[runName, node.starred && tr("Starred"), isLive && tr("Training")].filter(Boolean).join(", ")}
                                  onClick={e => {
                                    select(key);
                                    onSelectRun?.(key);
                                    setRunTooltip(null);
                                    // Native keyboard activation has no click count.
                                    if (!e.detail || (e.nativeEvent as PointerEvent).pointerType === "touch") onOpenInfo();
                                  }}
                                  onDoubleClick={onOpenInfo}
                                  onMouseMove={e => setRunTooltip({
                                    name: runName, createdAt: node.created_at, x: e.clientX, y: e.clientY,
                                  })}
                                  onMouseLeave={() => setRunTooltip(null)}
                                >
                                  <span className="tree-label">{runName}</span>
                                </button>
                                <PlotCheck label={runName} state={checkedKeys.has(key) ? "checked" : "unchecked"}
                                  style={styles.get(key)} onCheck={() => toggleChecked(key)} />
                              </div>
                            </li>
                          );
                        })}
                      </ul>}
                    </li>
                  );
                })}
              </ul>}
            </li>
          );
        })}
      </ul>
      {runTooltip && <RunStartTooltip tooltip={runTooltip} showHint={!infoPointer} />}
    </div>
  );
}

function TreeFilter({ query, count, total, error, onChange }: {
  query: string;
  count?: number;
  total: number;
  error: Message | null;
  onChange: (query: string) => void;
}) {
  const { tr, zh } = useLanguage();
  const [showTips, setShowTips] = useState(false);
  return (
    <div className="tree-filter" onKeyDown={e => {
      if (showTips && e.key === "Escape") {
        e.preventDefault();
        setShowTips(false);
      }
    }}>
      <input
        type="search"
        value={query}
        title={query || undefined}
        aria-label={tr("Filter runs...")}
        aria-invalid={!!error}
        aria-describedby={error ? "run-filter-status" : undefined}
        placeholder={tr("Filter runs...")}
        onChange={e => onChange(e.currentTarget.value)}
      />
      <button type="button" className="tree-filter-toggle"
        aria-expanded={showTips} aria-controls="run-filter-tips"
        onClick={() => setShowTips(open => !open)}>
        <span aria-hidden="true">?</span> {tr("Search tips")}
      </button>
      <span id="run-filter-status" role="status" className={error ? "tree-filter-error" : "tree-count"}>
        {error ? tr(error) : <>
          {count != null && `${count} / `}{total} {zh ? "次运行" : total === 1 ? "run" : "runs"}
        </>}
      </span>
      <div className="tree-filter-tips" id="run-filter-tips" hidden={!showTips}>
        <div><code>cnn &amp; v2</code> {tr("Both (AND)")}</div>
        <div><code>cnn | mlp</code> {tr("Either (OR)")}</div>
        <div><code>!debug</code> {tr("Exclude (NOT)")}</div>
        <div><code>"fold 1"</code> {tr("Literal text")}</div>
        <p>{tr("A space means AND. Use () to group terms. Case is ignored.")}</p>
        <code>mnist (cnn|mlp) !debug</code>
        <p>{tr("Use dataset:, model: or run: to search one field.")}</p>
        <code>model:cnn run:baseline</code>
      </div>
    </div>
  );
}

function RunStartTooltip({ tooltip, showHint }: { tooltip: RunTooltip; showHint: boolean }) {
  const { tr } = useLanguage();
  const date = tooltip.createdAt == null
    ? tr("Start date unavailable")
    : new Date(tooltip.createdAt * 1000).toLocaleDateString();
  const time = tooltip.createdAt == null
    ? tr("Start time unavailable")
    : new Date(tooltip.createdAt * 1000).toLocaleTimeString();
  const left = Math.min(tooltip.x + 14, window.innerWidth - 280);
  const top = Math.min(tooltip.y + 16, window.innerHeight - 88);

  return createPortal(
    <div className="tree-run-tooltip" style={{ left: Math.max(8, left), top: Math.max(8, top) }} role="tooltip">
      <strong>{tooltip.name}</strong>
      <div>{date} · {time}</div>
      {showHint && <div className="tree-tooltip-hint">{tr("Double-click to open Run Info")}</div>}
    </div>,
    document.body,
  );
}

function PlotCheck({ label, state, style, onCheck }: {
  label: string;
  state: CheckState;
  style?: RunStyle;
  onCheck: () => void;
}) {
  const checked = state === "checked";
  return (
    <label className="tree-check">
      <input type="checkbox" aria-label={label} checked={checked} onChange={onCheck}
        ref={el => { if (el) el.indeterminate = state === "partial"; }} />
      <span className="tree-check-box" aria-hidden="true" style={{ color: checked ? style?.color : undefined }}>
        {checked && style ? <RunMarker {...style} size={12} /> : state !== "unchecked" && (
          <svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round">
            <path d={checked ? "M2 6l2.7 2.8L10 3" : "M2.5 6H9.5"} />
          </svg>
        )}
      </span>
    </label>
  );
}

function NodeRow({
  label,
  collapsed,
  checkState,
  onCheck,
  onToggle,
}: {
  label: string;
  collapsed: boolean;
  checkState: CheckState;
  onCheck: () => void;
  onToggle: () => void;
}) {
  return (
    <div className="tree-row tree-row-group">
      <button type="button" className="tree-group-toggle" aria-expanded={!collapsed} onClick={onToggle}>
        <svg className="tree-caret" width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
          <path d="M4 2.5 7.5 6 4 9.5" stroke="currentColor" fill="none" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        <span className="tree-label tree-label-group" title={label}>{label}</span>
      </button>
      <PlotCheck label={label} state={checkState} onCheck={onCheck} />
    </div>
  );
}
