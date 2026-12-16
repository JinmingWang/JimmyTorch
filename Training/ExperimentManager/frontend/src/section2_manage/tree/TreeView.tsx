import { useLanguage } from "../../language";
import { attempt } from "../../state/saves";
import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { RunNode, TreeResponse } from "../../api/rest";
import { setColor, setStarred } from "../../api/rest";
import {
  iterRuns,
  parseKey,
  keyOf,
  useUIStore,
} from "../../state/uiStore";
import { useLiveStore } from "../../state/liveStore";
import { markers, selectRunStyles } from "../../state/runMarkers";
import { ColorCircle } from "./ColorCircle";
import { useRunHighlight } from "../runHighlight";

interface Props {
  tree: TreeResponse | null;
  reveal?: { key: string } | null;
  onSelectRun?: (key: string) => void;
}

type CheckState = "unchecked" | "partial" | "checked";

interface RunTooltip {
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

export function TreeView({ tree, reveal, onSelectRun }: Props) {
  const { tr, zh } = useLanguage();
  const selectedKey = useUIStore((s) => s.selectedKey);
  const checkedKeys = useUIStore((s) => s.checkedKeys);
  const styles = useUIStore(selectRunStyles);
  const overrides = useUIStore((s) => s.markerOverrides);
  const setRunMarker = useUIStore((s) => s.setRunMarker);
  const select = useUIStore((s) => s.select);
  const setChecked = useUIStore((s) => s.setChecked);
  const toggleChecked = useUIStore((s) => s.toggleChecked);
  const liveRun = useLiveStore((s) => s.wsState === "open" && s.snapshot?.connected ? s.snapshot.run : null);
  const liveStatus = useLiveStore((s) => s.snapshot?.status);
  const [query, setQuery] = useState("");
  const [collapsedGroups, setCollapsedGroups] = useState<Set<string>>(new Set());
  const [runTooltip, setRunTooltip] = useState<RunTooltip | null>(null);
  const highlight = useRunHighlight();

  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!reveal) return;
    const { dataset, model, run_name } = parseKey(reveal.key);
    setCollapsedGroups((groups) => {
      const next = new Set(groups);
      next.delete(`dataset:${dataset}`);
      next.delete(`model:${dataset}\u0000${model}`);
      return next;
    });
    setQuery((current) => [dataset, model, run_name].some(
      (name) => name.toLowerCase().includes(current.trim().toLowerCase()),
    ) ? current : "");
    const frame = requestAnimationFrame(() => {
      const panel = root.current?.closest(".manage-tree");
      const row = root.current?.querySelector(".tree-run.selected");
      if (panel && row) {
        const box = panel.getBoundingClientRect();
        const item = row.getBoundingClientRect();
        if (item.top < box.top) panel.scrollTop += item.top - box.top;
        if (item.bottom > box.bottom) panel.scrollTop += item.bottom - box.bottom;
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [reveal]);

  const allRuns = useMemo(() => iterRuns(tree), [tree]);

  if (!tree || Object.keys(tree.datasets).length === 0) {
    return (
      <div className="tree-empty">
        {tr("No runs yet. Start a training and it will appear here.")}
      </div>
    );
  }

  const q = query.trim().toLowerCase();
  const matches = (s: string) => !q || s.toLowerCase().includes(q);
  const toggleGroup = (groupKey: string) => {
    setCollapsedGroups((current) => {
      const next = new Set(current);
      if (next.has(groupKey)) next.delete(groupKey);
      else next.add(groupKey);
      return next;
    });
  };

  return (
    <div className="tree-view" ref={root}>
      <div className="tree-filter">
        <input
          type="text"
          value={query}
          placeholder={tr("Filter runs...")}
          onChange={(e) => setQuery(e.target.value)}
        />
        <span className="tree-count">{allRuns.length} {zh ? "次运行" : allRuns.length === 1 ? "run" : "runs"}</span>
      </div>
      <ul className="tree-root">
        {Object.entries(tree.datasets).map(([dataset, models]) => {
          const dsRuns: string[] = [];
          for (const [m, runs] of Object.entries(models)) {
            for (const r of Object.keys(runs)) {
              dsRuns.push(keyOf({ dataset, model: m, run_name: r }));
            }
          }
          const dsState = computeGroupState(dsRuns, checkedKeys);
          const showDs = !q || matches(dataset) || Object.entries(models).some(
            ([m, runs]) => matches(m) || Object.keys(runs).some(matches),
          );
          if (!showDs) return null;
          const datasetGroupKey = `dataset:${dataset}`;
          const datasetCollapsed = !q && collapsedGroups.has(datasetGroupKey);
          return (
            <li key={dataset} className="tree-node tree-dataset">
              <NodeRow
                label={dataset}
                depth={0}
                checkState={dsState}
                onCheck={() => setChecked(dsRuns, dsState !== "checked")}
                onToggle={() => toggleGroup(datasetGroupKey)}
              />
              {!datasetCollapsed && <ul>
                {Object.entries(models).map(([model, runs]) => {
                  const mRuns = Object.keys(runs).map((r) =>
                    keyOf({ dataset, model, run_name: r }),
                  );
                  const mState = computeGroupState(mRuns, checkedKeys);
                  const showM = !q || matches(dataset) || matches(model) || Object.keys(runs).some(matches);
                  if (!showM) return null;
                  const modelGroupKey = `model:${dataset}\u0000${model}`;
                  const modelCollapsed = !q && collapsedGroups.has(modelGroupKey);
                  return (
                    <li key={model} className="tree-node tree-model">
                      <NodeRow
                        label={model}
                        depth={1}
                        checkState={mState}
                        onCheck={() => setChecked(mRuns, mState !== "checked")}
                        onToggle={() => toggleGroup(modelGroupKey)}
                      />
                      {!modelCollapsed && <ul>
                        {runsByStartTime(runs).map(([runName, node]) => {
                          const key = keyOf({ dataset, model, run_name: runName });
                          if (q && !matches(dataset) && !matches(model) && !matches(runName)) return null;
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
                              className={`tree-node tree-run${isSelected ? " selected" : ""}${isLive ? " live" : ""}`}>
                              <div
                                className="tree-row tree-row-leaf"
                                style={{ paddingLeft: `${2 * 20}px` }}
                                onClick={() => { select(key); onSelectRun?.(key); }}
                                onMouseMove={(event) => {
                                  const target = event.target as Element;
                                  setRunTooltip(target.closest(".color-circle-wrap, .color-picker-popover")
                                    ? null : { createdAt: node.created_at, x: event.clientX, y: event.clientY });
                                }}
                                onMouseLeave={() => setRunTooltip(null)}
                              >
                                <input
                                  type="checkbox"
                                  checked={checkedKeys.has(key)}
                                  onChange={(e) => {
                                    e.stopPropagation();
                                    toggleChecked(key);
                                  }}
                                  onClick={(e) => e.stopPropagation()}
                                />
                                <span className="tree-label">
                                  {runName}
                                </span>
                                <button
                                  type="button"
                                  className={`tree-star-btn${node.starred ? " on" : ""}`}
                                  title={node.starred ? tr("Unstar") : tr("Star")}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void attempt(() => setStarred(dataset, model, runName, !node.starred));
                                  }}
                                >
                                  {node.starred ? "★" : "☆"}
                                </button>
                                <ColorCircle
                                  {...styles.get(key)!}
                                  runName={runName}
                                  automatic={!markers.includes(overrides[key])}
                                  onMarkerChange={(marker) => setRunMarker(key, marker)}
                                  onChange={(c) => {
                                    void attempt(() => setColor(dataset, model, runName, c));
                                  }}
                                />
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
      {runTooltip && <RunStartTooltip tooltip={runTooltip} />}
    </div>
  );
}

function RunStartTooltip({ tooltip }: { tooltip: RunTooltip }) {
  const { tr } = useLanguage();
  const date = tooltip.createdAt == null
    ? tr("Start date unavailable")
    : new Date(tooltip.createdAt * 1000).toLocaleDateString();
  const time = tooltip.createdAt == null
    ? tr("Start time unavailable")
    : new Date(tooltip.createdAt * 1000).toLocaleTimeString();
  const left = Math.min(tooltip.x + 14, window.innerWidth - 190);
  const top = Math.min(tooltip.y + 16, window.innerHeight - 64);

  return createPortal(
    <div className="tree-run-tooltip" style={{ left: Math.max(8, left), top: Math.max(8, top) }} role="tooltip">
      <div>{date}</div>
      <div>{time}</div>
    </div>,
    document.body,
  );
}

function NodeRow({
  label,
  depth,
  checkState,
  onCheck,
  onToggle,
}: {
  label: string;
  depth: number;
  checkState: CheckState;
  onCheck: () => void;
  onToggle: () => void;
}) {
  return (
    <div className="tree-row tree-row-group" style={{ paddingLeft: `${depth * 20}px` }} onClick={onToggle}>
      <input
        type="checkbox"
        checked={checkState === "checked"}
        ref={(el) => {
          if (el) el.indeterminate = checkState === "partial";
        }}
        onChange={onCheck}
        onClick={(event) => event.stopPropagation()}
      />
      <span className="tree-label tree-label-group">{label}</span>
    </div>
  );
}
