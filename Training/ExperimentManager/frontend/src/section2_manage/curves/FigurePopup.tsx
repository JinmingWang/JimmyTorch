import { useLanguage } from "../../language";
import { keyOf } from "../../state/uiStore";
import { figuresFor, useRevision } from "../../state/runData";
import { useEffect, useState } from "react";
import type { RunNode } from "../../api/rest";
import { figureBlobUrl } from "../../api/rest";
import { FigureMarker } from "../RunMarker";

interface Props {
  tag: string;
  node: RunNode;
  onClose: () => void;
}

export function FigurePopup({ tag, node, onClose }: Props) {
  const { tr } = useLanguage();
  const [step, setStep] = useState<number | null>(null);
  const [entries, setEntries] = useState<{ step: number }[]>([]);
  const revision = useRevision([keyOf(node)]);
  useEffect(() => {
    let cancelled = false;
    void figuresFor(node, tag).then(({entries}) => {
      if (cancelled) return;
      setEntries(entries);
      setStep(prev => prev != null && entries.some(e => e.step === prev) ? prev : entries.at(-1)?.step ?? null);
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [tag, revision]);
  return (
    <div className="fullscreen-overlay" onClick={onClose}>
      <div className="fullscreen-inner figure-popup" onClick={(e) => e.stopPropagation()}>
        <div className="figure-popup-header">
          <span>{tag} — <FigureMarker node={node} /> {node.dataset} / {node.model} / {node.run_name}</span>
          <button type="button" className="curve-btn" onClick={onClose}>{tr("Close")}</button>
        </div>
        <div className="figure-popup-body">
          {step !== null ? (
            <img
              src={figureBlobUrl(node.dataset, node.model, node.run_name, tag, step)}
              alt={`${tag} step ${step}`}
            />
          ) : (
            <div className="curve-empty">{tr("No figures.")}</div>
          )}
        </div>
        {entries.length > 1 && (
          <div className="figure-popup-footer">
            <input
              type="range"
              min={0}
              max={entries.length - 1}
              value={Math.max(0, entries.findIndex((e) => e.step === step))}
              onChange={(e) => setStep(entries[Number(e.target.value)].step)}
            />
            <span>step {step}</span>
          </div>
        )}
      </div>
    </div>
  );
}
