import { figuresFor, useRevision } from "../../state/runData";
import { useEffect, useState } from "react";
import type { RunNode } from "../../api/rest";
import { figureBlobUrl } from "../../api/rest";
import { effectiveColor, keyOf } from "../../state/uiStore";

interface Props {
  tag: string;
  node: RunNode;
  onFullscreen: () => void;
}

export function FigureCard({ tag, node, onFullscreen }: Props) {
  const [step, setStep] = useState<number | null>(null);
  const revision = useRevision([keyOf(node)]);
  useEffect(() => {
    let cancelled = false;
    void figuresFor(node, tag).then(({entries}) => {
      if (cancelled) return;
      setStep(entries.at(-1)?.step ?? null);
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [tag, revision]);
  return (
    <div className="figure-card" onClick={onFullscreen}>
      <div className="figure-card-header">
        <span className="figure-card-title">{tag}</span>
        <span className="figure-card-sub">
          <span className="figure-card-swatch" style={{ background: effectiveColor(node) }} />
          {node.model}/{node.run_name}
        </span>
      </div>
      {step !== null ? (
        <img
          src={figureBlobUrl(node.dataset, node.model, node.run_name, tag, step)}
          alt={`${tag} step ${step}`}
        />
      ) : (
        <div className="figure-card-empty">No figures.</div>
      )}
    </div>
  );
}
