import { useLanguage } from "../../language";
import { figuresFor, useRevision } from "../../state/runData";
import { useEffect, useState } from "react";
import type { RunNode } from "../../api/rest";
import { figureBlobUrl } from "../../api/rest";
import { keyOf } from "../../state/uiStore";
import { FigureMarker } from "../RunMarker";
import { CollapseCardButton } from "./CardSection";

interface Props {
  tag: string;
  node: RunNode;
  onFullscreen: () => void;
}

export function FigureCard({ tag, node, onFullscreen }: Props) {
  const { tr } = useLanguage();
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
        <CollapseCardButton tag={tag} node={node} />
        <span className="figure-card-sub">
          <FigureMarker node={node} />
          {node.model}/{node.run_name}
        </span>
      </div>
      {step !== null ? (
        <img
          src={figureBlobUrl(node.dataset, node.model, node.run_name, tag, step)}
          alt={`${tag} step ${step}`}
        />
      ) : (
        <div className="figure-card-empty">{tr("No figures.")}</div>
      )}
    </div>
  );
}
