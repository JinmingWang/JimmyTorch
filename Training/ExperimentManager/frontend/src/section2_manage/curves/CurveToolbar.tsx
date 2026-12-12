import { useUIStore } from "../../state/uiStore";
import { GearPopover, SkipPopover } from "./GearPopover";

export function CurveToolbar({tag, skipInitial, hasLive, doReset}: {
  tag: string; skipInitial: number; hasLive: boolean; doReset: () => void;
}) {
  const fullscreen = useUIStore(s => s.expandedTag === tag);
  const setExpandedTag = useUIStore(s => s.setExpandedTag);
  return (
    <div className="curve-header">
      <span className="curve-title">{tag}</span>
      {hasLive && <span className="curve-live-pill">● Training</span>}
      <span className="curve-header-actions">
        <SkipPopover tag={tag} count={skipInitial} />
        <button type="button" className="curve-btn" onClick={doReset} title="Reset zoom to fit data" aria-label="Reset zoom to fit data">⛶</button>
        <GearPopover tag={tag} />
        <button
          type="button"
          className="curve-btn"
          onClick={() => setExpandedTag(fullscreen ? null : tag)}
          title={fullscreen ? "Collapse to grid" : "Expand across row"}
          aria-label={fullscreen ? "Collapse" : "Expand"}
        >
          {fullscreen ? "⤡" : "⤢"}
        </button>
      </span>
    </div>
  );
}
