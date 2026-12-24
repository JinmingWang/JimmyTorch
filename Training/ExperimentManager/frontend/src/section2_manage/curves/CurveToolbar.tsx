import { useLanguage } from "../../language";
import { useUIStore } from "../../state/uiStore";
import { CollapseCardButton } from "./CardSection";
import { GearPopover, SkipPopover } from "./GearPopover";

export function CurveToolbar({tag, skipInitial, hasLive, doReset}: {
  tag: string; skipInitial: number; hasLive: boolean; doReset: () => void;
}) {
  const { tr } = useLanguage();
  const fullscreen = useUIStore(s => s.expandedTag === tag);
  const setExpandedTag = useUIStore(s => s.setExpandedTag);
  return (
    <div className="curve-header">
      <span className="curve-title">{tag}</span>
      {hasLive && <span className="curve-live-pill">{tr("● Training")}</span>}
      <span className="curve-header-actions">
        <SkipPopover tag={tag} count={skipInitial} />
        <button type="button" className="curve-btn" onClick={doReset} title={tr("Reset zoom to fit data")} aria-label={tr("Reset zoom to fit data")}>⛶</button>
        <GearPopover tag={tag} />
        <button
          type="button"
          className="curve-btn"
          onClick={() => setExpandedTag(fullscreen ? null : tag)}
          title={fullscreen ? tr("Collapse to grid") : tr("Expand across row")}
          aria-label={fullscreen ? tr("Collapse") : tr("Expand")}
        >
          {fullscreen ? "⤡" : "⤢"}
        </button>
        <CollapseCardButton tag={tag} />
      </span>
    </div>
  );
}
