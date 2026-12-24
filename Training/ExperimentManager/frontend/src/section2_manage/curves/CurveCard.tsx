import { useLanguage } from "../../language";
import { useRef } from "react";
import { useUIStore } from "../../state/uiStore";
import { SKIP_COUNTS } from "./downsample";
import { CurveToolbar } from "./CurveToolbar";
import { useCurveData } from "./useCurveData";
import { UPlotWrap, type CollapsedZooms } from "./UPlotWrap";

interface Props {
  tag: string;
  runKeys: string[];
  zooms: CollapsedZooms;
}

export function CurveCard({ tag, runKeys, zooms }: Props) {
  const { tr } = useLanguage();
  const savedSkip = useUIStore((s) => s.skipInitial[tag] ?? 0);
  const skipInitial = SKIP_COUNTS.includes(savedSkip) ? savedSkip : 0;
  const smoothing = useUIStore((s) => s.smoothing[tag] ?? 0);
  const xlim = useUIStore((s) => s.xlim[tag] ?? [null, null]);
  const ylim = useUIStore((s) => s.ylim[tag] ?? [null, null]);
  const logScale = useUIStore((s) => s.logScale[tag] ?? false);
  const rangeStartVal = useUIStore((s) => s.rangeStart[tag] ?? null);
  const rangeEndVal = useUIStore((s) => s.rangeEnd[tag] ?? null);
  const setRange = useUIStore((s) => s.setRange);
  const fullscreen = useUIStore(s => s.expandedTag === tag);
  const { sampled, displayed, error } = useCurveData(tag, runKeys, skipInitial, smoothing);
  const reset = useRef<(() => void) | null>(null);
  const maxPoints = Math.max(0, ...sampled.map((s) => s.points.length));
  const allSkipped = maxPoints > 0 && maxPoints <= skipInitial;
  const firstStep = Math.min(...displayed.map((s) => s.points[0]?.step ?? Infinity));
  const visibleMarker = (step: number | null) =>
    skipInitial > 0 && step != null && Number.isFinite(firstStep) ? Math.max(firstStep, step) : step;

  const hasLive = displayed.some((s) => s.isLive);

  return (
    <div className={["curve-card", fullscreen ? "expanded" : ""].filter(Boolean).join(" ")}>
      <CurveToolbar tag={tag} skipInitial={skipInitial} hasLive={hasLive} doReset={() => reset.current?.()} />
      {error && <div role="alert">{tr("History unavailable. Click Refresh to retry.")}</div>}
      {allSkipped ? <div className="curve-plot-wrap">
        <div className="curve-empty">{tr("No points left. Lower Skip below")} {maxPoints} {tr("to show the curve.")}</div>
      </div> : <UPlotWrap
        key={skipInitial}
        zooms={zooms}
        reset={reset}
        tag={tag}
        series={displayed}
        xlim={xlim}
        ylim={ylim}
        logScale={logScale}
        fullscreen={fullscreen}
        rangeStartVal={visibleMarker(rangeStartVal)}
        rangeEndVal={visibleMarker(rangeEndVal)}
        setRange={setRange}
      />}
    </div>
  );
}
