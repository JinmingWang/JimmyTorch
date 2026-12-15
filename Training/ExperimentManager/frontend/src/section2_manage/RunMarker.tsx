import { markerPaths, selectRunStyles, type RunStyle } from "../state/runMarkers";
import { keyOf, useUIStore, type RunKey } from "../state/uiStore";

export function FigureMarker({ node }: { node: RunKey }) {
  const key = keyOf(node);
  const style = useUIStore(s => selectRunStyles(s).get(key));
  return style ? <RunMarker {...style} size={14} /> : null;
}

export function RunMarker({ marker, color, size }: RunStyle & { size: number }) {
  return (
    <svg className="run-marker" width={size} height={size} viewBox="0 0 16 16" aria-hidden="true">
      <path d={markerPaths[marker]} fill={color} />
    </svg>
  );
}
