import { markerPaths, type RunStyle } from "../state/runMarkers";

export function RunMarker({ marker, color, size }: RunStyle & { size: number }) {
  return (
    <svg className="run-marker" width={size} height={size} viewBox="0 0 16 16" aria-hidden="true">
      <path d={markerPaths[marker]} fill={color} />
    </svg>
  );
}
