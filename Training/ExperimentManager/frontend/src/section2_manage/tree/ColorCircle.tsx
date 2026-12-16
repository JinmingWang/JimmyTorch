import { useLanguage } from "../../language";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { HexColorPicker } from "react-colorful";
import { RUN_COLORS } from "../../state/uiStore";
import { markers, type Marker, type RunStyle } from "../../state/runMarkers";
import { RunMarker } from "../RunMarker";

interface Props extends RunStyle {
  runName: string;
  automatic: boolean;
  onMarkerChange: (marker: Marker | null) => void;
  onChange: (c: string) => void;
}

export function ColorCircle({ color, marker, runName, automatic, onMarkerChange, onChange }: Props) {
  const { tr, zh } = useLanguage();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement | null>(null);
  const buttonRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const [draft, setDraft] = useState(color);
  const [position, setPosition] = useState({ left: 0, top: 0 });

  const positionPopover = useCallback(() => {
    const button = buttonRef.current;
    const popover = popoverRef.current;
    if (!button || !popover) return;

    const buttonRect = button.getBoundingClientRect();
    const popoverRect = popover.getBoundingClientRect();
    const viewportMargin = 8;
    const gap = 4;
    let left = buttonRect.right - popoverRect.width;
    let top = buttonRect.bottom + gap;

    if (top + popoverRect.height > window.innerHeight - viewportMargin) {
      top = buttonRect.top - popoverRect.height - gap;
    }

    setPosition({
      left: Math.min(
        Math.max(viewportMargin, left),
        window.innerWidth - popoverRect.width - viewportMargin,
      ),
      top: Math.min(
        Math.max(viewportMargin, top),
        window.innerHeight - popoverRect.height - viewportMargin,
      ),
    });
  }, []);

  useEffect(() => {
    if (!open) return;
    const onClickOutside = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        ref.current &&
        !ref.current.contains(target) &&
        !popoverRef.current?.contains(target)
      ) {
        setOpen(false);
        if (draft !== color) onChange(draft);
      }
    };
    window.addEventListener("mousedown", onClickOutside);
    return () => window.removeEventListener("mousedown", onClickOutside);
  }, [open, draft, color, onChange]);

  useEffect(() => setDraft(color), [color]);

  useLayoutEffect(() => {
    if (!open) return;
    positionPopover();
    window.addEventListener("resize", positionPopover);
    window.addEventListener("scroll", positionPopover, true);
    return () => {
      window.removeEventListener("resize", positionPopover);
      window.removeEventListener("scroll", positionPopover, true);
    };
  }, [open, positionPopover]);

  return (
    <div className="color-circle-wrap" ref={ref}>
      <button
        ref={buttonRef}
        type="button"
        className="color-circle-btn"
        onClick={(e) => {
          e.stopPropagation();
          if (open && draft !== color) onChange(draft);
          setOpen((v) => !v);
        }}
        aria-label={zh ? `设置 ${runName} 的颜色与标记，${tr(marker)}，${color}` : `Pick color and marker for ${runName}, ${marker}, ${color}`}
        aria-expanded={open}
      >
        <RunMarker color={color} marker={marker} size={16} />
      </button>
      {open && createPortal(
        <div
          ref={popoverRef}
          className="color-picker-popover"
          style={position}
          onClick={(e) => e.stopPropagation()}
          onMouseDown={(e) => e.stopPropagation()}
        >
          <HexColorPicker color={draft} onChange={setDraft} />
          <div className="color-picker-presets" aria-label={tr("Preset colors")}>
            {RUN_COLORS.map((preset) => (
              <button
                key={preset}
                type="button"
                className="color-picker-preset"
                style={{ background: preset }}
                title={zh ? `使用 ${preset}` : `Use ${preset}`}
                aria-label={zh ? `使用 ${preset}` : `Use ${preset}`}
                onClick={() => {
                  setDraft(preset);
                  onChange(preset);
                }}
              />
            ))}
          </div>
          <div className="color-picker-footer">
            <input
              type="text"
              aria-label={tr("Run color")}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
            />
          </div>
          <div className="marker-picker" role="group" aria-label={tr("Run marker")}>
            <div className="marker-picker-header">
              {tr("Marker")}
              <button type="button" aria-pressed={automatic} onClick={() => onMarkerChange(null)}
                title={tr("Choose a marker automatically to distinguish similar colors")}>{tr("Auto")}</button>
            </div>
            <div className="marker-picker-options">
              {markers.map(shape => (
                <button key={shape} type="button" title={tr(shape)} aria-label={tr(shape)}
                  aria-pressed={!automatic && shape === marker} onClick={() => onMarkerChange(shape)}>
                  <RunMarker marker={shape} color={draft} size={16} />
                </button>
              ))}
            </div>
          </div>
        </div>,
        document.body,
      )}
    </div>
  );
}
