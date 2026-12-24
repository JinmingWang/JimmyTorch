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

export function MarkerPicker({ color, marker, runName, automatic, onMarkerChange, onChange }: Props) {
  const { tr, zh } = useLanguage();
  const [open, setOpen] = useState(false);
  const buttonRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const [draft, setDraft] = useState({ value: color, pending: false });
  const [position, setPosition] = useState({ left: 0, top: 0 });

  const editColor = (value: string) => setDraft({ value, pending: true });
  const close = useCallback(() => {
    setOpen(false);
    if (draft.pending && draft.value !== color) onChange(draft.value);
  }, [draft, color, onChange]);

  const positionPopover = useCallback(() => {
    const button = buttonRef.current;
    const popover = popoverRef.current;
    if (!button || !popover) return;

    const buttonRect = button.getBoundingClientRect();
    const popoverRect = popover.getBoundingClientRect();
    const viewportMargin = 8;
    const gap = 4;
    const left = buttonRect.right - popoverRect.width;
    let top = buttonRect.bottom + gap;

    if (top + popoverRect.height > window.innerHeight - viewportMargin) {
      top = buttonRect.top - popoverRect.height - gap;
    }

    setPosition({
      left: Math.max(viewportMargin, Math.min(left, window.innerWidth - popoverRect.width - viewportMargin)),
      top: Math.max(viewportMargin, Math.min(top, window.innerHeight - popoverRect.height - viewportMargin)),
    });
  }, []);

  useEffect(() => {
    if (!open) return;
    const onClickOutside = (e: PointerEvent) => {
      const target = e.target as Node;
      if (!buttonRef.current?.contains(target) && !popoverRef.current?.contains(target)) close();
    };
    const onEscape = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      setOpen(false);
      buttonRef.current?.focus({ preventScroll: true });
    };
    document.addEventListener("pointerdown", onClickOutside, true);
    document.addEventListener("keydown", onEscape, true);
    return () => {
      document.removeEventListener("pointerdown", onClickOutside, true);
      document.removeEventListener("keydown", onEscape, true);
    };
  }, [open, close]);

  useLayoutEffect(() => {
    if (!open) return;
    positionPopover();
    popoverRef.current?.focus({ preventScroll: true });
    window.addEventListener("resize", positionPopover);
    window.addEventListener("scroll", positionPopover, true);
    return () => {
      window.removeEventListener("resize", positionPopover);
      window.removeEventListener("scroll", positionPopover, true);
    };
  }, [open, positionPopover]);

  return (
    <>
      <button
        ref={buttonRef}
        type="button"
        className="color-circle-btn"
        onClick={() => {
          if (open) return close();
          setDraft({ value: color, pending: false });
          setOpen(true);
        }}
        aria-label={zh ? `设置 ${runName} 的颜色与标记，${tr(marker)}，${color}` : `Pick color and marker for ${runName}, ${marker}, ${color}`}
        aria-haspopup="dialog"
        aria-expanded={open}
      >
        <RunMarker color={open ? draft.value : color} marker={marker} size={14} />
        {tr("Marker")}
      </button>
      {open && createPortal(
        <div
          ref={popoverRef}
          className="color-picker-popover"
          role="dialog"
          aria-label={tr("Run marker")}
          tabIndex={-1}
          style={position}
        >
          <HexColorPicker color={draft.value} onChange={editColor} />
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
                  setDraft({ value: preset, pending: false });
                  onChange(preset);
                }}
              />
            ))}
          </div>
          <div className="color-picker-footer">
            <input
              type="text"
              aria-label={tr("Run color")}
              value={draft.value}
              onChange={(e) => editColor(e.target.value)}
              onKeyDown={(e) => {
                if (e.key !== "Enter") return;
                close();
                buttonRef.current?.focus({ preventScroll: true });
              }}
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
                  <RunMarker marker={shape} color={draft.value} size={16} />
                </button>
              ))}
            </div>
          </div>
        </div>,
        document.body,
      )}
    </>
  );
}
