import { useEffect, useRef } from "react";
import { create } from "zustand";

// Transient focus is shared by the tree and all charts, independent of the
// checked runs and the run whose summary is open.
export const useHighlightedRun = create<{ key: string | null }>(() => ({ key: null }));

export function useRunHighlight() {
  const current = useRef<string | null>(null);
  function clear() {
    if (current.current != null && useHighlightedRun.getState().key === current.current) {
      useHighlightedRun.setState({ key: null });
    }
    current.current = null;
  }
  useEffect(() => clear, []);
  return (key: string) => {
    const highlight = () => {
      current.current = key;
      useHighlightedRun.setState({ key });
    };
    return {
      onMouseEnter: highlight,
      onMouseLeave: clear,
      onFocus: (event: React.FocusEvent) => {
        if (event.target.matches(":focus-visible")) highlight();
      },
      onBlur: clear,
    };
  };
}
