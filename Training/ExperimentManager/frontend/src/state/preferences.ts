import type { StateCreator } from "zustand";
import type { UIState } from "./uiStore";
import type { Marker } from "./runMarkers";
import { readSettings, saveGlobalSettings } from "./saves";

export interface ExperimentNote { id: string; title: string; content: string; }

export interface Preferences {
  checkedKeys: Set<string>;
  markerOverrides: Record<string, Marker>;
  setRunMarker: (key: string, marker: Marker | null) => void;

  theme: "light" | "dark";

  // Curve card UI persisted globally, keyed by tag.
  smoothing: Record<string, number>;
  skipInitial: Record<string, number>;
  xlim: Record<string, [number | null, number | null]>;
  ylim: Record<string, [number | null, number | null]>;
  logScale: Record<string, boolean>;
  rangeStart: Record<string, number | null>;
  rangeEnd: Record<string, number | null>;
  notes: ExperimentNote[];

  // Section collapse state, keyed by section id (e.g. 'curves-train'). Persisted.
  sectionCollapsed: Record<string, boolean>;
  collapsedCards: Set<string>;
  setCardsCollapsed: (keys: string[], collapsed: boolean) => void;

  loadGlobalSettings: () => Promise<void>;
  patchGlobalSettings: (patch: Record<string, unknown>) => Promise<void>;

  toggleChecked: (key: string) => void;
  setChecked: (keys: string[], value: boolean) => void;

  setTheme: (t: "light" | "dark") => Promise<void>;

  setSkipInitial: (tag: string, count: number) => void;
  setSmoothing: (tag: string, v: number) => void;
  setXlim: (tag: string, min: number | null, max: number | null) => void;
  setYlim: (tag: string, min: number | null, max: number | null) => void;
  setLogScale: (tag: string, v: boolean) => void;
  setRange: (tag: string, start: number | null, end: number | null) => void;
  setNotes: (notes: ExperimentNote[]) => void;
  resetCurveSettings: (tag: string) => void;
  toggleSection: (id: string) => void;
}

const SETTINGS_KEY_CHECKED = "tree.checked";
const SETTINGS_KEY_MARKERS = "tree.markers";
const SETTINGS_KEY_THEME = "theme";
const SETTINGS_KEY_SKIP_INITIAL = "curves.skipInitial";
const SETTINGS_KEY_SMOOTHING = "curves.smoothing";
const SETTINGS_KEY_XLIM = "curves.xlim";
const SETTINGS_KEY_YLIM = "curves.ylim";
const SETTINGS_KEY_LOGSCALE = "curves.logscale";
const SETTINGS_KEY_RANGE_START = "curves.rangeStart";
const SETTINGS_KEY_RANGE_END = "curves.rangeEnd";
const SETTINGS_KEY_SECTION_COLLAPSED = "curves.sectionCollapsed";
const SETTINGS_KEY_COLLAPSED_CARDS = "curves.collapsedCards";
const SETTINGS_KEY_NOTES = "notes.cards";
const SETTINGS_KEY_NOTES_CONTENT = "notes.content";

function applyThemeToDocument(t: "light" | "dark") {
  document.documentElement.setAttribute("data-theme", t);
}

export const preferences: StateCreator<UIState, [], [], Preferences> = (set, get) => ({
  checkedKeys: new Set(),
  markerOverrides: {},
  theme: "light",
  smoothing: {},
  skipInitial: {},
  xlim: {},
  ylim: {},
  logScale: {},
  rangeStart: {},
  rangeEnd: {},
  notes: [],
  sectionCollapsed: {},
  collapsedCards: new Set(),

  async loadGlobalSettings() {
    const s = await readSettings();
    const collapsedCards = s[SETTINGS_KEY_COLLAPSED_CARDS];
    const checked = new Set<string>(
      Array.isArray(s[SETTINGS_KEY_CHECKED]) ? (s[SETTINGS_KEY_CHECKED] as string[]) : [],
    );
    const theme = s[SETTINGS_KEY_THEME] === "dark" ? "dark" : "light";
    applyThemeToDocument(theme);
    set({
      checkedKeys: checked,
      markerOverrides: (s[SETTINGS_KEY_MARKERS] as Record<string, Marker>) ?? {},
      theme,
      skipInitial: (s[SETTINGS_KEY_SKIP_INITIAL] as Record<string, number>) ?? {},
      smoothing: (s[SETTINGS_KEY_SMOOTHING] as Record<string, number>) ?? {},
      xlim: (s[SETTINGS_KEY_XLIM] as Record<string, [number | null, number | null]>) ?? {},
      ylim: (s[SETTINGS_KEY_YLIM] as Record<string, [number | null, number | null]>) ?? {},
      logScale: (s[SETTINGS_KEY_LOGSCALE] as Record<string, boolean>) ?? {},
      rangeStart: (s[SETTINGS_KEY_RANGE_START] as Record<string, number | null>) ?? {},
      rangeEnd: (s[SETTINGS_KEY_RANGE_END] as Record<string, number | null>) ?? {},
      notes: Array.isArray(s[SETTINGS_KEY_NOTES])
        ? (s[SETTINGS_KEY_NOTES] as ExperimentNote[])
        : typeof s[SETTINGS_KEY_NOTES_CONTENT] === "string" && s[SETTINGS_KEY_NOTES_CONTENT].trim()
          ? [{ id: "legacy-notes", title: "Notes", content: s[SETTINGS_KEY_NOTES_CONTENT] }]
          : [],
      sectionCollapsed: (s[SETTINGS_KEY_SECTION_COLLAPSED] as Record<string, boolean>) ?? {},
      collapsedCards: new Set(Array.isArray(collapsedCards)
        ? collapsedCards.filter((key): key is string => typeof key === "string") : []),
    });
  },

  async patchGlobalSettings(patch) {
    await saveGlobalSettings(patch);
  },

  setRunMarker(key, marker) {
    const next = { ...get().markerOverrides };
    if (marker) next[key] = marker;
    else delete next[key];
    set({ markerOverrides: next });
    void saveGlobalSettings({ [SETTINGS_KEY_MARKERS]: next });
  },

  toggleChecked(key) {
    const s = new Set(get().checkedKeys);
    if (s.has(key)) s.delete(key);
    else s.add(key);
    set({ checkedKeys: s });
    void saveGlobalSettings({ [SETTINGS_KEY_CHECKED]: Array.from(s) });
  },

  setChecked(keys, value) {
    const s = new Set(get().checkedKeys);
    for (const k of keys) {
      if (value) s.add(k);
      else s.delete(k);
    }
    set({ checkedKeys: s });
    void saveGlobalSettings({ [SETTINGS_KEY_CHECKED]: Array.from(s) });
  },

  async setTheme(t) {
    applyThemeToDocument(t);
    set({ theme: t });
    await saveGlobalSettings({ [SETTINGS_KEY_THEME]: t });
  },

  setSkipInitial(tag, count) {
    const next = { ...get().skipInitial, [tag]: count };
    set({ skipInitial: next });
    void saveGlobalSettings({ [SETTINGS_KEY_SKIP_INITIAL]: next });
  },

  setSmoothing(tag, v) {
    const next = { ...get().smoothing, [tag]: v };
    set({ smoothing: next });
    void saveGlobalSettings({ [SETTINGS_KEY_SMOOTHING]: next });
  },

  setXlim(tag, min, max) {
    const next = { ...get().xlim, [tag]: [min, max] as [number | null, number | null] };
    set({ xlim: next });
    void saveGlobalSettings({ [SETTINGS_KEY_XLIM]: next });
  },

  setYlim(tag, min, max) {
    const next = { ...get().ylim, [tag]: [min, max] as [number | null, number | null] };
    set({ ylim: next });
    void saveGlobalSettings({ [SETTINGS_KEY_YLIM]: next });
  },

  setLogScale(tag, v) {
    const next = { ...get().logScale, [tag]: v };
    set({ logScale: next });
    void saveGlobalSettings({ [SETTINGS_KEY_LOGSCALE]: next });
  },

  setRange(tag, start, end) {
    const nextStart = { ...get().rangeStart, [tag]: start };
    const nextEnd = { ...get().rangeEnd, [tag]: end };
    set({ rangeStart: nextStart, rangeEnd: nextEnd });
    void saveGlobalSettings({
      [SETTINGS_KEY_RANGE_START]: nextStart,
      [SETTINGS_KEY_RANGE_END]: nextEnd,
    });
  },

  setNotes(notes) {
    set({ notes });
    void saveGlobalSettings({ [SETTINGS_KEY_NOTES]: notes });
  },

  resetCurveSettings(tag) {
    const nextSkip = { ...get().skipInitial }; delete nextSkip[tag];
    const nextSm = { ...get().smoothing }; delete nextSm[tag];
    const nextX = { ...get().xlim }; delete nextX[tag];
    const nextY = { ...get().ylim }; delete nextY[tag];
    const nextLog = { ...get().logScale }; delete nextLog[tag];
    const nextRS = { ...get().rangeStart }; delete nextRS[tag];
    const nextRE = { ...get().rangeEnd }; delete nextRE[tag];
    set({ skipInitial: nextSkip, smoothing: nextSm, xlim: nextX, ylim: nextY, logScale: nextLog, rangeStart: nextRS, rangeEnd: nextRE });
    void saveGlobalSettings({
      [SETTINGS_KEY_SKIP_INITIAL]: nextSkip,
      [SETTINGS_KEY_SMOOTHING]: nextSm,
      [SETTINGS_KEY_XLIM]: nextX,
      [SETTINGS_KEY_YLIM]: nextY,
      [SETTINGS_KEY_LOGSCALE]: nextLog,
      [SETTINGS_KEY_RANGE_START]: nextRS,
      [SETTINGS_KEY_RANGE_END]: nextRE,
    });
  },

  toggleSection(id) {
    const cur = get().sectionCollapsed;
    const next = { ...cur, [id]: !cur[id] };
    set({ sectionCollapsed: next });
    void saveGlobalSettings({ [SETTINGS_KEY_SECTION_COLLAPSED]: next });
  },

  setCardsCollapsed(keys, collapsed) {
    const next = new Set(get().collapsedCards);
    for (const key of keys) {
      if (collapsed) next.add(key);
      else next.delete(key);
    }
    set({ collapsedCards: next });
    void saveGlobalSettings({ [SETTINGS_KEY_COLLAPSED_CARDS]: Array.from(next) });
  },
});
