import { useLanguage } from "../language";
import { useUIStore } from "../state/uiStore";

export function ThemeToggle() {
  const { tr } = useLanguage();
  const theme = useUIStore((s) => s.theme);
  const setTheme = useUIStore((s) => s.setTheme);
  const next = theme === "light" ? "dark" : "light";
  const label = next === "dark" ? tr("Switch to dark theme") : tr("Switch to light theme");
  const switchTheme = async () => {
    await setTheme(next);
  };
  return (
    <button
      type="button"
      className="theme-toggle"
      onClick={() => { void switchTheme(); }}
      title={label}
      aria-label={label}
    >
      {theme === "light" ? "🌙" : "☀"}
      <span>{theme === "light" ? tr("Dark") : tr("Light")}</span>
    </button>
  );
}
