import { toggleLanguage, useLanguage } from "../language";

export function LanguageToggle() {
  const zh = useLanguage(s => s.zh);
  return (
    <button type="button" className="theme-toggle language-toggle" onClick={toggleLanguage}
      lang={zh ? "en" : "zh-CN"} title={zh ? "Switch to English" : "切换为中文"}>
      {zh ? "English" : "中文"}
    </button>
  );
}
