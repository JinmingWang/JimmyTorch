import { LanguageToggle } from "../components/LanguageToggle";
import { useLanguage } from "../language";
import { useEffect, useMemo, useRef, useState } from "react";
import { useParams } from "wouter";
import type { ModuleNode } from "./model-parser";
import { ModelParseError, parseModelArchitecture } from "./model-parser";
import { ModelDiagram } from "./diagram";
import "./arch.css";

interface Params { dataset: string; model: string; run: string; }

export function ArchViewer() {
  const { tr } = useLanguage();
  const params = useParams<Params>();
  const dataset = decodeURIComponent(params.dataset ?? "");
  const model = decodeURIComponent(params.model ?? "");
  const run = decodeURIComponent(params.run ?? "");

  const [source, setSource] = useState<string | null>(null);
  const [error, setError] = useState<string | number | null>(null);
  const [root, setRoot] = useState<ModuleNode | null>(null);
  const [selected, setSelected] = useState<ModuleNode | null>(null);

  const diagramContainer = useRef<HTMLDivElement | null>(null);
  const diagramInstance = useRef<ModelDiagram | null>(null);

  useEffect(() => {
    document.title = `${tr("Architecture")} · ${dataset}/${model}/${run}`;
  }, [dataset, model, run, tr]);

  useEffect(() => {
    let cancelled = false;
    setError(null); setSource(null); setRoot(null);
    void (async () => {
      const url = `/api/runs/${encodeURIComponent(dataset)}/${encodeURIComponent(model)}/${encodeURIComponent(run)}/arch_txt`;
      const r = await fetch(url);
      if (!r.ok) {
        if (!cancelled) setError(r.status);
        return;
      }
      const txt = await r.text();
      if (cancelled) return;
      setSource(txt);
    })().catch(e => { if (!cancelled) setError(String(e)); });
    return () => { cancelled = true; };
  }, [dataset, model, run]);

  useEffect(() => {
    if (source === null) return;
    try {
      const parsed = parseModelArchitecture(source);
      setRoot(parsed);
      setSelected(parsed);
      setError(null);
    } catch (e) {
      if (e instanceof ModelParseError) setError(e.message);
      else setError(String(e));
    }
  }, [source]);

  useEffect(() => {
    if (!diagramContainer.current || !root) return;
    const inst = new ModelDiagram(diagramContainer.current, { onSelect: setSelected });
    diagramInstance.current = inst;
    inst.setModel(root);
    return () => {
      diagramContainer.current?.replaceChildren();
      diagramInstance.current = null;
    };
  }, [root]);

  useEffect(() => { diagramInstance.current?.refreshLabels(); }, [tr]);

  return (
    <div className="arch-viewer">
      <div className="arch-header">
        <div>
          <div className="arch-header-path">{dataset} / {model} / {run}</div>
          <div className="arch-header-sub">{tr("architecture · click a card to expand · deeper hierarchy appears to the right")}</div>
        </div>
        <LanguageToggle />
      </div>

      {error && <div className="arch-error">{typeof error === "number"
        ? `${tr("Could not load model_arch.txt")} (HTTP ${error}).`
        : `${tr("Model architecture error")} · ${error}`}</div>}

      {!error && (
        <div className="arch-workspace">
          <div className="arch-diagram-panel">
            <div className="arch-diagram-scroll">
              <div className="arch-diagram" ref={diagramContainer} />
            </div>
          </div>
          <aside className="arch-detail-panel">
            <h2>{tr("Selected module")}</h2>
            <ArchDetail node={selected} />
          </aside>
        </div>
      )}

      {!error && source === null && <div className="arch-empty">{tr("Loading…")}</div>}
    </div>
  );
}

function ArchDetail({ node }: { node: ModuleNode | null }) {
  const { tr } = useLanguage();
  const items = useMemo(() => {
    if (!node) return [] as { k: string; v: string }[];
    return [
      { k: tr("variable"), v: node.key ?? tr("(root)") },
      { k: tr("class"), v: node.name },
      { k: tr("path"), v: node.path.join(" ▸ ") || node.name },
      { k: tr("children"), v: String(node.children.length) },
      { k: tr("parameters"), v: node.parameters || "—" },
    ];
  }, [node, tr]);
  if (!node) return <div className="arch-empty">{tr("Nothing selected.")}</div>;
  return (
    <dl>
      {items.map(({ k, v }) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}
