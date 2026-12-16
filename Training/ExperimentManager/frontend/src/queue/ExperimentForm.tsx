import { useLanguage, type Message } from "../language";
import { useState, type FormEvent, type ReactNode } from "react";
import { display, parse } from "./fields";
import type { Entry, Field } from "./state";
import "./experiment.css";

const titles: Record<string, Message> = {
  optimizer_cfg: "Optimizer", model_cfg: "Model",
  train_set_cfg: "Training set", eval_set_cfg: "Validation set", test_set_cfg: "Test set",
};
type Config = { cls: string; args: Record<string, unknown> };

function Parameter({ field, prefix, initial }: { field: Field; prefix: string; initial: unknown }) {
  const { tr } = useLanguage();
  const { name, kind, choices, required, nullable } = field;
  const value = display(initial);
  const props = { name: prefix + name, required: required && !nullable, defaultValue: value, "aria-label": name };
  const label = <span title={name}>{name}{props.required && <b> *</b>}</span>;
  if (kind === "code") {
    return <div className="exp-code">{label}<span>{tr("Python only")}</span></div>;
  }
  if (kind === "bool" && !nullable && !required && !choices) {
    return <label className="exp-flag">{label}
      <input type="checkbox" name={props.name} defaultChecked={initial === true} aria-label={name} />
    </label>;
  }
  const options = choices ?? (kind === "bool" ? [true, false] : null);
  const numeric = kind === "int" || kind === "float";
  return <label className="queue-field">{label}
    {options ? <select {...props}>
      {(nullable || required) && <option value="">{nullable ? "None" : tr("Choose…")}</option>}
      {options.map(v => <option key={String(v)} value={String(v)}>{String(v)}</option>)}
    </select> : name === "comments" ? <textarea {...props} rows={2} /> :
      <input {...props} type={numeric ? "number" : "text"} step={kind === "int" ? 1 : "any"}
        title={value || name} placeholder={nullable ? "None" : kind === "json" || kind === "tuple" ? "JSON" : ""} />}
  </label>;
}

function read(fields: Field[], prefix: string, data: FormData) {
  const args: Record<string, unknown> = {};
  for (const field of fields) {
    if (field.kind === "code") {
      if (field.required) throw new Error(field.name + useLanguage.getState().tr(" requires a Python training function."));
      continue;
    }
    const value = data.get(prefix + field.name);
    args[field.name] = field.kind === "bool" && !field.nullable && !field.required && !field.choices
      ? value === "on" : parse(field, String(value ?? ""));
  }
  return args;
}

export function ExperimentForm({ entry, initial, template, submit, onError, children }: {
  entry: Entry; initial?: Record<string, unknown>; template?: boolean; submit: (args: Record<string, unknown>) => Promise<void>;
  onError: (reason: string) => void; children: ReactNode;
}) {
  const { tr } = useLanguage();
  const runFields = template ? entry.fields.map(f => ({ ...f, required: false })) : entry.fields;
  const { groups, constants } = entry.experiment!;
  const saved = (key: string) => initial?.[key] as Config | undefined;
  const [selected, setSelected] = useState(() => Object.fromEntries(
    Object.entries(groups).map(([key, group]) => [key, saved(key)?.cls ?? group.selected])));
  const names = Object.keys(titles);
  function fields(items: Field[], prefix: string, initial?: Record<string, unknown>) {
    return items.map(f => <Parameter key={f.name} field={f} prefix={prefix}
      initial={initial && Object.hasOwn(initial, f.name) ? initial[f.name] : f.default} />);
  }
  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    try {
      const data = new FormData(event.currentTarget);
      const args = read(runFields, "", data);
      args.constants = read(constants, "constants.", data);
      for (const key of names) {
        const cls = selected[key];
        args[key] = { cls, args: read(groups[key].choices[cls], key + ".", data) };
      }
      await submit(args);
    } catch (e) { onError(String(e)); }
  }
  return <form className="experiment-form" onSubmit={save}>
    <div className="exp-grid">
      <section aria-label={tr("Experiment")}>
        <h4 title={entry.module + "." + entry.function}>{entry.function}</h4>
        <div className="exp-parameters" tabIndex={0} aria-label={tr("Experiment parameters")}>
          {fields(runFields, "", initial)}
          <h5>{tr("Constants")}</h5>
          <div className="exp-constants">
            {fields(constants, "constants.", initial?.constants as Record<string, unknown>)}
          </div>
        </div>
      </section>
      {names.map(key => {
        const cls = selected[key];
        const choices = groups[key].choices;
        const keys = Object.keys(choices);
        return <section key={key} aria-label={tr(titles[key])}>
          <h4>{tr(titles[key])}</h4>
          <select required className="exp-class" value={cls} aria-label={tr(titles[key]) + tr(" class")}
            title={cls || tr("Select a class")} onChange={e => {
              setSelected({ ...selected, [key]: e.target.value }); onError("");
            }}>
            <option value="" disabled>{keys.length ? tr("Select class…") : tr("No classes found")}</option>
            {keys.map(path => {
              const name = path.split(".").pop()!;
              const duplicate = keys.some(k => k !== path && k.endsWith("." + name));
              return <option key={path} value={path}>{duplicate ? path : name}</option>;
            })}
          </select>
          {cls && <div key={cls} className="exp-parameters" tabIndex={0} aria-label={tr(titles[key]) + tr(" parameters")}>
            {fields(choices[cls], key + ".", saved(key)?.cls === cls ? saved(key)?.args : undefined)}
            {key === "test_set_cfg" && <p className="exp-note">{tr("Saved for testing. Training does not run this split.")}</p>}
          </div>}
        </section>;
      })}
    </div>
    {children}
  </form>;
}
