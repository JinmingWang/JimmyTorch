import { useLanguage, type Message } from "../language";
import { useState } from "react";
import { Sparkline } from "./Sparkline";
import type { Sample } from "../state/telemetry";
import type { LearningRateState } from "../api/types";
import { postLearningRate } from "../api/ws";
import { formatFloat } from "../utils/format";

interface Props {
  learningRate: LearningRateState;
  runId?: string | null;
  samples?: Sample[];
}

export function LearningRateControl({ learningRate, samples, runId }: Props) {
  const { tr } = useLanguage();
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Message | null>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!runId) return;
    setError(null);
    const lr = Number(text);
    if (!isFinite(lr) || lr <= 0) {
      setError("Enter a positive number.");
      return;
    }
    setBusy(true);
    try {
      await postLearningRate(lr, runId);
      setText("");
    } catch {
      setError("Request failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="metric-card lr-panel accent-coral">
      <div>
        <div className="metric-title">{tr("Learning Rate")}</div>
        <div className="metric-value">
          <span className="lr-values-value">{formatLR(learningRate.applied)}</span>
          <small>{tr("Applied")}</small>
        </div>
        <Sparkline samples={samples} metric="lr" format={formatLR} />
      </div>
      <form className="lr-form" onSubmit={submit}>
        <div className="metric-title">{tr("Pending")}</div>
        <div className="metric-value lr-values-value">{formatLR(learningRate.pending)}</div>
        <div className="lr-controls">
          <input
            type="text"
            aria-label={tr("New learning rate")}
            inputMode="decimal"
            placeholder={tr("e.g. 5e-5")}
            value={text}
            onChange={(e) => setText(e.target.value)}
            disabled={busy}
          />
          <button type="submit" disabled={!runId || busy || text === ""} title={runId ? undefined : tr("Requires a connected trainer with an execution ID")}>
            {tr("Apply")}
          </button>
        </div>
        {error && <div className="lr-error" role="alert">{tr(error)}</div>}
      </form>
    </div>
  );
}

function formatLR(v: number | null): string {
  if (v == null) return "—";
  const abs = Math.abs(v);
  if (abs !== 0 && (abs < 1e-3 || abs >= 1e4)) return v.toExponential(3);
  return formatFloat(v, 6);
}
