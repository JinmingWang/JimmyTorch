import { useLanguage } from "../language";
import { useEffect, useRef, useState } from "react";
import { useLiveStore } from "../state/liveStore";
import { refreshQueue, useQueue } from "../queue/state";
import { CurrentJobActions, LaunchError } from "../queue/RunActions";
import { QueuePanel } from "../queue/QueuePanel";
import { TrainingStrip } from "../section1_live/TrainingStrip";
import { TrainingStatus } from "../section1_live/TrainingStatus";
import { ProgressBars } from "../section1_live/ProgressBars";
import { MetricCards } from "../section1_live/MetricCards";
import { LearningRateControl } from "../section1_live/LearningRateControl";
import "./trainingPanels.css";

const EMPTY_PROGRESS = {
  overall: 0, total: 0, percent: 0, epoch: 0, epochs: 0,
  step: 0, steps_per_epoch: 0, elapsed: 0, rate: 0, remaining: null,
};

function CurrentTraining() {
  const { tr } = useLanguage();
  const { snapshot, history, wsState } = useLiveStore();
  return (
    <section className="section section-live" aria-label={tr("Current training")}>
      <div className="training-heading">
        <h2 className="section-heading">{tr("Current Training")}</h2>
        <CurrentJobActions />
      </div>
      <TrainingStatus
        status={snapshot?.status ?? "idle"}
        connected={snapshot?.connected ?? false}
        wsState={wsState}
      />
      <ProgressBars progress={snapshot?.progress ?? EMPTY_PROGRESS} />
      <MetricCards
        progress={snapshot?.progress ?? EMPTY_PROGRESS}
        system={snapshot?.system ?? {}}
        nodes={snapshot?.nodes}
        samples={history?.samples}
      >
        <LearningRateControl
          key={snapshot?.run?.id}
          runId={wsState === "open" && snapshot?.connected ? snapshot.run?.id : null}
          samples={history?.samples}
          learningRate={snapshot?.learning_rate ?? { applied: null, pending: null }}
        />
      </MetricCards>
    </section>
  );
}

export function TrainingPanels() {
  const { tr } = useLanguage();
  const wsState = useLiveStore(s => s.wsState);
  const { data, unavailable, error } = useQueue();
  const [showQueue, setShowQueue] = useState(false);
  const panel = useRef<HTMLDivElement>(null);
  const available = !unavailable && !!(data || error);
  const open = available && showQueue;
  const count = data?.jobs.filter(job => job.status === "pending").length ?? 0;
  const label = open ? tr("Current Training") : tr("Training Queue");
  const description = open ? label : label + (error ? tr(" · Unavailable") :
    ` · ${count} ${tr("waiting")}${data?.paused ? " · " + tr("Launches paused") : ""}`);

  useEffect(() => { void refreshQueue(); }, [wsState]);

  return <>
    <div className="training-panels" ref={panel}>
      <div className={"training-track" + (open ? " queue-open" : "")}>
        <div className="training-page" id="current-training" aria-hidden={open}
          ref={el => { if (el) el.inert = open; }}>
          <CurrentTraining />
        </div>
        {available && <>
          <button type="button" className="training-switch" aria-expanded={open}
            aria-controls="training-queue" title={description} aria-label={description}
            onClick={() => setShowQueue(!open)}>
            <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <path d="M12.5 4.5 7 10l5.5 5.5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <span className="training-switch-label">{label}</span>
            {!open && <span className="training-switch-count">{error ? "!" : count}</span>}
            {!open && data?.paused && <span className="training-switch-paused">{tr("Paused")}</span>}
          </button>
          <div className="training-page" id="training-queue" aria-hidden={!open}
            ref={el => { if (el) el.inert = !open; }}>
            <QueuePanel />
          </div>
        </>}
      </div>
    </div>
    <TrainingStrip panel={panel} onReturn={() => setShowQueue(false)} />
    <LaunchError />
  </>;
}
