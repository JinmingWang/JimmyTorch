import { useLanguage } from "./language";
import { refreshQueue } from "./queue/state";
import { attempt, useSaveProblem } from "./state/saves";
import { useEffect } from "react";
import { Route, Switch } from "wouter";
import { useLiveStore } from "./state/liveStore";
import { useUIStore } from "./state/uiStore";
import { connectLiveWebSocket } from "./api/ws";
import { Dashboard } from "./dashboard/Dashboard";
import { ArchViewer } from "./arch/ArchViewer";

export function App() {
  const { tr, zh } = useLanguage();
  useEffect(() => { document.documentElement.lang = zh ? "zh-CN" : "en"; }, [zh]);
  const problem = useSaveProblem(s => s.problem);
  const loadGlobalSettings = useUIStore((s) => s.loadGlobalSettings);
  const applyTreeUpdate = useUIStore((s) => s.applyTreeUpdate);

  useEffect(() => {
    const setSnapshot = useLiveStore.getState().setSnapshot;
    const setWsState = useLiveStore.getState().setWsState;
    return connectLiveWebSocket({
      onMessage: (msg) => {
        if (msg.type === "live_snapshot") setSnapshot(msg.payload);
        else if (msg.type === "tree_updated") applyTreeUpdate(msg.payload);
        else if (msg.type === "queue_updated") void refreshQueue();
      },
      onStateChange: (s) => setWsState(s),
    });
  }, [applyTreeUpdate]);

  useEffect(() => {
    void attempt(loadGlobalSettings);
  }, [loadGlobalSettings]);

  return (
    <>
    {problem && <div className="save-problem" role="alert">{problem.message}
      <button onClick={() => void attempt(problem.retry)}>{tr("Retry")}</button>
      {!problem.persistent && <button onClick={() => useSaveProblem.setState({problem: null})}>{tr("Dismiss")}</button>}
    </div>}
    <Switch>
      <Route path="/arch/:dataset/:model/:run" component={ArchViewer} />
      <Route path="/compare"><Dashboard comparison /></Route>
      <Route path="/"><Dashboard /></Route>
      <Route><Dashboard /></Route>
    </Switch>
    </>
  );
}
