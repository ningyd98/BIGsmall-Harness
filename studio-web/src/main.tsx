import {
  Activity, OctagonAlert, Boxes, CircuitBoard, Clock3, Gauge, HardDrive, History,
  LayoutDashboard, LayoutGrid, Radio, ShieldCheck, Terminal, type LucideIcon,
} from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import { post, type StudioState } from "./api";
import { useAction, useStudio } from "./live";
import { Middleware } from "./middleware";
import { Safety } from "./safety";
import { Sessions } from "./sessions";
import { Skills } from "./skills";
import { Generalized } from "./generalized";
import { V14 } from "./v14";
import { System } from "./system";
import { Tasks } from "./tasks";
import { clockLabels, ErrorNotice, Feedback, StageName } from "./ui";
import "./style.css";

type Workspace = "tasks" | "middleware" | "safety" | "skills" | "sessions" | "system" | "generalized" | "v14";

const workspaces: { id: Workspace; title: string; icon: LucideIcon }[] = [
  { id: "tasks", title: "任务控制台", icon: LayoutDashboard },
  { id: "middleware", title: "中间件透视镜", icon: Gauge },
  { id: "safety", title: "人工介入与安全", icon: ShieldCheck },
  { id: "skills", title: "技能与策略", icon: Boxes },
  { id: "sessions", title: "会话与回放", icon: History },
  { id: "system", title: "系统与知识包", icon: CircuitBoard },
  { id: "generalized", title: "泛化场景", icon: LayoutGrid },
  { id: "v14", title: "v1.4 全栈台", icon: Activity },
];

function currentWorkspace() {
  const id = window.location.hash.slice(1);
  return workspaces.find((workspace) => workspace.id === id)?.id ?? "tasks";
}

function App() {
  const { state, status, error, events, planEvents, cameraFeed, refresh } = useStudio();
  const [workspace, setWorkspace] = useState(currentWorkspace);
  const pendingCount = state?.pending_hitl.length ?? 0;
  const current = workspaces.find((item) => item.id === workspace) ?? workspaces[0];

  useEffect(() => {
    const change = () => setWorkspace(currentWorkspace());
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);

  return (
    <div className="app-shell">
      <Topbar state={state} status={status} refresh={refresh} />
      <aside className="sidebar">
        <nav aria-label="工作区导航">
          {workspaces.map(({ id, title, icon: Icon }) => (
            <a key={id} href={`#${id}`} aria-current={workspace === id ? "page" : undefined}>
              <Icon size={18} aria-hidden /><span>{title}</span>
              {id === "safety" && pendingCount > 0 && <span className="navigation-count" aria-label={`${pendingCount} 条待审批`}>{pendingCount}</span>}
            </a>
          ))}
        </nav>
        <div className="sidebar-footer">
          <Activity size={17} aria-hidden />
          <div><span>驱动链路</span><strong>{state ? (state.health.connected ? "已连接" : "未连接") : "等待状态"}</strong></div>
          <i className={state?.health.connected ? "on" : ""} />
        </div>
      </aside>
      <main className="main">
        <header className="workspace-title">
          <div>
            <h1>{current.title}</h1>
            {workspace === "tasks" && state?.app.description && <p>{state.app.description}</p>}
          </div>
          {pendingCount > 0 && workspace !== "safety" && <a className="button warning" href="#safety"><ShieldCheck size={17} />{pendingCount} 条待审批</a>}
        </header>
        <ErrorNotice error={error ? `运行时状态暂时不可用 · ${error}` : undefined} retry={refresh} />
        {workspace === "tasks" && <Tasks state={state} planEvents={planEvents} cameraFeed={cameraFeed} refresh={refresh} />}
        {workspace === "middleware" && <Middleware state={state} events={events} planEvents={planEvents} refresh={refresh} />}
        {workspace === "safety" && <Safety state={state} refresh={refresh} events={events} />}
        {workspace === "skills" && <Skills state={state} refresh={refresh} />}
        {workspace === "sessions" && <Sessions liveEvents={events} />}
        {workspace === "system" && <System state={state} />}
        {workspace === "generalized" && <Generalized stage={state?.stage} />}
        {workspace === "v14" && <V14 refresh={refresh} />}
      </main>
    </div>
  );
}

function Topbar({ state, status, refresh }: { state: StudioState | null; status: string; refresh: () => void }) {
  const emergency = useAction(refresh);
  const [resetting, setResetting] = useState(false);
  const [operator, setOperator] = useState("");
  const [estopAcknowledged, setEstopAcknowledged] = useState(false);
  const active = Boolean(state?.health.estop_active || estopAcknowledged);

  useEffect(() => {
    if (state?.health.estop_active) setEstopAcknowledged(false);
  }, [state?.health.estop_active]);

  function stop() {
    void emergency.run("stop", async () => {
      await post("/api/estop", { reason: "操作员通过 Web Studio 触发急停" });
      setEstopAcknowledged(true);
    }, "已触发急停。");
  }

  function reset(event: FormEvent) {
    event.preventDefault();
    if (!operator.trim()) return;
    void emergency.run("reset", async () => {
      await post("/api/estop/reset", { operator_id: operator.trim() });
      setEstopAcknowledged(false);
      setResetting(false);
      setOperator("");
    }, "已提交复位请求。");
  }

  return (
    <header className="topbar">
      <a href="#tasks" className="brand" aria-label="BIGsmall Studio · 任务控制台">
        <span className="brand-mark"><Terminal size={22} strokeWidth={2.4} aria-hidden /></span>
        <span><strong>BIGsmall<span> Studio</span></strong><small>具身智能控制台 v1.5</small></span>
      </a>
      <div className="header-state">
        <div className="header-field application"><span>当前应用</span><strong title={state?.app.name}>{state?.app.name ?? "等待运行时"}</strong></div>
        <div className="header-field"><span><HardDrive size={13} />驱动</span><strong title={state?.driver.driver_id} className="mono">{state?.driver.driver_id ?? "—"}</strong></div>
        <div className="header-field"><span><Clock3 size={13} />时钟域</span><strong title={state?.clock_domain}>{state?.clock_domain ? clockLabels[state.clock_domain] ?? state.clock_domain : "—"}</strong></div>
      </div>
      <div className="header-indicators">
        <span className="badge cyan"><StageName value={state?.stage} /></span>
        <span className={`live-state ${status === "实时连接" ? "connected" : ""}`}><Radio size={14} aria-hidden />{status}</span>
      </div>
      <div className="emergency">
        <button className={`estop ${active ? "active" : ""}`} type="button" onClick={stop} disabled={emergency.pending === "stop" || active}>
          <OctagonAlert size={21} strokeWidth={2.5} />{active ? "急停已锁定" : "急停"}<span>E-STOP</span>
        </button>
        {active && <button className="button compact subtle reset-button" type="button" disabled={!!emergency.pending} onClick={() => setResetting((value) => !value)} aria-expanded={resetting}>复位</button>}
        {(resetting || emergency.feedback) && (
          <div className="emergency-popover">
            {resetting && (
              <form className="form-stack" onSubmit={reset}>
                <label className="field">复位操作员标识<input value={operator} onChange={(event) => setOperator(event.target.value)} required /></label>
                <button className="button warning" disabled={!operator.trim() || !!emergency.pending}>解除急停锁定</button>
              </form>
            )}
            <Feedback feedback={emergency.feedback} dismiss={emergency.clearFeedback} />
          </div>
        )}
      </div>
    </header>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
