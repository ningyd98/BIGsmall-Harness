import { CircleCheck, Crosshair, Hand, Minus, Plus, Shield, ShieldAlert } from "lucide-react";
import { useState, type FormEvent } from "react";
import { post, segment, type HitlRequest, type StepFeedback, type StudioEvent, type StudioState } from "./api";
import { useAction } from "./live";
import { Empty, eventLabels, Feedback, formatDate, formatNumber, Panel, parseObject, RecordDetails } from "./ui";

type HitlDecision = "approve" | "reject" | "modify" | "cancel_mission";

const safetyReasons: Record<string, string> = {
  EMERGENCY_STOP_ENGAGED: "急停已触发",
  ESTOPPED: "急停锁定中",
  WORKSPACE_BOUND_EXCEEDED: "目标超出工作空间边界",
  DELTA_STEP_EXCEEDS_LIMIT: "单步位移超过安全上限",
  TCP_VELOCITY_LIMIT_EXCEEDED: "末端速度超过安全上限",
  NON_FINITE_POSE: "位姿包含无效数值",
};

export function Safety({ state, refresh, events }: { state: StudioState | null; refresh: () => void; events: StudioEvent[] }) {
  const requests = state?.pending_hitl ?? [];
  const recentBlocks = events.filter((event) => /^(safety.*(block|reject)|jog_blocked)/.test(event.type)).slice(0, 6);
  return (
    <div className="workspace-grid equal">
      <div className="stack">
        <Panel title="人工审批" icon={Hand} aside={<span className="panel-meta">{requests.length} 条待处理</span>}>
          {requests.length ? <div className="list">{requests.map((request) => <HitlCard key={request.request_id} request={request} refresh={refresh} />)}</div> : <Empty icon={CircleCheck}>{state ? "当前没有等待审批的动作。" : "等待运行时返回审批队列。"}</Empty>}
        </Panel>
        <Panel title="近期安全拦截" icon={ShieldAlert} aside={<span className="panel-meta">累计 {formatNumber(state?.metrics.safety_blocks, 0)}</span>}>
          {recentBlocks.length ? (
            <ol className="list">
              {recentBlocks.map((event) => (
                <li className="list-row" key={`${event.session_id}:${event.sequence}`}>
                  <div className="row-between"><strong>{eventLabels[event.type] ?? "安全护栏拦截"}</strong><time className="panel-meta">{formatDate(event.timestamp_utc)}</time></div>
                  {typeof event.payload.code === "string" && <p className="muted-text">{safetyReasons[event.payload.code] ?? event.payload.code}</p>}
                  <RecordDetails title="拦截详情" value={event.payload} />
                </li>
              ))}
            </ol>
          ) : <Empty>当前连接尚未收到安全拦截事件。</Empty>}
        </Panel>
      </div>
      <JogPanel state={state} refresh={refresh} />
    </div>
  );
}

function HitlCard({ request, refresh }: { request: HitlRequest; refresh: () => void }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [operator, setOperator] = useState("");
  const action = useAction(refresh);

  function decide(decision: HitlDecision) {
    void action.run(decision, () => post(`/api/hitl/${segment(request.request_id)}/resolve`, {
      decision,
      ...(operator.trim() ? { operator_id: operator.trim() } : {}),
      ...(decision === "modify" ? { modified_action: parseObject(draft) } : {}),
    }), "已提交审批结果。");
  }

  return (
    <article className="list-row">
      <strong>{request.reason}</strong>
      <p className="id-line mono">任务 {request.mission_id}</p>
      <RecordDetails title="待执行动作 JSON" value={request.action} open />
      <label className="field">操作员标识（可选）<input value={operator} onChange={(event) => setOperator(event.target.value)} /></label>
      {editing ? (
        <form className="form-stack" onSubmit={(event) => { event.preventDefault(); decide("modify"); }}>
          <label className="field">修改后的动作 JSON<textarea className="mono" rows={7} value={draft} onChange={(event) => setDraft(event.target.value)} required /></label>
          <div className="button-row">
            <button className="button primary" disabled={!!action.pending}>提交修改</button>
            <button type="button" className="button subtle" disabled={!!action.pending} onClick={() => setEditing(false)}>返回</button>
          </div>
        </form>
      ) : (
        <div className="button-row">
          <button className="button primary compact" disabled={!!action.pending} onClick={() => decide("approve")}>批准</button>
          <button className="button subtle compact" disabled={!!action.pending} onClick={() => decide("reject")}>拒绝</button>
          <button className="button subtle compact" disabled={!!action.pending} onClick={() => { setDraft(JSON.stringify(request.action, null, 2)); setEditing(true); }}>修改</button>
          <button className="button warning compact" disabled={!!action.pending} onClick={() => decide("cancel_mission")}>取消任务</button>
        </div>
      )}
      <Feedback feedback={action.feedback} />
    </article>
  );
}

function JogPanel({ state, refresh }: { state: StudioState | null; refresh: () => void }) {
  const [step, setStep] = useState("5");
  const [result, setResult] = useState<StepFeedback | null>(null);
  const action = useAction(refresh);
  const magnitude = Number(step);
  const disabled = !state?.health.connected || state.health.estop_active || Boolean(action.pending);
  const reason = result?.error_code ? safetyReasons[result.error_code] ?? result.error_code : null;

  function jog(axis: number | null, sign: number, gripper: "open" | "close" | null) {
    const delta = [0, 0, 0];
    if (axis !== null) delta[axis] = sign * magnitude / 1000;
    setResult(null);
    void action.run("jog", async () => {
      setResult(await post<StepFeedback>("/api/jog", { delta_pose: delta, gripper }));
    });
  }

  function ignoreSubmit(event: FormEvent) {
    event.preventDefault();
  }

  return (
    <Panel title="手动点动" icon={Crosshair} aside={<span className="badge green"><Shield size={13} />SafetyShield</span>}>
      <form className="panel-body form-stack" onSubmit={ignoreSubmit}>
        <label className="field">单步位移（毫米）<input type="number" min="0.001" step="any" inputMode="decimal" value={step} onChange={(event) => setStep(event.target.value)} /></label>
        <div className="axis-controls">
          {["X", "Y", "Z"].map((axis, index) => (
            <div key={axis}>
              <button type="button" className="button subtle" aria-label={`${axis} 轴负向点动`} disabled={disabled || !(magnitude > 0 && Number.isFinite(magnitude))} onClick={() => jog(index, -1, null)}><Minus size={16} />{axis}−</button>
              <span className="mono">{axis}</span>
              <button type="button" className="button subtle" aria-label={`${axis} 轴正向点动`} disabled={disabled || !(magnitude > 0 && Number.isFinite(magnitude))} onClick={() => jog(index, 1, null)}><Plus size={16} />{axis}+</button>
            </div>
          ))}
        </div>
        <div className="button-row">
          <button type="button" className="button subtle" disabled={disabled} onClick={() => jog(null, 0, "open")}>打开夹爪</button>
          <button type="button" className="button subtle" disabled={disabled} onClick={() => jog(null, 0, "close")}>关闭夹爪</button>
        </div>
        {result && <Feedback feedback={{
          text: result.accepted ? result.message || "点动已执行。" : `点动已拦截 · ${reason || result.message || "护栏拒绝该动作。"}`,
          error: !result.accepted,
        }} />}
        {result?.details && Object.keys(result.details).length > 0 && <RecordDetails title="点动反馈详情" value={result.details} />}
        <Feedback feedback={action.feedback} />
        {!state?.health.connected && <p className="muted-text">驱动接通后可执行点动。</p>}
        {state?.health.estop_active && <p className="muted-text">急停已锁定动作入口。</p>}
      </form>
    </Panel>
  );
}
