import { Activity, Clock3, Gauge, GitBranch, ShieldAlert, Signal, Timer, Workflow } from "lucide-react";
import { useEffect } from "react";
import { simulatorEnabled, type G3Sample, type SimulatorFaultState, type StudioEvent, type StudioState } from "./api";
import { FaultHistory, FaultLab, RecoveryHistory } from "./fault-lab";
import { useResource } from "./live";
import { Empty, formatNumber, gateReason, Panel, skillName, StatusBadge } from "./ui";

type Point = { x: number; y: number };

export function Middleware({ state, events, planEvents, refresh }: {
  state: StudioState | null;
  events: StudioEvent[];
  planEvents: StudioEvent[];
  refresh: () => void;
}) {
  const metrics = state?.metrics;
  const simulation = simulatorEnabled(state);
  const faults = useResource<SimulatorFaultState>(simulation ? "/api/sim/faults" : null);
  const reloadFaults = faults.reload;
  const latestFault = events.find(({ type }) => type === "fault_injected")?.sequence;
  const reset = planEvents.find(({ type }) => type === "scene_reset")?.sequence ?? 0;
  const recoveries = planEvents.filter(({ type, sequence }) => type === "g4_recovery" && sequence > reset);
  const network = metrics?.network_lost;
  const networkLabel = typeof network === "boolean" ? (network ? "检测到丢包" : "无丢包") : formatNumber(network);
  const g4 = metrics?.g4;
  const scheduler = metrics?.scheduler;
  useEffect(() => {
    if (simulation && (latestFault !== undefined || reset > 0)) reloadFaults();
  }, [latestFault, reset, simulation, reloadFaults]);

  return (
    <div className="stack">
      <div className="metrics-grid">
        <Metric label="世界时钟" value={formatNumber(metrics?.world_time_s, 3)} unit="s" icon={Clock3} />
        <Metric label="已采样往返延迟" value={formatNumber(metrics?.network_rtt_ms)} unit="ms" icon={Timer} />
        <Metric label="网络丢包" value={networkLabel} unit={typeof network === "number" ? "次" : undefined} icon={Signal} />
        <Metric label="安全拦截" value={formatNumber(metrics?.safety_blocks)} icon={ShieldAlert} />
      </div>
      <div className="workspace-grid equal fault-workspace">
        <FaultLab key={reset} enabled={simulation} ready={Boolean(state?.health.connected)} faults={faults} refresh={refresh} />
        <div className="stack">
          <Panel title="G3 · 一致性误差" icon={Activity} aside={<span className="panel-meta">累计拦截 {formatNumber(metrics?.g3_rejections)}</span>}>
            <G3Chart samples={metrics?.g3_samples ?? []} />
          </Panel>
          <Panel title="注入与恢复记录" icon={GitBranch}>
            <div className="panel-body lab-activity-grid">
              {simulation && <div className="form-stack"><h3 className="section-label">最近注入</h3><FaultHistory history={faults.data?.history ?? []} /></div>}
              <div className="form-stack"><h3 className="section-label">G4 · 恢复事件</h3><RecoveryHistory events={recoveries} /></div>
            </div>
          </Panel>
        </div>
      </div>
      <div className="workspace-grid equal">
        <Panel title="G4 · 动作提交账本" icon={GitBranch}>
          {g4 ? (
            <div className="panel-body form-stack">
              <div className="mini-metrics">
                <Metric label="已提交步骤" value={formatNumber(g4.committed_steps.length, 0)} icon={Workflow} />
                <Metric label="重复提交" value={formatNumber(g4.completed_resubmissions, 0)} />
                <Metric label="局部恢复" value={formatNumber(g4.local_recoveries, 0)} />
              </div>
              {g4.committed_steps.length ? <ol className="ledger-list">{g4.committed_steps.map((step) => <li className="mono" key={step}>{step}</li>)}</ol> : <p className="muted-text">当前账本暂无已提交步骤。</p>}
              <h3 className="section-label">DAG 步骤与依赖</h3>
              {g4.steps?.length ? (
                <ul className="inset-list">
                  {g4.steps.map((step) => (
                    <li key={step.step_id}>
                      <div className="row-between"><strong>{step.skill_name ? skillName(step.skill_name) : step.step_id}</strong><StatusBadge status={step.status} /></div>
                      <p className="muted-text mono">{step.skill_name && `${step.step_id} · `}{step.depends_on?.length ? `依赖 ${step.depends_on.join("、")}` : "无上游依赖"}</p>
                    </li>
                  ))}
                </ul>
              ) : <p className="muted-text">暂无任务步骤数据。</p>}
            </div>
          ) : <Empty>等待运行时发布 G4 账本。</Empty>}
        </Panel>
        <Panel title="云边调度与预算" icon={Gauge}>
          {scheduler ? (
            <div className="panel-body form-stack">
              <Budget label="云端调用" value={scheduler.cloud_calls} max={scheduler.max_cloud_calls} />
              <Metric label="端侧调用" value={formatNumber(scheduler.edge_calls, 0)} />
              <Budget label="Token 用量" value={scheduler.tokens} max={scheduler.max_tokens} />
            </div>
          ) : <Empty>等待运行时发布调度指标。</Empty>}
        </Panel>
      </div>
    </div>
  );
}

function Metric({ label, value, unit, icon: Icon }: {
  label: string;
  value: string;
  unit?: string;
  icon?: typeof Activity;
}) {
  return (
    <div className="metric">
      <div>{Icon && <Icon size={15} aria-hidden />}{label}</div>
      <strong>{value}<small>{unit}</small></strong>
    </div>
  );
}

function Budget({ label, value, max }: { label: string; value: number; max?: number | null }) {
  return (
    <div className="budget">
      <div className="row-between"><span>{label}</span><strong className="mono">{formatNumber(value, 0)}{max == null ? " · 无预算上限" : ` / ${formatNumber(max, 0)}`}</strong></div>
      {max != null && (
        <progress aria-label={label} className={value >= max ? "exhausted" : ""} value={max === 0 ? 1 : value} max={Math.max(max, 1)} />
      )}
    </div>
  );
}

function G3Chart({ samples }: { samples: G3Sample[] }) {
  const latest = samples.at(-1);
  const rejection = latest?.accepted === false && <p className="feedback error">最新动作已拦截{latest.reasons.length ? ` · ${latest.reasons.map(gateReason).join("、")}` : ""}</p>;
  const ordered = [...samples]
    .filter((sample): sample is G3Sample & { allowed_m: number; bound_m: number } => [sample.timestamp_s, sample.allowed_m, sample.bound_m].every(Number.isFinite))
    .sort((left, right) => left.timestamp_s - right.timestamp_s);
  if (!ordered.length) return rejection ? <div className="panel-body">{rejection}</div> : <Empty icon={Activity}>暂无 G3 采样，动作进入一致性门后将显示曲线。</Empty>;
  const first = ordered[0].timestamp_s;
  const last = ordered[ordered.length - 1].timestamp_s;
  const max = Math.max(...ordered.flatMap((sample) => [sample.allowed_m, sample.bound_m])) || 0.001;
  const peak = max * 1.15;
  const x = (sample: G3Sample) => first === last ? 347 : 58 + (sample.timestamp_s - first) / (last - first) * 578;
  const y = (value: number) => 174 - value / peak * 152;
  const points = (series: Point[]) => series.map((point) => `${point.x},${point.y}`).join(" ");
  const lastPoint = ordered[ordered.length - 1];
  return (
    <div className="panel-body form-stack">
      <div className="chart-legend">
        <span><i className="bound-key" />误差上界 {formatNumber(lastPoint.bound_m * 1000)} mm</span>
        <span><i className="allowed-key" />动态阈值 {formatNumber(lastPoint.allowed_m * 1000)} mm</span>
        <span><i className="reject-key" />拒绝采样</span>
      </div>
      <svg className="g3-chart" viewBox="0 0 660 206" role="img" aria-label="按世界时间排列的 G3 误差上界与动态阈值折线">
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => (
          <g key={fraction}>
            <line x1="58" x2="636" y1={y(peak * fraction)} y2={y(peak * fraction)} className="chart-gridline" />
            <text x="48" y={y(peak * fraction) + 4} textAnchor="end">{formatNumber(peak * fraction * 1000, 1)}</text>
          </g>
        ))}
        <text x="12" y="12">mm</text>
        <text x={first === last ? 347 : 58} y="197" textAnchor={first === last ? "middle" : "start"}>{formatNumber(first, 3)} s</text>
        {first !== last && <text x="636" y="197" textAnchor="end">{formatNumber(last, 3)} s</text>}
        <polyline points={points(ordered.map((sample) => ({ x: x(sample), y: y(sample.allowed_m) })))} className="allowed-curve" />
        <polyline points={points(ordered.map((sample) => ({ x: x(sample), y: y(sample.bound_m) })))} className="bound-curve" />
        {ordered.length === 1 && <circle cx={x(lastPoint)} cy={y(lastPoint.allowed_m)} r="4" className="allowed-point" />}
        {ordered.map((sample, index) => (
          <circle key={index} cx={x(sample)} cy={y(sample.bound_m)} r={sample.accepted ? 2.8 : 4.5} className={sample.accepted ? "bound-point" : "reject-point"}>
            <title>{formatNumber(sample.timestamp_s, 3)} s · {formatNumber(sample.bound_m * 1000)} mm · {sample.accepted ? "通过" : sample.reasons.map(gateReason).join("、") || "已拒绝"}</title>
          </circle>
        ))}
      </svg>
      {rejection}
    </div>
  );
}
