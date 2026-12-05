import { Activity, LockKeyhole, MoveVertical, Radio, ScanLine } from "lucide-react";
import { useState } from "react";
import { post, type JsonRecord, type SimulatorFault, type SimulatorFaultState, type SimulatorNetwork, type StudioEvent } from "./api";
import { useAction } from "./live";
import { Empty, ErrorNotice, Feedback, formatDate, formatNumber, Panel } from "./ui";

const faultNames: Record<string, string> = {
  TARGET_MOTION: "推动目标物体",
  OBJECT_SLIP: "抓取打滑",
  CAMERA_NOISE: "深度噪声与丢点",
  CLEAR_CAMERA_NOISE: "清除深度噪声",
  FRICTION_VARIATION: "改变摩擦系数",
  PAYLOAD_MASS_VARIATION: "改变负载质量",
};

const defaults: SimulatorNetwork = {
  network_rtt_ms: 0,
  network_loss_rate: 0,
  pause_world_during_thinking: false,
};

export function FaultLab({ enabled, ready, faults, refresh }: {
  enabled: boolean;
  ready: boolean;
  faults: { data?: SimulatorFaultState; loading: boolean; error?: string; reload: () => void };
  refresh: () => void;
}) {
  const [draft, setDraft] = useState<Partial<SimulatorNetwork>>({});
  const [speed, setSpeed] = useState(0.025);
  const [direction, setDirection] = useState(1);
  const [duration, setDuration] = useState("0.8");
  const [depthNoise, setDepthNoise] = useState(10);
  const [depthLoss, setDepthLoss] = useState(15);
  const action = useAction(() => { faults.reload(); refresh(); });
  const config = faults.data ?? defaults;
  const network = { ...config, ...draft };
  const disabled = !enabled || !ready || !faults.data || !!action.pending;
  const pushDuration = Number(duration);
  const durationValid = Number.isFinite(pushDuration) && pushDuration > 0;

  function inject(faultType: string, parameters: JsonRecord = {}) {
    const message = faultType === "TARGET_MOTION" ? "已施加推动扰动。仿真时钟推进时可观察位移。" : `已应用${faultNames[faultType]}。`;
    void action.run(faultType, () => post("/api/sim/faults", { fault_type: faultType, parameters }), message);
  }

  return (
    <Panel title="在线故障注入实验台" icon={Activity} aside={<span className={`badge ${enabled ? "cyan" : "muted"}`}>{!enabled && <LockKeyhole size={13} />}{enabled ? "仿真" : "已锁定"}</span>}>
      <div className="panel-body form-stack">
        {!enabled && <p className="muted-text">故障注入仅允许在仿真阶段使用。</p>}
        {enabled && faults.loading && !faults.data && <p className="muted-text" role="status">正在读取仿真设置…</p>}
        <ErrorNotice error={faults.error} retry={faults.reload} />
        <form onSubmit={(event) => {
          event.preventDefault();
          void action.run("network", async () => {
            await post("/api/sim/faults", {
              network_rtt_ms: network.network_rtt_ms,
              network_loss_rate: network.network_loss_rate,
              pause_world_during_thinking: network.pause_world_during_thinking,
            });
            setDraft({});
          }, "网络设置已应用。");
        }}>
          <fieldset className="lab-fieldset form-stack" disabled={disabled}>
            <legend><Radio size={15} />云边网络</legend>
            <div className="lab-control-grid">
              <RangeControl id="network-rtt" label="往返延迟（RTT）" value={network.network_rtt_ms} min={0} max={1500} step={10} units="ms" onChange={(value) => setDraft((current) => ({ ...current, network_rtt_ms: value }))} />
              <RangeControl id="network-loss" label="丢包率" value={network.network_loss_rate * 100} min={0} max={20} step={0.1} units="%" onChange={(value) => setDraft((current) => ({ ...current, network_loss_rate: value / 100 }))} />
            </div>
            <div className="form-footer">
              <label className="check-label"><input type="checkbox" checked={!network.pause_world_during_thinking} onChange={(event) => setDraft((current) => ({ ...current, pause_world_during_thinking: !event.target.checked }))} />模型思考时世界时钟继续</label>
              <button className="button primary compact" disabled={!!action.pending}>应用网络设置</button>
            </div>
          </fieldset>
        </form>
        <div className="lab-control-grid">
          <fieldset className="lab-fieldset form-stack" disabled={disabled}>
            <legend><MoveVertical size={15} />物理扰动</legend>
            <RangeControl id="target-speed" label="推动速度" value={speed} min={0.015} max={0.035} step={0.001} digits={3} units="m/s" onChange={setSpeed} />
            <div className="lab-control-grid">
              <label className="field">方向<select value={direction} onChange={(event) => setDirection(Number(event.target.value))}><option value={1}>+Y</option><option value={-1}>−Y</option></select></label>
              <label className="field">时长（秒）<input type="number" min="0.01" step="any" inputMode="decimal" value={duration} onChange={(event) => setDuration(event.target.value)} /></label>
            </div>
            <div className="button-row">
              <button className="button warning compact" type="button" disabled={!durationValid} onClick={() => inject("TARGET_MOTION", { speed_m_s: speed, direction_y: direction, duration_s: pushDuration })}>推动目标物体</button>
              <button className="button subtle compact" type="button" onClick={() => inject("OBJECT_SLIP")}>注入抓取打滑</button>
            </div>
          </fieldset>
          <fieldset className="lab-fieldset form-stack" disabled={disabled}>
            <legend><ScanLine size={15} />深度传感</legend>
            <RangeControl id="depth-noise" label="深度噪声" value={depthNoise} min={0} max={50} step={1} units="mm" onChange={setDepthNoise} />
            <RangeControl id="depth-loss" label="丢点率" value={depthLoss} min={0} max={85} step={1} units="%" onChange={setDepthLoss} />
            <div className="button-row">
              <button className="button warning compact" type="button" onClick={() => inject("CAMERA_NOISE", { depth_noise_m: depthNoise / 1000, invalid_depth_fraction: depthLoss / 100 })}>注入深度噪声</button>
              <button className="button subtle compact" type="button" onClick={() => inject("CLEAR_CAMERA_NOISE")}>清除噪声</button>
            </div>
          </fieldset>
        </div>
        <Feedback feedback={action.feedback} />
      </div>
    </Panel>
  );
}

function RangeControl({ id, label, value, min, max, step, units, digits = 1, onChange }: {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  units: string;
  digits?: number;
  onChange: (value: number) => void;
}) {
  const readout = `${formatNumber(value, digits)} ${units}`;
  return (
    <div className="field range-control">
      <div className="row-between"><label htmlFor={id}>{label}</label><output htmlFor={id} className="mono">{readout}</output></div>
      <input id={id} type="range" min={min} max={max} step={step} value={Math.min(Math.max(value, min), max)} aria-valuetext={readout} onChange={(event) => onChange(event.target.valueAsNumber)} />
    </div>
  );
}

function describe(fault: SimulatorFault) {
  const params = fault.parameters ?? {};
  if (fault.fault_type === "TARGET_MOTION") return `${formatNumber(params.speed_m_s, 3)} m/s · ${params.direction_y < 0 ? "−Y" : "+Y"} · ${formatNumber(params.duration_s, 2)} s`;
  if (fault.fault_type === "CAMERA_NOISE") return `噪声 ${formatNumber((params.depth_noise_m ?? 0) * 1000)} mm · 丢点 ${formatNumber((params.invalid_depth_fraction ?? 0) * 100)}%`;
  if (fault.fault_type === "FRICTION_VARIATION") return `摩擦系数 ${formatNumber(params.friction_coefficient)}`;
  if (fault.fault_type === "PAYLOAD_MASS_VARIATION") return `负载 ${formatNumber(params.object_mass_kg)} kg`;
  if (!fault.fault_type) return `${formatNumber(fault.network_rtt_ms, 0)} ms · 丢包 ${formatNumber(fault.network_loss_rate * 100)}% · ${fault.pause_world_during_thinking ? "思考时暂停" : "时钟持续"}`;
  return null;
}

export function FaultHistory({ history }: { history: SimulatorFault[] }) {
  if (!history.length) return <p className="muted-text">本场景暂无注入记录。</p>;
  return (
    <ol className="signal-list" aria-label="最近注入记录">
      {[...history].sort((a, b) => b.sequence - a.sequence).slice(0, 5).map((fault) => (
        <li key={fault.sequence}>
          <div className="row-between">
            <strong>{fault.fault_type ? faultNames[fault.fault_type] ?? "仿真故障" : "网络设置"}</strong>
            <time className="panel-meta" title={formatDate(fault.timestamp ?? fault.timestamp_utc)}>{typeof fault.sim_time_s === "number" ? `仿真 ${formatNumber(fault.sim_time_s, 3)} s` : formatDate(fault.timestamp ?? fault.timestamp_utc)}</time>
          </div>
          {describe(fault) && <p className="muted-text">{describe(fault)}</p>}
        </li>
      ))}
    </ol>
  );
}

export function RecoveryHistory({ events }: { events: StudioEvent[] }) {
  const labels: Record<string, [string, string]> = {
    LOCAL_BOUNDED: ["局部恢复", "amber"],
    ESCALATE_CLOUD: ["请求重新规划", "cyan"],
    SAFE_STOP: ["安全停止", "red"],
  };
  if (!events.length) return <Empty>本场景暂无恢复事件。</Empty>;
  return (
    <ol className="signal-list" aria-label="G4 恢复事件">
      {events.slice(0, 4).map(({ sequence, payload, timestamp_utc }) => {
        const [label, tone] = labels[String(payload.mode)] ?? ["恢复决策", "muted"];
        const steps = Array.isArray(payload.steps_to_run) ? payload.steps_to_run as string[] : [];
        const preserved = Array.isArray(payload.preserved_steps) ? payload.preserved_steps as string[] : [];
        return (
          <li key={sequence}>
            <div className="row-between"><span className={`badge ${tone}`}>{label}</span><time className="panel-meta">{formatDate(timestamp_utc)}</time></div>
            {typeof payload.failed_step_id === "string" && <p>拦截步骤 <span className="mono">{payload.failed_step_id}</span></p>}
            {steps.length > 0 && <p className="muted-text">重观测与恢复 <span className="mono">{steps.join("、")}</span></p>}
            {preserved.length > 0 && <p className="muted-text">保留已提交 <span className="mono">{preserved.join("、")}</span></p>}
          </li>
        );
      })}
    </ol>
  );
}
