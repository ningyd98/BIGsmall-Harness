import { CircleAlert, FlaskConical, Gauge, Play, Ruler } from "lucide-react";
import { useState } from "react";
import type { JsonRecord } from "./api";
import { formatNumber, Panel } from "./ui";

const scenes = {
  "S-F1": { label: "笔记本翻盖", kind: "lid", dual: false },
  "S-F2": { label: "水壶倒水", kind: "pour", dual: false },
  "S-F3": { label: "插插座", kind: "socket", dual: false },
  "S-F1b": { label: "双臂翻盖", kind: "lid", dual: true },
  "S-F2b": { label: "双臂倒水", kind: "pour", dual: true },
  "S-F3b": { label: "双臂插电", kind: "socket", dual: true },
} as const;

export function everydayScene(id?: string) {
  return id && Object.hasOwn(scenes, id) ? scenes[id as keyof typeof scenes] : undefined;
}

type Fault = { fault_type: string; label: string };

export type EverydaySnapshot = {
  observation_id?: string;
  active_effects?: Record<string, boolean>;
  stage?: string;
  scene_id?: string;
  instruction?: string;
  sim_time_s?: number;
  next_skill?: string | null;
  free_socket_id?: string | null;
  faults?: Fault[];
  queued_faults?: string[];
  applied_disturbances?: string[];
  wrist_wrench_nm?: number[] | null;
  secondary_wrist_wrench_nm?: number[] | null;
  wrist_force_n?: number | null;
  wrist_torque_nm?: number | null;
  secondary_wrist_force_n?: number | null;
  secondary_wrist_torque_nm?: number | null;
  physical_metrics?: Record<string, number | null>;
  ft_shield?: {
    alert?: boolean;
    force_limit_n?: number;
    torque_limit_nm?: number;
    blocks?: number;
    reason?: string | null;
  };
};

export type WristTelemetry = {
  episode_id: string | null;
  sim_time_s: number | null;
  running_skill: string | null;
  wrist_wrench_nm: number[] | null;
  secondary_wrist_wrench_nm: number[] | null;
};

const actions: Record<string, string> = {
  STABILIZE_BASE: "左臂稳持",
  RELEASE_STABILIZE: "左臂松开稳持",
  APPROACH_LIP: "抓握翻盖边缘",
  HINGE_OPEN_ARC: "沿铰链打开",
  HINGE_CLOSE_ARC: "沿铰链关闭",
  GRASP_HANDLE: "抓握水壶把手",
  ALIGN_SPOUT: "对准目标杯",
  POUR_LIQUID: "倾倒入杯",
  RETURN_VESSEL: "放回水壶",
  PICK_PLUG: "拿起插头",
  PRE_ALIGN_SOCKET: "预对准空闲插槽",
  INSERT_PLUG_COMPLIANT: "柔顺插入并释放",
};
const errors: Record<string, string> = {
  FORCE_LIMIT_EXCEEDED: "腕部合力超限",
  TORQUE_LIMIT_EXCEEDED: "腕部合力矩超限",
  BIMANUAL_CAPSULE_SEPARATION_VIOLATION: "双臂间距低于下限",
  INSERTION_JAMMED: "插入受阻",
  GRIP_LOST: "夹持丢失",
  SOCKET_OCCUPIED_OR_AMBIGUOUS: "插槽已被占用或识别不确定",
  FREE_SOCKET_NOT_VISIBLE: "当前无法辨识空闲插槽",
  UNREACHABLE: "目标位姿不可达",
};

export function everydayFeedback(value?: string | null) {
  return value ? actions[value] ?? errors[value] ?? value : "—";
}

const isSlot = (value?: string | null) => value === "slot_a" || value === "slot_b";

export function EverydayActions({ state, busy, onStep }: {
  state: EverydaySnapshot;
  busy: boolean;
  onStep: (skill: string, params: JsonRecord) => void;
}) {
  const initialAngle = state.instruction?.match(/(\d+(?:\.\d+)?)\s*(?:°|度)/u)?.[1] ?? "";
  const [editedAngle, setEditedAngle] = useState<string | null>(null);
  const [editedSlot, setEditedSlot] = useState<string | null>(null);
  const angleField = editedAngle ?? initialAngle;
  const slot = editedSlot ?? (isSlot(state.free_socket_id) ? state.free_socket_id : "");
  const angle = Number(angleField);
  const skill = state.next_skill;
  if (!skill || !actions[skill]) return null;

  const opensLid = skill === "HINGE_OPEN_ARC";
  const alignsSocket = skill === "PRE_ALIGN_SOCKET";
  const disabled = busy || (opensLid && !(angle > 0 && angle <= 128)) || (alignsSocket && !isSlot(slot));

  return (
    <form className="v15-step" onSubmit={(event) => {
      event.preventDefault();
      if (disabled) return;
      const params = opensLid ? { target_angle_deg: angle } : alignsSocket ? { slot } : {};
      onStep(skill, params);
    }}>
      {opensLid && <label className="field">打开角度（°）
        <input type="number" min="0.1" max="128" step="any" value={angleField}
          onChange={(event) => setEditedAngle(event.target.value)} required />
      </label>}
      {alignsSocket && <label className="field">空闲插槽
        <select value={slot ?? ""} onChange={(event) => setEditedSlot(event.target.value)} required>
          <option value="">选择插槽</option>
          <option value="slot_a">插槽 A</option>
          <option value="slot_b">插槽 B</option>
        </select>
      </label>}
      <button type="submit" className="button compact primary" disabled={disabled}>
        <Play size={14} aria-hidden />{actions[skill]}
      </button>
    </form>
  );
}

export function EverydayFaultControls({ state, runtimeStage, busy, onInject }: {
  state: EverydaySnapshot;
  runtimeStage?: string;
  busy: boolean;
  onInject: (fault: Fault) => void;
}) {
  const simulation = runtimeStage === "simulation" && state.stage === "simulation";
  const lidFaults = everydayScene(state.scene_id)?.dual
    ? ["BASE_SLIP", "HINGE_STALL"]
    : ["HINGE_STALL", "BASE_SLIP"];
  const buttons = [
    { label: "铰链阻滞/底座打滑", ids: lidFaults },
    { label: "倒水中途移杯", ids: ["CUP_SHIFT"] },
    { label: "插孔微偏卡阻", ids: ["SOCKET_JAM"] },
  ];
  const cupQueued = state.queued_faults?.includes("CUP_SHIFT");
  const cupApplied = state.applied_disturbances?.includes("CUP_SHIFT");
  const pourCompleted = state.active_effects?.pour_liquid_completed === true;
  const cupStatus = cupQueued
    ? <span className="badge amber">移杯已预约</span>
    : cupApplied ? <span className="badge green">移杯已触发</span> : undefined;

  return (
    <Panel title="日常故障注入" icon={FlaskConical} className="v15-faults" aside={cupStatus}>
      {!simulation && <p className="v15-fault-note muted-text">仅在仿真阶段可用。</p>}
      <div className="v15-fault-buttons">
        {buttons.map(({ label, ids }) => {
          const fault = ids
            .map((id) => state.faults?.find(({ fault_type }) => fault_type === id))
            .find(Boolean);
          const cupShift = fault?.fault_type === "CUP_SHIFT";
          const cupShiftUnavailable = cupShift && (cupQueued || cupApplied || pourCompleted);
          const disabled = busy || !simulation || !state.observation_id || !fault || cupShiftUnavailable;
          return (
            <button key={label} type="button" className="button subtle compact warning"
              title={cupShift && pourCompleted ? "倒水已完成" : fault?.label} disabled={disabled}
              onClick={() => { if (!disabled && fault) onInject(fault); }}>
              {label}
            </button>
          );
        })}
      </div>
    </Panel>
  );
}

type Wrench = [number, number, number, number, number, number];

function validWrench(value?: number[] | null): value is Wrench {
  return Array.isArray(value) && value.length === 6 && value.every(Number.isFinite);
}

function validNorm(value: number | null | undefined, measured: number) {
  return value != null && Number.isFinite(value) && value >= 0 ? value : measured;
}

function limitValue(value: number | undefined, fallback: number) {
  return value != null && Number.isFinite(value) && value > 0 ? value : fallback;
}

const axes = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"] as const;
type ArmSample = {
  label: string;
  wrench?: number[] | null;
  force?: number | null;
  torque?: number | null;
  fallback?: boolean;
};

function wristNorms({ wrench, force, torque }: ArmSample) {
  if (!validWrench(wrench)) return null;
  const [fx, fy, fz, tx, ty, tz] = wrench;
  return {
    force: validNorm(force, Math.hypot(fx, fy, fz)),
    torque: validNorm(torque, Math.hypot(tx, ty, tz)),
  };
}

function NormMeter({ label, symbol, unit, value, limit }: {
  label: string; symbol: string; unit: string; value: number; limit: number;
}) {
  const exceeded = value > limit;
  return (
    <div className={`v15-norm ${exceeded ? "v15-limit-exceeded" : ""}`}>
      <div className="v15-norm-label">
        <span>{symbol}</span>
        <span className="mono">{formatNumber(value)} / {formatNumber(limit)} {unit}</span>
      </div>
      <meter aria-label={label} aria-valuetext={`${formatNumber(value)} ${unit}，上限 ${formatNumber(limit)} ${unit}`}
        min={0} max={limit} value={Math.min(value, limit)} />
    </div>
  );
}

function WristCard({ arm, forceLimit, torqueLimit }: { arm: ArmSample; forceLimit: number; torqueLimit: number }) {
  const norms = wristNorms(arm);
  return (
    <section className="v15-wrist-card" aria-label={`${arm.label}腕部数据`}>
      <h3>{arm.label}{arm.fallback && norms && <small className="panel-meta"> · 最近观测</small>}</h3>
      {norms && validWrench(arm.wrench) ? <>
        <dl className="v15-axis-grid">
          {arm.wrench.map((value, index) => (
            <div key={axes[index]}>
              <dt>{axes[index]}</dt>
              <dd className="mono">{formatNumber(value)} <small>{index < 3 ? "N" : "N·m"}</small></dd>
            </div>
          ))}
        </dl>
        <NormMeter label={`${arm.label}合力`} symbol="|F|" value={norms.force} limit={forceLimit} unit="N" />
        <NormMeter label={`${arm.label}合力矩`} symbol="|τ|" value={norms.torque} limit={torqueLimit} unit="N·m" />
      </> : <p className="v15-missing muted-text">暂未收到腕部采样。</p>}
    </section>
  );
}

const dimensions = {
  lid: [
    { key: "lid_angle_deg", label: "翻盖角", unit: "°", scale: 1 },
    { key: "base_slip_m", label: "底座滑移", unit: "mm", scale: 1000 },
  ],
  pour: [
    { key: "beads_in_target_ratio", label: "入杯率", unit: "%", scale: 100 },
    { key: "spill_ratio", label: "洒落率", unit: "%", scale: 100 },
  ],
  socket: [
    { key: "plug_insertion_depth_m", label: "插入深度", unit: "mm", scale: 1000 },
    { key: "base_slip_m", label: "底座滑移", unit: "mm", scale: 1000 },
  ],
};

export function EverydayTelemetry({ state, liveWrist }: {
  state: EverydaySnapshot;
  liveWrist?: WristTelemetry | null;
}) {
  const scene = everydayScene(state.scene_id);
  if (!scene) return null;
  const primary = liveWrist?.wrist_wrench_nm;
  const secondary = liveWrist?.secondary_wrist_wrench_nm;
  const livePrimary = validWrench(primary);
  const liveSecondary = scene.dual && validWrench(secondary);
  const live = livePrimary || liveSecondary;
  const sampleTime = live ? liveWrist?.sim_time_s : state.sim_time_s;
  const arms: ArmSample[] = [{
    label: scene.dual ? "左臂" : "机械臂",
    wrench: livePrimary ? primary : state.wrist_wrench_nm,
    force: livePrimary ? undefined : state.wrist_force_n,
    torque: livePrimary ? undefined : state.wrist_torque_nm,
    fallback: live && !livePrimary,
  }];
  if (scene.dual) arms.push({
    label: "右臂",
    wrench: liveSecondary ? secondary : state.secondary_wrist_wrench_nm,
    force: liveSecondary ? undefined : state.secondary_wrist_force_n,
    torque: liveSecondary ? undefined : state.secondary_wrist_torque_nm,
    fallback: live && !liveSecondary,
  });
  const shield = state.ft_shield;
  const forceLimit = limitValue(shield?.force_limit_n, 18);
  const torqueLimit = limitValue(shield?.torque_limit_nm, 3.5);
  const aboveLimit = arms.some((arm) => {
    const norm = wristNorms(arm);
    return norm && (norm.force > forceLimit || norm.torque > torqueLimit);
  });
  const warning = shield?.alert || aboveLimit;

  return (
    <div className="v15-telemetry">
      <Panel title="六轴腕部力与力矩" icon={Gauge} className="v15-wrenches"
        aside={<span className="panel-meta">{live ? "实时采样" : "最近观测"}
          {sampleTime != null && ` · ${formatNumber(sampleTime)} s`}
        </span>}>
        <div className={`v15-wrist-grid ${scene.dual ? "v15-dual" : ""}`}>
          {arms.map((arm) => <WristCard key={arm.label} arm={arm} forceLimit={forceLimit} torqueLimit={torqueLimit} />)}
        </div>
        {warning && <div className="v13-alert red" role="alert">
          <CircleAlert size={15} aria-hidden />
          <span>SafetyShield 力学告警 · {shield?.reason
            ? everydayFeedback(shield.reason)
            : shield?.alert ? "执行已触发力学保护" : "当前腕部载荷超限"}</span>
        </div>}
        {!!shield?.blocks && <p className="v15-shield-count muted-text">力学护栏累计拦截 {formatNumber(shield.blocks, 0)} 次</p>}
      </Panel>
      <Panel title="场景物理指标" icon={Ruler} className="v15-physics">
        <dl className="v15-physical-grid">
          {dimensions[scene.kind].map(({ key, label, unit, scale }) => {
            const raw = state.physical_metrics?.[key];
            const value = raw != null && Number.isFinite(raw) ? `${formatNumber(raw * scale)} ${unit}` : "—";
            return <div key={key}><dt>{label}</dt><dd className="mono">{value}</dd></div>;
          })}
        </dl>
      </Panel>
    </div>
  );
}
