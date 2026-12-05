import { CircleAlert, CircleCheck, Inbox, X, type LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import type { JsonRecord } from "./api";

const statusLabels: Record<string, [string, string]> = {
  PENDING: ["待执行", "muted"],
  RUNNING: ["执行中", "cyan"],
  PAUSED: ["已暂停", "amber"],
  WAITING_HITL: ["等待审批", "amber"],
  SUCCEEDED: ["已完成", "green"],
  FAILED: ["失败", "red"],
  CANCELLED: ["已取消", "muted"],
  ESTOPPED: ["急停中止", "red"],
  BLOCKED: ["已拦截", "red"],
  NEEDS_RECOVERY: ["待恢复", "amber"],
  COMMITTED: ["已提交账本", "green"],
  G3_BLOCKED: ["G3 门控拦截", "red"],
  G4_RECOVERING: ["G4 局部恢复", "amber"],
  SKIPPED: ["已跳过", "muted"],
  READY: ["可执行", "cyan"],
};

export const stageLabels: Record<string, string> = {
  simulation: "仿真",
  shadow: "影子模式",
  dry_run: "试运行",
  supervised: "监督执行",
  guarded_auto: "受保护自动执行",
};

export const clockLabels: Record<string, string> = {
  SIM_TIME_V1: "仿真时钟",
  WALL_TIME_V1: "墙钟时间",
  MONO_REALTIME_V1: "单调实时钟",
};

export function StageName({ value }: { value?: string }) {
  return <>{value ? stageLabels[value] ?? value : "阶段待连接"}</>;
}

export function StatusBadge({ status }: { status: string }) {
  const [label, tone] = statusLabels[status.toUpperCase()] ?? [status, "muted"];
  return <span className={`badge ${tone}`}><i />{label}</span>;
}

const skillLabels: Record<string, string> = {
  scan_workspace: "扫描工作台",
  locate_object: "定位目标物体",
  approach_grasp: "对准抓取位置",
  grasp: "抓取并抬升",
  transport_and_place: "运送至目标区",
  recover_dropped_object: "恢复掉落物体",
  home_arm: "机械臂归位",
  open_container: "打开容器",
  observe_workspace: "刷新工作区观测",
  hold_position: "保持末端姿态",
};

export const skillName = (name: string) => skillLabels[name] ?? name;

const gateReasons: Record<string, string> = {
  completion_bound_exceeds_tolerance: "预计完成误差超过容差",
  context_mismatch: "动作引用的观测上下文已变化",
  calibration_mismatch: "相机标定不一致",
  identity_or_sensor_invalid: "目标身份或感知数据无效",
  identity_or_sensor_unknown: "目标身份或感知状态待确认",
  current_sensor_status_unknown: "当前感知状态待确认",
  current_sensor_status_invalid: "当前感知数据无效",
  required_sensor_unavailable: "缺少必需传感器",
  ordinary_ttl_expired: "动作引用的观测已过期",
  geometric_or_motion_bound_missing: "缺少几何或运动误差上界",
};

export const gateReason = (code: string) => gateReasons[code] ?? `动作证据未通过（${code}）`;

export function Panel({ title, icon: Icon, aside, children, className = "" }: {
  title: string;
  icon?: LucideIcon;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className}`}>
      <header className="panel-heading">
        <h2>{Icon && <Icon size={17} aria-hidden />}{title}</h2>
        {aside}
      </header>
      {children}
    </section>
  );
}

export function Empty({ children, icon: Icon = Inbox }: { children: ReactNode; icon?: LucideIcon }) {
  return <div className="empty"><Icon size={24} aria-hidden /><p>{children}</p></div>;
}

export function Feedback({ feedback, dismiss }: { feedback?: { text: string; error: boolean } | null; dismiss?: () => void }) {
  if (!feedback) return null;
  const Icon = feedback.error ? CircleAlert : CircleCheck;
  return (
    <div className={`feedback ${feedback.error ? "error" : "success"}`} role={feedback.error ? "alert" : "status"}>
      <Icon size={17} aria-hidden /><span>{feedback.text}</span>
      {dismiss && <button className="icon-button" type="button" onClick={dismiss} aria-label="关闭提示"><X size={15} /></button>}
    </div>
  );
}

export function ErrorNotice({ error, retry }: { error?: string; retry?: () => void }) {
  if (!error) return null;
  return (
    <div className="feedback error" role="alert">
      <CircleAlert size={17} aria-hidden />
      <span>{error}</span>
      {retry && <button className="button subtle compact" type="button" onClick={retry}>重试</button>}
    </div>
  );
}

export function JsonView({ value }: { value: unknown }) {
  return <pre className="json-view">{JSON.stringify(value, null, 2)}</pre>;
}

export function RecordDetails({ title, value, open }: { title: string; value: unknown; open?: boolean }) {
  return <details className="record-details" open={open}><summary>{title}</summary><JsonView value={value} /></details>;
}

export function formatNumber(value: number | null | undefined, digits = 2) {
  return value === null || value === undefined || !Number.isFinite(value)
    ? "—"
    : value.toLocaleString("zh-CN", { maximumFractionDigits: digits });
}

export function formatDate(value?: string | null) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? value : date.toLocaleString("zh-CN", { hour12: false });
}

export const eventLabels: Record<string, string> = {
  replay_completed: "已生成仿真复现",
  replay_started: "已开始仿真复现",
  replay_hitl_blocked: "复现审批已拦截",
  replay_mission_source: "复现任务来源",
  app_started: "应用启动",
  app_stopped: "应用停止",
  studio_connected: "Studio 已连接",
  observation: "在线观测更新",
  camera_frame: "相机帧更新",
  camera_frame_updated: "相机帧更新",
  frame_updated: "相机帧更新",
  mission_plan: "任务计划已生成",
  skill_step_status: "技能步骤状态变更",
  mission_submitted: "任务已提交",
  mission_status: "任务状态变更",
  mission_status_changed: "任务状态变更",
  hitl_requested: "发起人工审批",
  hitl_resolved: "人工审批已处理",
  hitl_timed_out: "人工审批超时",
  hitl_timeout: "人工审批超时",
  hitl_interrupted: "人工审批中断",
  g3_sample: "G3 一致性采样",
  g4_ledger: "G4 执行账本更新",
  g4_ledger_updated: "G4 执行账本更新",
  g4_recovery: "G4 恢复决策",
  safety_blocked: "安全护栏拦截",
  action_blocked: "中间件拦截动作",
  action_preview: "动作规划预演",
  action_dispatch: "动作已下发",
  action_feedback: "动作执行反馈",
  estop: "触发急停",
  estop_triggered: "触发急停",
  estop_reset: "急停已复位",
  model_degraded: "模型网关降级",
  planner_fallback: "规划器已回退到规则路由",
  planner_mode_changed: "规划模式变更",
  fault_injected: "已应用仿真故障设置",
  scene_reset: "仿真场景已重置",
  sim_operation_blocked: "仿真操作已拦截",
  model_accounting: "模型调用计量",
  policy_metrics: "快环策略运行指标",
  policy_replan: "快环请求重规划",
  policy_replan_degraded: "重规划已降级",
};

export function parseObject(text: string): JsonRecord {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new Error("请输入有效的 JSON。");
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("请输入 JSON 对象。");
  }
  return value as JsonRecord;
}
