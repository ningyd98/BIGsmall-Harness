import { Box, Camera as CameraIcon, Crosshair, Play, Radio, RotateCcw, Send, SquareTerminal, VideoOff, Workflow } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { post, segment, simulatorEnabled, type Camera, type Mission, type PlanningMode, type StudioEvent, type StudioState, type WorldState } from "./api";
import { useAction, type CameraFeed } from "./live";
import { MissionPlan } from "./mission-plan";
import { Empty, Feedback, formatNumber, Panel, RecordDetails, StatusBadge } from "./ui";

type Props = {
  state: StudioState | null;
  planEvents: StudioEvent[];
  cameraFeed: CameraFeed | null;
  refresh: () => void;
};

const quickCommands = [
  { label: "抓放到绿色区", text: "先巡视桌面辨认方块的位置，然后把它捡起，安放在绿框内。" },
  { label: "确认目标是否移动", text: "看看桌上的方块，确认它现在的位置和是否在动。" },
  { label: "机械臂回初始位置", text: "机械臂先回原点休息一下。" },
  { label: "确认目标区是否有物体", text: "只确认桌面绿框里有没有方块，机械臂保持不动。" },
];

export function Tasks({ state, planEvents, cameraFeed, refresh }: Props) {
  const [instruction, setInstruction] = useState("");
  const [preempt, setPreempt] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const action = useAction(refresh);
  const planning = useAction(refresh);
  const blocked = !state || state.health.estop_active;
  const missions = state?.missions ?? [];
  const snapshotFrame = state?.frame_seq ?? state?.cameras[0]?.frame_seq ?? 0;
  const feed = cameraFeed && cameraFeed.sequence > snapshotFrame ? cameraFeed : null;
  const cameras = feed?.cameras ?? state?.cameras ?? [];
  const world = feed?.world ?? state?.world_state;

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const command = instruction.trim();
    if (!command) return;
    const sent = await action.run("submit", () => post("/api/missions", { instruction: command, preempt }), "任务已提交。");
    if (sent) setInstruction((current) => current.trim() === command ? "" : current);
  }

  return (
    <div className="workspace-grid task-workspace">
      <Panel title={state?.driver.driver_id === "bigsmall_franka" ? "MuJoCo 实时相机" : "实时相机"} className="task-camera" icon={CameraIcon} aside={<span className="panel-meta"><Radio size={14} />{cameras.length} 路视角</span>}>
        <CameraPanel cameras={cameras} world={world} state={state} refresh={refresh} />
      </Panel>
      <Panel title="下发任务" className="task-compose" icon={SquareTerminal}>
        <form className="panel-body form-stack" onSubmit={submit}>
          <label className="field" htmlFor="planning-mode">规划模式
            <select id="planning-mode" value={state?.planning_mode ?? "routes_first"} disabled={!state || !!planning.pending} onChange={(event) => {
              const mode = event.target.value as PlanningMode;
              void planning.run("mode", () => post("/api/models/mode", { planning_mode: mode }));
            }}>
              <option value="llm_first">大模型优先</option>
              <option value="edge_only">仅本地边端</option>
              <option value="routes_first">规则优先</option>
              <option value="routes_only">仅规则</option>
            </select>
          </label>
          <Feedback feedback={planning.feedback} />
          <label className="field" htmlFor="instruction">自由自然语言指令
            <textarea id="instruction" ref={input} placeholder="描述要观察的情况或要完成的动作…" value={instruction} onChange={(event) => setInstruction(event.target.value)} rows={3} maxLength={4096} required />
          </label>
          <div className="chip-row" aria-label="快捷指令">
            {quickCommands.map(({ label, text }) => <button className="quick-command" title={text} type="button" key={label} onClick={() => { setInstruction(text); input.current?.focus(); }}>{label}</button>)}
          </div>
          <div className="form-footer">
            <label className="check-label">
              <input type="checkbox" checked={preempt} onChange={(event) => setPreempt(event.target.checked)} />
              抢占执行
            </label>
            <button className="button primary" disabled={blocked || !!action.pending || !!planning.pending || !instruction.trim()}><Send size={16} />提交任务</button>
          </div>
          <Feedback feedback={action.feedback} />
        </form>
      </Panel>
      <MissionPlan missions={missions} events={planEvents} models={state?.models.profiles ?? []} />
      <Panel title="场景感知" className="task-world" icon={Crosshair} aside={world && <span className="panel-meta mono">{formatNumber(world.timestamp_s, 3)} s</span>}>
        <WorldPanel world={world} />
      </Panel>
      <Panel title="任务队列" className="task-queue" icon={Workflow} aside={<span className="panel-meta">{missions.length} 项任务</span>}>
        {missions.length ? (
          <ol className="list">
            {missions.map((mission) => <MissionRow key={mission.mission_id} mission={mission} action={action} locked={blocked} />)}
          </ol>
        ) : <Empty icon={Play}>{state ? "暂无任务，提交指令即可开始执行。" : "等待运行时返回任务队列。"}</Empty>}
      </Panel>
    </div>
  );
}

function MissionRow({ mission, action, locked }: { mission: Mission; action: ReturnType<typeof useAction>; locked: boolean }) {
  const active = ["PENDING", "RUNNING", "PAUSED", "WAITING_HITL"].includes(mission.status);
  const controls = [
    { op: "pause", label: "暂停", statuses: ["PENDING", "RUNNING", "WAITING_HITL"] },
    { op: "resume", label: "恢复", statuses: ["PAUSED"] },
    { op: "cancel", label: "取消", statuses: ["PENDING", "RUNNING", "PAUSED", "WAITING_HITL"] },
  ];
  return (
    <li className="list-row">
      <div className="row-between"><strong>{mission.instruction}</strong><StatusBadge status={mission.status} /></div>
      <div className="id-line mono">{mission.mission_id}</div>
      {typeof mission.detail === "string" && mission.detail && <p className="muted-text">{mission.detail}</p>}
      {mission.detail != null && typeof mission.detail !== "string" && <RecordDetails title="任务详情" value={mission.detail} />}
      {active && (
        <div className="button-row">
          {controls.filter(({ statuses }) => statuses.includes(mission.status)).map(({ op, label }) => (
            <button className="button subtle compact" key={op} disabled={locked || !!action.pending} onClick={() => {
              void action.run(`${mission.mission_id}:${op}`, () => post(`/api/missions/${segment(mission.mission_id)}/${op}`), `已提交${label}请求。`);
            }}>{label}</button>
          ))}
        </div>
      )}
    </li>
  );
}

function CameraPanel({ cameras, world, state, refresh }: { cameras: Camera[]; world?: WorldState | null; state: StudioState | null; refresh: () => void }) {
  const [selected, setSelected] = useState("");
  const [showHud, setShowHud] = useState(false);
  const reset = useAction(refresh);
  const connected = Boolean(state?.health.connected);
  const canReset = simulatorEnabled(state);
  const busy = state?.missions.some(({ status }) => ["PENDING", "RUNNING", "PAUSED", "WAITING_HITL"].includes(status));
  const active = cameras.find((camera) => camera.camera_id === selected) ?? cameras[0];
  const frameWorld = world && world.observation_id === active?.observation_id ? world : null;
  return (
    <>
      <div className="viewfinder">
        {active ? <CameraFrame key={active.camera_id} camera={active} connected={connected} refresh={refresh} /> : (
          <Empty icon={VideoOff}>{connected ? "等待相机返回首帧。" : "等待驱动连接与相机画面。"}</Empty>
        )}
        {active && showHud && <CameraHud world={frameWorld} frameSeq={active.frame_seq} />}
      </div>
      {(active || canReset) && (
        <div className="camera-footer">
          <div className="camera-tabs" aria-label="相机视角">
            {cameras.map((camera) => (
              <button type="button" key={camera.camera_id} aria-pressed={camera.camera_id === active.camera_id} onClick={() => setSelected(camera.camera_id)}>
                <CameraIcon size={15} />{cameraNames[camera.camera_id] ?? camera.camera_id}
              </button>
            ))}
          </div>
          {active && <span className="panel-meta mono">{active.width} × {active.height}</span>}
          <div className="camera-actions">
            {active && <button type="button" className="button compact subtle" aria-pressed={showHud} onClick={() => setShowHud((show) => !show)}><Crosshair size={14} />{showHud ? "隐藏在线感知" : "查看在线感知"}</button>}
            {canReset && <button type="button" className="button compact warning" disabled={!connected || busy || !!reset.pending} title={busy ? "请等待当前任务结束后重置场景" : undefined} onClick={() => {
              void reset.run("reset", () => post("/api/sim/reset"), "场景已重置，已清空故障与 G4 执行账本。");
            }}><RotateCcw size={14} />{reset.pending ? "正在重置…" : "重置仿真场景"}</button>}
          </div>
        </div>
      )}
      <Feedback feedback={reset.feedback} />
    </>
  );
}

const cameraNames: Record<string, string> = { overhead_rgbd: "顶视 RGB-D" };

function CameraFrame({ camera, connected, refresh }: { camera: Camera; connected: boolean; refresh: () => void }) {
  const [attempt, setAttempt] = useState(0);
  const [failedUrl, setFailedUrl] = useState("");
  const version = camera.frame_seq === undefined ? `observation=${segment(camera.observation_id)}` : `seq=${camera.frame_seq}`;
  const url = `/api/camera/${segment(camera.camera_id)}/latest.png?${version}&retry=${attempt}`;
  const failed = failedUrl === url;

  useEffect(() => {
    if (!failed) return;
    const retry = window.setTimeout(() => setAttempt((current) => current + 1), 1500);
    return () => window.clearTimeout(retry);
  }, [failed]);

  return (
    <>
      <img className={failed ? "camera-image hidden-frame" : "camera-image"} src={url} alt={`实时画面 · ${cameraNames[camera.camera_id] ?? camera.camera_id}`} onError={() => { setFailedUrl(url); refresh(); }} />
      {failed && <Empty icon={VideoOff}>暂未取得画面，正在重试。</Empty>}
      {!failed && <span className="frame-indicator"><i />{connected ? "在线观测" : "最近观测"}</span>}
    </>
  );
}

function CameraHud({ world, frameSeq }: { world: WorldState | null; frameSeq?: number }) {
  const target = world?.entities.target;
  const position = target?.position_m;
  const speed = target?.velocity_m_s;
  const bound = world?.geometric_error_bound_m;
  const holding = world?.predicates.holding_object;
  return (
    <dl className="camera-hud" aria-label="在线感知">
      <dt>目标坐标</dt><dd>{position?.length === 3 ? `(${position.map((value) => value.toFixed(3)).join(", ")}) m` : "待观测"}</dd>
      <dt>表观速度</dt><dd>{speed?.length === 3 ? `${Math.hypot(...speed).toFixed(3)} m/s` : "待观测"}</dd>
      <dt>几何误差上界</dt><dd>{bound == null ? "—" : `${formatNumber(bound * 1000)} mm`}</dd>
      <dt>夹爪</dt><dd>{holding === undefined ? "待观测" : holding ? "持物" : "未持物"}</dd>
      <dt>帧序号</dt><dd>{frameSeq ?? "—"}</dd>
    </dl>
  );
}

const predicateLabels: Record<string, string> = {
  scene_ready: "场景就绪",
  holding_object: "正在持物",
  object_at_goal: "物体已到目标区",
  gripper_open: "夹爪已张开",
  gripper_closed: "夹爪已闭合",
  gripper_holding_contact: "夹爪检测到持物接触",
  estop_engaged: "急停已触发",
  target_visible: "目标可见",
  estop_clear: "未触发急停",
  workspace_observed: "已观测工作台",
  target_localized: "已定位目标",
  goal_localized: "已定位目标区",
  grasp_aligned: "抓取已对准",
  hand_empty: "夹爪空闲",
  target_dropped: "检测到目标掉落",
  container_handle_localized: "已定位容器把手",
  container_closed: "容器已关闭",
  container_open: "容器已打开",
  moveit_plan_validated: "MoveIt 规划已校验",
  sent_to_hardware: "已下发真机",
};

function WorldPanel({ world }: { world?: StudioState["world_state"] }) {
  if (!world) return <Empty icon={Box}>等待感知管线发布世界状态。</Empty>;
  const entities = Object.entries(world.entities);
  const predicates = Object.entries(world.predicates);
  return (
    <div className="panel-body form-stack">
      {entities.length ? (
        <div className="entity-grid">
          {entities.map(([id, entity]) => (
            <article className="entity" key={id}>
              <Box size={16} aria-hidden />
              <div>
                <h3>{{ target: "目标方块", goal: "目标区", container_handle: "容器把手" }[id] ?? entity.label ?? id}</h3>
                <p className="muted-text mono">{id}</p>
                <p className="mono">{entity.position_m?.length ? `(${entity.position_m.map((value) => formatNumber(value, 3)).join(", ")}) m` : "坐标待观测"}</p>
                {entity.confidence != null && <p className="muted-text">置信度 {formatNumber(entity.confidence * 100, 1)}%</p>}
              </div>
            </article>
          ))}
        </div>
      ) : <p className="muted-text">当前世界状态暂无可识别实体。</p>}
      {predicates.length > 0 && <div className="chip-row">{predicates.map(([key, value]) => <span className={`badge ${value ? "green" : "muted"}`} key={key} title={key}>{predicateLabels[key] ?? key} · {value ? "成立" : "未成立"}</span>)}</div>}
      <RecordDetails title="本体感知数据" value={world.proprio} />
    </div>
  );
}
