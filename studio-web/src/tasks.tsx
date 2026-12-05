import { Box, Camera as CameraIcon, Crosshair, Play, Radio, Send, SquareTerminal, VideoOff, Workflow } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import { post, segment, type Camera, type Mission, type StudioState } from "./api";
import { useAction } from "./live";
import { Empty, Feedback, formatNumber, Panel, RecordDetails, StatusBadge } from "./ui";

type Props = { state: StudioState | null; refresh: () => void };

export function Tasks({ state, refresh }: Props) {
  const [instruction, setInstruction] = useState("");
  const [preempt, setPreempt] = useState(false);
  const action = useAction(refresh);
  const blocked = !state || state.health.estop_active;
  const missions = state?.missions ?? [];

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const command = instruction.trim();
    if (!command) return;
    const sent = await action.run("submit", () => post("/api/missions", { instruction: command, preempt }), "任务已提交。");
    if (sent) setInstruction((current) => current.trim() === command ? "" : current);
  }

  return (
    <div className="workspace-grid">
      <div className="stack">
        <Panel title="实时相机" icon={CameraIcon} aside={<span className="panel-meta"><Radio size={14} />{state?.cameras.length ?? 0} 路视角</span>}>
          <CameraPanel cameras={state?.cameras ?? []} connected={Boolean(state?.health.connected)} />
        </Panel>
        <Panel title="场景感知" icon={Crosshair} aside={state?.world_state && <span className="panel-meta mono">{formatNumber(state.world_state.timestamp_s, 3)} s</span>}>
          <WorldPanel world={state?.world_state} />
        </Panel>
      </div>
      <div className="stack">
        <Panel title="下发任务" icon={SquareTerminal}>
          <form className="panel-body form-stack" onSubmit={submit}>
            <label htmlFor="instruction">自然语言指令</label>
            <textarea id="instruction" placeholder="输入机械臂需要执行的任务…" value={instruction} onChange={(event) => setInstruction(event.target.value)} rows={4} required />
            <div className="form-footer">
              <label className="check-label">
                <input type="checkbox" checked={preempt} onChange={(event) => setPreempt(event.target.checked)} />
                抢占执行
              </label>
              <button className="button primary" disabled={blocked || !!action.pending || !instruction.trim()}><Send size={16} />提交任务</button>
            </div>
            <Feedback feedback={action.feedback} />
          </form>
        </Panel>
        <Panel title="任务队列" icon={Workflow} aside={<span className="panel-meta">{missions.length} 项任务</span>}>
          {missions.length ? (
            <ol className="list">
              {missions.map((mission) => <MissionRow key={mission.mission_id} mission={mission} action={action} locked={blocked} />)}
            </ol>
          ) : <Empty icon={Play}>{state ? "暂无任务，提交指令即可开始执行。" : "等待运行时返回任务队列。"}</Empty>}
        </Panel>
      </div>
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

function CameraPanel({ cameras, connected }: { cameras: Camera[]; connected: boolean }) {
  const [selected, setSelected] = useState("");
  const active = cameras.find((camera) => camera.camera_id === selected) ?? cameras[0];
  return (
    <>
      <div className="viewfinder">
        {active ? <CameraFrame key={active.camera_id} camera={active} connected={connected} /> : (
          <Empty icon={VideoOff}>{connected ? "等待相机返回首帧。" : "等待驱动连接与相机画面。"}</Empty>
        )}
      </div>
      {active && (
        <div className="camera-footer">
          <div className="camera-tabs" aria-label="相机视角">
            {cameras.map((camera) => (
              <button type="button" key={camera.camera_id} aria-pressed={camera.camera_id === active.camera_id} onClick={() => setSelected(camera.camera_id)}>
                <CameraIcon size={15} />{camera.camera_id}
              </button>
            ))}
          </div>
          <span className="panel-meta mono">{active.width} × {active.height}</span>
        </div>
      )}
    </>
  );
}

function CameraFrame({ camera, connected }: { camera: Camera; connected: boolean }) {
  const [attempt, setAttempt] = useState(0);
  const [failedUrl, setFailedUrl] = useState("");
  const url = `/api/camera/${segment(camera.camera_id)}/latest.png?observation=${segment(camera.observation_id)}&retry=${attempt}`;
  const failed = failedUrl === url;

  useEffect(() => {
    if (!failed) return;
    const retry = window.setTimeout(() => setAttempt((current) => current + 1), 1500);
    return () => window.clearTimeout(retry);
  }, [failed]);

  return (
    <>
      <img className={failed ? "camera-image hidden-frame" : "camera-image"} src={url} alt={`实时画面 · ${camera.camera_id}`} onError={() => setFailedUrl(url)} />
      {failed && <Empty icon={VideoOff}>暂未取得画面，正在重试。</Empty>}
      {!failed && <span className="frame-indicator"><i />{connected ? "在线观测" : "最近观测"}</span>}
    </>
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
                <h3>{entity.label || id}</h3>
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
