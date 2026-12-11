import { Camera, CircleAlert, Download, LockKeyhole, Play, RefreshCw, Send, Sparkles, SquareStack } from "lucide-react";
import { useEffect, useState } from "react";
import { download, errorMessage, get, post, type JsonRecord } from "./api";
import {
  EverydayActions, EverydayFaultControls, EverydayTelemetry, everydayFeedback, everydayScene,
  type EverydaySnapshot, type WristTelemetry,
} from "./everyday";
import { Panel } from "./ui";

type SceneInfo = { scene_id: string; family: string; cameras: string[]; label?: string; default_seed?: number };
type Catalog = { scenes: SceneInfo[]; ood_dimensions: string[]; safety: Record<string, unknown> };
type Entity = { entity_id: string; color?: string; label?: string; position_m?: number[]; confidence?: number };
type MarkerOverlay = { marker_id: number; camera_id: string; u: number; v: number; radius_px: number };
type CameraInfo = { camera_id: string; width: number; height: number; url: string };
type V13State = EverydaySnapshot & {
  episode_id?: string;
  sim_time_s: number;
  scene_id?: string;
  scene_variant?: string;
  instruction?: string;
  cameras: CameraInfo[];
  entities: Entity[];
  moka_global_ids: number[];
  moka_overlay: MarkerOverlay[];
  mtl: { soft_violation: boolean; open_duration_s: number };
  arm_states: Record<string, { tcp_pose?: number[]; gripper_width_m?: number; holding?: boolean }>;
  active_effects: Record<string, boolean>;
  safety: { hardware_execution_gate: string; real_motion: boolean };
  last_result?: { accepted?: boolean; done?: boolean; message?: string; error_code?: string } | null;
};

const emptyState: V13State = {
  sim_time_s: 0, cameras: [], entities: [], moka_global_ids: [], moka_overlay: [],
  mtl: { soft_violation: false, open_duration_s: 0 }, arm_states: {}, active_effects: {},
  safety: { hardware_execution_gate: "LOCKED", real_motion: false }, last_result: null,
};

const sceneActions: Record<string, { skill: string; label: string; params?: Record<string, unknown> }[]> = {
  default: [{ skill: "SCAN", label: "刷新观测" }, { skill: "PICK", label: "抓红色", params: { color: "red" } }],
  "S-A1": [{ skill: "PICK", label: "抓蓝色", params: { color: "blue" } }, { skill: "PICK", label: "抓红色", params: { color: "red" } }, { skill: "PLACE", label: "入堆叠区", params: { zone_id: "stack_zone" } }],
  "S-A2": [{ skill: "PICK", label: "抓红块", params: { color: "red" } }, { skill: "PLACE", label: "入绿区", params: { zone_id: "green_goal" } }],
  "S-A3": [{ skill: "PICK", label: "抓蓝色", params: { color: "blue" } }, { skill: "ABSTAIN", label: "拒答" }],
  "S-B1": [{ skill: "OPEN_DRAWER", label: "拉开抽屉" }, { skill: "PICK", label: "抓橙色", params: { color: "orange" } }, { skill: "PLACE", label: "放入抽屉", params: { zone_id: "drawer_inside" } }, { skill: "CLOSE_DRAWER", label: "缓闭抽屉" }],
  "S-C1": [{ skill: "TRACK_PICK", label: "动态跟踪抓取", params: { color: "red" } }],
  "S-C2": [{ skill: "OPEN_LID", label: "开盖" }, { skill: "PICK", label: "抓零件A", params: { color: "blue" } }, { skill: "PLACE", label: "A入盒", params: { zone_id: "box_inside" } }, { skill: "CLOSE_LID", label: "关盖" }],
  "S-D1": [{ skill: "BIMANUAL_SORT", label: "双臂分拣" }],
  "S-D2": [{ skill: "BIMANUAL_SUPPORT", label: "扶稳放置" }],
  "S-D3": [{ skill: "BIMANUAL_HANDOVER", label: "MOKA 交接" }],
};

const cameraNames: Record<string, string> = {
  overhead_rgbd: "顶视 RGB-D",
  wrist_rgb: "腕部 RGB",
  left_wrist_rgb: "左腕 RGB",
  right_wrist_rgb: "右腕 RGB",
};

type PendingStep = { episodeId: string; skill: string; simTime: number };

function useStepWristTelemetry(step: PendingStep | null) {
  const [reading, setReading] = useState<{ step: PendingStep; sample: WristTelemetry } | null>(null);

  useEffect(() => {
    if (!step) return;
    let stopped = false;
    let active: AbortController | undefined;
    let nextPoll: number | undefined;
    let lastTime = step.simTime;

    async function poll() {
      if (stopped || !step) return;
      const request = new AbortController();
      active = request;
      const timeout = window.setTimeout(() => request.abort(), 1500);
      try {
        const sample = await get<WristTelemetry>("/api/v13/wrist-telemetry", request.signal);
        if (stopped) return;
        const time = sample.sim_time_s;
        if (sample.episode_id !== step.episodeId || sample.running_skill !== step.skill
          || time == null || !Number.isFinite(time) || time < step.simTime) {
          setReading(null);
        } else if (time >= lastTime) {
          lastTime = time;
          setReading({ step, sample });
        }
      } catch {
        if (!stopped) setReading(null);
      } finally {
        window.clearTimeout(timeout);
        active = undefined;
        if (!stopped) nextPoll = window.setTimeout(() => void poll(), 250);
      }
    }

    void poll();
    return () => {
      stopped = true;
      active?.abort();
      window.clearTimeout(nextPoll);
    };
  }, [step]);

  return reading?.step === step ? reading.sample : null;
}

export function Generalized({ stage }: { stage?: string }) {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [scene, setScene] = useState("S-A1");
  const [seed, setSeed] = useState(2026128100);
  const [ood, setOod] = useState("none");
  const [state, setState] = useState<V13State>(emptyState);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [instruction, setInstruction] = useState("红色方块不要动，其余放到右侧篮子。");
  const [evaluation, setEvaluation] = useState<JsonRecord | null>(null);
  const [pendingStep, setPendingStep] = useState<PendingStep | null>(null);
  const liveWrist = useStepWristTelemetry(pendingStep?.episodeId === state.episode_id ? pendingStep : null);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    void Promise.all([
      get<Catalog>("/api/v13/scenes", signal),
      get<Partial<V13State>>("/api/v13/state", signal),
    ]).then(([scenes, snapshot]) => {
      if (signal.aborted) return;
      setCatalog(scenes);
      setState({ ...emptyState, ...snapshot });
      if (snapshot.scene_id) {
        setScene(snapshot.scene_id);
        setSeed(scenes.scenes.find((entry) => entry.scene_id === snapshot.scene_id)?.default_seed ?? 2026128100);
      }
    }).catch((err: unknown) => {
      if (!signal.aborted) setError(errorMessage(err));
    }).finally(() => {
      if (!signal.aborted) setLoading(false);
    });
    return () => controller.abort();
  }, []);

  async function run(label: string, command: () => Promise<void>) {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await command();
    } catch (err) {
      setError(`${label}失败 · ${errorMessage(err)}`);
    } finally {
      setBusy(false);
    }
  }

  function selectScene(id: string) {
    const selectedSeed = catalog?.scenes.find((entry) => entry.scene_id === id)?.default_seed;
    if (selectedSeed != null) setSeed(selectedSeed);
    else if (everydayScene(scene)) setSeed(2026128100);
    setScene(id);
  }

  async function reset() {
    setEvaluation(null);
    await run("场景启动", async () => {
      setState(await post<V13State>("/api/v13/reset", {
        scene_id: scene, seed, ood_mode: ood, language_variant: 0,
      }));
    });
  }

  async function step(skill: string, params: JsonRecord) {
    await run("场景动作", async () => {
      setEvaluation(null);
      if (state.episode_id && everydayScene(state.scene_id)) {
        setPendingStep({ episodeId: state.episode_id, skill, simTime: state.sim_time_s });
      }
      try {
        setState(await post<V13State>("/api/v13/step", { skill, params }));
      } finally {
        setPendingStep(null);
      }
    });
  }

  async function injectFault(fault: { fault_type: string; label: string }) {
    await run("故障注入", async () => {
      const response = await post<{ state: V13State; result: { applied: boolean; queued?: boolean } }>(
        "/api/v13/fault", { fault_type: fault.fault_type },
      );
      setState(response.state);
      if (response.result.queued) {
        setNotice("已预约，倒水过程中触发");
      } else if (response.result.applied) {
        setNotice(`已注入${fault.label}`);
      } else {
        throw new Error("仿真器未接受故障。");
      }
    });
  }

  const activeEveryday = everydayScene(state.scene_id);
  const sceneReady = Boolean(state.observation_id && state.scene_id === scene);
  const actions = sceneActions[state.scene_id ?? scene] ?? sceneActions.default;
  const byCamera = (cameraId: string) => state.moka_overlay.filter((marker) => marker.camera_id === cameraId);

  return (
    <div className="v13-console">
      <Panel title="场景控制" icon={SquareStack} className="v13-controls" aside={<span className="badge cyan">{catalog?.scenes.length ?? 0} 场景</span>}>
        <div className="v13-control-grid">
          <label className="field">场景
            <select value={scene} onChange={(event) => selectScene(event.target.value)}>
              {(catalog?.scenes ?? []).map((entry) => {
                const label = entry.label ?? everydayScene(entry.scene_id)?.label;
                const legacyArm = entry.family === "dual_arm" ? "双臂" : "单臂";
                return (
                  <option key={entry.scene_id} value={entry.scene_id}>
                    {label ? `${entry.scene_id} ${label}` : `${entry.scene_id} · ${legacyArm}`}
                  </option>
                );
              })}
            </select>
          </label>
          <label className="field">种子<input type="number" value={seed} onChange={(event) => setSeed(Number(event.target.value))} /></label>
          <label className="field">OOD 维度<select value={ood} onChange={(event) => setOod(event.target.value)}><option value="none">无 OOD</option>{(catalog?.ood_dimensions ?? []).map((dimension) => <option key={dimension} value={dimension}>{dimension}</option>)}<option value="ALL">四维全开</option></select></label>
          <button className="button primary" onClick={() => void reset()} disabled={busy || loading}><RefreshCw size={15} />启动 / 重置</button>
        </div>
        {activeEveryday && state.instruction && <p className="v15-instruction">{state.instruction}</p>}
        <div className={activeEveryday ? "v13-actions v15-actions" : "v13-actions"}>
          {activeEveryday
            ? <EverydayActions key={`${state.episode_id}-${state.next_skill}`} state={state}
                busy={busy || !sceneReady} onStep={(skill, params) => void step(skill, params)} />
            : actions.map((action) => (
              <button type="button" className="button compact subtle" key={`${action.skill}-${action.label}`}
                disabled={busy || !sceneReady} onClick={() => void step(action.skill, action.params ?? {})}>
                {action.label}
              </button>
            ))}
          <button type="button" className="button compact subtle" disabled={busy || !sceneReady}
            onClick={() => void run("离线判定", async () => {
              setEvaluation(await post<JsonRecord>("/api/v13/evaluate"));
            })}>离线判定</button>
          {activeEveryday && <button type="button" className="button compact subtle" disabled={busy || !sceneReady}
            onClick={() => void run("导出录像", () => download(
              "/api/v13/export-rerun", `bigsmall-${state.episode_id ?? scene}.rrd`, "GET",
            ))}>
            <Download size={14} aria-hidden />导出 .rrd
          </button>}
        </div>
        {!activeEveryday && <div className="v13-reinstruct">
          <label className="field">中途改口<textarea rows={2} value={instruction} onChange={(event) => setInstruction(event.target.value)} /></label>
          <button type="button" className="button compact" disabled={busy || !sceneReady || !instruction.trim()}
            onClick={() => void run("提交改口", async () => {
              setState(await post<V13State>("/api/v13/reinstruct", { instruction }));
            })}><Send size={14} />提交改口</button>
        </div>}
        {error && <div className="v13-alert red" role="alert"><CircleAlert size={15} />{error}</div>}
        {notice && <div className="v13-alert green" role="status"><Sparkles size={15} />{notice}</div>}
        {state.last_result && <div className={`v13-alert ${state.last_result.accepted ? "green" : "amber"}`}>
          <Sparkles size={15} />{activeEveryday
            ? everydayFeedback(state.last_result.error_code ?? state.last_result.message)
            : state.last_result.message ?? state.last_result.error_code ?? "—"}
        </div>}
        {state.mtl.soft_violation && <div className="v13-alert amber"><CircleAlert size={15} />MTL 软义务告警 · 敞开 {state.mtl.open_duration_s.toFixed(1)} s</div>}
      </Panel>

      {everydayScene(scene) && <EverydayFaultControls state={state} runtimeStage={stage}
        busy={busy || !sceneReady} onInject={(fault) => void injectFault(fault)} />}

      <EverydayTelemetry state={state} liveWrist={liveWrist} />

      <Panel title="实时相机画面" icon={Camera} className="v13-cameras" aside={<span className="panel-meta"><LockKeyhole size={13} />{state.safety.hardware_execution_gate}</span>}>
        <div className="v13-camera-grid">
          {state.cameras.map((camera) => (
            <figure className="v13-camera" key={camera.camera_id}>
              <div className="v13-camera-frame">
                <img src={camera.url} alt={cameraNames[camera.camera_id] ?? camera.camera_id} />
                {byCamera(camera.camera_id).map((marker) => (
                  <span className="v13-marker" key={`${camera.camera_id}-${marker.marker_id}`} style={{ left: `${(marker.u / camera.width) * 100}%`, top: `${(marker.v / camera.height) * 100}%` }}>M{marker.marker_id}</span>
                ))}
              </div>
              <figcaption><span>{cameraNames[camera.camera_id] ?? camera.camera_id}</span><small>{camera.width}×{camera.height}</small></figcaption>
            </figure>
          ))}
          {!state.cameras.length && <div className="v13-empty">启动场景后显示顶视和腕部画面。</div>}
        </div>
      </Panel>

      <Panel title="在线实体与本体状态" icon={Play} className="v13-observability">
        <div className="v13-two-col">
          <div>
            <h3>在线实体 <small>{state.entities.length}</small></h3>
            <ul className="v13-entities">
              {state.entities.map((entity) => <li key={entity.entity_id}><span className={`v13-dot ${entity.color ?? ""}`} />{entity.label ?? entity.entity_id}<small>{entity.position_m?.map((value) => value.toFixed(3)).join(", ")}</small></li>)}
              {!state.entities.length && <li className="muted">暂无在线实体；可刷新观测。</li>}
            </ul>
          </div>
          <div>
            <h3>双臂/夹爪</h3>
            <ul className="v13-entities">
              {Object.entries(state.arm_states).map(([arm, value]) => <li key={arm}>{arm}<small>TCP {value.tcp_pose?.map((item) => item.toFixed(3)).join(", ")} · 开口 {value.gripper_width_m?.toFixed(3)} m</small></li>)}
              <li>MOKA ID<small>{state.moka_global_ids.join(", ") || "—"}</small></li>
              <li>仿真时间<small>{state.sim_time_s.toFixed(2)} s</small></li>
            </ul>
          </div>
        </div>
        {evaluation && <pre className="v13-eval">{JSON.stringify(evaluation, null, 2)}</pre>}
      </Panel>
    </div>
  );
}
