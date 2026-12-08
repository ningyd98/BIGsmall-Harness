import { Camera, CircleAlert, LockKeyhole, Play, RefreshCw, Send, Sparkles, SquareStack } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { post } from "./api";
import { Panel } from "./ui";

type SceneInfo = { scene_id: string; family: string; cameras: string[] };
type Catalog = { scenes: SceneInfo[]; ood_dimensions: string[]; safety: Record<string, unknown> };
type Entity = { entity_id: string; color?: string; label?: string; position_m?: number[]; confidence?: number };
type MarkerOverlay = { marker_id: number; camera_id: string; u: number; v: number; radius_px: number };
type CameraInfo = { camera_id: string; width: number; height: number; url: string };
type V13State = {
  observation_id?: string;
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

export function Generalized() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [scene, setScene] = useState("S-A1");
  const [seed, setSeed] = useState(2026128100);
  const [ood, setOod] = useState("none");
  const [state, setState] = useState<V13State>(emptyState);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [instruction, setInstruction] = useState("红色方块不要动，其余放到右侧篮子。");
  const [evaluation, setEvaluation] = useState<Record<string, unknown> | null>(null);

  const load = useCallback(async () => {
    const response = await fetch("/api/v13/scenes");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    setCatalog(await response.json() as Catalog);
  }, []);

  useEffect(() => { void load().catch((err: Error) => setError(err.message)); }, [load]);

  async function callState(path: string, body: Record<string, unknown>, label: string) {
    setBusy(true); setError(null);
    try {
      const response = await post(path, body) as unknown as V13State;
      setState(response);
      if (label === "evaluate") setEvaluation(response as unknown as Record<string, unknown>);
    } catch (err) {
      setError(`${label}失败：${err instanceof Error ? err.message : String(err)}`);
    } finally { setBusy(false); }
  }

  async function reset() {
    setBusy(true); setError(null); setEvaluation(null);
    try {
      const response = await post("/api/v13/reset", { scene_id: scene, seed, ood_mode: ood, language_variant: 0 }) as unknown as V13State;
      setState(response);
    } catch (err) { setError(`场景启动失败：${err instanceof Error ? err.message : String(err)}`); }
    finally { setBusy(false); }
  }

  async function step(skill: string, params: Record<string, unknown>) {
    await callState("/api/v13/step", { skill, params }, skill);
  }

  async function evaluate() {
    setBusy(true); setError(null);
    try {
      const response = await fetch("/api/v13/evaluate", { method: "POST" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      setEvaluation(await response.json() as Record<string, unknown>);
    } catch (err) { setError(`离线判定失败：${err instanceof Error ? err.message : String(err)}`); }
    finally { setBusy(false); }
  }

  const actions = sceneActions[scene] ?? sceneActions.default;
  const byCamera = (cameraId: string) => state.moka_overlay.filter((marker) => marker.camera_id === cameraId);

  return (
    <div className="v13-console">
      <Panel title="Core 9 泛化场景" icon={SquareStack} className="v13-controls" aside={<span className="badge cyan">{catalog?.scenes.length ?? 0} 场景</span>}>
        <div className="v13-control-grid">
          <label className="field">场景<select value={scene} onChange={(event) => setScene(event.target.value)}>{(catalog?.scenes ?? []).map((entry) => <option key={entry.scene_id} value={entry.scene_id}>{entry.scene_id} · {entry.family === "dual_arm" ? "双臂" : "单臂"}</option>)}</select></label>
          <label className="field">种子<input type="number" value={seed} onChange={(event) => setSeed(Number(event.target.value))} /></label>
          <label className="field">OOD 维度<select value={ood} onChange={(event) => setOod(event.target.value)}><option value="none">无 OOD</option>{(catalog?.ood_dimensions ?? []).map((dimension) => <option key={dimension} value={dimension}>{dimension}</option>)}<option value="ALL">四维全开</option></select></label>
          <button className="button primary" onClick={() => void reset()} disabled={busy}><RefreshCw size={15} />启动 / 重置</button>
        </div>
        <div className="v13-actions">
          {actions.map((action) => <button className="button compact subtle" key={`${action.skill}-${action.label}`} disabled={busy} onClick={() => void step(action.skill, action.params ?? {})}>{action.label}</button>)}
          <button className="button compact subtle" disabled={busy} onClick={() => void evaluate()}>离线判定</button>
        </div>
        <div className="v13-reinstruct">
          <label className="field">中途改口<textarea rows={2} value={instruction} onChange={(event) => setInstruction(event.target.value)} /></label>
          <button className="button compact" disabled={busy || !instruction.trim()} onClick={() => void callState("/api/v13/reinstruct", { instruction }, "reinstruction")}><Send size={14} />提交改口</button>
        </div>
        {error && <div className="v13-alert red"><CircleAlert size={15} />{error}</div>}
        {state.last_result && <div className={`v13-alert ${state.last_result.accepted ? "green" : "amber"}`}><Sparkles size={15} />{state.last_result.message ?? state.last_result.error_code ?? "—"}</div>}
        {state.mtl.soft_violation && <div className="v13-alert amber"><CircleAlert size={15} />MTL 软义务告警 · 敞开 {state.mtl.open_duration_s.toFixed(1)} s</div>}
      </Panel>

      <Panel title="三视角实时画面" icon={Camera} className="v13-cameras" aside={<span className="panel-meta"><LockKeyhole size={13} />{state.safety.hardware_execution_gate}</span>}>
        <div className="v13-camera-grid">
          {state.cameras.map((camera) => (
            <figure className="v13-camera" key={camera.camera_id}>
              <div className="v13-camera-frame">
                <img src={camera.url} alt={camera.camera_id} />
                {byCamera(camera.camera_id).map((marker) => (
                  <span className="v13-marker" key={`${camera.camera_id}-${marker.marker_id}`} style={{ left: `${(marker.u / camera.width) * 100}%`, top: `${(marker.v / camera.height) * 100}%` }}>M{marker.marker_id}</span>
                ))}
              </div>
              <figcaption><span>{camera.camera_id}</span><small>{camera.width}×{camera.height}</small></figcaption>
            </figure>
          ))}
          {!state.cameras.length && <div className="v13-empty">启动场景后显示 overhead + wrist 画面。</div>}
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
