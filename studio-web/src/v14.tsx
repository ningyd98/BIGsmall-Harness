import { Activity, Cpu, Radio, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { Panel } from "./ui";

type V14Status = {
  cameras: { camera_id: string; seq: number }[];
  metrics: Record<string, unknown>;
  router: { method: string; local_autonomy: number; decisions: unknown[] };
  safety_shield_enabled: boolean;
  api_cost_usd: number;
  completed_steps: unknown[];
  hardware_execution_gate: string;
};

const empty: V14Status = {
  cameras: [], metrics: {}, router: { method: "M8_adaptive_router", local_autonomy: 0, decisions: [] },
  safety_shield_enabled: true, api_cost_usd: 0, completed_steps: [], hardware_execution_gate: "LOCKED",
};

export function V14({ refresh }: { refresh?: () => void }) {
  const [status, setStatus] = useState<V14Status>(empty);
  const [message, setMessage] = useState("等待 v1.4 运行时状态。");
  const [mode, setMode] = useState("M8_adaptive_router");
  const [shield, setShield] = useState(true);

  async function load() {
    try {
      const response = await fetch("/api/v14/status");
      if (response.ok) setStatus(await response.json() as V14Status);
    } catch {
      setMessage("Studio 后端未连接。");
    }
  }
  useEffect(() => { void load(); const timer = setInterval(() => void load(), 3000); return () => clearInterval(timer); }, []);

  async function postJson(path: string, payload: unknown) {
    const response = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    setMessage(response.ok ? "操作已提交。" : `操作失败：HTTP ${response.status}`);
    await load(); refresh?.();
  }

  return (
    <div className="stack">
      <Panel title="v1.4 全栈可观测台" icon={Activity} aside={<span className="badge cyan">7864 · SIM</span>}>
        <div className="panel-body form-stack">
          <p className="muted-text">{message}</p>
          <div className="lab-control-grid">
            <fieldset className="lab-fieldset"><legend><Cpu size={15}/>路由器</legend>
              <select value={mode} onChange={(e) => setMode(e.target.value)}>
                <option value="M_edge_local">M_edge_local</option>
                <option value="M7_zs_full">M7_zs_full</option>
                <option value="M8_adaptive_router">M8_adaptive_router</option>
                <option value="M2_periodic_b0">M2_periodic_b0</option>
              </select>
              <button className="button primary compact" onClick={() => void postJson("/api/v14/router", { method: mode })}>切换策略</button>
              <p className="mono">local autonomy: {(status.router.local_autonomy * 100).toFixed(1)}% · decisions: {status.router.decisions.length}</p>
            </fieldset>
            <fieldset className="lab-fieldset"><legend><ShieldCheck size={15}/>安全与故障</legend>
              <label className="check-label"><input type="checkbox" checked={shield} onChange={(e) => { setShield(e.target.checked); void postJson("/api/v14/shield", { enabled: e.target.checked }); }} /> SafetyShield</label>
              <button className="button warning compact" onClick={() => void postJson("/api/v14/fault", { fault_type: "TARGET_MOTION", parameters: { speed_m_s: 0.03, direction_y: 1, duration_s: 1.0 } })}>推偏目标物</button>
              <button className="button subtle compact" onClick={() => void postJson("/api/v14/fault", { fault_type: "OBJECT_SLIP" })}>模拟抓取滑移</button>
              <button className="button subtle compact" onClick={() => void postJson("/api/v14/fault", { network_rtt_ms: 600, network_loss_rate: 0.05, pause_world_during_thinking: false })}>短暂切断云端</button>
              <button className="button subtle compact" onClick={() => void postJson("/api/v14/contact/S-E1", {})}>S-E1 销孔 5 seeds</button>
            </fieldset>
          </div>
          <div className="lab-control-grid">
            <div className="v13-eval">GATE: {status.hardware_execution_gate} · API: ${status.api_cost_usd.toFixed(4)}<br/>STEP LEDGER: {status.completed_steps.length} 条</div>
            <div className="v13-eval">CAMERAS: {status.cameras.map((c) => c.camera_id).join(", ") || "—"}<br/>METRICS: {JSON.stringify(status.metrics).slice(0, 180)}</div>
          </div>
        </div>
      </Panel>
      <Panel title="实时路由决策流" icon={Radio}>
        <div className="panel-body"><ol className="signal-list">{status.router.decisions.slice(-5).map((decision, index) => <li key={index}><span className="mono">{JSON.stringify(decision)}</span></li>)}</ol></div>
      </Panel>
    </div>
  );
}
