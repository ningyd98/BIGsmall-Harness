import { CircuitBoard, Clipboard, Database, FileCode2, HardDrive, RefreshCw, Server } from "lucide-react";
import type { JsonRecord, ModelStatus, StudioState } from "./api";
import { useAction, useResource } from "./live";
import { clockLabels, Empty, ErrorNotice, Feedback, formatNumber, Panel, RecordDetails, StageName } from "./ui";

export function System({ state }: { state: StudioState | null }) {
  const drivers = useResource<{ drivers: (JsonRecord & { driver_id: string })[] }>("/api/drivers");
  const copy = useAction();
  const health = state?.health;
  return (
    <div className="workspace-grid equal">
      <div className="stack">
        <ModelsPanel state={state} />
        <Panel title="应用配置" icon={FileCode2}>
          {state ? (
            <div className="panel-body form-stack">
              <strong>{state.app.name}</strong>
              {state.app.description && <p className="muted-text">{state.app.description}</p>}
              <RecordDetails title="查看 AppSpec" value={state.app} />
            </div>
          ) : <Empty>等待运行时提供 AppSpec。</Empty>}
        </Panel>
        <Panel title="ICL 冻结知识包" icon={Database}>
          {state?.icl ? (
            <div className="panel-body form-stack">
              <strong>{state.icl.package_id}</strong>
              <div className="field">SHA-256 <code className="hash">{state.icl.manifest_sha256}</code></div>
              {navigator.clipboard && <div><button className="button subtle compact" disabled={!!copy.pending} onClick={() => {
                const hash = state.icl?.manifest_sha256;
                if (hash) void copy.run("copy", () => navigator.clipboard.writeText(hash), "已复制 SHA-256。");
              }}><Clipboard size={15} />复制摘要</button></div>}
              <Feedback feedback={copy.feedback} />
            </div>
          ) : <Empty icon={Database}>{state ? "此应用未挂载 ICL 冻结知识包。" : "等待运行时提供知识包状态。"}</Empty>}
        </Panel>
      </div>
      <div className="stack">
        <Panel title="当前驱动健康检查" icon={CircuitBoard}>
          {health && state ? (
            <div className="panel-body form-stack">
              <dl className="definition-list">
                <dt>驱动</dt><dd className="mono">{state.driver.driver_id}</dd>
                <dt>连接状态</dt><dd><span className={`badge ${health.connected ? "green" : "red"}`}><i />{health.connected ? "已连接" : "未连接"}</span></dd>
                <dt>运行阶段</dt><dd><StageName value={health.stage} /></dd>
                <dt>时钟域</dt><dd>{clockLabels[health.clock_domain] ?? health.clock_domain}</dd>
                <dt>看门狗</dt><dd>{health.watchdog_ok === undefined ? "—" : health.watchdog_ok ? "健康" : "异常"}</dd>
                <dt>最近心跳</dt><dd className="mono">{formatNumber(health.last_heartbeat_s, 3)} s</dd>
                <dt>急停锁定</dt><dd>{health.estop_active ? "已锁定" : "未锁定"}</dd>
              </dl>
              <RecordDetails title="驱动能力" value={state.driver} />
              <RecordDetails title="完整健康数据" value={health} />
            </div>
          ) : <Empty>等待运行时提供驱动健康状态。</Empty>}
        </Panel>
        <Panel title="可用驱动" icon={HardDrive} aside={<button className="icon-button" type="button" aria-label="刷新驱动列表" onClick={drivers.reload}><RefreshCw size={15} /></button>}>
          <ErrorNotice error={drivers.error} retry={drivers.reload} />
          {drivers.data?.drivers.length ? (
            <ul className="list">
              {drivers.data.drivers.map((driver) => <li className="list-row" key={driver.driver_id}><strong className="mono">{driver.driver_id}</strong><RecordDetails title="注册信息" value={driver} /></li>)}
            </ul>
          ) : !drivers.error && <Empty>{drivers.loading ? "正在读取驱动列表…" : "暂无可用驱动。"}</Empty>}
        </Panel>
      </div>
    </div>
  );
}

function ModelsPanel({ state }: { state: StudioState | null }) {
  const models = useResource<ModelStatus>(state ? "/api/models" : null);
  const profiles = models.data?.profiles ?? state?.models.profiles ?? [];
  const cloud = profiles.some(({ tier }) => tier === "cloud");
  const degraded = state?.models.cloud_degraded ?? models.data?.cloud_degraded;
  const timeouts = state?.models.consecutive_timeouts ?? models.data?.consecutive_timeouts;

  return (
    <Panel title="规划模型健康" icon={Server} aside={<button className="icon-button" type="button" aria-label="重新探测模型" onClick={models.reload} disabled={!state || models.loading}><RefreshCw size={15} /></button>}>
      <ErrorNotice error={models.error} retry={models.reload} />
      {profiles.length > 0 ? (
        <>
          {cloud && <div className="panel-body">
            <p className="row-between"><span>云端熔断 · 连续超时 {formatNumber(timeouts, 0)} 次</span><span className={`badge ${degraded ? "amber" : "green"}`}>{degraded ? "已降级" : "正常"}</span></p>
          </div>}
          <ul className="list">
            {profiles.map((profile, index) => (
              <li className="list-row" key={`${profile.tier}:${profile.model}:${index}`}>
                <div className="row-between"><strong className="mono">{profile.model || "离线配置"}</strong><span className={`badge ${profile.available === undefined ? "muted" : profile.available ? "green" : "red"}`}>{profile.available === undefined ? "待探测" : profile.available ? "可用" : "不可用"}</span></div>
                <p className="muted-text">{profile.tier === "cloud" ? "云端" : "本地边端"}{profile.provider === "ollama" && " · Ollama"}{profile.probe_latency_ms != null && ` · 探测 ${formatNumber(profile.probe_latency_ms, 1)} ms`}{profile.last_latency_ms != null && ` · 最近调用 ${formatNumber(profile.last_latency_ms, 0)} ms`}</p>
                {profile.error && <p className="muted-text">{profile.error}</p>}
              </li>
            ))}
          </ul>
        </>
      ) : !models.error && <Empty>{models.loading ? "正在探测模型…" : "当前应用未配置规划模型。"}</Empty>}
    </Panel>
  );
}
