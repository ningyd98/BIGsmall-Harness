import { useEffect, useState, type FormEvent } from "react";
import { CircuitBoard, Clipboard, Cloud, Database, FileCode2, HardDrive, RefreshCw, RotateCcw, Server, Trash2 } from "lucide-react";
import { post, type JsonRecord, type ModelStatus, type StudioState } from "./api";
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
                <dt>连接状态</dt><dd><span className={`badge ${health.connected ? "green" : "red"}`}>{health.connected ? "已连接" : "未连接"}</span></dd>
                <dt>发布阶段</dt><dd><StageName value={health.stage} /></dd>
                <dt>时钟域</dt><dd>{clockLabels[health.clock_domain] ?? health.clock_domain}</dd>
                <dt>急停状态</dt><dd><span className={`badge ${health.estop_active ? "red" : "green"}`}>{health.estop_active ? "急停锁定" : "解除"}</span></dd>
                {health.watchdog_ok !== undefined && <><dt>看门狗</dt><dd>{health.watchdog_ok ? "正常" : "异常"}</dd></>}
                <dt>最近心跳</dt><dd className="mono">{formatNumber(health.last_heartbeat_s, 3)} s</dd>
              </dl>
              {Boolean(health.details) && <RecordDetails title="健康详情" value={health.details} />}
            </div>
          ) : <Empty icon={CircuitBoard}>等待运行时返回驱动健康状态。</Empty>}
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
  const action = useAction(models.reload);
  const profiles = models.data?.profiles ?? state?.models.profiles ?? [];
  const cloudProfile = profiles.find(({ tier }) => tier === "cloud");
  const degraded = state?.models.cloud_degraded ?? models.data?.cloud_degraded;
  const timeouts = state?.models.consecutive_timeouts ?? models.data?.consecutive_timeouts;
  const currentTier = models.data?.current_tier ?? state?.models.current_tier;

  const [baseUrl, setBaseUrl] = useState("https://api.openai.com/v1");
  const [modelName, setModelName] = useState("gpt-4o-mini");
  const [apiKey, setApiKey] = useState("");
  const [supportsVision, setSupportsVision] = useState(true);
  const [initialized, setInitialized] = useState(false);

  useEffect(() => {
    if (!initialized && cloudProfile) {
      if (cloudProfile.base_url) setBaseUrl(cloudProfile.base_url);
      if (cloudProfile.model) setModelName(cloudProfile.model);
      setSupportsVision(cloudProfile.supports_vision ?? true);
      setInitialized(true);
    }
  }, [cloudProfile, initialized]);

  function saveCloud(event: FormEvent) {
    event.preventDefault();
    const trimmedUrl = baseUrl.trim();
    const trimmedModel = modelName.trim();
    if (!trimmedUrl || !trimmedModel) return;
    const payload: JsonRecord = {
      provider: "openai_compatible",
      base_url: trimmedUrl,
      model: trimmedModel,
      supports_vision: supportsVision,
      timeout_s: 30,
      max_latency_ms: 25000,
    };
    if (apiKey.trim()) {
      payload.api_key = apiKey.trim();
    }
    void action.run(
      "cloud-save",
      async () => {
        await post<ModelStatus>("/api/models/cloud", payload);
        setApiKey("");
      },
      "已更新云端大模型配置并完成连通探测（密钥仅保存在内存）。",
    );
  }

  return (
    <Panel title="云边规划模型与接入" icon={Server} aside={<button className="icon-button" type="button" aria-label="重新探测模型" onClick={models.reload} disabled={!state || models.loading}><RefreshCw size={15} /></button>}>
      <ErrorNotice error={models.error} retry={models.reload} />
      {profiles.length > 0 ? (
        <>
          <div className="panel-body form-stack">
            <p className="row-between">
              <span>当前活动层级 · <strong>{currentTier === "cloud" ? "云端优先" : currentTier === "edge" ? "本地边端" : "离线规则"}</strong></span>
              {cloudProfile && <span className={`badge ${degraded ? "amber" : cloudProfile.available ? "green" : "muted"}`}>{degraded ? `云端已降级（超时 ${formatNumber(timeouts, 0)} 次）` : cloudProfile.available ? "云端在线" : "云端待配置"}</span>}
            </p>
            {degraded && <div>
              <button className="button subtle compact" type="button" disabled={!!action.pending} onClick={() => void action.run("reset-circuit", () => post<ModelStatus>("/api/models/cloud/reset-circuit"), "已重置云端熔断状态，恢复云端优先路由。")}>
                <RotateCcw size={14} />恢复云端路由
              </button>
            </div>}
          </div>
          <ul className="list">
            {profiles.map((profile, index) => (
              <li className="list-row" key={`${profile.tier}:${profile.model}:${index}`}>
                <div className="row-between">
                  <strong className="mono">{profile.model || "离线配置"}</strong>
                  <span className={`badge ${profile.available === undefined ? "muted" : profile.available ? "green" : "red"}`}>{profile.available === undefined ? "待探测" : profile.available ? "可用" : "不可用"}</span>
                </div>
                <p className="muted-text">
                  {profile.tier === "cloud" ? "云端大模型" : "本地边端"}
                  {profile.provider === "ollama" && " · Ollama"}
                  {profile.supports_vision && " · 视觉"}
                  {profile.tier === "cloud" && (profile.api_key_configured ? " · 密钥已就绪" : " · 未配密钥")}
                  {profile.probe_latency_ms != null && ` · 探测 ${formatNumber(profile.probe_latency_ms, 1)} ms`}
                  {profile.last_latency_ms != null && ` · 最近调用 ${formatNumber(profile.last_latency_ms, 0)} ms`}
                </p>
                {profile.base_url && <p className="muted-text mono">{profile.base_url}</p>}
                {profile.error && <p className="muted-text">{profile.error}</p>}
              </li>
            ))}
          </ul>
        </>
      ) : !models.error && <Empty>{models.loading ? "正在探测模型…" : "当前应用未配置规划模型。"}</Empty>}

      {state && (
        <form className="panel-body form-stack" onSubmit={saveCloud}>
          <strong><Cloud size={15} style={{ verticalAlign: "text-bottom", marginRight: 6 }} />接入云端 OpenAI 兼容大模型（免重启）</strong>
          <p className="muted-text">支持 OpenAI / DeepSeek / 通义千问 DashScope / Gemini 兼容端点 / 中转站；密钥仅驻留服务端内存，不写磁盘也不回传浏览器。超时或断网时自动降级到本地 Ollama。</p>
          <label className="field">
            <span>云端 Base URL</span>
            <input type="url" value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} placeholder="https://api.openai.com/v1" required />
          </label>
          <label className="field">
            <span>云端模型名</span>
            <input type="text" value={modelName} onChange={(e) => setModelName(e.target.value)} placeholder="例如 gpt-4o / qwen-vl-max / deepseek-chat" required />
          </label>
          <label className="field">
            <span>API Key（留空则沿用服务端 OPENAI_API_KEY）</span>
            <input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)} placeholder="sk-..." autoComplete="off" />
          </label>
          <label className="checkbox">
            <input type="checkbox" checked={supportsVision} onChange={(e) => setSupportsVision(e.target.checked)} />
            <span>支持多模态视觉（随指令上传当前在线相机帧）</span>
          </label>
          <div className="button-row">
            <button className="button primary compact" type="submit" disabled={!!action.pending}>
              <Cloud size={14} />{action.pending === "cloud-save" ? "正在探测…" : "启用并测试云端"}
            </button>
            {cloudProfile && (
              <button className="button subtle compact" type="button" disabled={!!action.pending} onClick={() => void action.run("cloud-clear", () => post<ModelStatus>("/api/models/cloud/clear"), "已清除云端配置并切回纯本地边端模式。")}>
                <Trash2 size={14} />切回纯本地
              </button>
            )}
          </div>
          <Feedback feedback={action.feedback} dismiss={action.clearFeedback} />
        </form>
      )}
    </Panel>
  );
}
