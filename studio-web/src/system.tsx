import { CircuitBoard, Clipboard, Database, FileCode2, HardDrive, RefreshCw } from "lucide-react";
import type { JsonRecord, StudioState } from "./api";
import { useAction, useResource } from "./live";
import { clockLabels, Empty, ErrorNotice, Feedback, formatNumber, Panel, RecordDetails, StageName } from "./ui";

export function System({ state }: { state: StudioState | null }) {
  const drivers = useResource<{ drivers: (JsonRecord & { driver_id: string })[] }>("/api/drivers");
  const copy = useAction();
  const health = state?.health;
  return (
    <div className="workspace-grid equal">
      <div className="stack">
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
