import { Archive, Clock, Database, Download, FileText, ListOrdered, Play, RefreshCw } from "lucide-react";
import { useState } from "react";
import { download, post, segment, type SessionInfo, type StudioEvent } from "./api";
import { useAction, useResource } from "./live";
import { Empty, ErrorNotice, eventLabels, Feedback, formatDate, Panel, RecordDetails } from "./ui";

export function Sessions({ liveEvents }: { liveEvents: StudioEvent[] }) {
  const sessions = useResource<{ sessions: SessionInfo[] }>("/api/sessions");
  const [selectedId, setSelectedId] = useState("");
  const available = sessions.data?.sessions ?? [];
  const selected = available.find((session) => session.session_id === selectedId) ?? available[0];

  return (
    <div className="workspace-grid session-grid">
      <Panel title="历史会话" icon={Archive} aside={<button className="icon-button" type="button" aria-label="刷新会话列表" onClick={sessions.reload}><RefreshCw size={15} /></button>}>
        <ErrorNotice error={sessions.error} retry={sessions.reload} />
        {available.length ? (
          <ul className="session-list">
            {available.map((session) => (
              <li key={session.session_id}>
                <button className={session.session_id === selected?.session_id ? "selected" : ""} aria-pressed={session.session_id === selected?.session_id} onClick={() => setSelectedId(session.session_id)}>
                  <strong className="mono">{session.session_id}</strong>
                  <span>{session.active ? "当前会话 · " : ""}{formatDate(new Date(session.modified_at_s * 1000).toISOString())}</span>
                </button>
              </li>
            ))}
          </ul>
        ) : !sessions.error && <Empty icon={Archive}>{sessions.loading ? "正在读取会话列表…" : "暂无已记录会话。"}</Empty>}
      </Panel>
      {selected ? <SessionTimeline key={selected.session_id} session={selected} liveEvents={liveEvents} onReproduced={(id) => { sessions.reload(); setSelectedId(id); }} /> : <Panel title="事件时间轴" icon={ListOrdered}><Empty>选择会话后可查看事件并导出。</Empty></Panel>}
    </div>
  );
}

type Inspection = {
  first_failure: StudioEvent | null;
  first_g3_block: StudioEvent | null;
  first_safety_block: StudioEvent | null;
};

function SessionTimeline({ session, liveEvents, onReproduced }: {
  session: SessionInfo;
  liveEvents: StudioEvent[];
  onReproduced: (sessionId: string) => void;
}) {
  const id = session.session_id;
  const base = `/api/sessions/${segment(id)}`;
  const timeline = useResource<{ events: StudioEvent[] }>(`${base}/events`);
  const inspection = useResource<Inspection>(`${base}/inspect`);
  const actions = useAction();
  const [reproducedId, setReproducedId] = useState("");
  const eventMap = new Map((timeline.data?.events ?? []).map((event) => [event.sequence, event]));
  for (const event of liveEvents) {
    if (event.session_id === id) eventMap.set(event.sequence, event);
  }
  const events = [...eventMap.values()].sort((a, b) => a.sequence - b.sequence);
  const incidents = [
    { label: "首次失败", event: inspection.data?.first_failure },
    { label: "首次 G3 拦截", event: inspection.data?.first_g3_block },
    { label: "首次安全拦截", event: inspection.data?.first_safety_block },
  ];
  const eventId = (sequence: number) => `session-${id}-event-${sequence}`;

  function focusEvent(sequence: number) {
    const entry = document.getElementById(eventId(sequence));
    entry?.focus({ preventScroll: true });
    entry?.scrollIntoView({ block: "center" });
  }

  return (
    <Panel title="事件时间轴" icon={ListOrdered} aside={<button className="icon-button" type="button" aria-label="刷新会话事件" onClick={() => { timeline.reload(); inspection.reload(); }}><RefreshCw size={15} /></button>}>
      <div className="panel-body session-actions">
        <div className="button-row">
          <button className="button primary" disabled={!!actions.pending} onClick={() => {
            void actions.run("repro", async () => {
              const result = await post<{ session_id: string }>(`${base}/sim-repro`);
              setReproducedId(result.session_id);
            }, "已生成本地仿真复现会话。");
          }}><Play size={16} />{actions.pending === "repro" ? "正在复现…" : "仿真复现"}</button>
          <button className="button subtle" disabled={!!actions.pending} onClick={() => {
            void actions.run("dataset", () => download(`${base}/export-lerobot`, `${id}-lerobot.zip`), "已导出 LeRobot 数据集。");
          }}><Database size={16} />导出 LeRobot</button>
          <button className="button subtle" disabled={!!actions.pending} onClick={() => {
            void actions.run("reflect", () => download(`${base}/reflect`, `${id}-reflection.md`), "已生成反思草稿。");
          }}><FileText size={16} />下载反思</button>
          <button className="button subtle" disabled={!!actions.pending} onClick={() => {
            void actions.run("html", () => download(`${base}/export-html`, `${id}.html`), "已生成离线 HTML。");
          }}><FileText size={16} />导出 HTML</button>
          <button className="button subtle" disabled={!!actions.pending} onClick={() => {
            void actions.run("rerun", () => download(`${base}/export-rerun`, `${id}.rrd`), "已生成 Rerun 记录。");
          }}><Download size={16} />下载 .rrd</button>
        </div>
        {reproducedId && <button className="button subtle" type="button" onClick={() => onReproduced(reproducedId)}>打开复现会话</button>}
        {incidents.some(({ event }) => event) && (
          <div className="chip-row">
            {incidents.map(({ label, event }) => event && (
              <button className="badge amber" key={label} type="button" disabled={!eventMap.has(event.sequence)} onClick={() => focusEvent(event.sequence)}>
                {label} · #{event.sequence}
              </button>
            ))}
          </div>
        )}
        <Feedback feedback={actions.feedback} />
        <ErrorNotice error={timeline.error} retry={timeline.reload} />
        <ErrorNotice error={inspection.error} retry={inspection.reload} />
      </div>
      {events.length ? (
        <ol className="timeline">
          {events.map((event) => (
            <li key={event.sequence} id={eventId(event.sequence)} tabIndex={-1}>
              <div className="row-between"><strong>{event.type === "estop" && event.payload.active === false ? "急停已复位" : eventLabels[event.type] ?? event.type}</strong><time><Clock size={13} />{formatDate(event.timestamp_utc)}</time></div>
              <p className="id-line mono">#{event.sequence}{event.mission_id && ` · ${event.mission_id}`}</p>
              <RecordDetails title="事件数据" value={event.payload} />
            </li>
          ))}
        </ol>
      ) : !timeline.error && <Empty>{timeline.loading ? "正在读取会话事件…" : "此会话暂无事件。"}</Empty>}
    </Panel>
  );
}
