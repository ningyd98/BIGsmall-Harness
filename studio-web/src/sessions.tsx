import { Archive, Clock, Download, FileText, ListOrdered, RefreshCw } from "lucide-react";
import { useState } from "react";
import { download, segment, type SessionInfo, type StudioEvent } from "./api";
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
      {selected ? <SessionTimeline key={selected.session_id} session={selected} liveEvents={liveEvents} /> : <Panel title="事件时间轴" icon={ListOrdered}><Empty>选择会话后可查看事件并导出。</Empty></Panel>}
    </div>
  );
}

function SessionTimeline({ session, liveEvents }: { session: SessionInfo; liveEvents: StudioEvent[] }) {
  const id = session.session_id;
  const base = `/api/sessions/${segment(id)}`;
  const timeline = useResource<{ events: StudioEvent[] }>(`${base}/events`);
  const actions = useAction();
  const eventMap = new Map((timeline.data?.events ?? []).map((event) => [event.sequence, event]));
  for (const event of liveEvents) {
    if (event.session_id === id) eventMap.set(event.sequence, event);
  }
  const events = [...eventMap.values()].sort((a, b) => a.sequence - b.sequence);

  return (
    <Panel title="事件时间轴" icon={ListOrdered} aside={<button className="icon-button" type="button" aria-label="刷新会话事件" onClick={timeline.reload}><RefreshCw size={15} /></button>}>
      <div className="panel-body session-actions">
        <div className="button-row">
          <button className="button subtle" disabled={!!actions.pending} onClick={() => {
            void actions.run("html", () => download(`${base}/export-html`, `${id}.html`), "已生成离线 HTML。");
          }}><FileText size={16} />导出 HTML</button>
          <button className="button subtle" disabled={!!actions.pending} onClick={() => {
            void actions.run("rerun", () => download(`${base}/export-rerun`, `${id}.rrd`), "已生成 Rerun 记录。");
          }}><Download size={16} />下载 .rrd</button>
        </div>
        <Feedback feedback={actions.feedback} />
        <ErrorNotice error={timeline.error} retry={timeline.reload} />
      </div>
      {events.length ? (
        <ol className="timeline">
          {events.map((event) => (
            <li key={event.sequence}>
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
