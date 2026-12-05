import { GitBranch } from "lucide-react";
import { useId } from "react";
import type { Mission, ModelProfile, StudioEvent } from "./api";
import { Empty, formatNumber, Panel, skillName, StatusBadge } from "./ui";

type PlanStep = { step_id: string; skill_name: string; depends_on: string[] };
type Plan = {
  steps: PlanStep[];
  planner_source?: string;
  model_name?: string | null;
  reasoning_summary?: string;
  latency_ms?: number;
  tokens?: number;
  repair_attempts?: number;
};

type StepState = { status: string; g3Blocks: number; g4Recoveries: number; committed: boolean };
const sources: Record<string, [string, string]> = {
  cloud_llm: ["云端模型", "cyan"],
  edge_llm: ["本地边端", "green"],
  route_fallback: ["规则路由", "amber"],
  direct_skill: ["直接调用技能", "muted"],
};
const activeStatuses = new Set(["RUNNING", "WAITING_HITL"]);

export function MissionPlan({ missions, events, models }: { missions: Mission[]; events: StudioEvent[]; models: ModelProfile[] }) {
  const mission = missions.find(({ status }) => activeStatuses.has(status))
    ?? missions.find(({ status, mission_id }) => status === "PAUSED" && events.some((event) => event.mission_id === mission_id && event.type === "mission_plan"))
    ?? missions.at(-1);
  const history = mission ? events.filter(({ mission_id }) => mission_id === mission.mission_id) : [];
  const source = history.find(({ type }) => type === "mission_plan");
  const plan = source?.payload as Plan | undefined;
  const [label, tone] = sources[plan?.planner_source ?? ""] ?? ["来源未记录", "muted"];
  const tier = plan?.planner_source === "cloud_llm" ? "cloud" : "edge";
  const profile = models.find((item) => item.model === plan?.model_name && item.tier === tier);
  const modelLabel = tier === "cloud" && profile?.supports_vision ? "云端 VLM" : tier === "edge" && profile?.provider === "ollama" ? "本地 Ollama" : label;
  const display = history.some(({ type }) => type === "planner_fallback") ? "规则回退" : modelLabel;

  return (
    <Panel title="动态规划 DAG" className="task-plan" icon={GitBranch} aside={plan && <span className={`badge ${tone}`}><i />{display}</span>}>
      {mission && plan?.steps?.length ? (
        <div className="panel-body form-stack">
          <div className="row-between">
            <strong className="plan-instruction">{mission.instruction}</strong>
            <StatusBadge status={mission.status} />
          </div>
          {Boolean(plan.model_name || plan.latency_ms || plan.tokens) && (
            <div className="plan-model">
              {plan.model_name && <span className="mono">{plan.model_name}</span>}
              <span>模型耗时 <strong>{formatNumber(plan.latency_ms, 0)} ms</strong></span>
              <span>用量 <strong>{formatNumber(plan.tokens, 0)} Token</strong></span>
              {Boolean(plan.repair_attempts) && <span>修复 <strong>{plan.repair_attempts} 次</strong></span>}
            </div>
          )}
          {plan.reasoning_summary && <p className="plan-summary">{plan.reasoning_summary}</p>}
          <PlanGraph steps={plan.steps} states={stepStates(plan.steps, [...history].reverse(), mission)} />
        </div>
      ) : (
        <Empty icon={GitBranch}>{mission ? activeStatuses.has(mission.status) || mission.status === "PENDING" ? "正在等待任务规划。" : "该任务没有可展示的规划。" : "提交任务后，查看技能顺序、依赖和执行状态。"}</Empty>
      )}
    </Panel>
  );
}

function stepStates(steps: PlanStep[], history: StudioEvent[], mission: Mission) {
  const states = new Map<string, StepState>(steps.map(({ step_id }) => [step_id, { status: "PENDING", g3Blocks: 0, g4Recoveries: 0, committed: false }]));
  for (const { type, payload } of history) {
    const step = typeof payload.step_id === "string" ? states.get(payload.step_id) : undefined;
    if (type === "skill_step_status" && step && typeof payload.status === "string") {
      if (step.status !== "G3_BLOCKED" || payload.status !== "NEEDS_RECOVERY") step.status = payload.status;
    }
    if (type === "g3_sample" && payload.accepted === false && step) {
      step.status = "G3_BLOCKED";
      step.g3Blocks++;
    }
    if (type === "g4_recovery" && payload.mode === "LOCAL_BOUNDED") {
      const affected = new Set(Array.isArray(payload.steps_to_run) ? payload.steps_to_run : []);
      affected.add(payload.failed_step_id);
      for (const id of affected) {
        const recovering = states.get(id);
        if (!recovering) continue;
        recovering.status = "G4_RECOVERING";
        recovering.g4Recoveries++;
      }
    }
    if (type === "g4_ledger" && payload.committed_steps && typeof payload.committed_steps === "object") {
      for (const id of Object.keys(payload.committed_steps)) {
        const committed = states.get(id);
        if (!committed) continue;
        committed.committed = true;
        if (committed.status !== "SUCCEEDED") committed.status = "COMMITTED";
      }
    }
  }
  // 最终任务快照也覆盖短暂断线后缺少状态事件的情况。
  for (const result of mission.steps ?? []) {
    const step = states.get(result.metadata?.step_id ?? "");
    if (step && (step.status !== "G3_BLOCKED" || result.status === "SUCCEEDED")) step.status = result.status;
  }
  if (mission.status === "CANCELLED" || mission.status === "ESTOPPED") {
    for (const step of states.values()) {
      if (step.status === "RUNNING" || step.status === "PENDING") step.status = mission.status;
    }
  }
  return states;
}

const nodeWidth = 156;
const nodeHeight = 98;
const columnGap = 24;
const rowGap = 10;

function PlanGraph({ steps, states }: { steps: PlanStep[]; states: Map<string, StepState> }) {
  const arrow = useId();
  const byId = new Map(steps.map((step) => [step.step_id, step]));
  const columns = new Map<string, number>();

  function column(step: PlanStep): number {
    const previous = columns.get(step.step_id);
    if (previous !== undefined) return previous;
    columns.set(step.step_id, 0);
    let level = 0;
    for (const id of step.depends_on) {
      const predecessor = byId.get(id);
      if (predecessor) level = Math.max(level, column(predecessor) + 1);
    }
    columns.set(step.step_id, level);
    return level;
  }

  const rowCounts: number[] = [];
  const nodes = steps.map((step) => {
    const col = column(step);
    const row = rowCounts[col] ?? 0;
    rowCounts[col] = row + 1;
    return { ...step, col, row, x: col * (nodeWidth + columnGap), y: row * (nodeHeight + rowGap) };
  });
  const positions = new Map(nodes.map((node) => [node.step_id, node]));
  const width = rowCounts.length * (nodeWidth + columnGap) - columnGap;
  const height = Math.max(...rowCounts) * (nodeHeight + rowGap) - rowGap;

  return (
    <div className="dag-scroll" tabIndex={0} aria-label="技能依赖图">
      <div className="dag-graph" style={{ width, height }}>
        <svg aria-hidden="true" width={width} height={height} className="dag-edges">
          <defs><marker id={arrow} markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7Z" /></marker></defs>
          {nodes.flatMap((node) => node.depends_on.flatMap((id) => {
            const previous = positions.get(id);
            if (!previous || previous.col >= node.col) return [];
            const x0 = previous.x + nodeWidth;
            const y0 = previous.y + nodeHeight / 2;
            const x1 = node.x - 2;
            const y1 = node.y + nodeHeight / 2;
            const mid = (x0 + x1) / 2;
            return <path key={`${id}:${node.step_id}`} d={`M${x0},${y0} C${mid},${y0} ${mid},${y1} ${x1},${y1}`} markerEnd={`url(#${arrow})`} />;
          }))}
        </svg>
        {nodes.map((node) => {
          const state = states.get(node.step_id)!;
          const label = skillName(node.skill_name);
          const dependencies = node.depends_on.map((id) => skillName(byId.get(id)?.skill_name ?? id));
          return (
            <article className={`dag-node status-${state.status.toLowerCase()}`} key={node.step_id}
              style={{ width: nodeWidth, height: nodeHeight, left: node.x, top: node.y }} aria-label={`${label}${dependencies.length ? `，依赖 ${dependencies.join("、")}` : ""}`}>
              <h3 title={node.skill_name}>{label}</h3>
              <div className="dag-status"><StatusBadge status={state.status} /></div>
              <div className="dag-evidence" aria-label="执行记录">
                {state.g3Blocks > 0 && <span className="badge red" title={`G3 门控拦截 ${state.g3Blocks} 次`}>G3 ×{state.g3Blocks}</span>}
                {state.g4Recoveries > 0 && <span className="badge amber" title={`G4 局部恢复 ${state.g4Recoveries} 次`}>G4 ×{state.g4Recoveries}</span>}
                {state.committed && state.status !== "COMMITTED" && <span className="badge green" title="效果已核验并提交账本">入账</span>}
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
