import { Bot, Cloud, Cpu, FlaskConical, Layers3, RefreshCw } from "lucide-react";
import { useState, type FormEvent } from "react";
import { post, segment, type JsonRecord, type JsonSchema, type Mission, type PolicyState, type SkillSpec, type StudioState } from "./api";
import { useAction, useResource } from "./live";
import { Empty, ErrorNotice, Feedback, formatNumber, Panel, RecordDetails, StatusBadge } from "./ui";

type SkillResult = JsonRecord & Mission;
const tierLabels: Record<string, string> = { cloud: "云端", edge: "端侧", offline: "离线" };

export function Skills({ state, refresh }: { state: StudioState | null; refresh: () => void }) {
  const skills = useResource<{ skills: SkillSpec[] }>("/api/skills");
  const policies = useResource<{ policies: PolicyState[] }>("/api/policies");
  const livePolicies = state?.policies ?? policies.data?.policies ?? [];
  const [selected, setSelected] = useState("");
  const available = skills.data?.skills ?? [];
  const skill = available.find((item) => item.name === selected) ?? available[0];
  const models = state?.models;
  const tier = models?.current_tier;
  const tierLabel = tier ? tierLabels[tier] ?? tier : "待确认";
  return (
    <div className="workspace-grid equal">
      <div className="stack">
        <Panel title="已注册技能" icon={Layers3} aside={<button type="button" className="icon-button" aria-label="刷新技能列表" onClick={skills.reload}><RefreshCw size={15} /></button>}>
          <ErrorNotice error={skills.error} retry={skills.reload} />
          {skill ? (
            <div className="panel-body form-stack">
              <label className="field">选择技能
                <select value={skill.name} onChange={(event) => setSelected(event.target.value)}>
                  {available.map((item) => <option key={item.name} value={item.name}>{item.name} · {item.version}</option>)}
                </select>
              </label>
              {skill.description && <p className="muted-text">{skill.description}</p>}
              <div className="contract-grid">
                <Contract title="前置契约" conditions={skill.preconditions} />
                <Contract title="后置契约" conditions={skill.postconditions} />
              </div>
              <div className="chip-row">
                {skill.requires_hitl && <span className="badge amber">需要人工审批</span>}
                {skill.irreversible && <span className="badge amber">不可逆动作</span>}
                {skill.timeout_s != null && <span className="badge muted">超时 {skill.timeout_s} s</span>}
                {skill.fallback_skill && <span className="badge muted">回退技能 {skill.fallback_skill}</span>}
              </div>
            </div>
          ) : !skills.error && <Empty icon={Layers3}>{skills.loading ? "正在读取技能注册表…" : "暂无已注册技能。"}</Empty>}
        </Panel>
        <Panel title="技能单步调试" icon={FlaskConical}>
          {skill ? <SkillForm key={skill.name} skill={skill} state={state} refresh={refresh} /> : <Empty>选择已注册技能后可填写调用参数。</Empty>}
        </Panel>
      </div>
      <div className="stack">
        <Panel title="模型网关" icon={Cloud} aside={tier && <span className={`badge ${tier === "offline" ? "muted" : "cyan"}`}>{tierLabel}</span>}>
          {models ? (
            <div className="panel-body form-stack">
              <dl className="definition-list">
                <dt>当前模型层级</dt><dd>{tierLabel}</dd>
                {models.cloud_degraded != null && <><dt>云端熔断</dt><dd>{models.cloud_degraded ? "已触发" : "未触发"}</dd></>}
                {models.consecutive_timeouts != null && <><dt>连续超时</dt><dd>{formatNumber(models.consecutive_timeouts, 0)} 次</dd></>}
              </dl>
              <RecordDetails title="模型配置" value={models.profiles} />
            </div>
          ) : <Empty icon={Cpu}>等待运行时发布模型网关状态。</Empty>}
        </Panel>
        <Panel title="快环策略" icon={Bot} aside={<button type="button" className="icon-button" aria-label="刷新策略列表" onClick={policies.reload}><RefreshCw size={15} /></button>}>
          <ErrorNotice error={policies.error} retry={policies.reload} />
          {livePolicies.length ? (
            <ul className="list">
              {livePolicies.map((policy) => (
                <li className="list-row" key={policy.policy_id}>
                  <div className="chip-row">
                    <strong>{policy.policy_id}</strong>
                    <span className={`badge ${policy.connected ? "green" : "muted"}`}>
                      {policy.connected === null ? "等待调用" : policy.connected ? "已连通" : "连接中断"}
                    </span>
                  </div>
                  <dl className="definition-list">
                    <dt>快环频率</dt><dd>{formatNumber(policy.fast_hz)} Hz</dd>
                    <dt>慢环频率</dt><dd>{formatNumber(policy.slow_hz)} Hz</dd>
                    <dt>快慢环切换</dt><dd>{formatNumber(policy.metrics?.switch_count, 0)} 次</dd>
                    <dt>快环步数</dt><dd>{formatNumber(policy.metrics?.fast_steps, 0)}</dd>
                    <dt>慢环规划</dt><dd>{formatNumber(policy.metrics?.slow_plans, 0)}</dd>
                  </dl>
                  <RecordDetails title="策略配置与状态" value={policy} />
                </li>
              ))}
            </ul>
          ) : !policies.error && <Empty icon={Bot}>{policies.loading ? "正在读取快环策略…" : "暂无已注册快环策略。"}</Empty>}
        </Panel>
      </div>
    </div>
  );
}

function Contract({ title, conditions }: { title: string; conditions: string[] }) {
  return (
    <div>
      <h3 className="section-label">{title}</h3>
      {conditions.length ? <ul>{conditions.map((condition, index) => <li key={index} className="mono">{condition}</li>)}</ul> : <p className="muted-text">无</p>}
    </div>
  );
}

function fieldType(schema: JsonSchema) {
  return Array.isArray(schema.type) ? schema.type.find((type) => type !== "null") : schema.type;
}

function encodeValue(value: unknown, schema: JsonSchema) {
  if (value === undefined || (value === null && !schema.enum)) return "";
  return fieldType(schema) === "string" && !schema.enum ? String(value) : JSON.stringify(value);
}

function SkillForm({ skill, state, refresh }: { skill: SkillSpec; state: StudioState | null; refresh: () => void }) {
  const schema = skill.input_schema;
  const properties = Object.entries(schema.properties ?? {});
  const [values, setValues] = useState(() => Object.fromEntries(properties.map(([key, field]) => [key, encodeValue(field.default, field)])));
  const [result, setResult] = useState<SkillResult | null>(null);
  const action = useAction(refresh);
  const mission = state?.missions.find((item) => item.mission_id === result?.mission_id) ?? result;
  const disabled = !state || state.health.estop_active;

  function invoke(event: FormEvent) {
    event.preventDefault();
    setResult(null);
    void action.run("invoke", async () => {
      const inputs: JsonRecord = {};
      for (const [key, field] of properties) {
        const value = values[key];
        if (value === "" && !schema.required?.includes(key)) continue;
        try {
          const type = fieldType(field);
          if (!field.enum && (type === "number" || type === "integer")) {
            const number = Number(value);
            if (!Number.isFinite(number)) throw new Error("invalid number");
            inputs[key] = number;
          } else {
            inputs[key] = type === "string" && !field.enum ? value : JSON.parse(value);
          }
        } catch {
          throw new Error(`${field.title || key} 的输入格式有误。`);
        }
      }
      setResult(await post<SkillResult>(`/api/skills/${segment(skill.name)}/invoke`, { inputs }));
    });
  }

  return (
    <form className="panel-body form-stack" onSubmit={invoke}>
      {properties.length ? properties.map(([key, field]) => (
        <SkillField key={key} name={key} field={field} value={values[key]} required={Boolean(schema.required?.includes(key))}
          onChange={(value) => setValues((previous) => ({ ...previous, [key]: value }))} />
      )) : <p className="muted-text">此技能无声明输入参数。</p>}
      <div><button className="button primary" disabled={disabled || !!action.pending}><FlaskConical size={16} />{action.pending ? "正在调用…" : "运行技能"}</button></div>
      <Feedback feedback={action.feedback} />
      {mission && (
        <>
          <div><StatusBadge status={mission.status} /></div>
          {typeof mission.detail === "string" && mission.detail && <p className="muted-text">{mission.detail}</p>}
          <RecordDetails title="调用结果" value={mission} />
        </>
      )}
    </form>
  );
}

function SkillField({ name, field, value, required, onChange }: {
  name: string;
  field: JsonSchema;
  value: string;
  required: boolean;
  onChange: (value: string) => void;
}) {
  const type = fieldType(field);
  const options = field.enum ?? (type === "boolean" ? [true, false] : null);
  const numeric = type === "number" || type === "integer";
  return (
    <label className="field">
      <span>{field.title || name}{required && <span className="required"> *</span>}</span>
      {options ? (
        <select value={value} required={required} onChange={(event) => onChange(event.target.value)}>
          <option value="">请选择</option>
          {options.map((option) => (
            <option value={JSON.stringify(option)} key={JSON.stringify(option)}>{option === true ? "是" : option === false ? "否" : String(option)}</option>
          ))}
        </select>
      ) : type === "string" || numeric ? (
        <input type={numeric ? "number" : "text"} step={type === "integer" ? 1 : "any"} min={field.minimum} max={field.maximum}
          value={value} required={required} onChange={(event) => onChange(event.target.value)} />
      ) : (
        <textarea className="mono" rows={3} placeholder={type === "array" ? "[…]" : "JSON 值"} value={value} required={required} onChange={(event) => onChange(event.target.value)} />
      )}
      {field.description && <small>{field.description}</small>}
    </label>
  );
}
