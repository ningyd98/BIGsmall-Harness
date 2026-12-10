export type JsonRecord = Record<string, unknown>;

export interface Mission {
  mission_id: string;
  instruction: string;
  status: string;
  detail?: unknown;
  steps?: { status: string; metadata?: { step_id?: string } }[];
}

export interface HitlRequest {
  request_id: string;
  mission_id: string;
  reason: string;
  action: JsonRecord;
}

export interface Camera {
  camera_id: string;
  width: number;
  height: number;
  observation_id: string;
  frame_seq?: number;
}

export interface WorldState {
  entities: Record<string, {
    label: string;
    position_m?: number[] | null;
    velocity_m_s?: number[] | null;
    confidence?: number | null;
  }>;
  predicates: Record<string, boolean>;
  proprio: JsonRecord;
  observation_id: string;
  timestamp_s: number;
  geometric_error_bound_m?: number;
}

export interface G3Sample {
  timestamp_s: number;
  bound_m: number | null;
  allowed_m: number | null;
  accepted: boolean;
  reasons: string[];
}

export type PlanningMode = "llm_first" | "edge_only" | "routes_first" | "routes_only";

export interface ModelProfile {
  tier: string;
  provider: string;
  base_url?: string;
  model: string;
  api_key_configured?: boolean;
  available?: boolean;
  supports_vision?: boolean;
  probe_latency_ms?: number | null;
  last_latency_ms?: number | null;
  error?: string | null;
}

export interface ModelStatus {
  planning_mode?: PlanningMode;
  profiles: ModelProfile[];
  current_tier?: string | null;
  cloud_degraded?: boolean;
  consecutive_timeouts?: number;
}

export interface SimulatorNetwork {
  network_rtt_ms: number;
  network_loss_rate: number;
  pause_world_during_thinking: boolean;
}

export interface SimulatorFault extends SimulatorNetwork {
  fault_type?: string | null;
  parameters?: Record<string, number>;
  sequence: number;
  timestamp?: string;
  timestamp_utc?: string;
  sim_time_s?: number;
}

export interface SimulatorFaultState extends SimulatorNetwork {
  history: SimulatorFault[];
}

export interface G4Step {
  step_id: string;
  skill_name?: string;
  status: string;
  depends_on?: string[];
}

export interface Metrics {
  world_time_s?: number | null;
  network_rtt_ms?: number | null;
  network_lost?: boolean | number | null;
  g3_rejections: number;
  g3_samples: G3Sample[];
  g4: {
    committed_steps: string[];
    completed_resubmissions: number;
    local_recoveries: number;
    steps?: G4Step[];
  };
  scheduler: {
    cloud_calls: number;
    edge_calls: number;
    tokens: number;
    max_cloud_calls?: number | null;
    max_tokens?: number | null;
  };
  safety_blocks: number;
}

export interface DriverHealth extends JsonRecord {
  connected: boolean;
  stage: string;
  clock_domain: string;
  estop_active: boolean;
  watchdog_ok?: boolean;
  last_heartbeat_s?: number | null;
}

export interface PolicyState {
  policy_id: string;
  name: string;
  fast_hz: number;
  slow_hz: number;
  connected: boolean | null;
  metrics: {
    switch_count: number;
    slow_plans: number;
    fast_steps: number;
    timeouts: number;
  } | null;
}

export interface StudioState {
  app: JsonRecord & { name: string; description?: string };
  driver: JsonRecord & { driver_id: string; is_simulated?: boolean };
  health: DriverHealth;
  stage: string;
  clock_domain: string;
  world_state: WorldState | null;
  cameras: Camera[];
  frame_seq?: number;
  metrics: Metrics;
  policies?: PolicyState[];
  missions: Mission[];
  pending_hitl: HitlRequest[];
  planning_mode?: PlanningMode;
  models: ModelStatus;
  icl: { package_id: string; manifest_sha256: string } | null;
}

export const simulatorEnabled = (state: StudioState | null) =>
  state?.stage === "simulation" && state.app.stage === "simulation" && state.driver.is_simulated === true;

export interface StudioEvent {
  session_id: string;
  sequence: number;
  type: string;
  timestamp_utc: string;
  mission_id?: string | null;
  payload: JsonRecord;
}

export interface SessionInfo extends JsonRecord {
  session_id: string;
  modified_at_s: number;
  active: boolean;
}

export interface JsonSchema {
  type?: string | string[];
  title?: string;
  description?: string;
  enum?: unknown[];
  default?: unknown;
  minimum?: number;
  maximum?: number;
  properties?: Record<string, JsonSchema>;
  required?: string[];
}

export interface SkillSpec {
  name: string;
  description: string;
  version: string;
  input_schema: JsonSchema;
  preconditions: string[];
  postconditions: string[];
  requires_hitl: boolean;
  irreversible: boolean;
  timeout_s?: number;
  fallback_skill?: string | null;
}

export interface StepFeedback {
  accepted: boolean;
  error_code?: string | null;
  message?: string | null;
  details?: JsonRecord;
}

export function errorMessage(error: unknown) {
  if (error instanceof TypeError) return "无法连接到 Studio 服务。";
  if (error instanceof DOMException && error.name === "AbortError") return "运行时响应超时，请重试。";
  return error instanceof Error ? error.message : "请求失败，请稍后重试。";
}

async function check(response: Response) {
  if (response.ok) return response;
  const data = await response.json().catch(() => null);
  const detail = data?.detail;
  const message = typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : "";
  throw new Error(message || `服务请求失败（HTTP ${response.status}）`);
}

export async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  return (await check(await fetch(path, { cache: "no-store", signal }))).json();
}

export async function post<T>(path: string, body: JsonRecord = {}): Promise<T> {
  const response = await check(await send(path, body));
  return response.json();
}

function send(path: string, body: JsonRecord) {
  return fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function download(path: string, fallback: string, method: "GET" | "POST" = "POST") {
  const response = await check(await (method === "GET"
    ? fetch(path, { cache: "no-store" })
    : send(path, {})));
  const disposition = response.headers.get("Content-Disposition") ?? "";
  const encoded = disposition.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
  const plain = disposition.match(/filename="([^"]+)"|filename=([^;]+)/i);
  let filename = plain?.[1] ?? plain?.[2]?.trim() ?? fallback;
  if (encoded) {
    try {
      filename = decodeURIComponent(encoded);
    } catch {
      // Keep the plain filename when the encoded form is malformed.
    }
  }
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const segment = encodeURIComponent;
