import { useCallback, useEffect, useRef, useState } from "react";
import { errorMessage, get, type Camera, type StudioEvent, type StudioState, type WorldState } from "./api";

type LiveStatus = "连接中" | "实时连接" | "重新连接中";
export type CameraFeed = { sequence: number; cameras: Camera[]; world: WorldState | null };
const planEventTypes = new Set(["mission_plan", "planner_fallback", "skill_step_status", "g4_ledger", "g4_recovery"]);

export function useStudio() {
  const [state, setState] = useState<StudioState | null>(null);
  const [error, setError] = useState("");
  const [status, setStatus] = useState<LiveStatus>("连接中");
  const [events, setEvents] = useState<StudioEvent[]>([]);
  const [planEvents, setPlanEvents] = useState<StudioEvent[]>([]);
  const [cameraFeed, setCameraFeed] = useState<CameraFeed | null>(null);
  const refreshRef = useRef(() => {});
  const refresh = useCallback(() => refreshRef.current(), []);

  useEffect(() => {
    let stopped = false;
    let socket: WebSocket | undefined;
    let reconnect: number | undefined;
    let scheduled: number | undefined;
    let active: AbortController | undefined;
    let refreshAgain = false;
    let retryMs = 600;
    let eventBuffer: StudioEvent[] = [];
    let planBuffer: StudioEvent[] = [];
    let lastWorld: WorldState | null = null;
    let sessionId: string | undefined;
    let lastSequence: number | undefined;

    function queueRefresh() {
      if (stopped || scheduled !== undefined) return;
      scheduled = window.setTimeout(() => {
        scheduled = undefined;
        if (eventBuffer.length) {
          const batch = eventBuffer;
          eventBuffer = [];
          setEvents((previous) => [...batch.reverse(), ...previous].slice(0, 100));
        }
        if (planBuffer.length) {
          const batch = planBuffer;
          planBuffer = [];
          setPlanEvents((previous) => [...batch.reverse(), ...previous].slice(0, 384));
        }
        void load();
      }, 240);
    }

    async function load() {
      if (stopped) return;
      if (active) {
        refreshAgain = true;
        return;
      }
      const request = new AbortController();
      const timeout = window.setTimeout(() => request.abort(), 5000);
      active = request;
      try {
        const next = await get<StudioState>("/api/state", request.signal);
        if (!stopped) {
          setState(next);
          setError("");
        }
      } catch (failure) {
        if (!stopped) setError(errorMessage(failure));
      } finally {
        window.clearTimeout(timeout);
        active = undefined;
        if (refreshAgain) {
          refreshAgain = false;
          queueRefresh();
        }
      }
    }

    function connect() {
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const cursor = lastSequence ?? 0;
      socket = new WebSocket(`${protocol}//${window.location.host}/ws/events?since=${cursor}`);
      socket.onopen = () => {
        retryMs = 600;
        setStatus("实时连接");
        queueRefresh();
      };
      socket.onmessage = ({ data }) => {
        try {
          const event = JSON.parse(data) as StudioEvent;
          if (typeof event.type !== "string" || typeof event.sequence !== "number") return;
          if (event.session_id !== sessionId) {
            const sessionChanged = sessionId !== undefined;
            sessionId = event.session_id;
            lastSequence = undefined;
            eventBuffer = [];
            planBuffer = [];
            lastWorld = null;
            setEvents([]);
            setPlanEvents([]);
            setCameraFeed(null);
            if (sessionChanged && cursor > 0) {
              socket?.close();
              return;
            }
          }
          if (lastSequence !== undefined && event.sequence <= lastSequence) return;
          lastSequence = event.sequence;
          if (event.type === "studio_connected") return;
          if (event.type === "observation") {
            lastWorld = (event.payload.world_state as WorldState | undefined) ?? null;
          }
          if (event.type === "camera_frame_updated") {
            const { frame_seq: sequence, cameras, observation_id } = event.payload;
            if (typeof sequence === "number" && typeof observation_id === "string" && Array.isArray(cameras)) {
              const world = lastWorld?.observation_id === observation_id ? lastWorld : null;
              setCameraFeed({ sequence, cameras: cameras.map((camera: Camera) => ({ ...camera, observation_id, frame_seq: sequence })), world });
            }
          }
          if (event.type === "scene_reset" || (event.mission_id && (planEventTypes.has(event.type) || (event.type === "g3_sample" && event.payload.accepted === false)))) {
            planBuffer.push(event);
            if (planBuffer.length > 384) planBuffer.shift();
          }
          eventBuffer.push(event);
          if (eventBuffer.length > 100) eventBuffer.shift();
          queueRefresh();
        } catch {
          // Ignore malformed event messages while continuing to poll snapshots.
        }
      };
      socket.onerror = () => socket?.close();
      socket.onclose = () => {
        if (stopped) return;
        setStatus("重新连接中");
        reconnect = window.setTimeout(connect, retryMs);
        retryMs = Math.min(retryMs * 2, 8000);
      };
    }

    refreshRef.current = queueRefresh;
    void load();
    connect();
    const poll = window.setInterval(queueRefresh, 2500);
    return () => {
      stopped = true;
      active?.abort();
      window.clearTimeout(scheduled);
      window.clearTimeout(reconnect);
      window.clearInterval(poll);
      socket?.close();
    };
  }, []);

  return { state, error, status, events, planEvents, cameraFeed, refresh };
}

export function useResource<T>(path: string | null) {
  const [version, setVersion] = useState(0);
  const [result, setResult] = useState<{ path: string; value?: T; error?: string }>();
  const [loading, setLoading] = useState(Boolean(path));
  const reload = useCallback(() => setVersion((current) => current + 1), []);

  useEffect(() => {
    if (!path) return;
    const request = new AbortController();
    setLoading(true);
    get<T>(path, request.signal)
      .then((value) => {
        if (!request.signal.aborted) setResult({ path, value });
      })
      .catch((failure) => {
        if (!request.signal.aborted) setResult({ path, error: errorMessage(failure) });
      })
      .finally(() => {
        if (!request.signal.aborted) setLoading(false);
      });
    return () => request.abort();
  }, [path, version]);

  return {
    data: result?.path === path ? result.value : undefined,
    error: result?.path === path ? result.error : undefined,
    loading: Boolean(path && (loading || result?.path !== path)),
    reload,
  };
}

export function useAction(refresh?: () => void) {
  const lock = useRef(false);
  const [pending, setPending] = useState("");
  const [feedback, setFeedback] = useState<{ text: string; error: boolean } | null>(null);

  async function run(key: string, action: () => Promise<unknown>, success?: string) {
    if (lock.current) return false;
    lock.current = true;
    setPending(key);
    setFeedback(null);
    try {
      await action();
      if (success) setFeedback({ text: success, error: false });
      return true;
    } catch (failure) {
      setFeedback({ text: errorMessage(failure), error: true });
      return false;
    } finally {
      lock.current = false;
      setPending("");
      refresh?.();
    }
  }

  return { pending, feedback, run, clearFeedback: () => setFeedback(null) };
}
