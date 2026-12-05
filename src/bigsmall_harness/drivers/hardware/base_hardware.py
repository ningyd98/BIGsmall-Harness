"""真机时钟、发布授权和最终动作门禁。"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from threading import RLock, Timer
from types import ModuleType
from typing import Any, ClassVar, Protocol
from uuid import uuid4

from pydantic import ValidationError

from bigsmall_harness.core.clock import ClockDomain, RealtimeClock, ensure_hardware_clock_domain
from bigsmall_harness.core.safety import (
    HardwareUnlockToken,
    SafetyLimits,
    SimToRealStage,
    StageAccess,
    StagePromotionValidator,
    WorkspaceBounds,
)
from bigsmall_harness.drivers.base import DriverHealth, EmbodimentCapabilities, EmbodimentDriver
from bigsmall_harness.middleware.base import ActionContext
from bigsmall_harness.middleware.safety_shield import SafetyShieldMiddleware
from bigsmall_harness.schemas.models import (
    ActionKind,
    ActionPayload,
    ObservationPayload,
    StepFeedback,
)

type XYZ = tuple[float, float, float]
type Pose = tuple[float, float, float, float, float, float]
type JointLimits = tuple[tuple[float, float], ...]

_MOTION_STAGES: tuple[SimToRealStage, ...] = ("supervised", "guarded_auto")


@dataclass(frozen=True)
class HardwareState:
    """受信任的设备采样，TCP 使用米和弧度，关节位置使用弧度。"""

    tcp_pose: Pose
    joint_positions: tuple[float, ...]
    gripper_open: bool = True
    estop_active: bool = False
    clock_domain: ClockDomain = "MONO_REALTIME_V1"


@dataclass(frozen=True)
class HardwareSetpoint:
    """经过检查的目标。在保持模式下，设备安全停止并保持当前姿态。"""

    tcp_pose: Pose
    duration_s: float
    tcp_velocity: float
    joint_velocity_limit: float
    joint_limits: JointLimits
    workspace: WorkspaceBounds
    max_delta_step_m: float
    gripper_open: bool | None = None
    hold: bool = False


class HardwareBackend(Protocol):
    """受信任的现场 SDK 适配器。

    connect 必须无运动，watchdog_ms=None 时保持只读。具备运动能力的实现须在设备
    侧安装独立的看门狗和锁存急停，并对整个运动轨迹执行 setpoint 的空间及关节约束。
    读写必须有界，read_state 须返回当前设备遥测。estop 必须线程安全且不等待遥测、
    提交、复位或断开。dispatch 提交后立即返回，设备侧闩锁须原子拒绝急停后的提交。
    disconnect 须停止动作。急停和断开都须清空已提交的目标，reset_estop 须经现场
    确认且不能恢复旧目标。
    """

    def connect(self, *, calibration: bytes | None, watchdog_ms: int | None) -> None: ...
    def disconnect(self) -> None: ...
    def read_state(self) -> HardwareState: ...
    def kick_watchdog(self) -> None: ...
    def dispatch(self, setpoint: HardwareSetpoint) -> None: ...
    def estop(self) -> None: ...
    def reset_estop(self, operator_id: str) -> None: ...


type HardwareBackendFactory = Callable[[ModuleType], HardwareBackend]


class _StandIn:
    def __init__(self, state: HardwareState) -> None:
        self._state = state
        self._lock = RLock()

    def connect(self, *, calibration: bytes | None, watchdog_ms: int | None) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def read_state(self) -> HardwareState:
        with self._lock:
            return self._state

    def kick_watchdog(self) -> None:
        pass

    def dispatch(self, setpoint: HardwareSetpoint) -> None:
        with self._lock:
            if self._state.estop_active:
                raise RuntimeError("安全替身急停锁定中")
            self._state = replace(
                self._state,
                tcp_pose=setpoint.tcp_pose,
                gripper_open=(
                    self._state.gripper_open
                    if setpoint.gripper_open is None
                    else setpoint.gripper_open
                ),
            )

    def estop(self) -> None:
        with self._lock:
            self._state = replace(self._state, estop_active=True)

    def reset_estop(self, operator_id: str) -> None:
        with self._lock:
            self._state = replace(self._state, estop_active=False)


class _SafetyFault(ValueError):
    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


class BaseHardwareDriver(EmbodimentDriver):
    """在 SDK 入口统一校验授权、最新设备状态和标准化目标。"""

    driver_id: ClassVar[str]
    dof: ClassVar[int]
    models: ClassVar[tuple[str, ...]]
    transport: ClassVar[str]
    sdk_module: ClassVar[str]
    sdk_install: ClassVar[str]
    has_gripper: ClassVar[bool] = False
    joint_limits_by_model: ClassVar[dict[str, JointLimits]] = {}

    def __init__(
        self,
        *,
        stage: SimToRealStage | None = None,
        clock_domain: ClockDomain = "MONO_REALTIME_V1",
        safety_limits: SafetyLimits | None = None,
        dry_run_simulator: bool = True,
        calibration_path: str | Path | None = None,
        unlock_token: HardwareUnlockToken | None = None,
        watchdog_ms: int | None = None,
        robot_model: str | None = None,
        backend_factory: HardwareBackendFactory | None = None,
        supervised_approval: Callable[[ActionPayload], bool] | None = None,
    ) -> None:
        ensure_hardware_clock_domain(clock_domain)
        effective_stage = "dry_run" if stage is None else stage
        if effective_stage not in ("shadow", "dry_run", *_MOTION_STAGES):
            raise ValueError(f"真机驱动不支持阶段 {effective_stage!r}")
        if robot_model is not None and robot_model not in self.models:
            raise ValueError(f"{self.driver_id} 不支持机型 {robot_model!r}")
        if watchdog_ms is not None and (type(watchdog_ms) is not int or watchdog_ms <= 0):
            raise ValueError("watchdog_ms 必须是正整数")
        if unlock_token is not None:
            unlock_token = HardwareUnlockToken.model_validate(unlock_token.model_dump())
        if type(dry_run_simulator) is not bool:
            raise ValueError("dry_run_simulator 必须为布尔值")
        if dry_run_simulator and backend_factory is not None:
            raise ValueError("安全替身不能加载真实设备后端")

        self._stage: SimToRealStage = effective_stage
        self._clock = RealtimeClock()
        self._limits = SafetyLimits.model_validate((safety_limits or SafetyLimits()).model_dump())
        self._shield = SafetyShieldMiddleware(limits=self._limits)
        self._dry_run_simulator = dry_run_simulator
        self._robot_model = robot_model or self.models[0]
        self._joint_limits = self.joint_limits_by_model.get(self._robot_model, ())
        self._calibration = Path(calibration_path).resolve() if calibration_path else None
        self._token = unlock_token
        token_timeout = unlock_token.estop_watchdog_ms if unlock_token is not None else 500
        self._timeout_ms = min(watchdog_ms or token_timeout, token_timeout)
        self._backend_factory = backend_factory
        self._supervised_approval = supervised_approval
        self._backend: HardwareBackend | None = None
        self._last_heartbeat: float | None = None
        self._timer: Timer | None = None
        self._timer_epoch = 0
        self._estop_reason = ""
        self._estop_epoch = 0
        self._connection_epoch = 0
        self._estop_delivery_failed = False
        self._sent_to_hardware = False
        self._episode_id = uuid4().hex
        self._step_index = 0
        self._lock = RLock()
        # 只在短状态转换和设备独立急停路径中持有，遥测和指令提交都不占用。
        self._safety_lock = RLock()

    def capabilities(self) -> EmbodimentCapabilities:
        kinds: tuple[ActionKind, ...] = ("eef_pose", "directional_delta", "hold", "observe", "stop")
        return EmbodimentCapabilities(
            driver_id=self.driver_id,
            embodiment_type=f"arm_{self.dof}dof",
            dof=self.dof,
            is_simulated=self._dry_run_simulator,
            supported_action_kinds=(*kinds, "skill") if self.has_gripper else kinds,
            supported_stages=("shadow", "dry_run", *_MOTION_STAGES),
        )

    def _stage_access(self) -> StageAccess:
        try:
            return StagePromotionValidator.validate(
                self._stage, self._clock.domain, self._limits, self._token
            )
        except ValueError as exc:
            raise _SafetyFault("HARDWARE_LOCKED", str(exc)) from exc

    def _verified_calibration(self) -> bytes:
        if self._calibration is None or self._token is None:
            raise _SafetyFault("CALIBRATION_INVALID", "缺少现场标定文件或其 SHA-256 解锁令牌")
        try:
            calibration = self._calibration.read_bytes()
        except OSError as exc:
            raise _SafetyFault("CALIBRATION_INVALID", "无法读取现场标定文件") from exc
        if (
            not calibration
            or hashlib.sha256(calibration).hexdigest() != self._token.calibration_sha256
        ):
            raise _SafetyFault("CALIBRATION_INVALID", "现场标定 SHA-256 校验失败")
        return calibration

    def _watchdog_ok(self) -> bool:
        if self._last_heartbeat is None:
            return False
        elapsed = self._clock.now_s() - self._last_heartbeat
        if not 0 <= elapsed < self._timeout_ms / 1000:
            self._latch_estop("WATCHDOG_TIMEOUT")
            return False
        return self._estop_reason != "WATCHDOG_TIMEOUT"

    def _arm_watchdog(self, delay: float) -> None:
        timer = Timer(delay, self._watchdog_tick, args=(self._timer_epoch,))
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _watchdog_tick(self, epoch: int) -> None:
        with self._safety_lock:
            if epoch != self._timer_epoch:
                return
            self._timer = None
            if self._watchdog_ok() and self._last_heartbeat is not None and not self._estop_reason:
                remaining = self._last_heartbeat + self._timeout_ms / 1000 - self._clock.now_s()
                self._arm_watchdog(max(0, remaining))

    def _cancel_watchdog(self) -> None:
        self._timer_epoch += 1
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def health(self) -> DriverHealth:
        with self._safety_lock:
            eligible = self._watchdog_ok() and not self._estop_reason
            epoch = (self._estop_epoch, self._connection_epoch)
        unlocked = False
        if eligible and self._stage in _MOTION_STAGES:
            try:
                unlocked = self._stage_access().real_motion_dispatch_enabled and bool(
                    self._verified_calibration()
                )
            except _SafetyFault:
                pass
        with self._safety_lock:
            watchdog_ok = self._watchdog_ok()
            unlocked = (
                unlocked
                and watchdog_ok
                and not self._estop_reason
                and epoch == (self._estop_epoch, self._connection_epoch)
            )
            return DriverHealth(
                connected=self._backend is not None,
                stage=self._stage,
                clock_domain=self._clock.domain,
                watchdog_ok=watchdog_ok,
                estop_active=bool(self._estop_reason),
                last_heartbeat_s=self._last_heartbeat,
                details={
                    "hardware_execution_gate": "UNLOCKED" if unlocked else "LOCKED",
                    "real_motion_dispatch_enabled": unlocked
                    and not self._dry_run_simulator
                    and (self._stage != "supervised" or self._supervised_approval is not None),
                    "sent_to_hardware": self._sent_to_hardware,
                    "dry_run_simulator": self._dry_run_simulator,
                    "estop_reason": self._estop_reason,
                    "estop_delivery_failed": self._estop_delivery_failed,
                    "requires_hitl": self._stage == "supervised",
                    "robot_model": self._robot_model,
                    "transport": self.transport,
                },
            )

    def _load_backend(self) -> HardwareBackend:
        if self._dry_run_simulator:
            joints = tuple((lower + upper) / 2 for lower, upper in self._joint_limits)
            return _StandIn(
                HardwareState((0.0, 0.0, 0.25, 0.0, 0.0, 0.0), joints or (0.0,) * self.dof)
            )
        try:
            sdk = import_module(self.sdk_module)
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                f"无法加载 {self.driver_id} 真机 SDK，请在当前 Python 环境运行 {self.sdk_install}"
            ) from exc
        if self._backend_factory is None:
            raise RuntimeError(f"{self.driver_id} 需要现场提供具备独立看门狗及急停的受信任设备后端")
        return self._backend_factory(sdk)

    def connect(self) -> None:
        with self._lock:
            if self._backend is not None:
                return
            ensure_hardware_clock_domain(self._clock.domain)
            calibration = None
            timeout = None
            if not self._dry_run_simulator:
                try:
                    access = self._stage_access()
                    if access.real_motion_dispatch_enabled:
                        calibration = self._verified_calibration()
                        timeout = self._timeout_ms
                except _SafetyFault as exc:
                    self.estop(exc.code)
                    raise
            backend = self._load_backend()
            try:
                backend.connect(calibration=calibration, watchdog_ms=timeout)
                with self._safety_lock:
                    self._backend = backend
                    self._connection_epoch += 1
                    self._episode_id = uuid4().hex
                    self._step_index = 0
                    self._sent_to_hardware = False
                    stopped = bool(self._estop_reason)
                    if stopped:
                        backend.estop()
                if not stopped:
                    self._sample(backend)
            except BaseException:
                with self._safety_lock:
                    self._backend = backend
                    self.estop("CONNECTION_FAILURE")
                self.disconnect()
                raise

    def disconnect(self) -> None:
        with self._lock:
            with self._safety_lock:
                backend = self._backend
                self._cancel_watchdog()
                self._connection_epoch += 1
                self._last_heartbeat = None
            try:
                if backend is not None:
                    backend.disconnect()
            finally:
                with self._safety_lock:
                    self._backend = None

    def _connected_backend(self) -> HardwareBackend:
        if self._backend is None:
            raise RuntimeError("驱动尚未连接")
        return self._backend

    def _sample(self, backend: HardwareBackend, *, reset_epoch: int | None = None) -> HardwareState:
        started = self._clock.now_s()
        resetting = reset_epoch is not None
        with self._safety_lock:
            alive_before = self._last_heartbeat is None or self._watchdog_ok()
            estop_epoch = self._estop_epoch if reset_epoch is None else reset_epoch
        state = backend.read_state()
        ensure_hardware_clock_domain(state.clock_domain)
        if (
            len(state.tcp_pose) != 6
            or len(state.joint_positions) != self.dof
            or not all(math.isfinite(v) for v in (*state.tcp_pose, *state.joint_positions))
        ):
            raise _SafetyFault("INVALID_HARDWARE_STATE", "现场设备返回无效 TCP 或关节遥测")
        if any(
            not lower <= angle <= upper
            for angle, (lower, upper) in zip(
                state.joint_positions, self._joint_limits, strict=False
            )
        ):
            raise _SafetyFault("JOINT_LIMIT_EXCEEDED", "现场关节位置超过机型限位")
        elapsed = self._clock.now_s() - started
        if not 0 <= elapsed < self._timeout_ms / 1000:
            raise _SafetyFault("WATCHDOG_TIMEOUT", "读取设备遥测超过看门狗时限")
        if state.estop_active:
            if not resetting:
                self._latch_estop("DEVICE_ESTOP")
            return state

        with self._safety_lock:
            if estop_epoch != self._estop_epoch or (
                not resetting
                and (
                    not alive_before
                    or self._estop_reason
                    or (self._last_heartbeat is not None and not self._watchdog_ok())
                )
            ):
                return state
        if not self._dry_run_simulator and self._stage_access().real_motion_dispatch_enabled:
            self._verified_calibration()
            with self._safety_lock:
                if estop_epoch != self._estop_epoch or (
                    not resetting and self._last_heartbeat is not None and not self._watchdog_ok()
                ):
                    return state
            backend.kick_watchdog()
        with self._safety_lock:
            if estop_epoch == self._estop_epoch:
                self._last_heartbeat = self._clock.now_s()
                if self._timer is None:
                    self._arm_watchdog(self._timeout_ms / 1000)
        return state

    def _observation(self, state: HardwareState) -> ObservationPayload:
        with self._safety_lock:
            estop_reason = self._estop_reason
        material = repr((state.tcp_pose, state.joint_positions, state.gripper_open, estop_reason))
        captured = self._clock.now_s()
        return ObservationPayload(
            observation_id=uuid4().hex,
            episode_id=self._episode_id,
            step_index=self._step_index,
            sim_time_s=0,
            wall_time_s=captured,
            captured_at=self._clock.to_utc(captured),
            clock_domain=state.clock_domain,
            context_hash=hashlib.sha256(material.encode()).hexdigest(),
            calibration_version=self._token.calibration_sha256 if self._token else "unverified",
            available_sensors=("proprio",),
            tcp_pose=state.tcp_pose,
            gripper_open=state.gripper_open,
            estop_engaged=bool(estop_reason) or state.estop_active,
            metadata={"joint_positions_rad": state.joint_positions},
        )

    def read_observation(self) -> ObservationPayload:
        with self._lock:
            backend = self._connected_backend()
            try:
                return self._observation(self._sample(backend))
            except _SafetyFault as exc:
                self.estop(exc.code)
                raise
            except Exception:
                self.estop("OBSERVATION_FAILURE")
                raise

    def _target(self, action: ActionPayload, state: HardwareState) -> HardwareSetpoint:
        if (
            action.chunk
            or action.code_source is not None
            or action.params.keys() - {"clock_domain", "tcp_velocity", "joint_velocity", "gripper"}
        ):
            raise _SafetyFault("INVALID_MOTION_PAYLOAD", "只允许单个绝对目标、相对增量或夹爪指令")

        current = state.tcp_pose[:3]
        target: XYZ
        gripper_open = None
        raw_gripper = action.params.get("gripper")
        if raw_gripper is not None:
            if (
                not self.has_gripper
                or type(raw_gripper) not in (float, int)
                or raw_gripper not in (-1, 1)
            ):
                raise _SafetyFault("INVALID_MOTION_PAYLOAD", "夹爪只接受 -1（打开）或 1（闭合）")
            gripper_open = raw_gripper == -1
        if (
            action.kind == "eef_pose"
            and action.target_pose is not None
            and action.delta_pose is None
        ):
            target = action.target_pose
        elif (
            action.kind == "directional_delta"
            and action.delta_pose is not None
            and action.target_pose is None
        ):
            dx, dy, dz = action.delta_pose
            x, y, z = current
            target = (x + dx, y + dy, z + dz)
        elif (
            action.target_pose is None
            and action.delta_pose is None
            and (
                (action.kind == "hold" and not action.params)
                or (
                    action.kind == "skill"
                    and gripper_open is not None
                    and action.skill_name in ("GRASP", "RELEASE")
                )
            )
        ):
            target = current
        else:
            raise _SafetyFault("INVALID_MOTION_PAYLOAD", "不支持该动作形态")

        if not all(math.isfinite(coord) for coord in target):
            raise _SafetyFault("NON_FINITE_POSE")
        workspace = self._limits.workspace
        for x, y, z in (current, target):
            if not (
                workspace.x_min <= x <= workspace.x_max
                and workspace.y_min <= y <= workspace.y_max
                and workspace.z_min <= z <= workspace.z_max
            ):
                raise _SafetyFault("WORKSPACE_BOUND_EXCEEDED")
        distance = math.dist(current, target)
        if distance > self._limits.max_delta_step_m:
            raise _SafetyFault("DELTA_STEP_EXCEEDS_LIMIT")
        duration = (
            (action.hold_duration_s or 0) if action.kind == "hold" else action.expected_duration_s
        )
        tcp_limit = self._bounded_speed(action, "tcp_velocity", self._limits.max_tcp_velocity)
        joint_limit = self._bounded_speed(action, "joint_velocity", self._limits.max_joint_velocity)
        if distance and (duration <= 0 or distance / duration > tcp_limit):
            raise _SafetyFault("TCP_VELOCITY_LIMIT_EXCEEDED")
        return HardwareSetpoint(
            tcp_pose=(*target, *state.tcp_pose[3:]),
            duration_s=duration,
            tcp_velocity=tcp_limit,
            joint_velocity_limit=joint_limit,
            joint_limits=self._joint_limits,
            workspace=workspace,
            max_delta_step_m=self._limits.max_delta_step_m,
            gripper_open=gripper_open,
            hold=action.kind == "hold",
        )

    @staticmethod
    def _bounded_speed(action: ActionPayload, name: str, upper: float) -> float:
        speed = action.params.get(name, upper)
        if type(speed) not in (int, float) or not 0 < speed <= upper:
            raise _SafetyFault(f"{name.upper()}_LIMIT_EXCEEDED")
        return float(speed)

    def _feedback(
        self,
        error_code: str | None = None,
        *,
        message: str = "",
        state: HardwareState | None = None,
        sent: bool = False,
    ) -> StepFeedback:
        return StepFeedback(
            accepted=error_code is None,
            sim_time_s=0,
            error_code=error_code,
            message=message,
            safety_violation=error_code is not None,
            observation=self._observation(state) if state is not None else None,
            details={
                "sent_to_hardware": sent,
                "dry_run_simulator": self._dry_run_simulator,
                "shadow_only": self._stage == "shadow",
            },
        )

    def _fail_safe(self, code: str, message: str, *, sent: bool = False) -> StepFeedback:
        self.estop(code)
        return self._feedback(code, message=message, sent=sent)

    def send_command(self, action: ActionPayload) -> StepFeedback:
        ensure_hardware_clock_domain(self._clock.domain)
        if "clock_domain" in action.params:
            try:
                ensure_hardware_clock_domain(action.params["clock_domain"])
            except ValueError:
                self.estop("CLOCK_DOMAIN_MISMATCH")
                raise

        with self._safety_lock:
            if self._estop_reason:
                return self._feedback("EMERGENCY_STOP_ENGAGED")
            if action.kind == "stop":
                self.estop("STOP_COMMAND")
                return self._feedback()
            estop_epoch = self._estop_epoch
            connection_epoch = self._connection_epoch

        with self._lock:
            with self._safety_lock:
                if self._estop_reason or self._estop_epoch != estop_epoch:
                    return self._feedback("EMERGENCY_STOP_ENGAGED")
                if self._connection_epoch != connection_epoch:
                    return self._feedback("NOT_CONNECTED")
            try:
                access = self._stage_access()
                if action.kind == "observe":
                    state = self._sample(self._connected_backend())
                    with self._safety_lock:
                        code = "EMERGENCY_STOP_ENGAGED" if self._estop_reason else None
                        return self._feedback(code, state=state)
                if not access.real_motion_dispatch_enabled:
                    return self._feedback("HARDWARE_LOCKED")
                self._verified_calibration()
                backend = self._backend
                if backend is None:
                    return self._feedback("NOT_CONNECTED")
                with self._safety_lock:
                    if not self._watchdog_ok():
                        return self._feedback("WATCHDOG_TIMEOUT")

                action = ActionPayload.model_validate(action.model_dump())
            except _SafetyFault as exc:
                return self._fail_safe(exc.code, str(exc))
            except ValidationError as exc:
                return self._fail_safe("INVALID_MOTION_PAYLOAD", str(exc))
            except Exception:
                return self._fail_safe("HARDWARE_IO_FAILURE", "设备遥测失败，已锁存急停")

        # 审批和设备 I/O 等待都不能拖延设备侧的急停。
        if access.requires_hitl:
            try:
                if self._supervised_approval is None or (
                    self._supervised_approval(action.model_copy(deep=True)) is not True
                ):
                    return self._feedback("HITL_REQUIRED")
            except Exception:
                return self._fail_safe("HITL_FAILURE", "人工审批失败，已锁存急停")

        with self._lock:
            with self._safety_lock:
                if self._estop_reason or self._estop_epoch != estop_epoch:
                    return self._feedback("EMERGENCY_STOP_ENGAGED")
                if self._connection_epoch != connection_epoch:
                    return self._feedback("NOT_CONNECTED")

            sent = False
            try:
                self._stage_access()
                self._verified_calibration()
                state = self._sample(backend)
                observation = self._observation(state)
                if observation.estop_engaged:
                    return self._feedback("EMERGENCY_STOP_ENGAGED", state=state)
                decision = self._shield.before_action(
                    ActionContext(observation.episode_id, "hardware", observation, action)
                )
                if decision.outcome != "ALLOW":
                    raise _SafetyFault(decision.reasons[0])
                setpoint = self._target(action, state)
                self._stage_access()
                with self._safety_lock:
                    if self._estop_reason or self._estop_epoch != estop_epoch:
                        return self._feedback("EMERGENCY_STOP_ENGAGED", state=state)
                    if not self._watchdog_ok():
                        return self._feedback("WATCHDOG_TIMEOUT")

                # 设备锁存会拒绝发生在最后一次状态检查之后的并发急停所阻断的提交。
                backend.dispatch(setpoint)
                sent = not self._dry_run_simulator
                with self._safety_lock:
                    self._sent_to_hardware |= sent
                self._step_index += 1
                state = self._sample(backend)
                with self._safety_lock:
                    if self._estop_reason:
                        return self._feedback("EMERGENCY_STOP_ENGAGED", state=state, sent=sent)
                return self._feedback(state=state, sent=sent)
            except _SafetyFault as exc:
                return self._fail_safe(exc.code, str(exc), sent=sent)
            except Exception:
                with self._safety_lock:
                    if self._estop_epoch != estop_epoch:
                        return self._feedback("EMERGENCY_STOP_ENGAGED", sent=sent)
                return self._fail_safe(
                    "HARDWARE_IO_FAILURE", "设备动作或遥测失败，已锁存急停", sent=sent
                )

    def hold(self, duration_s: float) -> StepFeedback:
        return self.send_command(
            ActionPayload(action_id=uuid4().hex, kind="hold", hold_duration_s=duration_s)
        )

    def _latch_estop(self, reason: str, *, repeat: bool = False) -> None:
        with self._safety_lock:
            if self._estop_reason and not repeat:
                return
            self._estop_reason = self._estop_reason or reason or "EMERGENCY_STOP_ENGAGED"
            self._estop_epoch += 1
            self._cancel_watchdog()
            if self._backend is not None:
                try:
                    self._backend.estop()
                except Exception:
                    self._estop_delivery_failed = True

    def estop(self, reason: str) -> None:
        # 操作者重复按下急停会使正在等待现场确认的复位失效。
        self._latch_estop(reason, repeat=True)

    def reset_estop(self, operator_id: str) -> None:
        with self._lock:
            if not operator_id or self._token is None or operator_id != self._token.operator_id:
                raise ValueError("解除急停需要解锁令牌登记的操作者标识")
            with self._safety_lock:
                if not self._estop_reason:
                    return
                estop_epoch = self._estop_epoch
            if not self._stage_access().real_motion_dispatch_enabled:
                raise ValueError("LOCKED：当前阶段不可释放设备急停")
            self._verified_calibration()
            backend = self._connected_backend()
            try:
                self._sample(backend)
                with self._safety_lock:
                    if self._estop_epoch != estop_epoch:
                        raise RuntimeError("收到新的急停请求，解除急停已取消")
                backend.reset_estop(operator_id)
                state = self._sample(backend, reset_epoch=estop_epoch)
                with self._safety_lock:
                    if self._estop_epoch != estop_epoch or state.estop_active:
                        raise RuntimeError("现场设备保持急停，解除急停已取消")
                    self._estop_reason = ""
                    self._estop_delivery_failed = False
            except Exception:
                self._latch_estop("RESET_FAILURE", repeat=True)
                raise

    def query(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if name == "health":
            return self.health().model_dump(mode="json")
        if name == "capabilities":
            return self.capabilities().model_dump(mode="json")
        raise ValueError(f"硬件驱动不支持只读查询 {name!r}")
