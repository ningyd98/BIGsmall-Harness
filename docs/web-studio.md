# Web Studio v1.1 使用与二次开发

在仓库根目录安装 `.[studio]` 后启动服务。标准开发环境安装见 [快速上手](getting-started.md)。

```bash
./scripts/bigsmall-harness studio --app apps/tabletop_arm_workstation/app.yaml
```

打开 [本机 Web Studio](http://127.0.0.1:7860)。远程主机上使用 SSH 本地转发访问回环端口。控制面默认绑定 `127.0.0.1`，浏览器写操作会检查同源。部署时应把认证和访问控制放在受信任的本地或远程入口。

使用真实 MuJoCo EGL 渲染和本地 Ollama 前，确认同级 `../BIGsmall` 仿真环境可用，并结束占用默认端口的 Studio 进程。

```bash
app_dir=apps/tabletop_arm_workstation
./scripts/bigsmall-harness studio --app "$app_dir/app.yaml" \
  --profile "$app_dir/profiles/mujoco_franka.yaml"
```

样板连接 `http://127.0.0.1:11434` 的 `qwen3-vl-research:8b-instruct-q8_0`，可通过 `BIGSMALL_OLLAMA_BASE_URL` 和 `BIGSMALL_OLLAMA_MODEL` 覆盖。「任务控制台」提供「大模型优先」「仅本地边端」「规则优先」和「仅规则」。任务开始规划时读取当前模式。[模型配置和降级策略](app-development.md)

## 六个工作区

| 工作区 | 常用操作 |
| --- | --- |
| 任务控制台 | 提交自由中文任务、选择规划模式、查看技能依赖和在线感知、管理队列 |
| 中间件透视镜 | 观察 G3 误差和 G4 账本，在仿真中调节网络并注入扰动 |
| 人工介入与安全 | 核对待执行动作、批准、拒绝、修改或取消任务，进行受限点动 |
| 技能与策略 | 查看技能契约、触发技能、检查策略健康、快慢环频率与运行指标 |
| 会话与回放 | 选择会话，查看历史事件、导出 HTML 或 Rerun，分析失败、发起仿真复现、导出 LeRobot 布局和反思稿 |
| 系统与知识包 | 查看应用、驱动能力、运行阶段、环境和冻结知识包信息 |

在「任务控制台」输入「麻烦先巡视桌面辨认方块的位置，随后把它捡起，安放在绿框内。」，或从快捷指令开始。规划卡显示模型来源、编排说明、耗时、Token 用量和有向技能依赖。运行中可追踪每步的 G3 门控、G4 恢复、账本验证和最终结果。实时相机的在线感知叠层显示目标位置、表观速度、几何误差上界、夹爪持物状态及帧序号。

页首「急停」作用于当前应用。零 GPU 扰动配置演示一次 G3 拒绝、两次 G4 局部恢复和已验证步骤的保留。拒绝、取消和急停也有独立演练。[样板应用演练](../apps/tabletop_arm_workstation/README.md)

在「会话与回放」选择一个会话，点选首次故障或保护拦截标记可定位事件。可复现的会话可以点击「仿真复现」，完成后打开新会话。包含在线故障注入或网络调整记录的会话使用只读回放，可以检查事件与画面，并导出记录。「导出 LeRobot」会下载数据集 ZIP，「下载反思」会下载 Markdown 草稿。[回放与导出说明](icl-and-agents.md)

## 在线故障注入实验台

打开「中间件透视镜」。仿真中可在实验台调节 RTT（0–1500 毫秒）、丢包率（0–20%）和模型等待期间是否推进仿真时钟，点击「应用网络设置」生效。物理与传感器操作支持推动目标、抓取打滑、深度噪声和丢点、清除深度噪声。推动可选择速度、`+Y` 或 `-Y` 方向以及持续时间。

把 RTT 设为 300 毫秒，勾选「模型思考时世界时钟继续」，应用设置后再提交模型规划任务。在「中间件透视镜」核对模型等待产生的网络开销。物体推动随仿真保持或动作推进，空闲浏览和仅刷新画面不会推进物理时间。按样板教程开启逐步审批和批准后的仿真保持，等接近动作 `APPROACH` 待批时，先点击「推动目标物体」，再批准接近动作。[MuJoCo 扰动演示](../apps/tabletop_arm_workstation/README.md#演示网络延迟和目标移动)

注入后可同时查看最近记录、在线速度、G3 误差上界及 G4 恢复事件。G3 基于在线观测校验动作，拦截后的局部恢复会重新读取当前观测。任务空闲时点击相机工具栏的「重置仿真场景」，清除活动故障和 G4 当前账本，并刷新首帧。急停通过安全工作区单独解锁。

实验台和场景重置仅在 `simulation` 阶段可操作。`shadow`、`dry_run`、`supervised` 和 `guarded_auto` 模式下，服务端拒绝注入和重置，返回 HTTP `403` 并写审计事件。真机默认保持 `LOCKED`。

## 后端接口

Studio 和 `app serve` 通过同一个 FastAPI 控制面操作应用。运行服务后访问 [接口文档](http://127.0.0.1:7860/docs)，也可直接验证常用的本机请求。

```bash
curl -fsS http://127.0.0.1:7860/api/health
curl -fsS http://127.0.0.1:7860/api/state
curl -fsS http://127.0.0.1:7860/api/models
curl -fsS http://127.0.0.1:7860/api/missions
curl -fsS http://127.0.0.1:7860/api/camera/overhead_rgbd/latest.png \
  -o /tmp/workstation-camera.png
```

| 接口 | 用途 |
| --- | --- |
| `GET /api/models` | 当前规划模式、云边模型健康探测、最近耗时和云端熔断状态 |
| `POST /api/models/mode` | 传入 `{"planning_mode":"edge_only"}` 等模式，变更时发布 `planner_mode_changed` |
| `GET /api/sim/faults` | 当前 `network_rtt_ms`、`network_loss_rate`、`pause_world_during_thinking` 和故障历史 `history` |
| `POST /api/sim/faults` | 调整网络参数、注入一项物理故障，或同时执行这两项操作，成功后发布 `fault_injected` |
| `POST /api/sim/reset` | 接受空请求或 `{"seed":20261201}`，重置场景并发布 `scene_reset` |
| `GET /api/camera/{camera_id}/latest.png?seq=...` | 获取最新在线 PNG，使用 `Cache-Control: no-store` |

API 的 RTT 范围为 0–2000 毫秒，`network_loss_rate` 使用 0–0.3 的小数比例。`pause_world_during_thinking: false` 允许模型调用期间按等待时间推进仿真。非仿真阶段访问仿真接口时，响应为 `{"detail":"故障注入仅允许在 simulation 阶段使用"}`。

| `fault_type` | `parameters` |
| --- | --- |
| `TARGET_MOTION` | `speed_m_s` 为 0–0.04 米/秒，`direction_y` 为 `-1` 或 `1`，`duration_s` 为正秒数 |
| `OBJECT_SLIP` | `{}`，模拟抓取打滑 |
| `FRICTION_VARIATION` | `friction_coefficient` 为非负摩擦系数 |
| `PAYLOAD_MASS_VARIATION` | `object_mass_kg` 为正的物体质量，单位为千克 |
| `CAMERA_NOISE` | `depth_noise_m` 为 0–0.05 米，`invalid_depth_fraction` 为 0–0.85 |
| `CLEAR_CAMERA_NOISE` | `{}`，恢复正常深度采样 |

在已启动的仿真会话中，可通过以下请求同时设置 RTT 和推动目标。

```bash
curl -fsS http://127.0.0.1:7860/api/sim/faults
curl -fsS http://127.0.0.1:7860/api/sim/faults \
  -H 'Content-Type: application/json' \
  -d '{"network_rtt_ms":300,"fault_type":"TARGET_MOTION","parameters":{"speed_m_s":0.025,"direction_y":1,"duration_s":0.4}}'
```

`POST /api/missions` 提交任务，`POST /api/hitl/{request_id}/resolve` 记录人工决策，`POST /api/estop` 触发停止，`POST /api/jog` 通过运行时安全链路点动。WebSocket `/ws/events` 推送任务、观测、中间件和安全事件，可用 `since` 参数从已有序号恢复。客户端收到 `camera_frame_updated` 后，可用事件的 `frame_seq` 请求最新帧。会话事件也可以通过 `/api/sessions/{session_id}/events` 读取。[Studio 服务端](../src/bigsmall_harness/studio/server.py)

## 开发与构建

前端在 Node `18.19.1` 上使用 React 18、Vite 5、Tailwind 3 和 TypeScript 5.5 构建。静态页面从 Studio 本机加载所需资源。保持后端在默认端口运行，另开终端启动 Vite。开发服务器将 `/api` 和 `/ws` 代理到本机 7860。

```bash
cd studio-web
npm ci --registry=https://registry.npmmirror.com
npm run dev
```

```bash
cd studio-web
npm run build
```

构建先运行 TypeScript 类型检查，再将静态资源写入 [studio/static](../src/bigsmall_harness/studio/static/)。FastAPI 从这里服务单页应用。前端入口和组件见 [studio-web/src](../studio-web/src/)。

## v1.3 泛化场景工作区

侧栏新增「泛化场景」页，用于不启动正式任务队列时的快速验证：

1. 选择 Core 9 场景、种子与 `OOD-1..4`/`ALL`；
2. 启动后显示 overhead 与单/双臂腕部三视角网格；
3. MOKA 检测结果以 `M1/M2` 叠层显示；
4. 可直接触发高层技能（`PICK`/`PLACE`/`STACK`/`TRACK_PICK`/
   `OPEN_DRAWER`/`BIMANUAL_*`）；
5. 输入中途改口并提交，观察 G3/G4/MTL 告警；
6. 「离线判定」只调用仿真回合结束后的私有 evaluator，不在在线路径暴露真值。

前端继续锁定 Node 18.19.1 + Vite 5.4 + React 18 + Tailwind 3.4。构建：

```bash
cd studio-web
npm ci --registry=https://registry.npmmirror.com
npm run build
```

自测 Studio 使用独立端口 7862，验证后关闭，不干扰端口 7860/18765 的并行主线。
