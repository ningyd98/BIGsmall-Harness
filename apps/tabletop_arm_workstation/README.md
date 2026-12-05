# 桌面机械臂智能工作站

默认使用零 GPU 的 `fake_arm` 演示扫描、定位、接近、抓取、搬运、放置及开容器。应用使用内置中文任务路由，无需模型服务或 API 密钥。抓取在动作下发前等待人工审批。

## 零 GPU 快速体验

在 BIGsmall-Harness 仓库根目录执行。已有可用的 `.venv` 和 Studio 依赖时可直接运行第二段。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e '.[studio]'
```

```bash
app_dir=apps/tabletop_arm_workstation
./scripts/bigsmall-harness app run --app "$app_dir/app.yaml" '扫描工作台'
./scripts/bigsmall-harness studio --app "$app_dir/app.yaml"
```

单次扫描应返回 `SUCCEEDED`。保持 Studio 进程运行并打开 [工作站](http://127.0.0.1:7860)。如果 Studio 运行在远程主机，可以通过 SSH 本地端口转发访问，例如 `ssh -N -L 7860:127.0.0.1:7860 192.168.3.221`。

1. 在「任务控制台」的「实时相机」查看俯视图，在「下发任务」输入「把目标物体搬到目标区」，点击「提交任务」。
2. 任务显示「等待审批」时，打开「人工介入与安全」。核对「待执行动作 JSON」后点击「批准」。
3. 回到「任务控制台」，确认任务成功、物体位于目标区。可再提交「打开容器」，观察开容器任务及其在线反馈。

```mermaid
flowchart LR
    Scan[扫描] --> Locate[定位目标] --> Approach[接近抓取位]
    Approach --> HITL{批准本次抓取}
    HITL -->|批准| Grasp[抓取] --> Place[搬运并放置]
    HITL -->|拒绝或取消| End[结束任务]
```

五层中间件由默认应用启用，包含世界时钟、安全护栏、云边调度、G3 观测一致性校验和 G4 效果恢复。审批通过后，动作仍需经过运行时检查。

### 用 CLI 提交和审批

继续使用已运行的 Studio 服务。在仓库根目录另开终端执行以下命令。使用 `app status` 查看 `pending_hitl` 中对应的 `request_id`，再代入审批命令。

```bash
./scripts/bigsmall-harness app send '把目标物体搬到目标区'
./scripts/bigsmall-harness app status
./scripts/bigsmall-harness app hitl '<request_id>' approve
./scripts/bigsmall-harness app status
```

如用自定义端口，在各控制命令加上 `--server http://127.0.0.1:<端口>`。带审批的任务通过持续运行的 Studio 或 `app serve` 提交，审批窗口为 120 秒。

## 在 Studio 演练拒绝、取消和急停

使用默认仿真配置。每次演练从新的 Studio 进程开始，以取得同一初始场景。完成上一轮后用 `Ctrl+C` 结束进程，再运行快速体验中的 Studio 启动命令。

| 演练 | 在「等待审批」出现时执行 | 只读核验 |
| --- | --- | --- |
| 拒绝抓取 | 在「人工介入与安全」点击「拒绝」 | 任务最终为 `FAILED`，审批记录已关闭，账本未提交 `grasp` 和 `place` |
| 取消任务 | 在同一审批卡点击「取消任务」 | 任务最终为 `CANCELLED`，审批列表为空 |
| 急停 | 点击页首「急停」 | 页首显示「急停已锁定」，任务最终为 `ESTOPPED`，`health.estop_active` 为 `true` |

取消或急停后，用「任务队列」「中间件透视镜」「会话与回放」或 `./scripts/bigsmall-harness app status` 读取状态。审批、任务终止和急停事件可在「会话与回放」中核对。

## 注入扰动并观察 G3 和 G4

结束原 Studio 进程，按以下命令启动新会话。

```bash
app_dir=apps/tabletop_arm_workstation
./scripts/bigsmall-harness studio --app "$app_dir/app.yaml" \
  --profile "$app_dir/profiles/perturbation.yaml"
```

1. 提交「把目标物体搬到目标区」，逐次核对并批准抓取请求。
2. 每次批准后，工作台执行一次经安全护栏校验的 0.05 秒仿真保持。接近目标后的第一次保持触发目标横移 12 mm，额外的只读观测不会改变触发时机。G3 拦截来源观测已失效的抓取动作，G4 重新观测并重算受影响的抓取。
3. 首次实际夹取时，在线反馈显示夹取打滑，持物条件未成立。G4 据此执行局部恢复并重新请求抓取审批。预计出现三次抓取审批，最后一次成功后继续搬运放置。
4. 在「中间件透视镜」查看 G3 拒绝和 G4 提交账本。也可执行 `./scripts/bigsmall-harness app status`，核对 `metrics.g3_rejections` 至少为 1、`metrics.g4.local_recoveries` 为 2、`metrics.g4.completed_resubmissions` 为 0，且该任务最终为 `SUCCEEDED`。

## 切换底座

以下命令从仓库根目录运行。每次切换前先结束当前 Studio 进程。可用 `./scripts/bigsmall-harness env doctor` 检查可选运行时。

```bash
app_dir=apps/tabletop_arm_workstation
```

### Franka MuJoCo EGL

该配置通过同级 `../BIGsmall/.venv/bin/python` 启动隔离进程，并使用同级仓库的场景资产。验证范围为驱动挂载、工作台扫描和 EGL 相机帧。

```bash
./scripts/bigsmall-harness studio --app "$app_dir/app.yaml" \
  --profile "$app_dir/profiles/mujoco_franka.yaml"
```

在 Studio 提交「扫描工作台」，确认任务成功并显示 `overhead_rgbd` 画面。也可在另一终端取帧。

```bash
curl -fsS http://127.0.0.1:7860/api/camera/overhead_rgbd/latest.png \
  -o /tmp/tabletop-mujoco.png
file /tmp/tabletop-mujoco.png
```

### LIBERO 隔离仿真

环境缺失时先执行 `bash benchmarks/libero/setup_libero_env.sh`。脚本安装 Python 3.11 隔离环境、固定版本的资产，在 `~/.libero/config.yaml` 写入 LIBERO 路径配置。配置中的 `assets` 经环境内的链接指向仓库内 `.envs/libero-assets`。如更换仓库目录，确认 `assets`、`bddl_files` 和 `init_states` 仍指向有效路径。

```bash
.envs/libero/bin/python --version
./scripts/bigsmall-harness studio --app "$app_dir/app.yaml" \
  --profile "$app_dir/profiles/libero.yaml"
```

在 Studio 提交「扫描工作台」，确认任务成功并查看 `agentview_rgb` 和 `eye_in_hand_rgb`。此配置选择 `libero_spatial:0`，使用 `object_shift` 在回合初始化时施加确定性位置扰动。本节验证驱动挂载、扫描和相机帧。运行中 G3 和 G4 的扰动恢复使用上一节的零 GPU 配置。

```bash
curl -fsS http://127.0.0.1:7860/api/camera/agentview_rgb/latest.png \
  -o /tmp/tabletop-libero.png
file /tmp/tabletop-libero.png
```

### ROS 2 Jazzy 与 MoveIt 2 规划演练

该配置通过同级 BIGsmall 的 ROS 2 Jazzy / MoveIt 2 运行时，在 `dry_run` 阶段请求 Panda 无碰撞轨迹规划。确保同级运行时和 MoveIt 工作区已可用。

```bash
./scripts/bigsmall-harness studio --app "$app_dir/app.yaml" \
  --profile "$app_dir/profiles/ros2_moveit.yaml"
```

在 Studio 提交「演练规划」，或在另一终端执行 `./scripts/bigsmall-harness app send '演练规划'`。任务使用米制目标 `[0.42, 0.0, 0.45]`。任务成功后，打开「会话与回放」，在对应任务的「动作执行反馈」事件内展开「事件数据」。在 `details` 中核对 `point_count > 0`、`collision_validation_claimed == true`、`sent_to_hardware == false` 和 `direct_moveit_execute_called == false`。

### Isaac Sim 6.0

```bash
./scripts/bigsmall-harness studio --app "$app_dir/app.yaml" \
  --profile "$app_dir/profiles/isaac_franka.yaml"
```

该配置使用同级 `../BIGsmall/cache/isaac-sim-6.0/bin/python`。在 Studio 可提交「扫描工作台」核对驱动连接和观测。扫描读取适配器状态。真正启动独立物理仿真时，适配器通过已有的显存守卫检查 NVIDIA GPU，显存已用量超过 4500 MiB 时返回 `GPU_VRAM_CONFLICT`。在 16 GB GPU 上，运行 Isaac 物理验证前应释放 Ollama 等模型所占显存。

## 真机锁定模板

可任选以下一种模板验证替身状态。每次切换前先结束当前 Studio 进程。

```bash
./scripts/bigsmall-harness studio --app "$app_dir/app.yaml" \
  --profile "$app_dir/profiles/franka_real_locked.yaml"

./scripts/bigsmall-harness studio --app "$app_dir/app.yaml" \
  --profile "$app_dir/profiles/so100_real_locked.yaml"
```

两种模板均使用 `stage: dry_run`、`dry_run_simulator: true` 和 `MONO_REALTIME_V1`。通过 `./scripts/bigsmall-harness app status` 查看 `health.details`，确认 `hardware_execution_gate == "LOCKED"`、`real_motion_dispatch_enabled == false`、`sent_to_hardware == false`。硬件驱动入口只接受实时单调时钟域。

现场接入由设备负责人检查厂商 SDK、设备侧独立急停及看门狗。Franka 需核对 Panda 或 FR3 机型及 FCI，SO-100 系列需核对机型及 Feetech 串口舵机映射。确认基座坐标系、关节零位、工具中心点、工作区和速度限制后保存现场标定文件。应用使用标定文件的 SHA-256 指纹验证标定内容。

实际放行属于现场发布流程。运行时要求具名操作者、UTC 确认时间、标定 SHA-256、已验证的急停看门狗和明确的环境解锁确认（`BIGSMALL_ALLOW_REAL_HARDWARE`），还需受信任的设备后端以及独立配置的有限安全边界。应用和驱动都校验解锁材料。`supervised` 阶段要求人工批准，`guarded_auto` 阶段要求看门狗不超过 500 ms。随样板提供的 CLI 配置用于锁定演练。

## 校验和重建 ICL 冻结包

工作站启动时校验 `icl_package/` 的文件哈希，并注册只读检索工具。可在「系统与知识包」查看包标识和清单指纹。初始经验和故障恢复资料放在 `icl_seed/`。

```bash
app_dir=apps/tabletop_arm_workstation
./scripts/bigsmall-harness icl verify "$app_dir/icl_package"

rebuild_dir=$(mktemp -d)
./scripts/bigsmall-harness icl build \
  --source "$app_dir/icl_seed" \
  --destination "$rebuild_dir/icl_package" \
  --package-id tabletop-workstation-v1 \
  --memory '桌面操作经验:tabletop-operation.md' \
  --memory '抓取故障恢复:recovery.md'
./scripts/bigsmall-harness icl verify "$rebuild_dir/icl_package"
diff -r "$app_dir/icl_package" "$rebuild_dir/icl_package"
```

两次校验应得到相同的清单 SHA-256，`diff` 应无输出。工作站的会话记录保存在仓库根目录 `sessions/tabletop_arm_workstation/`。
