# v1.3 泛化仿真场景套件

v1.3 把原有的“单臂单方块”MuJoCo 底座扩展为 Core 9 场景：6 个单臂场景
（`S-A1`、`S-A2`、`S-A3`、`S-B1`、`S-C1`、`S-C2`）与 3 个双臂场景
（`S-D1`、`S-D2`、`S-D3`）。`S-A3` 按种子确定性展开为 `S-A3a` 改口与
`S-A3b` 视觉可观测不可解两个子类。

## 1. 资产与场景构建

- `assets/scenes/robots/franka_panda/scene.xml` 按字节只读拷贝自冻结论文基线，
  SHA-256 记录在资产 `NOTICE.md` 中。
- `envs/generalized_mujoco/scene_builder.py` 在内存中生成单/双臂 MJCF，
  使用 `mujoco.MjSpec` 完成四维 OOD 域随机化后编译。
- 双臂沿 Y 轴并排，桌面中心 `(0.48, 0.0)`；中央交接区距两臂约 `0.658 m`，
  对侧远端 `0.959 m` 超出单臂 `0.855 m` 可达半径。

## 2. 零真值边界

`perception/multi_object_rgbd.py` 与 `perception/moka_marker.py` 只接收
`ObservationPayload` 中的相机、本体与带时间戳的在线估计。物体位置、
偏航、尺寸和速度均来自 RGB-D 反投影与跨帧滤波；不读取 `qpos`、`qvel`、
`xpos`、接触 ID、质量或故障注入参数。`dev leak-audit` 将新增在线模块纳入
AST 扫描。

## 3. 评测分栏

- `evaluation/mtl_judge.py` 把硬安全违例与 `:never` / `:until` 软义务分开。
- `evaluation/plan_evaluator.py` 使用全分母完成率与恢复惩罚计算确定性 `RSR`，
  恢复上限 `Rcap = 60.0 s`。
- `evaluation/app_runner.py` 将 `EmbodiedApp` 任务与矩阵结果桥接，保留
  `completed_resubmissions`、G3 拦截、G4 局部恢复等原账本指标。

## 4. 双臂与 Web Studio

- Dual-Franka 沿 Y 轴并排，三视角 `overhead_rgbd`、`left_wrist_rgb`、
  `right_wrist_rgb`；腕部 MOKA 色标在 overhead 与对侧腕相机中形成多视角
  一致编号，交接门控要求 `<= 8 mm`。
- `skills/bimanual_executor.py` 提供字典序共享资源锁、租约、持续维护型
  不变量和安全检查点；`middleware/safety_shield.py` 提供 1 cm 步长全连杆
  胶囊预演。
- `studio-web` 新增「泛化场景」工作区：Core 9 切换、三视角网格、MOKA 叠层、
  四维 OOD 开关、中途改口、MTL 告警与离线成功判定。使用 Node 18.19.1
  锁定 Vite 5.4 构建。
