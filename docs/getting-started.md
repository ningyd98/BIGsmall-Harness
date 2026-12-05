# 快速上手与环境配置指南

本文档介绍如何在本地工作站（Linux / macOS）上配置 `BIGsmall-Harness` 主控环境、LIBERO 隔离环境以及跨仓库桥接后端，并完成端到端体检。

---

## 1. 环境前置要求

- **操作系统**：用 Linux 运行全部可选后端。主控和零 GPU 仿真也可在 macOS 上运行。
- **Python 版本**：主控和 CI 使用 **Python 3.12**；LIBERO 隔离工作进程使用独立 **Python 3.11**（由 `micromamba` 自动创建，不与主环境冲突）。
- **前端开发**：Node 18（最低 18.19.1）。运行仓库随附的 Studio 静态构建产物无需 Node。
- **推荐硬件（GPU 后端）**：NVIDIA GPU ≥ 16 GB VRAM（已在 RTX 4070 Ti SUPER 16 GB + 62 GB RAM 环境验证）。
- **无需 Docker**：本框架采用“零 Docker 优先”策略，所有异构仿真后端通过独立进程组与本地回环 HTTP 协议隔离运行。

---

## 2. 安装主控环境（`.venv`）

获取仓库源码后，在仓库根目录执行。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  -e '.[dev,studio,observability]'
```

发行版名称为 `v1.0.0-alpha.1`，Python 包版本为 `1.0.0a1`。需要 Parquet 导出时可额外安装 `.[dataset]`。

安装完成后，可直接启动零 GPU 工作站。

```bash
./scripts/bigsmall-harness studio --app apps/tabletop_arm_workstation/app.yaml
```

打开 [本机工作站](http://127.0.0.1:7860) 后提交「扫描工作台」。查看 [样板演练](../apps/tabletop_arm_workstation/README.md) 或 [开发自己的应用](app-development.md)。

另开终端执行静态质量检查和离线测试。测试使用本地回环服务，筛选表达式排除外部模拟器及 ROS 环境测试。

```bash
./scripts/bigsmall-harness dev check
.venv/bin/pytest -v -m "not libero and not moveit and not isaac and not bigsmall_mujoco"
```

---

## 3. 配置 LIBERO 隔离环境（用于 Exp 6）

`libero` 与 `robosuite 1.4.1` 强依赖 Python 3.11 和 `mujoco==3.1.6`，与主控环境的 Python 3.12 及新版 MuJoCo 存在依赖冲突。项目提供了一键隔离安装脚本 [`benchmarks/libero/setup_libero_env.sh`](../benchmarks/libero/setup_libero_env.sh)：

```bash
bash benchmarks/libero/setup_libero_env.sh
```

脚本会自动完成以下工作：
1. 在 `.envs/libero` 创建独立 Python 3.11 环境；
2. 安装 `numpy==1.26.4`、`mujoco==3.1.6`、`robosuite==1.4.1`、`bddl==1.0.1`、`torch`、`libero==0.1.1` 及协议通信依赖；
3. 从 Hugging Face 固定提交 `3ba78404b48e8c70fa4ac9782d5aac8e5b46d55f` 拉取 `RLinf/LIBERO-assets` 到 `.envs/libero-assets` 并建立资产软链；
4. 非交互式初始化 `~/.libero/config.yaml`，避免首次导入 LIBERO 时阻塞在标准输入提示。

### 可选环境变量覆盖（国内镜像加速）

脚本默认使用清华 TUNA 与 `hf-mirror.com` 镜像，如需自定义可覆盖：

```bash
export BIGSMALL_MAMBA_EXE=/path/to/micromamba
export BIGSMALL_CONDA_CHANNEL=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
export BIGSMALL_PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
export HF_ENDPOINT=https://hf-mirror.com
```

---

## 4. 多后端配置与显存互斥策略（`configs/runtimes.yaml`）

所有外部运行时的定位路径、默认环境变量与探针（probes）均集中维护在 [`configs/runtimes.yaml`](../configs/runtimes.yaml)：

| Profile 名称 | 对应后端 | 定位方式 | 是否可选 |
| :--- | :--- | :--- | :---: |
| `core_harness` | 主控框架、CLI、`fake_manipulation` | `.venv/bin/python` | 必选 |
| `libero` | LIBERO 隔离 MuJoCo Worker | `.envs/libero/bin/python` | 可选 |
| `bigsmall_mujoco` | 同级 `../BIGsmall` Franka MuJoCo EGL | `../BIGsmall/.venv/bin/python` | 可选 |
| `ros2_moveit` | 同级 `../BIGsmall` ROS 2 Jazzy + MoveIt 2 | `micromamba` (`bigsmall-ros2-jazzy-moveit`) | 可选（Linux） |
| `isaac_sim` | 同级 `../BIGsmall` NVIDIA Isaac Sim 6.0 | `../BIGsmall/cache/isaac-sim-6.0/bin/python` | 可选（Linux+GPU） |
| `ollama_local` | 本地 Ollama 视觉/文本模型服务 | `http://127.0.0.1:11434` | 可选 |

### 16 GB 显存互斥规则

- `isaac_sim` 标记为 `exclusive_profiles` 且声明 `conflicts_with: ["ollama_local"]`。运行 Isaac Sim 验证时，适配器内置的显存守卫会检查可用显存，避免与常驻 GPU 的 Ollama 模型发生 OOM 冲突。
- `core_harness`、`libero`、`bigsmall_mujoco` 与 `ollama_local` 属于 `coexisting_profiles`，可在 16 GB 显存上并行协作（例如 LIBERO 无头 EGL 渲染 + Ollama 4B/8B/12B 边端视觉反馈）。

---

## 5. 环境体检与安全自检

### 跨平台只读环境体检

```bash
./scripts/bigsmall-harness env doctor
```

体检报告以结构化 JSON 输出，逐项检查：
- 各个 Runtime Profile 的解释器存在性与模块导入探针；
- GPU 型号与当前空闲显存、工作区剩余磁盘空间；
- 硬件安全边界（确认 `real_motion_dispatch_enabled == false` 且 `hardware_execution_gate == LOCKED`）；
- 可选组件缺失时标记为 `BLOCKED` 或 `SKIPPED`，不会阻塞主控运行。

### 查看单个 Profile 导出的环境变量

```bash
./scripts/bigsmall-harness env profile libero
```

### 校验安全护栏与硬件锁定状态

```bash
./scripts/bigsmall-harness safety status
./scripts/bigsmall-harness safety verify-shield
```

---

## 6. 常见问题排查

1. **首次导入 LIBERO 卡住无输出**：
   通常是 `~/.libero/config.yaml` 尚未生成，LIBERO 正在等待交互式确认数据集路径。可执行 `echo "N" | .envs/libero/bin/python -c "import libero.libero"` 完成非交互初始化。
2. **无头服务器下 MuJoCo / LIBERO 报 OpenGL 初始化失败**：
   确认环境变量已包含 `MUJOCO_GL=egl` 与 `PYOPENGL_PLATFORM=egl`（使用 `SubprocessBenchmarkHost` 启动 `libero` 或 `bigsmall_franka` 时框架会自动注入）。
3. **跨环境子进程报 `ModuleNotFoundError: No module named 'pydantic'`**：
   请勿将虚拟环境的 `bin/python` 软链接手工替换为系统 `/usr/bin/python3.12`；框架内部已保留 venv 软链接路径以维护正确的 `sys.prefix`。
