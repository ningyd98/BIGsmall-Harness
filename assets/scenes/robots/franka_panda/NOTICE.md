# Franka Panda MuJoCo 场景资产说明

本目录的 `scene.xml` 从冻结论文基线 `../BIGsmall/assets/robots/franka_panda/scene.xml`
按字节只读拷贝，用于 BIGsmall-Harness v1.3 单臂与双臂场景的机器人几何基线。

- 原始 SHA-256：`66a0e27047e530a141259f1d74155d404d71a4d7cae4520f7e0c87140dbe87e2`
- 原始仓库：`/home/ningyd/文档/ChatGPT/BIGsmall`
- 使用范围：仅 MuJoCo/CI 物理仿真，不代表任何真机控制权限。
- 冻结仓库保持只读；v1.3 的缩放、命名空间和双臂布局由
  `src/bigsmall_harness/envs/generalized_mujoco/scene_builder.py` 在内存中生成。
