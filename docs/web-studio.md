# Web Studio 使用与二次开发

在仓库根目录安装 `.[studio]` 后启动服务。标准开发环境安装见 [快速上手](getting-started.md)。

```bash
./scripts/bigsmall-harness studio --app apps/tabletop_arm_workstation/app.yaml
```

打开 [本机 Web Studio](http://127.0.0.1:7860)。远程主机上使用 SSH 本地转发访问回环端口。控制面默认绑定 `127.0.0.1`，浏览器写操作会检查同源。部署时应把认证和访问控制放在受信任的本地或远程入口。

## 六个工作区

| 工作区 | 常用操作 |
| --- | --- |
| 任务控制台 | 看实时相机、提交文本任务、查看队列、暂停、恢复、抢占或取消 |
| 中间件透视镜 | 看时间域、G3 拒绝、G4 提交与恢复、云边预算及护栏统计 |
| 人工介入与安全 | 核对待执行动作、批准、拒绝、修改或取消任务，进行受限点动 |
| 技能与策略 | 查看技能契约、触发技能、检查策略健康、快慢环频率与运行指标 |
| 会话与回放 | 选择会话，查看历史事件、导出 HTML 或 Rerun，分析失败、发起仿真复现、导出 LeRobot 布局和反思稿 |
| 系统与知识包 | 查看应用、驱动能力、运行阶段、环境和冻结知识包信息 |

页首「急停」作用于当前应用。样板教程演示拒绝、取消、急停及扰动恢复。默认扰动场景应看到 1 次 G3 拒绝、2 次 G4 局部恢复和 0 次已完成动作重提交。[官方样板演练](../apps/tabletop_arm_workstation/README.md)

在「会话与回放」选择一个会话，点选首次故障或保护拦截标记可定位事件。点击「仿真复现」，完成后可打开新会话。「导出 LeRobot」会下载数据集 ZIP，「下载反思」会下载 Markdown 草稿。[回放与导出说明](icl-and-agents.md)

## 后端接口

Studio 和 `app serve` 通过同一个 FastAPI 控制面操作应用。运行服务后访问 [接口文档](http://127.0.0.1:7860/docs)，也可直接验证常用的本机请求。

```bash
curl -fsS http://127.0.0.1:7860/api/health
curl -fsS http://127.0.0.1:7860/api/state
curl -fsS http://127.0.0.1:7860/api/camera/overhead_rgbd/latest.png \
  -o /tmp/workstation-camera.png
```

`POST /api/missions` 提交任务。 `POST /api/hitl/{request_id}/resolve` 记录人工决策， `POST /api/estop` 触发停止， `POST /api/jog` 走运行时安全链路。WebSocket `/ws/events` 推送任务、观测、中间件和安全事件，可用 `since` 参数从已有序号恢复。会话事件也可以通过 `/api/sessions/{session_id}/events` 读取。接口和请求模型见 [Studio 服务端](../src/bigsmall_harness/studio/server.py)。

## 开发与构建

前端使用 Node 18（最低 18.19.1）、React 18、Vite 5、Tailwind 3 和 TypeScript 5.5。保持后端在默认端口运行，另开终端启动 Vite。开发服务器将 `/api` 和 `/ws` 代理到本机 7860。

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
