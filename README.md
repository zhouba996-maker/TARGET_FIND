# Target Find

**一款由用户圈选示例或开放文本驱动、无需提前训练的多路流实时视觉目标匹配、无人机抗抖跟踪、Webhook 告警与低延迟 RTMP 重推流平台。**

---

## 一、核心功能与适用场景

### 核心功能
- **三模目标定义（零训练即用）**：
  - **视觉示例模式**：上传照片或一键截取当前纯净直播帧，支持 **MobileSAM 粗框/点选自动抠图**、自由套索、多边形、矩形框，支持滚轮 50%~1400% 缩放与顶点微调（拖点/双击边线加点/右键删点），提取去背景精确轮廓 Mask。
  - **开放文本模式**：支持任意英文开放词汇提示（如 `hand, human hand`、`white SUV`），底层经 MobileCLIP 编码，纯文本目标自动跳过 DINOv2 复核，帧率更快，适合强形变目标。
  - **图文混合模式**：同时使用文本提示与多视角视觉特征，兼顾高召回率与特定外观精准锁定。
- **多目标并行 & 多视角参考库**：单路流最多同时追踪 **6 类独立目标**（自动分配区分色与独立跟踪器），每个目标支持录入 **1~6 个不同角度特征**（YOLOE 多槽位不稀释融合 + DINOv2/HSV 多视角最大相似度）。
- **目标档案持久化**：一键将目标的多视角特征、文本提示向量与调参保存到本地磁盘（`profiles/`），支持模糊查重、补充旧档案、手风琴展开单删特征、跨任务毫秒级秒加载。
- **无人机移动视角抗抖跟踪**：每帧全图共享一次 **稀疏光流 GMC（全局运动补偿）** 抵消相机平移/旋转/缩放，配合卡尔曼滤波、双阈值滞回两级匈牙利匹配、三层防重框去重与 SAHI 2×2 切片小目标兜底。
- **低延迟流媒体与双画面诊断**：
  - 支持 **实时分析** 与 **RTMP 重推流** 独立热启停，内置 `h264_nvenc` 硬件编码（自动降级 `libx264`）；
  - 支持 **单画面 AI / 双画面并排对比（原始流 vs AI 流）**、按需降采样预览编码，以及 **框内实时诊断信息**（显示 DINO/颜色/检测置信度与被过滤低分候选框）。
- **结构化告警与 Webhook 异步外发**：支持目标出现、持续停留、离开画面三类事件，带冷却防刷屏、可选 Base64 抓拍图与一键连通测试。
- **多路流任务管理 + 标准 API / Python SDK**：支持最多 8 路直播流共享同一份 GPU 模型显存并发运行，提供 OpenAPI Swagger 文档（`/docs`）与 `TargetFindClient` SDK。

### 适用场景
- 无人机航拍巡检、应急搜救、特定车辆/设备/人员实时盯防与追踪
- 临时性、非固定类别的实时直播流目标查找与二次带框推流
- 园区/工地/仓储监控视频的快速定制化视觉告警接入

---

## 二、系统架构图

```mermaid
flowchart LR
    subgraph Web["交互控制台 & 外部集成"]
        UI["Web 控制台 (web/index.html)"]
        SDK["Python SDK / 业务系统"]
    end

    subgraph API["控制与接口面 (FastAPI + WebSocket)"]
        REST["REST API (tasks / profiles / segment)"]
        WS["WebSocket 遥测 (ws stats)"]
        MJPEG["按需双路预览 (AI / RAW MJPEG)"]
    end

    subgraph GPU["共享 GPU 模型池 (SharedVisionModels, FP16)"]
        SAM["MobileSAM (交互式框/点抠图)"]
        YOLOE["YOLOE-11s-seg (Visual + Text Prompt)"]
        DINO["DINOv2 ViT-S/14 (合并 Batch 外观复核)"]
    end

    subgraph Tasks["多路流任务管理 (TaskManager)"]
        R["LatestFrameReader (最新帧覆盖拉流)"]
        E["VisualTargetEngine (共享 GMC + 多目标跟踪)"]
        A["AlertManager (异步 Webhook 告警)"]
        W["FFmpegStreamWriter (异步 NVENC/x264 推流)"]
    end

    subgraph Store["本地存储 & 流媒体网关"]
        PF["目标档案库 (profiles)"]
        MTX["MediaMTX / ZLMediaKit (RTMP / WebRTC)"]
    end

    UI <--> REST
    UI <--> WS
    MJPEG --> UI
    SDK <--> REST
    REST <--> Tasks
    REST <--> PF
    REST --> SAM
    MTX -->|源 RTMP 流| R
    R --> E
    E <--> YOLOE
    E <--> DINO
    E --> MJPEG
    E --> A
    E --> W
    W -->|带框 AI RTMP 流| MTX
    A -->|HTTP POST JSON| HOOK["第三方 Webhook 服务"]
```

---

## 三、技术栈与版本要求

| 类别 | 组件 / 库 | 推荐版本 | 用途 |
| :--- | :--- | :--- | :--- |
| 运行环境 | Python (Conda) | `3.10` | 核心运行环境 |
| 深度学习 | PyTorch / TorchVision | `2.6.0+cu124` / `0.21.0+cu124` | GPU FP16 推理加速 |
| 开放目标检测 | Ultralytics (`YOLOE` / `SAM`) | `>= 8.3.95`（实测 `8.4.266`） | 视觉/文本提示检测 + MobileSAM 交互抠图 |
| 自监督视觉特征 | `timm` (`vit_small_patch14_dinov2.lvd142m`) | `>= 1.0.9` | 细粒度外观特征提取与余弦相似度复核 |
| 文本编码 | `clip` (`mobileclip_blt.ts`) | Ultralytics 自动安装 | 开放英文文本提示编码 |
| 图像与跟踪 | OpenCV / NumPy / SciPy | `>= 4.9` / `>= 1.26` / `>= 1.12` | 稀疏光流 GMC、卡尔曼滤波、匈牙利匹配、HSV 直方图 |
| Web 与接口 | FastAPI / Uvicorn / Pydantic / WebSockets | `>= 0.111` / `>= 0.30` | REST API、MJPEG 预览、WebSocket 实时状态推送 |
| 音视频处理 | FFmpeg（含 `h264_nvenc` / `libx264`） | `>= 6.0`（conda-forge `9.1`） | 低延迟拉流解码与硬件编码重推 |

---

## 四、硬件要求

| 级别 | GPU | 显存 | CPU / 内存 | 推荐能力 |
| :--- | :--- | :--- | :--- | :--- |
| **最低要求** | NVIDIA GTX 1660 / RTX 3050 | 6 GB | 4 核 / 16 GB | 单路 720p@25fps 实时分析与推流 |
| **推荐配置** | NVIDIA RTX 3060 / 4060 及以上 | 8 ~ 12 GB | 8 核 / 16 ~ 32 GB | 单路 1080p@30fps 多目标并行（3 目标检测帧 ~25ms）或 2~3 路并发 |
| **无 GPU 模式** | CPU（自动降级） | — | 8 核+ / 16 GB | 仅建议功能调试与离线验证，实时帧率较低 |

> **实测参考（RTX 4060 Laptop 8GB · 1080p · 3 目标并发）**：总显存占用约 `2.8 ~ 3.5 GB`，检测帧耗时 `~25 ms`，共享光流 GMC `~8.4 ms`，配合 `detect_interval=2` 与 `h264_nvenc` 硬编可稳定满帧推流。

---

## 五、目录结构说明

```text
target_find/
├── main.py                      # 服务启动入口（Uvicorn + FastAPI）
├── config.py                    # 全局配置与环境变量定义
├── environment.yml              # Conda 一键复现环境清单（含 Python 3.10 + FFmpeg + CUDA 依赖）
├── requirements.txt             # Python pip 依赖清单
├── README.md                    # 项目说明文档
├── doc/
│   └── technical_architecture.md # 算法与系统详细技术方案文档
├── core/
│   ├── types.py                 # 核心数据结构（BBox/TargetSlot/TrackedObject/PipelineStats）
│   ├── detector.py              # 共享线程安全 YOLOE 检测器（支持多目标多槽位与文本提示）
│   ├── feature_extractor.py     # DINOv2 ViT-S/14 批量特征提取 + 64x64 快速 HSV 直方图
│   ├── segmenter.py             # MobileSAM 粗框/点选交互式自动分割与顶点抽稀
│   ├── tracker.py               # 无人机稀疏光流 GMC + 卡尔曼滤波 + 双阈值防重框跟踪器
│   ├── engine.py                # SharedVisionModels 共享池 + VisualTargetEngine 引擎
│   ├── profile_store.py         # 目标档案本地磁盘持久化与模糊检索
│   └── alerts.py                # 结构化事件状态机与异步 Webhook 派发器
├── stream/
│   ├── reader.py                # LatestFrameReader 最新帧覆盖拉流与自动重连
│   ├── writer.py                # FFmpegStreamWriter 异步后台写线程（NVENC/x264）
│   ├── visualizer.py            # 多目标彩色画框、诊断微条与目标缩略图叠加
│   ├── pipeline.py              # 单路流处理流水线（按需双路 MJPEG + 独立推流热开关）
│   └── manager.py               # TaskManager 多路流并发任务管理器
├── api/
│   ├── schemas.py               # Pydantic 请求/响应模型
│   └── server.py                # 标准化 REST / MJPEG / WebSocket 路由定义
├── sdk/
│   ├── __init__.py
│   └── client.py                # TargetFindClient 标准 Python SDK
├── web/
│   └── index.html               # 单页现代化暗色无人机视觉追踪控制台
├── scripts/
│   └── test_offline.py          # 离线视频端到端算法验证脚本
├── weights/                     # 自动缓存的模型权重（yoloe-11s-seg.pt, mobile_sam.pt）
└── profiles/                    # 持久化保存的目标档案目录（自动创建）
```

---

## 六、本地开发、构建与运行命令

### 1. 一键创建与更新 Conda 环境（推荐，使用 `environment.yml`）
```powershell
# 首次创建环境
conda env create -f environment.yml

# 后续依赖更新时同步环境
conda env update -f environment.yml --prune
```

> 或分步手动安装：
> ```powershell
> conda create -n target_find python=3.10 ffmpeg --override-channels -c conda-forge -y
> conda activate target_find
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
> pip install -r requirements.txt
> ```

### 2. 在 Conda 环境下运行服务
```powershell
# 方式 A：先激活环境再启动（推荐）
conda activate target_find
python main.py

# 方式 B：不切换当前终端环境，直接通过 conda run 启动
conda run --no-capture-output -n target_find python main.py

# 方式 C：指定自定义端口或设备启动（Windows PowerShell 示例）
conda activate target_find
$env:TF_PORT="8080"; $env:TF_DEVICE="cuda:0"; python main.py
```
- **Web 控制台**：`http://127.0.0.1:8000`
- **交互式 API 文档（Swagger）**：`http://127.0.0.1:8000/docs`
- 退出环境：`conda deactivate`

### 3. 本地测试推流与离线验证（均在 `target_find` 环境下执行）
```powershell
conda activate target_find

# 方式 A：配合 MediaMTX 模拟 RTMP 源流循环推送（直接使用 conda 环境内置的 ffmpeg）
ffmpeg -re -stream_loop -1 -i drone_test.mp4 -c copy -f flv rtmp://127.0.0.1:1935/live/raw

# 方式 B：离线视频算法验证（无需 RTMP 服务器）
python scripts/test_offline.py --video drone.mp4 --ref ref.jpg --bbox 100 120 260 280 --out result.mp4
```

---

## 七、配置项说明与环境变量

所有配置集中在 [config.py](file:///d:/App/JetBrains/PyCharm%20workspaces/target_find/config.py)，均支持通过环境变量覆盖（前缀 `TF_`）：

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `TF_HOST` | `0.0.0.0` | HTTP/WebSocket 服务监听地址 |
| `TF_PORT` | `8000` | 服务监听端口 |
| `TF_DEVICE` | `cuda:0` | 推理计算设备（无 CUDA 时自动降级 `cpu`） |
| `TF_FP16` | `true` | 是否开启 GPU 半精度 FP16 推理 |
| `TF_YOLOE_WEIGHTS` | `weights/yoloe-11s-seg.pt` | YOLOE 检测模型权重路径 |
| `TF_SAM_WEIGHTS` | `weights/mobile_sam.pt` | MobileSAM 交互抠图模型权重路径 |
| `TF_DINOV2_MODEL` | `vit_small_patch14_dinov2.lvd142m` | `timm` DINOv2 外观特征模型名 |
| `TF_DINOV2_IMG_SIZE` | `224` | DINOv2 输入裁剪尺寸 |
| `TF_DETECT_INTERVAL` | `2` | 检测帧间隔（每 N 帧运行一次全图检测，中间帧靠光流跟踪） |
| `TF_YOLOE_CONF` | `0.12` | YOLOE 候选召回置信度下限 |
| `TF_YOLOE_IOU` | `0.50` | 检测器内部 NMS IoU 阈值 |
| `TF_YOLOE_IMGSZ` | `640` | YOLOE 推理输入尺寸 |
| `TF_MAX_PROPOSALS` | `16` | 单目标每帧最多进入复核的候选框数 |
| `TF_SIM_HIGH` | `0.62` | 新目标激活画框的综合相似度高阈值 |
| `TF_SIM_LOW` | `0.48` | 已锁定目标持续维持跟踪的低阈值 |
| `TF_COLOR_WEIGHT` | `0.18` | HSV 颜色相似度在综合得分中的权重 |
| `TF_ENABLE_SAHI` | `true` | 连续丢目标时是否启用 2×2 重叠切片小目标兜底 |
| `TF_SAHI_INTERVAL` | `20` | 连续无目标多少帧后触发一次 SAHI 切片巡检 |
| `TF_ENABLE_GMC` | `true` | 是否启用无人机稀疏光流全局运动补偿 |
| `TF_TRACK_MIN_HITS` | `2` | 新轨迹连续命中多少帧后转正画框 |
| `TF_TRACK_MAX_AGE` | `12` | 已确认目标遮挡丢失后惯性外推保持的最大帧数 |
| `TF_TRACK_IOU_THRESH` | `0.20` | 跟踪关联 IoU 下限 |
| `TF_INPUT_URL` | `rtmp://127.0.0.1:1935/live/raw` | 默认源直播流地址 |
| `TF_OUTPUT_URL` | `rtmp://127.0.0.1:1935/live/ai` | 默认 AI 带框重推流地址 |
| `TF_OUTPUT_FPS` | `25` | 默认重推流帧率 |
| `TF_OUTPUT_BITRATE` | `3500k` | 重推流 H.264 目标码率 |
| `TF_PREFER_NVENC` | `true` | 优先使用 NVIDIA `h264_nvenc` 硬编，不可用时自动降级 `libx264` |

---

## 八、接口、Webhook 回调、WebSocket 与 SDK 说明

### 1. 核心 REST API 一览

| 分组 | 方法与路径 | 说明 |
| :--- | :--- | :--- |
| **系统** | `GET /api/health` | 健康检查与默认流配置 |
| **交互抠图** | `POST /api/segment/point` | MobileSAM 粗框（`bbox`）或点击（`points`/`labels`）自动分割，返回可编辑顶点 |
| **多路流任务** | `GET /api/tasks` / `POST /api/tasks` / `DELETE /api/tasks/{id}` | 列举、新建、删除直播流分析通道（默认内置 `default`） |
| **流与推流控制** | `POST /api/tasks/{id}/start` / `stop` | 启动/停止实时分析（默认仅网页预览） |
| | `POST /api/tasks/{id}/push/start` / `stop` | 在分析运行期间独立热启停 RTMP 重推流 |
| | `POST /api/tasks/{id}/params` | 在线热调整阈值、帧间隔、SAHI 与诊断模式开关 |
| **多目标管理** | `GET /api/tasks/{id}/targets` / `POST .../targets/create` | 列举目标槽位 / 新建命名空目标槽位 |
| | `POST /api/tasks/{id}/targets` | 上传图片与轮廓（`polygon`）/矩形（`x1..y2`），新增目标或追加新视角 |
| | `POST /api/tasks/{id}/targets/{tid}/text` | 设置或清空目标的开放英文文本提示词 |
| | `PATCH /api/tasks/{id}/targets/{tid}` | 单独暂停或恢复某个目标槽位的追踪 |
| | `DELETE /api/tasks/{id}/targets/{tid}` / `.../views/{vid}` | 删除整个目标槽位或单张特征图 |
| **目标档案库** | `GET /api/profiles` / `GET /api/profiles/search?q=...` | 列举/模糊搜索持久化目标档案 |
| | `POST /api/profiles` / `POST /api/profiles/{pid}/append` | 保存目标为新档案 / 将特征补充合并到已有档案 |
| | `POST /api/tasks/{id}/profiles/{pid}/load` | 将档案毫秒级热加载到指定直播通道 |
| | `DELETE /api/profiles/{pid}` / `.../views/{vid}` | 删除档案或单张特征图 |
| **告警管理** | `GET/POST /api/tasks/{id}/alerts/config` | 查询或更新 Webhook 告警配置 |
| | `GET /api/tasks/{id}/alerts/events` / `POST .../alerts/test` | 拉取最近告警历史 / 发送测试 Webhook 回调 |
| **预览与截帧** | `GET /api/tasks/{id}/preview/ai` / `preview/raw` | AI 标注流与纯净原始流 MJPEG 实时预览 |
| | `GET /api/tasks/{id}/snapshot` | 抓取当前最新一帧无框纯净原始图 JPEG |

### 2. Webhook 异步回调格式（HTTP POST JSON）
触发事件类型：`target_appeared`（首次出现）、`target_dwelling`（持续停留超设定秒数）、`target_lost`（离开画面）、`webhook_test`（连通测试）。

```json
{
  "event_id": "a1b2c3d4e5",
  "event_type": "target_dwelling",
  "task_id": "default",
  "task_name": "无人机主通道",
  "target_id": "3be4e781",
  "target_name": "白色越野车",
  "track_id": 2,
  "score": 0.784,
  "dwell_sec": 3.12,
  "bbox": [412.0, 265.5, 588.2, 392.0],
  "timestamp": 1735622400.15,
  "webhook_status": "queued",
  "snapshot_base64": "<可选 Base64 JPEG 抓拍图>"
}
```

### 3. WebSocket 实时遥测
- 连接地址：`ws://<host>:<port>/ws/tasks/{task_id}/stats`
- 推送频率：每 `500 ms` 推送一次 JSON，包含 `stats`（输入/输出 FPS、AI 耗时、GMC 耗时、活跃目标数、编码器状态、告警计数等）和 `recent_alerts`（最近 8 条告警记录）。

### 4. Python SDK 调用示例
```python
from sdk import TargetFindClient

client = TargetFindClient("http://127.0.0.1:8000")
task = client.create_task("西门无人机")
tid = task["task_id"]

# 添加视觉示例目标（也可配合多边形 polygon 参数）
client.add_target(tid, "ref_car.jpg", name="白色越野车", bbox=(0.2, 0.3, 0.6, 0.7))

# 配置 Webhook 告警
client.configure_webhook(tid, enabled=True, webhook_url="http://127.0.0.1:9000/hook", dwell_sec=3.0)

# 启动实时分析并开启 RTMP 重推
client.start_stream(tid, input_url="rtmp://127.0.0.1:1935/live/raw", output_url="rtmp://127.0.0.1:1935/live/ai", enable_push=True)
```

---

## 九、中间件与外部依赖说明

| 依赖项 | 必选/可选 | 说明 |
| :--- | :--- | :--- |
| **FFmpeg** | 必选（推流） | Conda 环境已内置 `conda-forge::ffmpeg`；负责 H.264 编码与 RTMP 封装推流 |
| **MediaMTX / ZLMediaKit** | 推荐（RTMP 网关） | 负责接收无人机源流与 AI 重推流，并对外提供 RTMP / RTSP / WebRTC / HTTP-FLV 分发；单二进制文件零配置启动 |
| **NVIDIA 驱动 & CUDA** | 推荐 | 驱动需支持 CUDA 12.x 及 NVENC 硬件编码（无 GPU 时可降级 CPU + `libx264`） |
| **预训练模型权重** | 首次联网自动下载 | `weights/yoloe-11s-seg.pt` (~26MB)、`weights/mobile_sam.pt` (~39MB)、`mobileclip_blt.ts` (~572MB)、HuggingFace `dinov2` (~85MB) |

---

## 十、部署方式

### 1. Windows 单机部署（推荐现场/边缘工作站）
1. 安装 Miniconda 与 NVIDIA 最新驱动，按第六节完成 `target_find` 环境安装；
2. 提前运行一次服务以缓存模型权重至 `weights/`、根目录及 `~/.cache/huggingface/`；
3. 启动 MediaMTX（监听 `1935` 端口），再运行 `python main.py`（可配置环境变量 `TF_PORT=8000`、`TF_PREFER_NVENC=true`）。

### 2. Linux 服务器常驻部署（systemd）
```ini
[Unit]
Description=Target Find Live Visual Tracker
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/target_find
Environment="PATH=/opt/miniconda3/envs/target_find/bin:/usr/local/bin:/usr/bin"
Environment="TF_HOST=0.0.0.0"
Environment="TF_PORT=8000"
ExecStart=/opt/miniconda3/envs/target_find/bin/python main.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

### 3. 内网 / 离线环境部署注意事项
- 在有网环境预先下载全部模型权重并打包迁移：`weights/` 目录、`mobileclip_blt.ts` 以及 HuggingFace 缓存目录（`~/.cache/huggingface/hub/models--timm--vit_small_patch14_dinov2.lvd142m`）；
- 启动服务前设置环境变量 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`，即可实现完全断网离线运行。
