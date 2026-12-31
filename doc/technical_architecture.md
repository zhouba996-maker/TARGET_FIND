# Target Find 技术方案文档（从目标采集到实时推理与推流）

## 1. 背景与核心目标

本系统面向**无人机移动视角实时直播场景**，实现一套由**用户上传照片并圈选任意目标驱动**的开放目标匹配、稳定跟踪与低延迟重推流方案。

### 核心设计约束
- **无预设类别、无文本提示词**：不依赖固定类别检测模型（如 COCO 80 类 YOLO），也不依赖文本提示词，任意目标（越野车、箱子、设备、人员等）即圈即用。
- **动态热更新**：在直播流分析与推流不中断的前提下，随时更换参考图和圈选区域，毫秒级切换追踪目标。
- **适配无人机移动画面**：放弃传统固定机位背景建模（MOG2/帧差法），直接应对镜头平移、旋转、缩放及地面静止目标。
- **低延迟实时重推**：输出带目标框与状态标注的新 RTMP 直播流，并支持网页端实时预览与独立控制推流开关。

---

## 2. 整体系统架构

系统采用**控制面、流媒体面、AI 推理面三层解耦**架构，确保参考目标更新、AI 推理波动和推流开关互不阻塞。

```mermaid
flowchart LR
    subgraph UI["交互与控制面 (Web + FastAPI)"]
        A["上传参考照片"] --> B["智能选区(MobileSAM框/点) / 套索 / 多边形 / 矩形"]
        B --> C["滚轮缩放 + 顶点边缘微调"]
        C --> D["POST /api/reference 原子热更新"]
        E["实时调参 & 独立推流开关"] --> F["FastAPI 控制服务"]
    end

    subgraph Core["视觉推理引擎 (GPU FP16)"]
        D --> G["参考目标建模: YOLOE VPE + DINOv2 原型库 + HSV 直方图"]
        G -. "原子替换 TargetTemplate" .-> H["VisualTargetEngine"]
        H --> H1["YOLOE Visual-Prompt 候选召回"]
        H1 --> H2["DINOv2 + HSV 批量外观复核"]
        H2 --> H3["DroneGMCTracker 稀疏光流补偿跟踪"]
    end

    subgraph Stream["低延迟流媒体面"]
        S1["源直播流 (RTMP/RTSP/本地视频)"] --> S2["LatestFrameReader (最新帧覆盖队列)"]
        S2 --> H
        H3 --> S3["Visualizer 画框/HUD/参考缩略图叠加"]
        S3 --> S4["内置 MJPEG 网页实时预览"]
        S3 --> S5["FFmpegStreamWriter (h264_nvenc / libx264)"]
        S5 --> S6["MediaMTX / 目标 RTMP 直播流"]
    end
```

---

## 3. 阶段一：目标采集与参考目标建模

参考目标的特征质量直接决定后续直播匹配的准确率。由于参考目标仅在用户上传/更新时计算一次（离线单次计算，不占实时流帧预算），系统在采集与特征建模环节做了精细化去噪设计。

### 3.1 前端交互采集与精准贴合（`web/index.html`、`core/segmenter.py`）
无人机斜拍/俯拍场景下，单纯矩形框会在四角带入大量草地、道路等背景像素。系统提供 4 种圈选模式及专业级画布交互：

1. **智能选区（框/点自动分割，默认推荐）**：
   - **拖拽粗框（Box-Prompt，推荐）**：用户随手拖拽粗框罩住目标，服务端调用轻量 **MobileSAM**（`mobile_sam.pt`，懒加载）执行 Box-Prompt 分割，避免单点提示的“局部/整体歧义”，完整抠出目标轮廓。
   - **单击点选（Point-Prompt）**：支持左键添加前景点、Shift+左键添加背景排除点，多点联合精修。
   - **后处理与抽稀**：对分割掩码做轻量形态学闭运算（桥接车窗/车身等断裂部位），提取最大外轮廓后通过自适应 `cv2.approxPolyDP` 简化为 **8~16 个可编辑顶点**回显前端。
2. **自由套索 / 多边形 / 矩形框**：满足任意手工勾勒需求。
3. **无级缩放与小目标边缘微调**：
   - 所有几何坐标统一按**原图归一化坐标 `[0..1]`** 存储，画布支持 **50% ~ 1400% 滚轮缩放**、空格/中键平移以及 **「聚焦目标」** 一键居中放大；
   - 顶点和线宽按屏幕视觉像素恒定绘制，放大后顶点间距成倍拉开，支持**拖动顶点微调、双击边线插点、右键删点**。

### 3.2 多模态参考模板构建（`core/detector.py`、`core/feature_extractor.py`、`core/engine.py`）
后端收到用户勾勒的多边形顶点后，用 `cv2.fillPoly` 栅格化为与原图同尺寸的精确前景二值掩码 `fg_mask`，并同步提取三类互补表征封装为不可变对象 `TargetTemplate`：

| 表征模块 | 模型 / 方法 | Mask 去背景机制 | 作用 |
| :--- | :--- | :--- | :--- |
| **视觉提示向量 (VPE)** | `YOLOE-11s-seg` (`YOLOEVPSegPredictor`) | 将精确 `fg_mask` 经同参数 LetterBox 变换后直接送入 `LoadVisualPrompt` 提取 `(1, 1, 512)` 视觉提示嵌入，并固化到检测头 | 实现直播阶段单阶段、零参考图重复编码的高速开放目标召回 |
| **细粒度外观原型库** | `DINOv2 (ViT-S/14)` FP16 | 将轮廓外背景像素置为 ImageNet 中性灰 `(104, 116, 124)`，再构建 5 个多视角增强样本（去背景原图、水平翻转、±15% 亮度、软融合上下文图）提取 `(5, 384)` L2 归一化特征 | 对颜色、纹理、局部结构和跨视角外观变化高度鲁棒，抑制复杂地物误检 |
| **纯前景颜色直方图** | OpenCV HSV 3D 直方图 `(12×6×4)` | 调用 `cv2.calcHist(..., mask=crop_mask)`，仅统计用户轮廓内部像素 | 区分形状相似但颜色不同的物体（如白车 vs 黑车） |

### 3.3 毫秒级热更新机制
新模板在后台线程计算完成后，通过可重入锁原子替换 `VisualTargetEngine._template`，并重置跟踪器历史轨迹。整个过程耗时约 **150~320 ms**，直播拉流与 RTMP 推流全程不断流。

---

## 4. 阶段二：实时视觉推理与无人机跟踪

实时推理在 `VisualTargetEngine.process_frame()` 中执行，采用**「检测-跟踪频率解耦」**设计，在 RTX 4060/3060 级别 GPU 上稳定满足 25~30fps 实时处理。

```mermaid
flowchart TD
    F["当前直播帧 (BGR)"] --> D{"是否为检测帧?<br/>(frame_idx % detect_interval == 1)"}
    D -- "是 (如每2帧1次)" --> S{"连续20帧无目标<br/>且开启SAHI?"}
    S -- "否" --> Y1["YOLOE 全图推理 (640, FP16, conf=0.12)"]
    S -- "是" --> Y2["YOLOE 2x2 重叠切片推理 + NMS (小目标兜底)"]
    Y1 --> C["候选框列表 (Top-16)"]
    Y2 --> C
    C --> E["DINOv2 Batch 提特征 + HSV 颜色直方图"]
    E --> M["综合相似度打分<br/>(外观 + 颜色 + 轻量检测先验)"]
    M --> T1["DroneGMCTracker.update()<br/>稀疏光流GMC + 卡尔曼 + 双阈值两级匈牙利匹配"]
    D -- "否 (中间帧)" --> T2["DroneGMCTracker.predict_only()<br/>仅稀疏光流GMC + 卡尔曼外推 (~3ms)"]
    T1 --> O["输出 Confirmed / Coasting 目标框"]
    T2 --> O
```

### 4.1 候选目标发现：`YOLOE` Visual-Prompt + SAHI 兜底（`core/detector.py`）
- **单阶段高速召回**：由于参考目标的 `VPE` 已预绑定到检测头，实时推理直接执行 `model.predict(frame, imgsz=640, conf=0.12, half=True)`。特意采用较低置信度阈值，保证在无人机高空、斜角或轻微模糊下的高召回率。
- **高空小目标 2×2 切片兜底（SAHI 思路）**：当画面连续 `sahi_interval_frames`（默认 20 帧）未锁定任何目标时，自动触发 `detect_tiled()`，将画面切分为 4 个带 15% 重叠的区域分别推理并做全局 NMS，找回高空极小目标后切回全图模式。

### 4.2 细粒度外观复核：`DINOv2` + `HSV`（`core/feature_extractor.py`）
对 YOLOE 召回的候选框（通常 1~16 个），执行批量精确判别：
1. **Batch 裁剪与编码**：将所有候选框缩放到 `224×224` 拼成单次 GPU Batch 送入 FP16 `DINOv2`，耗时仅 ~8~12 ms。
2. **原型库最大余弦相似度**：候选特征矩阵 $(N, 384)$ 与参考原型库 $(5, 384)$ 做矩阵乘法，取每行最大值作为 `visual_sim`。
3. **综合打分公式**：
   - 外观得分：$\text{combined} = (1 - w_c) \cdot S_{\text{visual}} + w_c \cdot S_{\text{color}}$（$w_c$ 为颜色权重，默认 `0.18`）
   - 最终综合分：$\text{score} = 0.85 \cdot \text{combined} + 0.15 \cdot \min(1.0, 1.5 \cdot \text{det\_conf})$

### 4.3 无人机专属跟踪：`DroneGMCTracker`（`core/tracker.py`）
针对无人机镜头持续平移、旋转、缩放的特点，设计了三层抗抖与稳框机制：

1. **稀疏光流全局运动补偿（`SparseOpticalFlowGMC`）**：
   - 每帧将画面降采样 50%，提取角点后运行 Lucas-Kanade 稀疏光流与 RANSAC 仿射估计（`cv2.estimateAffinePartial2D`），计算相邻两帧相机镜头的 2D 相似变换矩阵（平移、旋转、缩放）。
   - 在卡尔曼预测前，先将所有活跃轨迹的中心位置、框尺度和速度向量**经仿射矩阵投影到当前帧坐标系**，彻底解决无人机急转/晃动导致的 IoU 瞬断问题。
2. **双阈值滞回两级匈牙利匹配**：
   - 将候选框按综合分划分为**高分池**（$\ge T_{\text{high}}$）与**低分池**（$T_{\text{low}} \le \text{score} < T_{\text{high}}$）。
   - **第一级**：所有轨迹与高分池通过匈牙利算法最优匹配，联合代价矩阵为：
     $$\text{Cost} = 0.65 \cdot (1 - \text{IoU}) + 0.35 \cdot (1 - S_{\text{app}})$$
   - **第二级**：第一级未匹配上的**已确认轨迹**再去低分池补匹配，防止目标短暂模糊、背光掉分引起的画框闪烁。
3. **防误报与遮挡滑行状态机**：
   - **激活确认**：仅高分池中未匹配的框可创建新轨迹，且需连续命中 `min_hits=2` 帧才转为 `CONFIRMED`（画绿框），过滤单帧噪点。
   - **遮挡滑行（`COASTING`）**：已确认目标短时丢失时，依靠 GMC + 卡尔曼阻尼预测维持最多 `max_age=12` 帧（画橙色 `[PRED]` 框），遮挡结束后无缝续接原 Track ID。

---

## 5. 阶段三：低延迟直播流接入、渲染与重推

### 5.1 最新帧覆盖拉流（`stream/reader.py`）
`LatestFrameReader` 在独立后台线程持续解码 RTMP/RTSP/本地视频，内部仅保留最新一帧（`Latest-Frame Queue`）。即使 GPU 偶发波动，下游也永远消费最新画面并记录跳帧计数，**从根本上杜绝延迟雪崩**；网络断流时自动重连。

### 5.2 实时分析与 RTMP 推流独立解耦（`stream/pipeline.py`、`stream/writer.py`）
- **网页零依赖预览**：标注后的画面同步编码为 JPEG，通过 FastAPI `/api/preview/mjpeg` 实时输出到控制台；点击「启动实时分析」默认仅开启分析与预览。
- **按需热启停推流**：用户确认识别与调参效果后，可随时点击「开启 RTMP 推流」或「停止推流」（`POST /api/push/start` & `POST /api/push/stop`），动态启停 FFmpeg 子进程而不影响分析任务。
- **硬件低延迟编码**：`FFmpegStreamWriter` 启动时自动探测并优先启用 NVIDIA `h264_nvenc`（`-preset p1 -tune ull -rc cbr -bf 0 -g 25`），无硬编环境时自动降级 `libx264`（`-preset ultrafast -tune zerolatency -bf 0`）。

---

## 6. 实测性能与在线调参指南

### 6.1 实测性能基准（RTX 4060 Laptop 8GB，单路 720p/1080p）

| 环节 | 实测耗时 / 占用 | 说明 |
| :--- | :--- | :--- |
| 参考目标特征热更新（Mask 模式） | ~150 ~ 320 ms | 仅下发新目标时触发，不阻塞推流 |
| 智能点选 / 粗框自动分割（MobileSAM） | ~30 ~ 65 ms（稳态） | 首次点击懒加载，返回 8~16 个可编辑顶点 |
| 检测帧（YOLOE-11s + DINOv2 Batch + GMC） | ~21.5 ~ 25 ms | 默认每 2 帧运行 1 次 |
| 非检测帧（GMC 稀疏光流 + 卡尔曼预测） | ~3.0 ~ 4.5 ms | 逐帧运行，保证输出满帧率 |
| 均摊单帧 AI 耗时 | **~12 ~ 15 ms** | 可稳定支撑 25~30fps 实时分析与 NVENC 推流 |
| GPU 显存总占用 | ~2.5 ~ 3.2 GB | 包含 YOLOE + DINOv2 + MobileSAM + NVENC |

### 6.2 在线调参指南

| 参数 | 默认值 | 调优建议 |
| :--- | :--- | :--- |
| **激活阈值 (High)** | `0.62` | 新目标首次画框门槛。误检多时调高（如 `0.68~0.75`）；远景小目标或视角差异大时调低（如 `0.52~0.58`）。 |
| **维持阈值 (Low)** | `0.48` | 已锁定目标持续跟踪下限（应低于 High）。画面晃动模糊或频繁闪烁断跟时适当调低（如 `0.40~0.45`）。 |
| **颜色权重** | `0.18` | HSV 颜色特征占比。目标颜色醒目且唯一时可调高（`0.25~0.35`）；逆光、阴影、早晚光差大时调低（`0.05~0.10`）。 |
| **检测帧间隔** | `2` | 每隔几帧跑一次 AI 全图匹配。目标极速机动时设为 `1`；需要更低显存/算力负载时可调至 `3~4`。 |

---

## 7. 代码模块索引与后续演进方向

### 代码映射
- **配置与入口**：`config.py`、`main.py`
- **视觉与跟踪核心**：`core/types.py`、`core/segmenter.py`、`core/detector.py`、`core/feature_extractor.py`、`core/tracker.py`、`core/engine.py`
- **流媒体**：`stream/reader.py`、`stream/writer.py`、`stream/visualizer.py`、`stream/pipeline.py`
- **控制面与前端**：`api/schemas.py`、`api/server.py`、`web/index.html`

### 后续可演进方向
1. **多目标参考库（Multi-Template）**：支持同时下发多个不同参考目标，分别用不同颜色框和标签同步追踪。
2. **局部 Patch 匹配复核**：针对严重遮挡场景，在 DINOv2 全局 `[CLS]` 特征之外引入局部 Patch 相似度（如 Top-K Patch 对齐）提升遮挡鲁棒性。
3. **TensorRT 引擎导出与多路并发**：将 YOLOE 与 DINOv2 导出为 TensorRT FP16 引擎，并按多路流动态 Batch 调度，扩展至 2~4 路无人机并发分析。
