# Gaosu

[我的博客](https://blog.csdn.net/yuncengzhishang/article/details/161168080)

基于 `RF-DETR + ByteTrack + OpenCV` 的固定机位高速公路车辆计数原型。

本项目面向本地高速公路视频，先通过交互式工具标定左侧目标道路的 ROI 和计数线，再使用 RF-DETR 检测车辆、ByteTrack 关联轨迹，并按业务规则统计真正穿过计数线的车辆数量。它不是单帧检测 Demo，而是一套“检测模型 + 多目标跟踪 + ROI 过滤 + 过线计数 + 结果导出”的完整计数流程。

## 功能特性

- 本地视频或视频目录批量处理
- 交互式 ROI 和计数线校准
- RF-DETR 通用预训练模型车辆检测
- 支持 `car`、`truck`、`bus` 等 COCO 车辆类别过滤
- ByteTrack 多目标跟踪，避免同一辆车被重复计数
- 左侧指定道路 ROI 过滤，只统计目标区域内车辆
- 过线计数规则，同一 `track_id` 只计数一次
- 输出带标注结果视频和 `summary.csv` 统计文件

## 处理流程

```mermaid
flowchart LR
    A["本地高速公路视频"] --> B["OpenCV 逐帧读取"]
    B --> C["RF-DETR 车辆检测"]
    C --> D["车辆类别过滤"]
    D --> E["左侧道路 ROI 过滤"]
    E --> F["ByteTrack 多目标跟踪"]
    F --> G["计数线穿越判断"]
    G --> H["车辆总数"]
    H --> I["标注视频 / CSV 输出"]
```

## 项目状态

当前仓库处于第一阶段原型状态：

- 已实现本地视频计数主流程
- 已实现 ROI 和计数线交互校准
- 已实现配置读写、几何缩放、过线计数、视频收集和结果导出测试
- 当前聚焦总车辆数统计，暂不包含分车型统计、模型训练和实时摄像头接入

后续计划：

- 第二阶段：扩展为按车型统计
- 第三阶段：在自有高速场景数据上微调或训练 RF-DETR

## 环境要求

- Python `>= 3.12`
- 推荐使用 `uv` 管理环境
- 推荐 NVIDIA GPU + CUDA 运行 RF-DETR 推理
- CPU 可通过 `--device auto` 或 `--device cpu` 运行，但速度会明显变慢

核心依赖见 [pyproject.toml](./pyproject.toml)：

- `rfdetr`
- `torch`
- `torchvision`
- `opencv-python`
- `supervision`
- `numpy`

## 快速开始

### 1. 安装依赖

```powershell
uv venv --python 3.12
uv sync
```

### 2. 准备视频

将待处理视频放在本地目录中，或在命令中直接传入视频文件路径。项目默认示例使用：

```text
视频\高速视频.mp4
```

实际开源使用时，不建议把大体积视频、模型权重和运行输出提交到 Git 仓库。

### 3. 校准 ROI 和计数线

```powershell
.venv\Scripts\python.exe -m gaosu.calibrate --input "视频\高速视频.mp4"
```

校准窗口快捷键：

- `S` 保存配置
- `R` 重置配置
- `Q` 退出不保存

默认会在项目根目录生成：

```text
count_config.json
```

也可以指定配置文件路径：

```powershell
.venv\Scripts\python.exe -m gaosu.calibrate --input "视频\高速视频.mp4" --config "count_config.json"
```

### 4. 运行单视频计数

```powershell
.venv\Scripts\python.exe -m gaosu.count --input "视频\高速视频.mp4" --config "count_config.json"
```

如果当前机器没有可用 CUDA，但仍希望自动回退到 CPU：

```powershell
.venv\Scripts\python.exe -m gaosu.count --input "视频\高速视频.mp4" --config "count_config.json" --device auto
```

### 5. 批量处理目录

```powershell
.venv\Scripts\python.exe -m gaosu.count --input "视频" --config "count_config.json"
```

### 6. 查看命令帮助

```powershell
.venv\Scripts\python.exe -m gaosu.calibrate --help
.venv\Scripts\python.exe -m gaosu.count --help
```

## 输出结果

运行完成后，结果默认写入：

```text
outputs/<时间戳>/
```

目录中包含：

- `<视频名>_annotated.mp4`：带 ROI、计数线、检测框、轨迹和计数信息的结果视频
- `summary.csv`：每个视频的统计汇总

`summary.csv` 字段包括：

- `video_name`
- `total_frames`
- `total_count`
- `avg_fps`
- `output_path`
- `config_path`
- `model_size`

## 配置说明

`count_config.json` 保存计数流程所需的关键配置：

- `frame_size`：校准时的视频帧尺寸
- `roi_polygon`：目标道路 ROI 四边形
- `count_line`：计数线起点和终点
- `direction`：车辆穿线方向，当前支持 `top_to_bottom`
- `vehicle_classes`：需要统计的车辆类别，默认 `car`、`truck`、`bus`
- `model_size`：RF-DETR 模型规格，默认 `large`
- `detector_conf`：检测置信度阈值
- `tracker_activation`、`tracker_match_thresh`、`lost_track_buffer`：ByteTrack 跟踪参数

配置会根据实际视频分辨率自动缩放，因此同一配置可以在相同机位、不同分辨率的视频之间复用。

## 运行测试

```powershell
.venv\Scripts\python.exe -m unittest discover
```

测试覆盖当前项目中的配置读写、ROI/计数线缩放、过线计数、视频文件收集、结果导出和 CLI 辅助逻辑。

## 常见问题

### RF-DETR 首次运行很慢

首次执行计数时可能需要下载预训练权重并初始化模型，耗时会明显长于后续运行。

### 没有 CUDA 怎么运行

默认 `--device cuda` 会要求 PyTorch 能使用 CUDA。没有可用 GPU 时，可以使用：

```powershell
.venv\Scripts\python.exe -m gaosu.count --input "视频\高速视频.mp4" --config "count_config.json" --device auto
```

或者显式使用 CPU：

```powershell
.venv\Scripts\python.exe -m gaosu.count --input "视频\高速视频.mp4" --config "count_config.json" --device cpu
```

### OpenCV 校准窗口无法弹出

校准工具依赖 OpenCV 的 GUI 能力。如果环境中实际生效的是 `opencv-python-headless`，可能会出现 `GUI: NONE` 或 `cvNamedWindow` 相关错误。

可在项目根目录执行：

```powershell
uv pip uninstall --python .venv\Scripts\python.exe opencv-python-headless
uv pip uninstall --python .venv\Scripts\python.exe opencv-python
uv pip install --python .venv\Scripts\python.exe opencv-python==4.13.0.92
```

验证 OpenCV GUI 状态：

```powershell
.venv\Scripts\python.exe -c "import cv2; print(cv2.__version__); info=cv2.getBuildInformation(); print([line for line in info.splitlines() if 'GUI:' in line])"
```

如果输出不是 `GUI: NONE`，通常就可以正常运行校准窗口。

## 目录结构

```text
.
├── src/gaosu/
│   ├── calibrate.py   # 交互式 ROI 和计数线校准
│   ├── count.py       # 视频计数 CLI 主流程
│   ├── config.py      # 计数配置读写与缩放
│   ├── counting.py    # 轨迹历史与过线计数
│   ├── detector.py    # RF-DETR 模型和类别过滤
│   ├── geometry.py    # 几何判断工具
│   └── io_utils.py    # 视频收集与 CSV 输出
├── tests/             # 单元测试
├── doc/               # 阶段设计和运行说明
├── pyproject.toml     # 项目依赖与打包配置
└── README.md
```

## 适用场景与限制

适合：

- 固定机位高速公路视频
- 目标道路区域和车辆方向相对稳定的场景
- 需要先验证业务计数链路的原型项目

暂不适合：

- 摄像头剧烈抖动或频繁变焦的画面
- 多方向复杂车流同时穿越同一计数线的场景
- 对实时吞吐、分车型准确率或复杂天气鲁棒性有生产级要求的场景

## 参考文档

- [项目思路](./doc/01_项目思路.md)
- [项目技术栈](./doc/02_项目技术栈.md)
- [第一阶段计划](./doc/03_第一阶段计划.md)
- [第一阶段运行说明](./doc/06_第一阶段运行说明.md)
