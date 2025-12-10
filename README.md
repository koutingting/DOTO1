# KTT: DOTO-Tracker 3D Multi-Object Tracking Framework

## Overview

KTT (KITTI Tracking Toolkit) 是基于 DOTO-Tracker 算法的三维多目标跟踪框架。该框架实现了创新的 DOTO (Distance and Overlap based Tracking Optimization) 数据关联算法，结合了多种先进技术以提高跟踪性能。

### 支持的数据集
- **KITTI Tracking Dataset**
- **nuScenes Dataset**

## Core Features

### 1. Noise Scale Adaptive (NSA) Kalman Filter
- 基于检测置信度的自适应噪声缩放
- 优良的状态估计精度
- 适用于复杂场景下的三维物体跟踪

### 2. Enhanced Data Association
- 融合多种距离度量的鲁棒关联算法：
  - 鸟瞰图交并比 (BEV-IOU)
  - 检测与跟踪中心的欧氏距离
  - 基于状态不确定性的马氏距离

### 3. Prediction Preservation Mechanism
- 增强的轨迹管理
- 临时遮挡的鲁棒处理
- 提高跟踪连续性

### 项目结构

```
├── DOTO_libs/            # 核心库文件夹
├── utils/                # 工具函数集合
├── DOTO_tracker.py       # DOTO跟踪器主文件
├── DOTO_kalman_filter.py # NSA卡尔曼滤波实现
├── main.py               # 主入口文件
├── requirements.txt      # 依赖项
└── visualization.py      # 可视化工具
```

## Dependencies

- filterpy==1.4.5
- numba==0.43.1
- scikit-learn==0.19.2
- matplotlib==2.2.3
- pillow==6.2.2
- opencv-python==3.4.3.18
- glob2==0.6

安装依赖：
```bash
pip install -r requirements.txt
```

## Usage

### 运行跟踪器

```bash
# 在KITTI验证集上运行
python main.py --dataset kitti

# 在nuScenes数据集上运行
python main.py --dataset nuscenes
```

### 可视化结果

```bash
# 可视化KITTI跟踪结果
python visualization.py --dataset kitti

# 可视化nuScenes跟踪结果
python visualization.py --dataset nuscenes
```

## License