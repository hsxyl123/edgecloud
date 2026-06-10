# YOLOv5 完整使用指南

## 一、YOLO概述

### 1.1 什么是YOLO
YOLO（You Only Look Once，你只需看一次）是一系列实时目标检测算法的统称。与传统的两阶段检测器（如R-CNN系列）不同，YOLO将目标检测视为一个**单阶段的回归问题**：将输入图像一次性送入神经网络，网络直接输出所有目标的**位置（边界框）、类别和置信度**。

### 1.2 YOLO的核心优势
- **极致速度**：单次前向传播即可完成检测，可实现实时处理（30-100+ FPS）
- **端到端训练**：无需复杂的候选框生成流程
- **全局上下文理解**：能看到整张图像，减少背景误检
- **工程化成熟**：PyTorch原生实现，部署便捷

### 1.3 YOLOv5的定位
YOLOv5由Ultralytics公司于2020年发布。它不是理论创新最多的版本，但却是**最易用、生态最丰富**的YOLO实现：
- 完全基于PyTorch框架开发
- 代码结构清晰模块化，易于二次开发
- 提供从nano到x6等多个尺寸的模型变体
- 拥有庞大的社区支持和预训练模型库

## 二、网络架构详解

### 2.1 整体结构（四大部分）

#### Backbone（主干网络）— CSPDarknet
负责从输入图像中提取多尺度特征。采用CSP（Cross Stage Partial）结构，在保持特征表达能力的同时大幅降低计算量。
- 输入：640×640×3 的RGB图像
- 输出：三个尺度的特征图（用于检测不同大小的目标）
- 核心组件：Focus模块、CSP层、SPPF空间金字塔池化

#### Neck（颈部网络）— PANet + FPN
融合Backbone提取的多尺度特征。
- FPN（自顶向下）：传递深层语义信息到浅层
- PANet（自底向上）：传递浅层定位信息到深层
- 结果：每个检测头都能获得丰富的多尺度特征

#### Head（检测头）— 解耦检测
在每个特征图上执行最终的目标检测预测。
- 输出格式：每个网格单元预测 [x, y, w, h, objectness, class_probs]
- 三个检测头分别对应大、中、小目标
- 使用解耦头（Decoupled Head）分别回归位置和分类

#### Loss（损失函数）
综合三部分损失：
1. **边界框回归损失**：CIoU Loss（考虑重叠面积、中心点距离、长宽比）
2. **置信度损失**：BCE Loss（二元交叉熵）
3. **分类损失**：BCE Loss（多标签分类）

### 2.2 YOLOv5模型变体对比

| 模型 | 参数量 | FLOPs | 精度(mAP) | 适用场景 |
|------|--------|-------|-----------|----------|
| YOLOv5n (nano) | 1.9M | 4.5G | 28.0% | 极低资源边缘设备 |
| YOLOv5s (small) | 7.2M | 16.5G | 37.4% | 移动端/边缘端（推荐） |
| YOLOv5m (medium) | 21.2M | 49.0G | 45.4% | 通用场景 |
| YOLOv5l (large) | 46.5M | 109.1G | 49.0% | 高精度需求 |
| YOLOv5x (xlarge) | 86.7M | 205.7G | 50.7% | 服务器/云端 |

> 本系统边缘端使用 **YOLOv5s**，在精度和速度间取得最佳平衡。

## 三、环境配置与安装

### 3.1 系统要求
- Python >= 3.8.0
- PyTorch >= 1.8（建议1.12+）
- CUDA >= 10.2（GPU训练）/ CPU即可运行推理

### 3.2 安装步骤

```bash
# 1. 克隆代码仓库
git clone https://github.com/ultralytics/yolov5
cd yolov5

# 2. 创建虚拟环境（推荐）
conda create -n yolov5 python=3.10 -y
conda activate yolov5

# 3. 安装PyTorch（根据你的CUDA版本选择）
# CUDA 11.8 示例:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 4. 安装其他依赖
pip install -r requirements.txt
```

### 3.3 requirements.txt核心依赖
```
# 核心依赖
torch>=1.8.0
torchvision>=0.9.0
matplotlib>=3.2.2
numpy>=1.18.5
opencv-python>=4.1.1
Pillow>=7.1.2
PyYAML>=5.3.1
requests>=2.23.0
scipy>=1.4.1
tqdm>=4.64.0
pandas>=1.1.4
seaborn>=0.11.0
psutil  # 系统资源监控
thop  # FLOPs计算
```

## 四、数据集准备与标注

### 4.1 数据集目录结构
```
dataset/
├── data.yaml          # 数据集配置文件
├── images/
│   ├── train/         # 训练图片
│   │   ├── img001.jpg
│   │   └── ...
│   └── val/           # 验证图片
│       ├── img101.jpg
│       └── ...
└── labels/
    ├── train/         # 训练标签（YOLO格式.txt）
    │   ├── img001.txt
    │   └── ...
    └── val/           # 验证标签
        └── img101.txt
```

### 4.2 data.yaml 配置文件示例
```yaml
# 数据集根目录（相对于yolov5目录或绝对路径）
path: ../dataset/detect_data

# 训练/验证/测试集图片路径
train: images/train
val: images/val
test:  # 可选

# 类别数量和名称
nc: 3
names: ['person', 'car', 'dog']
```

### 4.3 YOLO标签格式
每张图片对应一个同名的`.txt`文件，每行一个目标：
```
class_id x_center y_center width height
```
其中坐标为**归一化值**（0~1），相对于图片宽高：

```
# 例：图片中有一个person，中心在(0.5, 0.5)，宽占0.3，高占0.4
0 0.500000 0.500000 0.300000 0.400000
```

### 4.4 标注工具推荐
```bash
# 安装LabelImg（最常用的图像标注工具）
pip install labelimg

# 启动标注工具
labelimg

# 操作步骤：
# 1. Open Dir → 选择图片文件夹
# 2. Change Save Dir → 选择labels保存路径
# 3. 选择 YOLO 格式（菜单 View → Auto Save mode）
# 4. 按 W 创建矩形框 → 选择类别 → Ctrl+S 保存
# 5. 快捷键：W=画框, D=下一张, A=上一张, Ctrl+S=保存
```

### 4.5 数据集划分脚本
```python
import os
import random
from shutil import copyfile

def split_dataset(images_dir, output_dir, val_ratio=0.2):
    """自动划分训练集和验证集"""
    images = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png'))]
    random.shuffle(images)
    split_idx = int(len(images) * (1 - val_ratio))

    for img in images[:split_idx]:
        copyfile(f"{images_dir}/{img}", f"{output_dir}/train/{img}")
        # 复制对应标签
        txt = os.path.splitext(img)[0] + '.txt'
        if os.path.exists(f"{images_dir.replace('images','labels')}/{txt}"):
            copyfile(...)

    for img in images[split_idx:]:
        copyfile(f"{images_dir}/{img}", f"{output_dir}/val/{img}")
        # 同上...
```

## 五、模型训练

### 5.1 基础训练命令
```bash
# 在yolov5目录下执行

# 单GPU训练（COCO128小数据集快速测试）
python train.py \
    --data coco128.yaml \     # 数据集配置文件
    --weights yolov5s.pt \    # 预训练权重（迁移学习）
    --epochs 100 \            # 训练轮数
    --batch-size 16 \         # 批大小
    --img 640 \               # 输入图像尺寸
    --device 0                # GPU编号（0表示第一块GPU）

# 使用CPU训练（无GPU时）
python train.py --data mydata.yaml --weights yolov5s.pt --epochs 50 --device cpu
```

### 5.2 关键训练参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--epochs` | 总训练轮数 | 100~300（初学者先用小值测试） |
| `--batch-size` | 批大小 | 根据GPU显存调整，V100可用64 |
| `--img` | 输入尺寸 | 640（标准），更大=更准但更慢 |
| `--weights` | 预训练权重 | yolov5s.pt / 空（从头训练） |
| `--data` | 数据集配置 | 你的data.yaml路径 |
| `--workers` | 数据加载线程数 | 8（根据CPU核数调整） |
| `--lr0` | 初始学习率 | 0.01（默认） |
| `--lrf` | 学习率衰减终值 | 0.01（最终学习率 = lr0 × lrf） |
| `--patience` | 早停耐心值 | 50（连续多少轮无改善则停止） |

### 5.3 迁移学习策略
```bash
# 推荐：使用预训练权重进行微调（收敛更快、效果更好）
python train.py --data my_custom.yaml --weights yolov5s.pt --epochs 100 --img 640

# 不推荐：完全从头训练（需要大量数据和计算资源）
python train.py --data my_custom.yaml --weights '' --cfg yolov5s.yaml --epochs 300
```

### 5.4 多GPU训练
```bash
# DataParallel方式（简单但不推荐，效率较低）
python train.py --data coco.yaml --weights yolov5s.pt --device 0,1,2,3

# DistributedDataParallel方式（推荐，效率更高）
python -m torch.distributed.launch --nproc_per_node 4 train.py \
    --data coco.yaml --weights yolov5s.pt --batch-size 64 --device 0,1,2,3
```

### 5.5 训练结果解读
训练完成后，结果保存在 `runs/train/exp/` 目录下：
- **results.png** — 训练曲线图（loss、mAP、precision、recall随epoch变化）
- **confusion_matrix.png** — 混淆矩阵（各类别的检测/误检情况）
- **labels.jpg** — 标签分布统计
- **labels_correlogram.jpg** — 类别相关性分析
- **F1_curve.png** — F1分数曲线
- **P_curve.png** — Precision曲线
- **R_curve.png** — Recall曲线
- **best.pt** — 最佳模型权重（验证集mAP最高时保存）
- **last.pt** — 最后一轮权重（可用于恢复训练）

## 六、模型推理（检测）

### 6.1 命令行推理
```bash
# 图片检测
python detect.py --weights yolov5s.pt --source image.jpg

# 视频检测
python detect.py --weights yolov5s.pt --source video.mp4

# 摄像头实时检测
python detect.py --weights yolov5s.pt --source 0

# 文件夹批量检测
python detect.py --weights yolov5s.pt --source path/to/images/

# 网络流检测（RTSP/HTTP）
python detect.py --weights yolov5s.pt --source rtsp://admin:password@192.168.1.1:554/stream

# YouTube视频检测
python detect.py --weights yolov5s.pt --source 'https://youtu.be/video_id'
```

### 6.2 推理参数调优
```bash
python detect.py \
    --weights runs/train/exp/weights/best.pt \  # 你训练好的模型
    --source test_images/ \                       # 待检测图片
    --img 640 \                                   # 输入尺寸
    --conf-thres 0.25 \                           # 置信度阈值（低于此值不显示）
    --iou-thres 0.45 \                            # NMS IoU阈值
    --max-det 300 \                               # 每张图最大检测数
    --device 0 \                                  # 推理设备
    --save-txt \                                  # 保存检测结果为txt文件
    --save-conf \                                 # 在标签中显示置信度
    --classes 0 2 3 \                             # 只检测指定类别
    --project runs/detect \                       # 结果保存目录
    --name my_test                                # 实验名称
```

### 6.3 Python API推理
```python
import torch

# 加载模型
model = torch.hub.load("ultralytics/yolov5", "custom", path="yolov5s.pt")

# 对单张图片推理
results = model("image.jpg")
results.print()      # 打印结果
results.show()       # 显示带标注的图片
results.save()       # 保存结果到 runs/detect/exp/
results.pandas()     # 转为DataFrame

# 批量推理
results = model(["img1.jpg", "img2.jpg", "img3.jpg"])

# 获取详细结果
for *xyxy, conf, cls in results.xyxy[0]:
    print(f"检测到: {model.names[int(cls)]}, 置信度: {conf:.2f}, 位置: {xyxy}")

# 自定义推理选项
model.conf = 0.30    # 置信度阈值
model.iou = 0.45     # NMS阈值
model.classes = [0, 2]  # 只检测特定类别
```

### 6.4 导出为ONNX格式（用于部署）
```bash
# 导出ONNX
python export.py --weights yolov5s.pt --include onnx --img 640

# 导出多种格式
python export.py --weights best.pt --include onnx coreml tflite openvnx

# ONNX推理示例
import onnxruntime as ort
import cv2
import numpy as np

session = ort.InferenceSession("yolov5s.onnx")
img = cv2.imread("test.jpg")
blob = cv2.resize(img, (640, 640)).transpose(2, 0, 1)[np.newaxis] / 255.0
outputs = session.run(None, {"images": blob.astype(np.float32)})
# outputs[0]: 检测结果 (1, 25200, 85)
```

## 七、模型评估

### 7.1 验证集评估
```bash
# 在验证集上评估模型性能
python val.py \
    --weights runs/train/exp/weights/best.pt \
    --data coco128.yaml \
    --img 640 \
    --task val          # val / test / speed / study

# 输出指标：
# - mAP@0.5: IoU阈值为0.5时的平均精度
# - mAP@0.5:0.95: IoU从0.5到0.95的平均mAP（主要评价指标）
# - Precision: 精确率
# - Recall: 召回率
# - FPS: 推理速度
```

### 7.2 性能优化技巧
1. **使用半精度推理（FP16）**：速度提升约2倍，精度几乎无损
   ```bash
   python detect.py --weights yolov5s.pt --source img.jpg --half
   ```

2. **减小输入分辨率**：速度显著提升但可能影响小目标检测
   ```bash
   python detect.py --weights yolov5s.pt --source img.jpg --img 320
   ```

3. **使用TensorRT加速**（NVIDIA GPU专用）
   ```bash
   python export.py --weights yolov5s.pt --include engine --device 0
   ```

## 八、常见问题排查

### Q1: 显存不足（CUDA out of memory）
- 减小 `--batch-size`（如从16降到4）
- 减小 `--img`（如从640降到320）
- 使用 `--half` 开启FP16混合精度

### Q2: 训练loss不下降
- 检查学习率是否过大（尝试 `--lr0 0.001`）
- 检查数据标注是否正确
- 确认预训练权重是否正确加载

### Q3: 检测效果差/漏检
- 增加 `--epochs`（训练不够）
- 调低 `--conf-thres`（阈值过高过滤掉了真阳性）
- 检查数据集质量和多样性
- 尝试更大的模型（如yolov5m代替yolov5s）

### Q4: 类别不平衡问题
- 在data.yaml中设置类别权重
- 使用过采样/欠采样平衡数据
- 考虑使用Focal Loss

### Q5: 如何恢复中断的训练
```bash
python train.py --resume  # 从最后一次检查点继续
# 或指定具体路径
python train.py --resume runs/train/exp/weights/last.pt
```

## 九、在本边云协同系统中的应用

本系统的边缘端使用 **YOLOv5s** 进行实时目标检测，工作流程如下：

1. **边缘端采集**：摄像头捕获视频帧
2. **YOLO推理**：边缘设备运行YOLOv5s模型，输出检测结果
3. **结果封装**：将检测到的目标（类别、置信度、边界框坐标）打包为JSON
4. **MQTT上传**：通过MQTT协议发送至云端
5. **云端分析**：Agent接收数据后进行语义分析和决策

典型输出格式：
```json
{
    "stats": {"person": 3, "car": 2},
    "detections": [
        {"class": "person", "confidence": 0.92, "bbox": {"x": 100, "y": 200, "w": 50, "h": 120}},
        {"class": "car", "confidence": 0.87, "bbox": {"x": 300, "y": 400, "w": 200, "h": 100}}
    ],
    "timestamp": "2024-06-09T10:30:00",
    "device_id": "edge_camera_01"
}
```
