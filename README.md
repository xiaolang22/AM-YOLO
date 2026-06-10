# AM-YOLO

AM-YOLO 是一个面向无人机视角 RGB-T 双模态小目标检测的项目实现，围绕可见光 RGB 与红外 IR 融合检测展开，核心目标是在复杂背景、弱光遮挡和小目标密集场景下提升车辆目标检测效果。当前仓库的完整模型实验分支为 `src/baseline+AlignMJRNet+MambaMSIA`，对应“`AlignMJRNet + MambaMSIA`”的完整方案；其余分支主要用于模块消融和模态有效性验证。

项目材料位于 [`docs/`](docs) 目录，包括项目介绍 PPT、项目概要/详细方案 PDF 和实验演示视频。

## 1. 项目简介

本项目基于 YOLO 检测框架，结合多模态联合表征与跨尺度特征增强思路，对无人机视角下的 RGB-T 小目标检测进行改进。整体设计沿着“输入对齐与融合 -> 主干特征提取 -> 颈部多尺度交互 -> 三尺度检测输出”的路径展开，重点围绕以下两个增强模块构建完整模型：

- `AlignMJRNet`：负责 RGB/IR 双模态输入的对齐与联合表征，缓解模态差异带来的特征不一致问题。
- `MambaMSIA`：负责多尺度特征间的信息交互与增强，提升对小目标、密集目标和复杂背景场景的表达能力。

从仓库结构来看，AM-YOLO 的实验组织方式非常清晰：

- `MROD-YOLO_baseline`、`baseline+AlignMJRNet`、`baseline+MambaMSIA`、`baseline+AlignMJRNet+MambaMSIA`：用于模块消融实验。
- `complete_single_IR`、`complete_single_RGB`：用于模态有效性验证实验。

## 2. 模型结构

### 2.1 整体结构说明

完整模型可以概括为：

1. 输入端同时接收 RGB 三通道图像和 IR 单通道图像。
2. 通过 `AlignMJRNet` 完成双模态对齐与联合特征表征。
3. 融合特征送入 YOLO 风格主干网络提取多尺度语义信息。
4. 主干内部结合 `RFEM`、`C2PSA` 等增强模块提升感受野与表示能力。
5. 颈部使用 `MambaMSIA` / `MSIA` 做跨层、多尺度特征迭代聚合。
6. 检测头输出 P3 / P4 / P5 三个尺度的检测结果，用于兼顾不同尺寸目标，尤其是小目标。

### 2.2 模型结构图

**AM-YOLO 整体模型框图**

![AM-YOLO 整体模型框图](docs/images/model-overview-slide5.png)

**AlignMJRNet 结构图**

![AlignMJRNet](docs/images/model-alignmjrnet.png)

**MambaMSIA 结构图**

![MambaMSIA](docs/images/model-mambamsia.png)

**FPN 结构图**

![FPN](docs/images/model-fpn.png)

### 2.3 各实验分支与模型模块对应关系

| 实验分支 | 模型组成 | 主要用途 |
| --- | --- | --- |
| `src/MROD-YOLO_baseline` | 基线结构 | 作为对照实验基线 |
| `src/baseline+AlignMJRNet` | Baseline + `AlignMJRNet` | 验证输入对齐与联合表征模块的贡献 |
| `src/baseline+MambaMSIA` | Baseline + `MambaMSIA` | 验证多尺度交互增强模块的贡献 |
| `src/baseline+AlignMJRNet+MambaMSIA` | Baseline + `AlignMJRNet` + `MambaMSIA` | 完整模型，作为主结果分支 |
| `src/complete_single_IR` | 单红外输入版本 | 验证 IR 模态单独使用时的效果 |
| `src/complete_single_RGB` | 单 RGB 输入版本 | 验证 RGB 模态单独使用时的效果 |

## 3. 涉及的实验结果数据

本项目在 PPT 中展示了三类核心实验结果：对比实验、消融实验和模态有效性实验。相关结果图均直接截取自项目 PPT。

### 3.1 实验设置简述

- 主要实验围绕 `DroneVehicle` / `DroneVehicle_mini` 数据配置展开。
- 双模态实验使用 `RGB + IR` 联合输入。
- 单模态有效性验证分别使用 `IR only` 和 `RGB only` 配置。

### 3.2 对比实验

对比实验将本项目方法与 `YOLOv5x`、`YOLOv6x`、`YOLOv8x`、`YOLOv10x`、`CFT`、`DEYOLO`、`SuperYOLO` 等常见单模态/多模态方法进行比较。

![对比实验结果](docs/images/result-comparison.png)

从 PPT 中给出的结果可以直接看到：

- 本项目方法 `Ours` 的 `mAP50 = 79.2`，`mAP50-95 = 56.7`。
- 在 `P = 78.5`、`R = 73.0` 的同时，参数量为 `28.89M`，`GFLOPS = 125.3`。
- 在表中，本方法在 `Trucks`、`Vans`、`Freight cars`、`P`、`R`、`mAP50`、`mAP50-95` 等多项指标上表现最优或领先，体现出较强的综合性能。

### 3.3 消融实验

消融实验围绕四个版本展开：

- `baseline`
- `baseline + AlignMJRNet`
- `baseline + mambaMSIA`
- `baseline + AlignMJRNet + mambaMSIA`

![消融实验结果](docs/images/result-ablation.png)

从 PPT 结果可见：

- 基线模型 `baseline` 的 `mAP50 = 75.7`，`mAP50-95 = 53.9`。
- 加入 `AlignMJRNet` 后，`mAP50` 提升到 `77.6`。
- 加入 `mambaMSIA` 后，参数量从约 `55.65M` 显著下降到 `34.79M`，同时 `mAP50` 提升到 `78.0`。
- 完整模型 `baseline + AlignMJRNet + mambaMSIA` 达到 `mAP50 = 79.2`、`mAP50-95 = 56.7`，且参数量进一步降至 `28.89M`，`GFLOPS` 降至 `125.30G`。

这说明两个核心模块都对性能提升有贡献，并且完整组合在精度与复杂度之间取得了更好的平衡。

### 3.4 模态有效性实验

模态有效性实验对比了三种输入方式：

- `IR`
- `RGB`
- `IR + RGB`

![模态有效性实验结果](docs/images/result-modality.png)

从 PPT 表格可见：

- `IR` 单模态的 `mAP50 = 53.1`，`mAP50-95 = 33.0`。
- `RGB` 单模态的 `mAP50 = 68.6`，`mAP50-95 = 44.9`。
- `IR + RGB` 双模态融合后，`mAP50 = 79.2`，`mAP50-95 = 56.7`。
- 双模态版本不仅精度最高，而且参数量为 `28.89M`，低于单模态结果表中的 `34.79M`。

这说明双模态融合不仅带来了更稳定、更全面的检测性能提升，也验证了本项目在模态融合策略上的有效性。

## 4. 获得的奖项

本项目获得：

- **第 17 届大学生服务外包创新创业大赛北部赛区三等奖**

## 5. 项目文件结构

### 5.1 顶层结构

```text
AM-YOLO
├─ README.md
├─ docs
│  ├─ images
│  ├─ 实验演示.mp4
│  ├─ 【A18】MROD-YOLO多模态小目标检测系统—天眼巡航-项目概要介绍.pdf
│  ├─ 【A18】MROD-YOLO多模态小目标检测系统—天眼巡航-项目详细方案.pdf
│  └─ 【A18】MROD-YOLO多模态小目标检测系统—天眼巡航-项目介绍.pptx
└─ src
```

### 5.2 `src` 目录说明

| 路径 | 作用说明 |
| --- | --- |
| `src/MROD-YOLO_baseline` | 基线模型代码，作为消融实验对照组，包含训练脚本、模块定义、论文整理文档和修改后的 `ultralytics` 框架。 |
| `src/baseline+AlignMJRNet` | 在基线基础上加入 `AlignMJRNet` 的实验分支，用于验证双模态对齐与联合表征模块的效果。 |
| `src/baseline+MambaMSIA` | 在基线基础上加入 `MambaMSIA` 的实验分支，用于验证多尺度增强模块的效果。 |
| `src/baseline+AlignMJRNet+MambaMSIA` | 完整模型分支，即本项目主模型代码；包含训练、验证、推理可视化和复杂度统计脚本。 |
| `src/complete_single_IR` | 单 IR 模态有效性验证代码，训练和验证都围绕红外单模态配置展开。 |
| `src/complete_single_RGB` | 单 RGB 模态有效性验证代码，训练和验证都围绕可见光单模态配置展开。 |

### 5.3 各实验分支中的关键文件

#### `src/MROD-YOLO_baseline`

- `train_baseline2.0.py`：基线训练脚本。
- `train_mrod.py`：另一套 MROD-YOLO 训练入口脚本。
- `count_params_flops.py`：统计模型参数量与 FLOPs。
- `modules/`：保存 `AlignMJRNet`、`MJRnet`、`MSIA`、`RFEM_C2PSA`、`SegGuideMSIA`、`mamba` 等自定义模块实现。
- `docs/`：保存模型结构说明、论文整理文本和阅读笔记。
- `ultralytics/`：修改后的 YOLO 框架代码、模型配置与运行逻辑。

#### `src/baseline+AlignMJRNet`

- `train_baseline2.0_align.py`：`Baseline + AlignMJRNet` 的训练脚本。
- `val_baseline2_align.py`：四通道 RGB+IR 条件下的验证脚本。
- `val_exp002.py`：针对 RGBT dataloader 适配过的测试/验证脚本。
- `model_complexity.py`：统计该分支模型复杂度。
- `modules/`：该分支依赖的自定义模块实现。
- `ultralytics/`：对应分支下的改造版框架代码。

#### `src/baseline+MambaMSIA`

- `train_baseline2.0_mambaMSIA.py`：`Baseline + MambaMSIA` 的训练脚本。
- `count_params_flops.py`：统计该分支模型参数量与 FLOPs。
- `ultralytics/`：包含该实验分支对应的模型配置和框架改动。

#### `src/baseline+AlignMJRNet+MambaMSIA`

- `train_baseline2.0_align_mambaMSIA.py`：完整模型训练脚本。
- `val_exp002.py`：完整模型测试/验证脚本，使用适配后的 RGBT dataloader。
- `model_complexity.py`：完整模型复杂度统计脚本。
- `infer_test_data.py`：**使用完整模型对测试数据集进行推理并可视化的脚本**，会展示输入图像、检测框、类别标签及推理耗时，是仓库中最直接的可视化推理入口。
- `ultralytics/`：完整模型使用的改造版框架与配置文件。

#### `src/complete_single_IR`

- `train_IR_only.py`：单 IR 模态训练脚本。
- `val_IR_only.py`：单 IR 模态测试/验证脚本。
- `val_baseline2_align.py`：复用四通道配置进行对照验证的脚本。
- `model_complexity.py`：单 IR 模型复杂度统计脚本。
- `exp_IR_only/`：训练输出结果，包括权重、参数和日志记录。
- `ultralytics/`：单 IR 实验分支对应的框架代码。

#### `src/complete_single_RGB`

- `train_rgb_only_mambaMSIA.py`：单 RGB 模态训练脚本。
- `val_baseline2_rgb_mambaMSIA.py`：单 RGB 模态测试/验证脚本。
- `val_exp002.py`：用于测试集评估的 RGB 版本验证脚本。
- `count_params_flops_mambaMSIA.py`：单 RGB 模型复杂度统计脚本。
- `train_baseline2.0_align_mambaMSIA.py`：保留的完整模型训练入口，用于与单模态实验做对照。
- `ultralytics/`：单 RGB 分支的框架改造代码。

## 6. 补充说明

- 如果需要快速查看项目材料，优先查看 `docs/` 下的 PDF、PPT 和演示视频。
- 如果需要查看完整模型代码，请从 `src/baseline+AlignMJRNet+MambaMSIA` 开始。
- 如果需要查看模块消融实验，请重点关注 `MROD-YOLO_baseline`、`baseline+AlignMJRNet`、`baseline+MambaMSIA`、`baseline+AlignMJRNet+MambaMSIA`。
- 如果需要查看模态有效性验证，请重点关注 `complete_single_IR` 和 `complete_single_RGB`。
