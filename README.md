# PCB 缺陷检测（YOLO 自动光学检测）

用 Ultralytics YOLO 对裸板 PCB 图片做自动光学检测（AOI）：定位并分类 6 种常见制造缺陷，输出画框图片、逐框明细 CSV 和按板 PASS/NG 汇总表。

默认数据集已指向本机 `E:\james\数据\dataset`（Kaggle PCB Defect 数据集），所有脚本共享 `src/common.py` 的配置，不需要在运行时手工改 `data.yaml`。

---

## 检测的 6 类缺陷

| ID | 类别 | 说明 |
|---:|---|---|
| 0 | `mouse_bite` | 铜箔走线边缘缺口 |
| 1 | `spur` | 走线上多出的细铜刺 |
| 2 | `missing_hole` | 应钻孔的位置缺孔 |
| 3 | `short` | 相邻走线被铜桥连短路 |
| 4 | `open_circuit` | 走线断开，开路 |
| 5 | `spurious_copper` | 不该有铜的位置残留铜箔 |

---

## 项目结构

```
.
├── assets/                          # 参考基线结果图
├── images/                          # OpenCV 示例脚本的输出
├── src/
│   ├── common.py                    # 共享配置：数据集路径、类别、设备、data.yaml 兼容
│   ├── 01_image_basics.py           # 读取图片并查看尺寸
│   ├── 02_image_processing.py       # 灰度 / 高斯模糊 / Canny 边缘
│   ├── 03_contours_and_pcb_detection.py  # 轮廓找 PCB 区域
│   ├── 04_defect_detection.py       # 在图上画 YOLO 真值框
│   ├── 05_dataset_check.py          # 数据集配对与标注校验（含越界框检查）
│   ├── 06_verify_filename_fix.py    # 标签文件名修复：默认预演，--apply 执行
│   ├── 07_fix_label_filenames.py    # 兼容入口：等价于 06 --apply
│   ├── 08_train.py                  # YOLO 训练
│   ├── 09_evaluate.py               # 评估与逐类指标 CSV
│   ├── 10_predict.py                # 批量推理、按类别阈值、PASS/NG 汇总
│   └── reports/                     # 评估报告 CSV
├── requirements.txt
└── README.md
```

数据集、`runs/`（训练输出）和 `*.pt` 权重均不纳入 git。

---

## 环境准备

建议 Python 3.11~3.13，带 NVIDIA GPU（6GB 显存可跑 `yolo26n`，`batch=4~8`）。

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate

# 先安装与本机驱动匹配的 CUDA 版 PyTorch，参见 https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

如果只用 CPU，直接 `pip install -r requirements.txt` 即可，脚本会自动检测设备（`--device auto`）。

---

## 数据集

默认路径：`E:\james\数据\dataset`，目录结构：

```
E:\james\数据\dataset/
├── data.yaml
├── train/{images,labels}   # 8,534
├── val/{images,labels}     # 1,066
└── test/{images,labels}    # 1,068
```

可通过 `--dataset <路径>` 或环境变量 `PCB_DATASET` 改成别的位置。

**关于 Kaggle 原版 `data.yaml`**：原文件写的是 `path: ../pcb-defect-dataset`、`train: train`，当数据集放在其他目录时会失效。`common.ensure_training_yaml()` 会自动检测；若原配置不可用，会在 `runs/data.yaml` 生成一份使用绝对路径的规范配置，**不会改动你的数据集文件**。

**关于标签文件名**：Kaggle 数据集中部分标签以 `_256.txt` 结尾，而对应图片是 `_600.jpg`。先校验、预演，再执行修复：

```bash
python src/05_dataset_check.py
python src/06_verify_filename_fix.py        # 预演，不改文件
python src/06_verify_filename_fix.py --apply  # 确认无误后执行（等价于 07_fix_label_filenames.py）
```

修复脚本只在某个 split 的所有不匹配项都能一一对应、且无重名冲突时才会处理该 split。修复完成后再跑一次 `05_dataset_check.py`，`Total problems` 应为 0。

---

## 使用

所有脚本都支持 `--help`，数据集路径、设备、阈值均可从命令行覆盖。

### 训练

```bash
# 快速冒烟测试（1 轮、10% 数据）
python src/08_train.py --name smoke_test --epochs 1 --fraction 0.1 --batch 4

# 针对小缺陷的推荐配置：copy-paste 增强 + 最后 10 轮关闭 Mosaic
python src/08_train.py --copy-paste 0.1 --close-mosaic 10

# CPU 训练
python src/08_train.py --device cpu
```

默认 `yolo26n.pt`、30 轮、imgsz 640、batch 8、早停 patience 10；最佳权重保存在 `runs/pcb_yolo_30epochs/weights/best.pt`。首次训练会自动下载 `yolo26n.pt` 预训练权重。

其他可调参数：`--imgsz 800`、`--batch 4`、`--cache disk`（缓存图片加速多轮读取）、`--data <自定义 data.yaml>`。

### 评估

```bash
python src/09_evaluate.py --split test
```

输出总体与逐类指标，图表保存到 `runs/pcb_eval_test/`，逐类 CSV 保存到 `src/reports/pcb_eval_test_per_class.csv`。

### 批量检测

```bash
# 整个文件夹
python src/10_predict.py --source E:/james/数据/dataset/test/images --conf 0.25

# 单张图片 + 按类别调阈值（降低 spur 误报）
python src/10_predict.py --source board.jpg --conf 0.25 --conf-by-class "spur=0.45,spurious_copper=0.35"
```

输出三个结果到 `--output`（默认 `runs/predictions`）：
- 画好检测框的图片
- `detections.csv`：`image, class, confidence, x1, y1, x2, y2`
- `summary.csv`：`image, defect_count, result(PASS/NG), 各缺陷类别计数`

---

## 参考基线

以下为原公开实现在 Kaggle 测试集（1,068 张图、2,158 个缺陷实例）上的结果，供训练后对比，不是本机跑出的结果：

| 指标 | 分数 |
|---|---|
| Precision | 0.967 |
| Recall | 0.973 |
| mAP@50 | 0.988 |
| mAP@50-95 | 0.576 |

![训练曲线](assets/training_results.png)
![归一化混淆矩阵](assets/confusion_matrix_test.png)
![PR 曲线](assets/pr_curve_test.png)

> 说明：mAP@50 高说明能稳定"找到"缺陷；mAP@50-95 偏低是因为缺陷只有几像素宽，紧致框难拟合。主要误报来自 `spur` 在干净背景上的触发，因此按类别调置信度阈值比统一阈值更实用。若要进一步严谨评估，建议先按原图来源分组划分 train/val/test，避免增强图跨集泄漏。

---

## 致谢

- 数据集：[PCB Defect dataset](https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset)（Norbert Elter），源自北京大学 [PKU-Market-PCB](https://robotics.pkusz.edu.cn/resources/dataset/)
- 检测框架：[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- 论文：R. Ding, L. Dai, G. Li, H. Liu, "TDD-net: a tiny defect detection network for printed circuit boards," *CAAI Transactions on Intelligence Technology*, 2019
- 项目初始结构与参考基线来自开源实现 [sounakkk14/pcb-defect-detection](https://github.com/sounakkk14/pcb-defect-detection)
