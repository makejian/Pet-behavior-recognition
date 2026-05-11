# Cat Behavior + Pose Video Pipeline（完整使用手册）

本项目用于猫咪视频的：
- 多目标检测（YOLO）
- 多目标跟踪（ByteTrack/BoT-SORT）
- 姿态估计（MMPose top-down）
- 行为识别（规则版 MVP）
- 可视化输出（bbox / cat_id / skeleton / behavior）
- JSON 结构化输出

---

##  项目功能总览

每帧处理流程：
1. YOLO 检测猫咪 bbox（cat-only）
2. 跟踪器分配稳定 `cat_id`
3. 对每个 bbox 执行 MMPose top-down 姿态估计
4. 时序平滑（OneEuro）+ 骨架约束
5. 行为识别（`stand/sit/lie/walk/run/jump/grooming/unknown`）
6. 绘制可视化结果并写出视频
7. 写出 JSON（逐帧、逐猫）

---

## 目录说明

- `run.py`：主入口（单视频/文件夹批处理）
- `app.py`：Streamlit 实时/交互页面
- `src/cat_pose_pipeline.py`：主流程
- `src/detector.py`：YOLO 检测器
- `src/tracker.py`：多目标跟踪器
- `src/pose_estimator.py`：MMPose 封装 + fallback
- `src/behavior.py`：行为识别（规则 + 预留模型接口）
- `src/smoothing.py`：时序平滑、骨架约束
- `src/render.py`：骨架可视化
- `src/utils.py`：通用工具
- `src/config/default.yaml`：统一配置
- `scripts/`：数据转换、训练等脚本

---

## 安装依赖

```powershell
pip install -r requirements.txt
```

---

##  配置文件关键项（`src/config/default.yaml`）

你会同时看到两种风格字段：
- 顶层字段（兼容你当前需求）
- 嵌套字段（兼容已有代码）

常用关键项：
- 输入输出：`input_video` / `output_video` / `output_json`
- 检测：`detector_model_path`、`detector_conf`
- 姿态：`pose_config`、`pose_checkpoint`
- 设备：`device`（`cpu` 或 `cuda:0`）
- 行为窗口：`behavior_window_size`

以及嵌套等价项：
- `models.detector_weights`
- `models.pose_config`
- `models.pose_weights`
- `models.device`

---

##  两种模型启动命令

## 17 点预训练模型（AP10K，快速验证）

```powershell
python run.py --config src/config/default.yaml --mode pretrained_demo --input input/cat.mp4 --output output/cat_behavior_pose_17.mp4
```

- 使用预训练 17 点模型

##  27 点微调模型（你的猫数据）

```powershell
python run.py --config src/config/default.yaml --mode cat27_finetune --input input/cat.mp4 --output output/cat_behavior_pose_27.mp4
```

前提：
- 你已经训练出 27 点模型
- `default.yaml` 中 `models.pose_config` / `models.pose_weights` 指向你的 27 点配置与权重

---

##  批处理命令（输入文件夹）

##  17点模式批处理

```powershell
python run.py --config src/config/default.yaml --mode pretrained_demo --input input --output output
```

##  27点模式批处理

```powershell
python run.py --config src/config/default.yaml --mode cat27_finetune --input input --output output
```

---

##  Streamlit 页面运行命令

```powershell
streamlit run app.py
```

页面中可选择：
- 推理模式（17点/27点）
- 摄像头或视频文件输入
- 最大处理帧数

---

##  输出结果说明

## 视频输出

输出视频包含：
- 检测框 bbox
- `cat_id`
- 姿态关键点与骨架线
- 行为标签与置信度

##  JSON 输出

每帧每只猫字段：
- `cat_id`
- `bbox`
- `keypoints`（每点 `[x, y, score]`）
- `pose_score`
- `behavior`
- `behavior_confidence`

---

##  训练你自己的 27 点模型（完整步骤）

> 训练脚本与数据转换脚本已在 `scripts/` 下。

##  数据准备（Label Studio -> COCO）

示例）：

```powershell
python scripts/convert_labelstudio_to_coco.py --input_json data/annotations/train_ls.json --output_json data/annotations/cat_keypoints_train.json --images_root data/splits/train/images --bbox_from bbox --kpt_from keypoints --category_name quadruped

python scripts/convert_labelstudio_to_coco.py --input_json data/annotations/val_ls.json --output_json data/annotations/cat_keypoints_val.json --images_root data/splits/val/images --bbox_from bbox --kpt_from keypoints --category_name quadruped
```

##  训练姿态模型

```powershell
python scripts/train_pose.py --dataset_root data/splits --ann_dir data/annotations --skeleton_cfg src/config/default.yaml --max_epochs 120 --work_dir runs/pose_cat27 --device cuda:0
```

##  更新配置为 27 点权重

将 `src/config/default.yaml` 中：
- `models.pose_config`
- `models.pose_weights`

改为你的 27 点训练产物路径。

##  用 27 点模式推理导出

```powershell
python run.py --config src/config/default.yaml --mode cat27_finetune --input input/cat.mp4 --output output/cat_behavior_pose_27.mp4
```

---

##  检测器训练（可选）

如需训练猫检测 YOLO：

```powershell
python scripts/train_detector.py --dataset_root data/splits --ann_dir data/annotations --base_model yolov8n.pt --epochs 100 --imgsz 960 --batch 8 --device 0
```

训练后把权重路径写入：
- `detector_model_path`
- 或 `models.detector_weights`

---