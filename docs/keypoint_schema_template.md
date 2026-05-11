# 猫咪关键点定义模板（Keypoint Schema Template）

> 目标：统一“每个点到底标在哪里”，避免训练时语义漂移导致错位。

## 1. 基本信息

- Schema 名称：`CatPose-17`（示例）
- 版本：`v1.0`
- 更新时间：`YYYY-MM-DD`
- 负责人：`xxx`

## 2. 关键点列表（模板）

请对每个关键点填写下列字段：

- `id`：整数索引（从 0 开始）
- `name`：点位名称（如 nose）
- `anatomy_definition`：解剖学定义（必须可操作）
- `labeling_rule`：标注规则（可见/半遮挡/不可见）
- `symmetric_with`：镜像点 id（若无填 null）

示例（请按你项目修改）：

1. `0 nose`：鼻尖正中最前点
2. `1 left_ear_base`：左耳与头骨连接根部外缘点
3. `2 right_ear_base`：右耳与头骨连接根部外缘点
4. `3 neck_base`：颈部与躯干连接中心
5. `4 left_shoulder`
6. `5 right_shoulder`
7. `6 left_elbow`
8. `7 right_elbow`
9. `8 left_wrist`
10. `9 right_wrist`
11. `10 spine_mid`
12. `11 left_hip`
13. `12 right_hip`
14. `13 left_knee`
15. `14 right_knee`
16. `15 left_ankle`
17. `16 right_ankle`
18. `17 tail_base`（若用 18 点）

## 3. 骨架连线定义（Skeletal Edges）

以索引对表示，例如：

- `(0,3)` nose-neck
- `(3,4)` neck-left_shoulder
- `(3,5)` neck-right_shoulder
- `(4,6)` left_shoulder-left_elbow
- `(6,8)` left_elbow-left_wrist
- `(5,7)` right_shoulder-right_elbow
- `(7,9)` right_elbow-right_wrist
- `(3,10)` neck-spine_mid
- `(10,11)` spine_mid-left_hip
- `(10,12)` spine_mid-right_hip
- `(11,13)` left_hip-left_knee
- `(13,15)` left_knee-left_ankle
- `(12,14)` right_hip-right_knee
- `(14,16)` right_knee-right_ankle
- `(10,17)` spine_mid-tail_base（若存在）

## 4. 可见性定义（Visibility）

建议三态：

- `2` 可见且位置明确
- `1` 被遮挡但可推断
- `0` 不可见且不可推断

## 5. 标注冲突处理优先级

当出现冲突时按顺序执行：

1. 先遵循解剖定义
2. 再遵循邻接骨段长度连续性
3. 若仍不确定，标为 `1` 或 `0`，不可硬猜

## 6. 质量门槛（建议）

- 标注员间一致性（随机抽检）
- 对同一帧重复标注偏差（像素）
- 对高动态场景专项抽检通过率
