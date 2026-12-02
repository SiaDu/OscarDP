# Stage06 v3 视线目标 · 进度与交接（2026-12-02）

新对话从这里接手。方法说明见 [Stage06.3](stage06_3_gaze_target.md)、[Stage06.1 scene3d](stage06_1_scene_layout.md)、
[Stage06.2 gaze3d](stage06_2_gaze_direction.md)。代码从 `447357f` 起的提交都未推送（侧脸修正是其后的 "Keep UniGaze face crops upright near profile"）。

## 目标与约束

- 目标：自动判定每个角色每一帧看向谁（人 / 自己的盘子 / AWAY 方向），不靠人工逐帧审核。
- 用户否定了 v2 的规则："看得最多的方向 = 对话对象"、"头部俯仰偏离基准 = 没在看"、"没有对话对象的角色不判"。v3 不用这些假设，每个角色同样判定。
- 人工标签（seq_006 `labels_001`，seq_012 `labels_001`）只用来自动评分、发现系统性错误；不按标签调参。用户说过眼动细节本来就难看清，结果不必和标签一致。
- 每次运行写新目录，不删任何 report（用户写 major 时要用）。
- 15 GB 内存：重任务必须单独设内存上限（见"运行环境"）。

## 当前结果（`score_004`；第一版、refine、grid 见 `score_003`；按时间对人工 HOLD 计分）

| 序列 | 方法 | 覆盖 | 准确 | 严格 | 人物准确 | DOWN 严格 | AWAY 严格 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seq_012（74 s） | v2 主方向 | 0.864 | 0.522 | 0.450 | 0.865 | 0.064 | 0.504 |
| | 第一版场景 `raycast_001` | 0.936 | 0.617 | 0.578 | 0.439 | 0.855 | 0.279 |
| | v3 `raycast_004`（ETH-XGaze 裁剪滚转） | 0.936 | 0.754 | 0.705 | 0.840 | 0.680 | 0.0 |
| | `raycast_007`（裁剪始终直立） | 0.938 | 0.805 | 0.755 | 0.904 | 0.719 | 0.0 |
| | **v3 `raycast_008`（auto 滚转）** | 0.937 | 0.813 | 0.762 | 0.920 | 0.717 | 0.0 |
| | `raycast_005` --refine | 0.937 | 0.746 | 0.699 | 0.838 | 0.660 | 0.086 |
| | `raycast_006` --grid | 0.936 | 0.719 | 0.672 | 0.777 | 0.680 | 0.0 |
| seq_006（119 s） | v2 主方向（参数在本段定） | 0.883 | 0.843 | 0.744 | 0.889 | 0.804 | 0.127 |
| | 第一版场景 `raycast_001` | 0.953 | 0.483 | 0.461 | 0.505 | 0.985 | 0.233 |
| | v3 `raycast_004`（ETH-XGaze 裁剪滚转） | 0.954 | 0.796 | 0.759 | 0.852 | 0.938 | 0.381 |
| | `raycast_007`（裁剪始终直立） | 0.954 | 0.745 | 0.710 | 0.797 | 0.938 | 0.345 |
| | **v3 `raycast_008`（auto 滚转）** | 0.954 | 0.789 | 0.752 | 0.843 | 0.938 | 0.381 |
| | `raycast_005` --refine | 0.953 | 0.826 | 0.788 | 0.913 | 0.789 | 0.239 |
| | `raycast_006` --grid | 0.954 | 0.805 | 0.768 | 0.862 | 0.938 | 0.381 |

默认方法是 `raycast_008`（`gaze3d_004`，不做任何视线标定）。refine / grid 用视线反推机位偏移，两段上一升一降，只作对照（基于 `gaze3d_002`）。

## 输出位置（全部保留）

| 内容 | seq_012 | seq_006 |
| --- | --- | --- |
| 场景（当前） | `reports/stage06_1/tt12300742/seq_012_scene3d_003` | `seq_006_scene3d_002` |
| 场景（第一版） | `seq_012_scene3d_002` | `seq_006_scene3d_001` |
| 中断残留（v1 整体联合注册） | `.seq_012_scene3d_001-knc7oap8`（只有 VGGT 结果，没有完成） | – |
| 视线 | `reports/stage06_2/tt12300742/seq_012/gaze3d_004`（auto 滚转，当前）；`gaze3d_003` 始终直立；`gaze3d_002` ETH-XGaze；第一版 `gaze3d_001` | 同左 |
| 目标 | `reports/stage06_3/tt12300742/<seq>/raycast_008`（当前）；`raycast_007` 直立；`raycast_004–006` ETH-XGaze；第一版 `raycast_001–003` | 同左 |
| 评分 | `<seq>/score_004`（裁剪滚转对比）；`score_003`（refine / grid）；第一版 `score_002`，v2 `score_001`；`timeline.png` 为逐镜头对照图 | 同左 |
| 标签 | `<seq>/labels_001/gaze_labels.json` | 同左 |
| 角色–Track 对应 | `seq_012/mapping_001` | `seq_006/pilot_003` |

每个场景目录有 `top_view.png`（俯视：人头、盘子、机位，按放置方式着色）和 README（每个镜头的放置方式和残差）。

## 设计决策（为什么这样做）

| 决策 | 原因 / 证据 |
| --- | --- |
| 世界以"锚镜头"定义：关键帧里定位到最多角色的镜头（≥2，通常是全景） | 全序列一次送 VGGT 时，正反打背景不重叠，VGGT 把所有镜头对齐到出镜最多的 Michelle 身上：三人头部共线，Don 离 Michelle 只有 0.4 m，全景里 Michelle 被放到 8.5 m 外 |
| 其余镜头逐个和锚成对跑 VGGT，用"同一角色的头离锚给的位置 ≤ 0.5 m"检验 | seq_012 中，Teddy 的 9 个镜头和 Michelle 的侧面/中景都在 0.27 m 内；Michelle 的正面特写偏了 3.6–4.9 m，被识别出来 |
| 特写（人脸框高 ≥ 画面高 45%）不用 VGGT 的朝向，放到"主体→反打对象"连线上 | 背景是虚的，机位绕主体镜像后仍能通过头部检验。对照原片确认过：Teddy 特写里瞳孔明显偏向画面右，而 VGGT 机位预测在左；seq_006 的 Michelle 特写被放在 Teddy 头旁 0.5 m。机位放在连线上，第三个人在哪一侧完全由布局决定，没有左右镜像的歧义 |
| 反打对象 = 前后最近的另一角色的镜头，并列时取景别更接近的 | 单人特写的机位通常在对方视线附近（正反打惯例）。这里只用剪辑结构，不用视线 |
| 第一版曾按全景一侧的 180° 规则加 10° 偏移：已放弃 | seq_012 的单人特写实际是从轴线另一侧拍的（越轴），按全景一侧放机位会把看 Teddy 判成 Don |
| 全景里只有背影的角色（seq_012 的 Don）：Keypoint R-CNN 人体框加排除法 | 把已定位的头投影回每帧来认领人体框；只在恰好剩一个人体框、一个角色时指派。不能用 Don 的单人镜头 580 来定位：VGGT 把它叠到了 Teddy 的位置 |
| 比例用人脸框高 0.21 m；头部 = 脸面深度再往后 0.10 m | 每组 VGGT 的尺度不同，用人脸统一成米 |
| 桌面目标只留注视者自己的盘子；去掉别人的盘子和桌心 | 隔桌看去，别人的盘子只比对方的脸低约 10°，小于视线误差。第一版里"Teddy 看 Michelle"有 129 帧被判成 Michelle 的盘子 |
| 先验机位的接受角为 √(20² + 20²) ≈ 28°，其余 20° | 单人特写机位偏离视线 5–25°，属于已知的不确定性，叠加到接受角里；判定仍取最近目标，不改变人物之间的区分 |
| 不默认用视线反推机位（`--grid` 只作用于先验机位，作为对照） | 网格配准在 seq_012 的 573 把机位转了 −12.5°，把看 Teddy 对到了 Don（从 Michelle 看两人只差 26°）。若要再调先验强度，就等于按标签调参 |
| UniGaze 的符号已核对 | 侧脸朝画面右 gaze_x 为正（+0.59～+0.82），朝左为负；看盘子仰角为负 |
| 侧脸时裁剪保持直立（`--roll auto`） | ETH-XGaze 归一化让两耳连线在裁剪图里水平。侧脸时这条轴几乎对着镜头，PnP 的几度噪声就让裁剪转 70–180°（头转 ≥ 90° 时中位 94°，脸横着或倒着）。auto：两耳连线离视线 ≥ 30° 时照旧（UniGaze 就是这样训练的），≤ 10° 时用头部自身的竖直轴，中间线性过渡。始终直立（`raycast_007`）会让仰拍的转头（seq_006 站着的 Teddy，两耳连线离视线 37–39°）变差，所以只在侧脸时用 |

## 实验经过（按时间）

1. v1 场景：全部关键帧一次送 VGGT，正反打注册错乱（见上表第一行）。期间 `ransac_plane` 用全尺寸 SVD 生成 N×N 矩阵（约 10 GB），systemd-oomd 依次杀掉终端、VS Code、Chrome 和任务本身；已改成 3×3 协方差特征分解（同一步峰值 244 MB）。
2. 分组测试：朝北组（586 + 侧面镜头）自洽，朝南组（厨房背景）三人叠在一起；586 + 574、586 + 576 成对成功，586 + 573 失败 → 改为成对注册 + 头部检验。
3. 第一版场景（`scene3d_002`/`001`，`raycast_001–003`）：seq_012 严格分 0.578，seq_006 0.461。DOWN 大幅改善（seq_012 从 0.064 到 0.855），人物大幅变差。
4. 诊断：几何预测与实测视线呈镜像（Teddy 特写：预测 Michelle 在 −6°～−13°，实测 +6°～+10°）；对照原片确认 UniGaze 对、几何错。seq_006 的 Michelle 特写由 VGGT"通过"检验，但朝向错误。
5. 改进：特写放到反打连线上，只留自己的盘子，先验机位接受角放宽到 28°，grid 只作用于先验机位 → `scene3d_003`/`002`，`raycast_004–006`，`score_003`。离线复算与正式结果完全一致。
6. 侧脸：按头部转角分组，转角 70–90° 准确 0.59、≥ 90° 只有 0.11，而 55–70° 是 0.95；侧脸时头部朝向（PnP）离标注目标约 8°，UniGaze 约 50°。原因是裁剪滚转（见设计决策）。始终直立（`gaze3d_003`）修好了 seq_012 的侧脸，但让 seq_006 仰拍的 Teddy 变差；auto（`gaze3d_004`）两者兼顾 → `raycast_008`，`score_004`。seq_012 的 570–572 正确时间从 6.0 s 到 10.2 s；转角 70–90° 的帧准确率在 seq_012 从 0.81 到 0.99。

## 已知问题

- 头转过 90°（脸开始背向镜头）的帧仍只有约一半判对（seq_012 121 帧，0.56）。seq_006 的 222 Michelle 侧脸（全景）视线和头部朝向都离 Teddy 约 22°，限制在布局误差上，不在侧脸。
- 特写机位偏离视线的真实角度未知（seq_006 的 Michelle 特写约 20°），只靠放宽接受角吸收。
- 目标之间角度太近：seq_012 从 Michelle 看 Teddy 与 Don 只差约 26°，误差超过 13° 就判错。
- 头部位置来自全景里的小脸（50–120 px）和 VGGT 深度，误差约 0.2–0.5 m。seq_006 中从 Michelle 看，布局给出 Teddy 与 Don 相隔约 52°，她的视线只差约 30°（可能是 Don 的深度偏远，或站着的人移动过）。
- DOWN 和看对面的人只差 10–20° 仰角，微微低头时两者互混（seq_012 DOWN 严格 0.68）。
- AWAY 类很少，分数不稳定（seq_012 只有约 1.6 s）。
- seq_012 的 580（Don）残差 0.97 m，走先验，反打对象 Michelle 是靠景别并列规则选出来的；590 没有人脸框（unverified，无注视者）。
- scene3d 要求序列里有一个至少定位到两个角色的镜头；排除法要求恰好缺一个角色。
- seq_006 里 Teddy、Don 站着，可能走动；目前每人只有一个固定头部位置。
- 只有两段素材、一位标注者；v2 在 seq_006 上是样本内结果。

## 下一步（建议顺序）

1. 第三段素材做样本外检验（进行中，seq_014，见下）：从 Stage04.3 的 17 个候选里选一段空间结构不同的（两人对话或有人走动），Stage05 跟踪 + 角色对应 → Stage06 v3 全默认、不调参；只请用户粗标约 8 个镜头（看对方 / 看别处，≥ 0.3 s 一段）。运行前确认序列。
2. 特写机位偏移：在不用视线的前提下估计。可选：反打两条特写互为镜像的约束（两台机都在同一侧、偏角相近）；VGGT 只用画面里清晰的部分（遮掉脸和虚背景）重试；或用肩线/躯干朝向（座位面向桌心）。
3. 头部位置：把锚以外清晰的多人镜头也作为锚；站立角色按时间分段定位（每段一个头）。
4. 仰角：按注视者估计 UniGaze 的仰角偏差（只用几何，例如看自己盘子时的已知方向），再区分 DOWN 和看人。
5. 输出互视（mutual gaze）、共同注意等关系（路线图里 Stage06 的剩余部分）。
6. 新序列需要先有 Stage05 跟踪和角色–Track 对应；在整部片上运行前先征得用户同意。Stage07 仍以人工 `labels_001` 为输入。

## seq_014 样本外检验（2026-12-02，进行中）

用户选了 seq_014（Michelle 与 Don 两人，地下室，683–700，152 s）。照 seq_012 的设置跑 Stage05（640 宽跟踪
→ 身份 → OpenFace → 事件 → full_sequence），角色对应由助手看 Track 中间帧完成（`mapping_001`，两条 5 帧短 Track
未对应）。之后 Stage06 v3 全默认：`seq_014_scene3d_001`（锚 687；7 vggt、9 prior、1 unverified；无桌子），
`gaze3d_001`，`raycast_001`。运行前修了一处通用性问题：Stage03 的 "basement worktable" 会让 scene3d 去找桌面和
盘子，现在要求同时有餐具类物体。

粗标表 `reports/stage06_3/tt12300742/seq_014/coarse_review_001`（种子 0，每个角色 4 行，共 66 s）：
Michelle 687、689、691、697；Don 685、690、698、700。等用户填好后：`coarse_review labels` → `labels_001`，
再 `score`（粗标模式）。

计分后先查（不按标签调参）：Michelle 的特写里，VGGT 注册的 689/691/693 多判为看 Don，按反打先验放置的
684/686/695/697/699 多判为 AWAY UP / LEFT；后段 Don 举枪走近，可能是固定头位的问题。

脚本：`~/tools/pipeline_logs/seq014_stage05.sh`、`seq014_stage06.sh`（各约 10 分钟、6 分钟）。

## 运行环境

| 项 | 位置 / 做法 |
| --- | --- |
| VGGT-1B | `~/tools/vggt`（权重在 `weights/VGGT-1B`），conda env `vggt`；权重直接加载到 GPU，主机内存约 5.6 GB（大部分是可回收的文件映射） |
| UniGaze | `~/tools/unigaze`，conda env `unigaze`；env 里的 timm `layers/helpers.py` 改过（`torch._six` → `collections.abc`，备份为 `helpers.py.orig`） |
| Keypoint R-CNN | torchvision 缓存 `~/.cache/torch/hub/checkpoints/keypointrcnn_resnet50_fpn_coco-fc266e95.pth`，在 `vggt` env 里运行 |
| 内存上限 | 驱动 3G、VGGT / 人体框 6G（`--memory`）、UniGaze 7G；都用 `systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=0`。长任务以 `systemd-run --user --unit=…` 服务运行，会话结束也不会中断 |
| 流水线脚本 | `~/tools/pipeline_logs/gaze3d_pipeline3.sh`（日志 `gaze3d_pipeline3.log`）：两段的 scene3d → gaze3d → raycast ×3 → score；已有目录会跳过。两段合计约 10 分钟。`gaze3d_pipeline5.sh`：已有场景上重跑 gaze3d（auto 滚转）→ raycast → score，约 7 分钟 |
| 离线复算 | 改判定逻辑时不用重跑 VGGT：从场景目录里的 `vggt.npz`、`persons.json` 重建场景，再跑 raycast 和 score |

## 代码地图

| 文件 | 作用 |
| --- | --- |
| `src/oscardp/stage06_1/scene3d.py` | 锚、成对注册、头部检验、特写先验放置、排除法、桌面、俯视图 |
| `src/oscardp/stage06_1/vggt_runner.py` | 在 `vggt` env 里运行；支持按 set 分组，模型只加载一次 |
| `src/oscardp/stage06_1/persons_runner.py` | 在 `vggt` env 里运行的 Keypoint R-CNN |
| `src/oscardp/stage06_2/face_boxes.py` | Stage05 跟踪框 → 角色人脸框 |
| `src/oscardp/stage06_2/gaze3d.py`, `unigaze_runner.py` | UniGaze 逐帧 3D 视线 |
| `src/oscardp/stage06_3/raycast.py` | 光线判定、平滑、`--refine` / `--grid` |
| `src/oscardp/stage06_3/review_labels.py` | 审核表 `human_misses` 文字 → `gaze_labels.json` |
| `src/oscardp/stage06_3/score.py` | 多方法按时间计分、`timeline.png`；粗标时 DOWN 并入 AWAY |
| `src/oscardp/stage06_3/coarse_review.py` | 盲标粗标：按种子抽镜头、只带正片时间的片段、表 → 粗标 `gaze_labels.json` |
| `tests/test_stage06_1_scene3d.py` 等 | 锚与成对集合、反打对象、先验放置、RANSAC、光线判定、标签解析、计分 |
