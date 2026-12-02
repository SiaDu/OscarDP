# Stage06.3 视线目标

## v3 · 3D 场景 + 3D 视线光线（当前）

进度、设计决策、已知问题和下一步见 [交接文档](stage06_gaze3d_status.md)。

每帧一条 3D 视线，从注视者的头射进序列的 3D 场景，取夹角最小的目标。没有"主方向 = 对话对象"的假设，每个角色同样判定。
三步各写各的目录（场景 [Stage06.1 scene3d](stage06_1_scene_layout.md)，视线 [Stage06.2 gaze3d](stage06_2_gaze_direction.md)）：

```sh
R=reports; M=tt12300742; seq=seq_012
TL=$R/stage06_2/$M/$seq/full_sequence_001/sequence_gaze_timeline.json
MAP=$R/stage06_3/$M/$seq/mapping_001/character_track_mapping.json
SC=$R/stage06_1/$M/${seq}_scene3d_003; GZ=$R/stage06_2/$M/$seq/gaze3d_004; T=$R/stage06_3/$M/$seq
uv --no-cache run --no-sync python -m oscardp.stage06_1.scene3d --timeline $TL --mapping $MAP \
  --stage03 "$MOVIE_DIR/Stage03_$M.json" --video "$VIDEO" --output-dir $SC
uv --no-cache run --no-sync python -m oscardp.stage06_2.gaze3d --timeline $TL --mapping $MAP --scene3d $SC \
  --video "$VIDEO" --output-dir $GZ
uv --no-cache run --no-sync python -m oscardp.stage06_3.raycast --scene3d $SC --gaze $GZ --output-dir $T/raycast_008
uv --no-cache run --no-sync python -m oscardp.stage06_3.score --labels $T/labels_001/gaze_labels.json \
  --run raycast=$T/raycast_008/gaze_targets.json --output-dir $T/score_004
```

| 步骤 | 做法 |
| --- | --- |
| 目标 | 其他角色的头；有桌子时加注视者自己的盘子（TABLE）。别人的盘子和桌心不作目标：隔桌看去它们只比对方的脸低约 10°，小于视线误差，算作看人 |
| 接受 | 夹角 ≤ 20° 取最近目标。机位由反打先验放置的特写，朝向本身有约 20° 不确定，接受角放宽到 √(20² + 20²) ≈ 28° |
| AWAY | 都不中时，仰角低于 −20° 为 DOWN，高于 20° 为 UP，否则 LEFT / RIGHT（注视者自己的左右） |
| 平滑 | 5 帧众数；缺测超过 2 帧断段 |
| 变体 | `--refine`：每个镜头、每个注视者一个偏移（已中目标帧的残差中位数）。`--grid`：只给先验机位找 ±25° 内让最多帧落到某个目标上的偏移 |

`score` 按时间对人工 HOLD 计分（MOVE、BLINK 不计）：类别为人名、DOWN（人工 DOWN；机器 TABLE 或 AWAY DOWN）、AWAY。
`timeline.png` 每个注视者一栏，人工一行，各方法各一行。

### Bugonia 两段（`score_004`，对人工标签）

| 序列 | 方法 | 覆盖 | 准确 | 严格 | 人物准确 | DOWN 严格 |
| --- | --- | --- | --- | --- | --- | --- |
| seq_012（74 s） | v2 主方向 | 0.864 | 0.522 | 0.450 | 0.865 | 0.064 |
| | v3 `raycast_004`（ETH-XGaze 裁剪滚转） | 0.936 | 0.754 | 0.705 | 0.840 | 0.680 |
| | v3 `raycast_008`（auto 滚转） | 0.937 | 0.813 | 0.762 | 0.920 | 0.717 |
| seq_006（119 s） | v2 主方向（参数在本段定） | 0.883 | 0.843 | 0.744 | 0.889 | 0.804 |
| | v3 `raycast_004`（ETH-XGaze 裁剪滚转） | 0.954 | 0.796 | 0.759 | 0.852 | 0.938 |
| | v3 `raycast_008`（auto 滚转） | 0.954 | 0.789 | 0.752 | 0.843 | 0.938 |

严格 = 判对的时间 / 全部人工 HOLD 时间。auto 滚转只改变侧脸帧（见 [gaze3d](stage06_2_gaze_direction.md)）：seq_012 的侧脸镜头
570–572 判对时间从 6.0 s 到 10.2 s；seq_006 只有全景 222 里 Michelle 的 0.8 s 变化，那里受布局误差限制。
`--refine` 和 `--grid`（基于 `gaze3d_002`）在两段上一升一降（见 `score_003/README.md`），只作对照。

主要错误：

- 特写机位偏离对方视线的真实角度未知（seq_006 的 Michelle 特写约 20°），只靠放宽的接受角吸收。
- seq_012 从 Michelle 看，Teddy 与 Don 只差约 26°，误差超过 13° 就判错。
- 头的位置来自全景里的小脸（50–120 px）和 VGGT 深度，误差约 0.2–0.5 m。seq_006 中从 Michelle 看 Teddy 与 Don，
  布局给出约 52°，她的视线只差约 30°。
- 微微低头和看对面的人只差 10–20° 仰角，人工 DOWN 与人物在这里互混。
- 头转过 90°（脸开始背向镜头）的帧仍只有约一半判对。只有两段、一位标注者。

### 样本外：seq_014（Michelle 与 Don，地下室，683–700）

全默认、不调参地跑完 Stage05 → v3（`seq_014_scene3d_001`，`gaze3d_001`，`raycast_001`）。锚是全景 687；
Don 站着，比坐在地上的 Michelle 高约 1.0 m。盲标 8 行（每个角色按种子抽 4 个镜头），标完才计分。

| 计分 | HOLD s | 覆盖 | 准确 | 严格 |
| --- | --- | --- | --- | --- |
| 逐类（`score_001`，口径同 seq_006/012） | 55.8 | 0.898 | 0.754 | 0.677 |
| 只分看对方 / 看别处（`score_002`，`--coarse`） | 55.8 | 0.898 | 0.844 | 0.758 |
| 计分后：scene3d v3 背后检验（`raycast_002`；`score_003` / `score_004`） | 55.8 | 0.898 | 0.756 / 0.850 | 0.679 / 0.764 |

同样只分两类（`score_005`）时 seq_006 0.796、seq_012 0.763。机位对的镜头（687、689、691、698）两类严格 0.97。
错误都在机位的水平方向，仰角偏差都 ≤ 6°：

| 镜头 | 机位 | 视线离目标（水平） | 原因 |
| --- | --- | --- | --- |
| 690 Don | vggt | 140–155° | 注册到全景机位上（Don 背后，f 4080 px），视线反向；人脸框不到 45%，没按特写处理。判对的 AWAY 是巧合。scene3d v3 的背后检验改走先验后，判为 AWAY RIGHT 约 50°，和人工一致 |
| 700 Don | vggt | 73° | 左右镜像：VGGT 把 Michelle 放在画面右侧，画面里 Don 举枪指向左侧。机位仍在 Don 前方，两道检验都拦不住 |
| 697 Michelle | prior | 44° | 先验机位偏角超出 28° 接受角；她看向画面右上，689 看向左上，是另一侧的机位，先验分不出哪一侧 |

`raycast_002` 用 `seq_014_scene3d_002`（`--reuse` 第一版的 VGGT）和原来的 `gaze3d_001`（gaze3d 只用内参，内参未变）。
685 Don 只有 3.3 / 8.9 s 有人脸；审核人写"闭眼或看右边"，按没看对方计。去掉这一行，逐类 0.736，两类 0.832。

```sh
T=reports/stage06_3/tt12300742/seq_014
uv --no-cache run --no-sync python -m oscardp.stage06_3.coarse_review sheet --timeline $TL --mapping $MAP \
  --video "$VIDEO" --output-dir $T/coarse_review_001          # 每个角色按种子抽 4 个镜头（脸 ≥ 2 s）
uv --no-cache run --no-sync python -m oscardp.stage06_3.coarse_review labels --review $T/coarse_review_001 \
  --output-dir $T/labels_001                                  # 填好的表 → gaze_labels.json
uv --no-cache run --no-sync python -m oscardp.stage06_3.score --labels $T/labels_001/gaze_labels.json \
  --run raycast=$T/raycast_001/gaze_targets.json --output-dir $T/score_001   # 加 --coarse 只分两类（score_002）
```

审核表每行可以只填 `not_looking` 的时间段（可写 DOWN 等方向或另一个人名；只写 YES 表示整段）和 `unsure`，其余时间算看对方；
也可以在 `notes` 里逐段写（`4559.64-4561.05 MIC-DON`、`BLINK`、`SHIFT`、`MIC-AWAY_DOWN`），这样的行按细标处理。
粗标的行计分时 DOWN 并入 AWAY。

## v2 · 主方向锚定 + 布局方位

不求机位，只用相对方向。输入为 [Stage06.2 v2](stage06_2_gaze_direction.md) 的段、角色–Track 对应和 Stage06.1 俯视布局。

```sh
seq=reports/stage06_2/tt12300742/seq_006
base=reports/stage06_3/tt12300742/seq_006
uv --no-cache run --no-sync python -m oscardp.stage06_3.targets \
  --direction "$seq/direction_001" --track-mapping "$base/pilot_003/character_track_mapping.json" \
  --layout reports/stage06_1/tt12300742/seq_006_v1_2/scene_layout.json \
  --labels "$base/labels_001/gaze_labels.json" --output-dir "$base/targets_001"
```

1. **标定单元**：Stage06.1 的同机位组（如 217/219/221），否则单个镜头。同一角色在单元内各 HOLD 的方向按时长做
   核密度（5°），峰值为锚点，假定是该角色的对话对象（布局里的 `facing_to`）。视线 yaw、头部 yaw、头部 pitch 各有一个锚点。
2. **期望偏移**：在俯视布局上算出从对话对象转到其他人的带符号方位（06.1 约定：正为注视者自己的右边）。
   摄影机在脸前方时，注视者的左边是画面右边，所以期望偏移 = −方位。seq_006 中，Michelle 看 Don 在 Teddy 左侧
   27°（画面 +27°），Teddy 看 Don 在 Michelle 右侧 45°（画面 −45°）。
3. **判定**：有虹膜用视线 yaw，否则用头部 yaw。取最近的期望人物，容差 15°（两人相距不足 30° 时取一半）；
   超出为 AWAY，按偏移方向记 LEFT / RIGHT（注视者自己的方向）。头部 pitch 偏离锚点超过 15° 为 AWAY DOWN / UP，
   LIDS 段为 AWAY DOWN_OR_CLOSED。布局里没有对话对象的角色（Don）不判定。
4. 同一角色在镜头内的 Track 碎片按时间拼接；前后碎片目标不同时，在碎片间隙记一次转移。

输出 `gaze_targets.json`（标定记录，每个注视者的段和带 from / to 的转移）。给 `--labels` 时另出 `evaluation.json`、
README 对比表和 `figures/`（每个注视者一张：相对锚点的偏移曲线、期望人物带、人工与机器时间线）。

### Bugonia seq_006（`targets_001`，对 `labels_001`）

| 指标 | v2 | 之前（`pilot_007` 单元） |
| --- | --- | --- |
| 人工转移被找到（±0.25 s） | 33/45 | 30/45 |
| 机器转移落在人工转移上 | 32/45 | 23/48 |
| 转移起点 / 落点相对人工（中位） | +0.04 / −0.04 s | 含头动单元 −0.37 / +0.75 s |
| 人物目标：覆盖率 | 0.90 | 0.23–0.29 |
| 人物目标：准确率 | 0.93 | 0.94–1.0 |
| 全部 HOLD（人物或 AWAY）：覆盖 / 准确 | 0.88 / 0.84 | – |

按通道（四类准确率 / 覆盖）：虹膜 0.89 / 0.56，仅头部 0.74 / 0.30，LIDS 1.0 / 0.02。

主要错误：

- 222 Michelle（远景，仅头部）：一段 8 s 的看 Teddy 里头部 yaw 漂移约 40°，被分成 DON / LEFT。
- 220 Teddy：整段没有看 Michelle，"主方向 = 对话对象"不成立；220 的 RIGHT 与 214 看 Michelle 在相机坐标里几乎同向，同机位标定也分不开。
- 223 的看 Don：虹膜丢失，头只转 6°，判为 TEDDY。
- 221 第一次看 Don 虹膜只移动 0.05 眼宽；212 的 RIGHT 落在 Don 方向附近；221 的 LEFT 落在 Teddy 容差内。

局限：

- "主方向 = 对话对象"是假设；不成立时整段判错（220）。
- 期望方位来自示意布局，误差可能超过 ±10°；在中间方向上分不清"看某人"和"看向那一侧"。
- 参数在看过本段的逐 HOLD 数值后、运行前确定，运行后没有调；但只有一个片段、一位标注者，数字偏乐观。

## Human gaze labels · labels_001

seq_006 的 gaze 结果用人工标签，供 Stage07 使用。机器单元只做评测。

| 规则 | 说明 |
| --- | --- |
| 读法 | 只按时间读审核表，忽略 `unit_id` 列（审核人复用了一些行） |
| 结构 | MOVE 在眼睛落点结束，后接同目标的 HOLD；BLINK 单列；眨眼也可作为 MOVE/HOLD 上的标记 |
| 目标 | MICHELLE / TEDDY / DON，或表演性方向 DOWN / UP / LEFT / RIGHT / CLOSED / UNFOCUSED / ROLL（原文保留在 `form_text`，左右按注视者自己的方向） |
| 修正 | MOVE 与同目标 HOLD 之间的空档由 HOLD 提前开始补齐；相邻同目标 HOLD 合并。每处修正写入 `corrections` |
| 不可标 | 看不清眼睛的角色记为 `not_annotatable`（218、222 的 DON） |
| 时间 | 正片秒，左闭右开，约 ±1 帧 |

评测（`evaluation.json`，容差 ±0.25 s）：45 次人工转移中，机器 MOVE 找到 30 次，原始事件找到 37 次。
48 个机器 MOVE 中 23 个对上转移，22 个落在人工 HOLD 内。含头部信号的 MOVE 中位比人工早 0.37 s 开始、
晚 0.75 s 结束，因为头在眼睛落点后还在转。HOLD 目标：fused 准确率 1.0、覆盖率 0.23。
探索性观察（未进评测）：近景里虹膜在眼眶中的横向位置能分开 TEDDY 和 DON，OpenFace 视线角度分不开；
这是后续自动检测的方向。

```sh
base=reports/stage06_3/tt12300742/seq_006
uv --no-cache run --no-sync python -m oscardp.stage06_3.gaze_labels \
  --sheet "$base/pilot_006/review/units.csv" \
  --full-sequence reports/stage06_2/tt12300742/seq_006/full_sequence_001 \
  --units "$base/pilot_007" --output-dir "$base/labels_001" \
  --approval "reviewer confirmed in conversation, 2026-11-27"
```

## 早期版本（v1.0–v1.4 pilot，保留复现命令）

### v1.0 · Cross-shot Gaze Target Inference

本次 Pilot 覆盖 Bugonia `tt12300742`、`seq_006` 的 13 个 Shot。
角色表保存 Stage03/04、Stage05.3 匿名聚类和已检查原片帧的证据。聚类只在各自
批次内解释，边界残留和碎片保留独立 Track。角色和目标均为候选。

每帧按 Track、上游行号和电影全局 PTS 对齐最新 Eye Observability QC。只有 Gaze 可用
掩码改变的 Track 会在内存重算 Stable Gaze。仍使用 Stage06.2 的双眼及均值 3° 容差、
连续至少 0.25 秒条件。没有有效 Gaze 的区间用独立头向，沿用连续段切分并用 12° 头向
稳定容差。眼位、短时眼动和 Blink 作为伴随观测保存。

每个候选镜头的机位网格和旧机位点作为不同假设。以 Stage06.1 的名义取景方向建立
水平投影，另检查 ±12° 取景偏转和归一化平面站位扰动。对每个人分别检查 Gaze 32°、
头向 46° 的水平相容范围，记录相容假设数和角差。这里的比例是敏感度检查；
没有标定实际机位、世界轴向、机身俯仰或演员眼高。命名主候选需两种机位来源
都满足至少 67% 相容（有该来源时），且对另一人有 15° 中位差距。头向保持候选集合，
无可用机位的相似组保留上下文。对白、身体朝向和反打只参与先验。

Hold/Switch 只比较相邻、有命名目标的 Gaze-supported 段。跨镜头还要求两段接近
各自剪辑边界、同一角色有视觉候选支持、同一空间布局。人物不可测的间隔单独输出
`coverage_gaps`。时间戳为正片全局秒。旧实验性边界仍保持待审状态。

### 复现

需要仓库现有的源结果和 Pilot 已检查的原片证据包。可用新的输出目录再次运行。

```sh
seq=reports/stage06_2/tt12300742/seq_006
pilot=reports/stage06_3/tt12300742/seq_006/pilot_001
uv --no-cache run --no-sync python -m oscardp.stage06_3 \
  --layout reports/stage06_1/tt12300742/seq_006_v1_2/scene_layout.json \
  --full-sequence "$seq/full_sequence_001" \
  --eye-qc "$seq/eye_observability_fix_001" \
  --movie-dir /media/sdu/SiyaoDu/datasets/oscar_movie_analysis/tt12300742 \
  --visual-evidence "$pilot/visual_evidence/reviewed_frames.json" \
  --output-dir reports/stage06_3/tt12300742/seq_006/pilot_replay_001
```

### v1.1 · Relative camera orientation

v1.1 直接复放 `pilot_001` 的 230 个区间和角色映射。新约束由实际原片帧逐项记录，
分为同框投影顺序、相对深度、身体视角和重复构图。223 的床轴投影使用既有平面代理；
217、219、221 的相似构图只支持相对观察。机位候选点及网格沿用 Stage06.1，
保留通过筛选的各个分支及示意平面方位范围。Gaze 与头向的角度容差沿用 v1.0。
只要某个备选人物仍有相容假设，就保留该候选。对比表另固定这条规则，
单独比较是否应用新机位过滤。

AWAY 和 OTHER 需区间内独立视觉方向证据。原片中可见的物件和可疑区域有单独的
复核记录。审核帧按原片 PTS 和 Track 有效性从区间内选取，标注首、中、尾抽样角色。
所有候选均待人工复核。CSV 中 `human_target` 留空，允许填写
`MICHELLE / TEDDY / DON / AWAY / OTHER / UNKNOWN / UNCLEAR`。

```sh
base=reports/stage06_3/tt12300742/seq_006
uv --no-cache run --no-sync python -m oscardp.stage06_3.orientation_pilot \
  --baseline "$base/pilot_001" \
  --layout reports/stage06_1/tt12300742/seq_006_v1_2/scene_layout.json \
  --eye-qc reports/stage06_2/tt12300742/seq_006/eye_observability_fix_001 \
  --orientation-evidence "$base/pilot_002/review_contact_sheets/orientation/observations.json" \
  --output-dir "$base/pilot_002_replay"
```

### v1.2 · Event-driven Look States

每条已测 Track 独立分析。以 Stage06.2 稳定方向建立初态，逐项核对 Eye Shift、
Weak Eye Motion、Adjustment 和头眼事件的稳定前后态。复用 Stage06.2 的 3°、
0.25 s 稳定判据和 6° 持续方向差，以及已有头向、连续段和间隔规则。短暂离开后
返回、校验失败、Blink、缺少稳定前后态都留在事件记录中。只有受支持的持续变化
才开新方向状态；缺测段标为 Unknown，可用数据恢复时重新建立状态。向量只在
同一镜头的相机坐标内比较，独立保留头向和实际相机 Gaze。

按 Look State 抽取原片帧。运动前、后帧分别标记，并明确是否在当前状态里。
逐状态的实际画面观察记录在 `visual_evidence/observations.json`，原片索引记录
帧号、全局 PTS、Track 框和散列。目标候选分别保存视觉支持、空间相容性和冲突。
人工表允许 MICHELLE、TEDDY、DON、AWAY、OTHER、UNKNOWN、UNCLEAR；标签留空。

```sh
seq=reports/stage06_2/tt12300742/seq_006
base=reports/stage06_3/tt12300742/seq_006
uv --no-cache run --no-sync python -m oscardp.stage06_3.look_pilot \
  --full-sequence "$seq/full_sequence_001" --eye-qc "$seq/eye_observability_fix_001" \
  --baseline-v1 "$base/pilot_001" --baseline-v2 "$base/pilot_002" \
  --layout reports/stage06_1/tt12300742/seq_006_v1_2/scene_layout.json \
  --observations "$base/pilot_003/visual_evidence/observations.json" \
  --output-dir "$base/pilot_003_replay"
```

若需重新逐帧检查，运行同一入口时省略 `--observations`，输出到临时目录以抽取
PTS 样本，填写逐状态观察后再发布。正式审核入口为
`review/<shot_id>/<track_id 的短编号>/review.md`。

### v1.3 · Gaze Target Hypothesis Evaluation

Bugonia `tt12300742` 的 `seq_006/pilot_004` 直接读取 `pilot_003/look_states.json` 的
44 个状态和 PTS 样本。Look State 的划分、方向、QC 和 Eye Motion 均沿用冻结值。
原片抽样包及每张 JPEG 的散列随运行核对。

- **Visual-only** 读取新的交互视觉观察，记录注视者、候选、可见线索、局限和帧引用。
  检查输入包含原片、Track 范围内的脸和眼区裁切及上下镜头。检查时使用画面中的人物关系，
  未提供数值布局、几何匹配或旧排序。212 的预期目标在实验请求中已知。
- **Geometry-only** 复用 Stage06.1 布局、相对机位约束、Stage06.2 冻结方向及 Track 身份候选。
  沿用 32° Gaze、46° 头向的空间检查。优先假设至少有一个分支达到 67% 相容，且在
  每个已建模分支中的相容样本数不低于对手、角差中位数领先至少 15°。
  这些数值描述示意平面扰动下的相容性。机位、镜头俯仰和演员眼高尚未标定。
- **Fusion** 在持有方向的画面与稳定测量给出同一优先目标时，提高其支持等级。
  如果仅有头向且视觉保留多人并列，融合继续保留该并列。来源分歧时保留双方候选，
  报告首选冲突及候选空间相容性。若稳定 Gaze 的空间证据与纯上下文假设冲突，
  可以优先排序空间假设。缺少测量时，仍可给出画面方向或纯上下文假设。

`preferred_target` 可以为 `null`。候选和排名由 `MICHELLE / TEDDY / DON / AWAY / OTHER`
组成，`target_ranking` 用内层数组表示并列。确定程度还体现在 `evidence_level` 和
`decision_status`。没有足够证据确认时，`selected_target` 为 `UNKNOWN`。视觉确认需至少两张
状态内帧显示独立落点且无竞争候选。几何确认沿用 v1.2 的 Gaze、唯一相容候选和
所有分支的检验，并要求稳定方向及支持的身份映射。融合确认还要求两种方法各自
达到确认条件且命中同一目标。无独立端点依据的 AWAY / OTHER 不进入融合确认。

已保存的交互视觉记录为 `pilot_004/visual_observations.json`。用同一记录生成新的回放目录。

```sh
base=reports/stage06_3/tt12300742/seq_006
uv --no-cache run --no-sync python -m oscardp.stage06_3.hypothesis_pilot run \
  --baseline "$base/pilot_003" \
  --layout reports/stage06_1/tt12300742/seq_006_v1_2/scene_layout.json \
  --orientation "$base/pilot_002/camera_orientation_constraints.json" \
  --observations "$base/pilot_004/visual_observations.json" \
  --output-dir "$base/pilot_004_replay"
```

三份 `*_predictions.json` 各保留全部 44 个状态。 `comparison.md` 给出目标覆盖、
一致与冲突、候选排序变动和全部状态的排序。 `review.md` 链接按 Shot、Track、Look State
组织的 18 个审核样本。可先从 `review/blind.md` 查看原片并填写
`review/blind_labels.csv`，或使用含预测列的 `human_review.csv`。
人工目标可填 `MICHELLE / TEDDY / DON / AWAY / OTHER / UNCLEAR`，确定程度和备注为
审核记录字段。填写后可执行评测。

```sh
base=reports/stage06_3/tt12300742/seq_006/pilot_004
uv --no-cache run --no-sync python -m oscardp.stage06_3.hypothesis_pilot evaluate \
  --pilot "$base" --labels "$base/review/blind_labels.csv"
```

评测单独计数空标签和 `UNCLEAR`，两者均不参与指标。Top-1 Accuracy 的分母是
有效人工标签中有 Preferred 的状态，Prediction Coverage 的分母是全部有效人工标签。
Candidate Recall 检查完整候选集合。准确率–覆盖率按所有 Preferred、排除纯上下文的
Preferred、`supported_hypothesis` 和 Selected 分别统计。没有有效人工标签时只输出标签状态。

### v1.4 · Gaze timeline

v1.3 的审核只看 Look State，短暂转头、瞥视、回避和测不到人脸的段落都没有进入审核表。
v1.4 只请人标注视行为：每个镜头、每个角色一条时间线，一行表示"从 `start_s` 起看向哪里"，
持续到下一行开始。`gaze` 取 MICHELLE / TEDDY / DON / OTHER（看向的人或物），
DOWN / UP / SIDE / AVERT / CLOSED（无明确目标的表演性注视），BLINK（视线延续）或 UNCLEAR。
`start_s` 是眼睛落到新目标的第一帧。头部运动、转移时长和普通眨眼不标，
它们由测量和人工切换时刻计算。连续相同的 `gaze` 自动合并。

机器只提供候选切分点，每个单元预填一行：

- **MOVE**：同一 Track 的头眼运动事件，间隔短于 0.25 s（最短 Look State）的合并为一段。
  排除眨眼、回到原方向的微调（`adjustment_or_same_direction`）和超过 2 s 的单个事件；
  后者多为漂移或小脸头姿噪声，只在所在状态上注明 `long motion`。
- MOVE 把 pilot_003 的状态切成 `look_NNN_p1`、`_p2`…，短于 0.25 s 的边角并入相邻 MOVE。
  状态分为 **HOLD**、**BLINK**（`blink_gap`）和 **UNMEASURED**。整个状态的目标候选只计在含稳定方向锚点的那一段。
- **GAP**：某角色在镜头里没有可测人脸、且长于 0.25 s 的段，列出其中未测量的 Track 碎片。

评测按时间比对：各方法的首选目标与人工时间线重合的秒数（准确率、覆盖率、候选召回），
以及人工切换时刻在 ±0.25 s 内是否有机器切分点或 MOVE 起点。
每个镜头、每个角色输出一个带正片时间、机器单元和注视者框的片段。

```sh
base=reports/stage06_3/tt12300742/seq_006
uv --no-cache run --no-sync python -m oscardp.stage06_3.behavior_pilot run \
  --look-pilot "$base/pilot_003" --hypothesis-pilot "$base/pilot_004" \
  --full-sequence reports/stage06_2/tt12300742/seq_006/full_sequence_001 \
  --unit-labels "$base/pilot_006/review/units.csv" --output-dir "$base/pilot_007"
uv --no-cache run --no-sync python -m oscardp.stage06_3.behavior_pilot evaluate --pilot "$base/pilot_007"
```

不给 `--unit-labels` 时转写 v1.3 盲审标签。审核说明见 `pilot_007/review/README.md`。
审核人最终没有填 `pilot_007` 的时间线，而是在 `pilot_006/review/units.csv` 上直接按 MOVE/HOLD 重标，见下节。


## 更新记录

- v3（2026-12-02）：3D 场景 + UniGaze 视线光线，seq_006 与 seq_012。第一版场景（`raycast_001`–`003`，`score_002`）也用
  VGGT 注册特写，背景虚的特写机位绕主体镜像后仍能通过头位检验，正反打判反；改为特写放在反打连线上（`raycast_004`–`006`）。
  另加 `review_labels`（审核表文字 → 标签）和 `score`（多方法按时间计分 + 时间线图）。
- v3 样本外（2026-12-02）：seq_014 全默认运行，逐类严格 0.677、两类 0.758；错误来自特写机位的水平方向。新增
  `coarse_review`（盲标，粗标或 `notes` 里逐段细标）和 `score --coarse`；scene3d 只在 Stage03 同时有桌子和餐具时才找桌面。
  计分后 scene3d v3 加背后检验（`raycast_002`，0.679 / 0.764），seq_006、seq_012 几何不变。
- v3 侧脸（2026-12-02）：gaze3d `--roll auto`，侧脸时 UniGaze 的裁剪保持直立（`gaze3d_004`，`raycast_008`，`score_004`）。
- v2：主方向锚定 + 布局方位，只在 seq_006 定参。
- v1.0–v1.4：pilot，见上节。
