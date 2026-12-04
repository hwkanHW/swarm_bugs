# Swarm PPO 三机集群

## 安装独立环境

Python 直接依赖只有 PyTorch，版本写在 [requirements.txt](requirements.txt)。Node.js 22 用于运行游戏采样进程，JavaScript 仅使用 Node.js 内置模块。项目与 `umi_physical_validation` 需放在同一父目录，游戏脚本和网页样式从后者的 `scripts/tools/` 读取。

在本机 RTX 5060 上使用 Python 3.12 和 CUDA 12.8 版 PyTorch：

```bash
cd ~/code/swarm_ppo
conda create -n swarm-ppo -c conda-forge python=3.12 pip nodejs=22 -y
conda activate swarm-ppo
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128
```

仅使用 CPU 时，将安装命令末尾的 `/cu128` 换成 `/cpu`，并在训练命令中使用 `--device cpu`。[PyTorch 官方安装版本表](https://pytorch.org/get-started/previous-versions/#v2110)

验证 GPU 和采样进程可用：

```bash
node --version
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
python swarm_ppo.py --device cuda --eval --checkpoint checkpoints/hunters/init_checkpoints.pt --eval-rounds 2
```

## 训练三机编队目标位置

```bash
python swarm_ppo.py --device cuda --no-preview
```

默认采用分层控制。上层 PPO 以 1 Hz 运行，每个游戏秒一次输出三组 `(目标 x, 目标 y)`，按 1、2、3 号机排列。`x` 和 `y` 是相对整个场地的绝对坐标，范围为 0 到 1，左上角为 `(0, 0)`，右下角为 `(1, 1)`。三机共享单机网络，每架输入包含三机的全局位置和机身朝向，以及本机周围的环境信息。底层负责瞄准转向、前后射切换、闪现和避险。

底层每个物理帧执行一次，采样环境为 60 Hz。底层复用旧版 `evade`，及时处理近身虫群和危险来弹，紧急侧移的冷却为 650 毫秒，近距离威胁可触发以三倍速度前往最多 135 像素外退避点的冲刺。避险优先于上层编队目标，新的高层目标会保留正在执行的避险动作。避险结束后，底层继续朝最新目标移动。

来弹避让使用未来 0.6 秒的相对运动预测，同时检查所有在途敌弹，覆盖横向穿越、交叉来弹和正在执行的退避路径。预测包含到达避让点后停止的阶段。底层比较停止、16 个方向的 52 像素避让点和原路径，考虑预计弹道间距、场地边界及近身虫群。18 像素以内的预计接近会触发避让，游戏实际命中半径沿用 8 像素。

同一次避让期间可以逐帧修正路径，沿用 650 毫秒冷却。到达安全点后可暂留，回归编队路径预计与来弹至少保持 28 像素、且附近虫群允许时提前恢复跟踪目标。暂留期间也会重新判断虫群风险。若现有冲刺路径不安全，可以改用更安全的普通速度避让，已经消耗的冲刺冷却保留。训练采样和网页共用 `projectile_evasion.js`。

平时跟踪目标的基础移动上限为每秒 250 像素，升级按游戏规则增加速度。接近目标时减速、到位停止，目标限制在距离场地边缘 10 像素的范围内。底层每帧选择最近的活跃敌人瞄准，使用其上一物理帧的位移估计运动，提前量最多 0.2 秒。前后射根据敌人与本机运动方向自动切换，切换冷却为 3 秒。机身按当前前后射模式对准预测瞄准点，子弹沿机头或机尾自动发射。

自动开火受全场在途子弹数量限制。敌我子弹总数达到 180 发时，无人机暂停生成新子弹；总容量为 184 发，额外 4 个名额预留给敌方。训练采样和网页使用相同上限。

模拟页面省去虫足吸附网页文字的装饰扫描，保留虫体和腿部动画，避免反复查询文字位置触发布局计算。子弹碰撞每帧缓存目标位移，并在精确检测前排除不可能相交的路径；避弹预测用单次遍历查找第二近的虫子，减少数组分配和排序。这些优化共用于训练和网页，物理频率、命中范围及控制规则沿用原设置。

网页中，存活无人机靠近时会出现蓝紫色流光连线，三机相互接近时显示半透明三角光幕、中心六边形和机身周围的旋转弧线。连线随距离平滑显隐，阵亡立即断开。桌面连接范围为 260 像素，小屏幕按尺寸缩小。特效由 `web/formation_effects.js` 在现有游戏循环中绘制到单层 Canvas，仅用于网页展示。

底层在预计 0.18 秒内会进入危险弹道，或 40 像素内有至少两只活虫时评估紧急闪现。它比较 16 个方向的 80 像素落点，选择预测弹道和虫群间距更安全的落点。闪现与紧急冲刺共用 10 秒冷却，落点受场地边界限制，瞬移过程沿用游戏闪现的碰撞语义。离线清空本机目标，重生后下一次上层决策接收新目标，底层可立即执行紧急避险。

每架网络输出二维高斯动作，经 `tanh` 转换成相对当前位置的偏移，每个轴最多为场地宽或高的 25%，再加上当前位置并限制到场地范围，得到全局目标位置。全队策略动作和执行目标均为 6 维。

评估中的 `greedy` 使用高斯均值，`sample` 与网页一样采样连续动作。PPO 使用二维动作的概率计算新旧概率比，每架分别学习自己的奖励和价值。训练时每局连续模拟 120 个游戏秒，升级、阵亡、冷却和重生状态跨秒保留。奖励包含击杀、近期团队击杀率、编队连击、本机及队友阵亡和多机离线项。采样需要 Node.js，使用相邻项目 `umi_physical_validation/scripts/tools/workbench_bug.js` 的游戏循环。

在 [formation_config.json](formation_config.json) 统一设置训练、微调和评估参数。`train_seconds` 控制训练局长，`eval_seconds` 单独控制评估局长。每个 update 采集的决策时间步数为 `envs × train_seconds × control_hz`，当前配置为 20 局 × 120 秒 × 1 Hz，共 2,400 个时间步。新策略权重保存在 `checkpoints/hunters/latest_checkpoints.pt`，同目录的 JSON 供浏览器推理。省略 `--no-preview` 会在训练时提供演示页面，保存后刷新页面即可加载新权重。

训练可通过 `--control-hz 5` 覆盖上层频率，通过 `--no-reactive-control` 关闭底层自动避险以做对照。控制频率必须是 60 的正整数约数，使每个策略步包含整数个 60 Hz 物理帧。频率和底层模式写入 PT 与 JSON，评估和网页读取权重中的设置。缺少字段的旧权重按其旧模式运行，迁移续训使用本次训练配置。每局游戏时长、阵亡重生计时和能力冷却都按游戏秒执行。奖励按每个控制步的新增事件和实际离线秒数累计，GAE 回溯衰减换算为每步 `0.85 ** (1 / control_hz)`。

终端进度条每完成一个 PPO update 就刷新一次。`deaths/10s` 是本轮三机阵亡总次数除以所有对局累计的游戏秒数，再乘以 10。进度条同时显示 `kills/10s`、`combos/10s`、平均单机原始总奖励 `reward/10s`，以及其中的击杀率奖励 `kill_rate_bonus/10s`。奖励显示值按每 10 个游戏秒折算，计算优势时原始奖励除以 10。写入权重后显示 `saved`，重定向到文件时每轮单独记录一行。

### 从已有权重初始化

以下示例从旧编组权重迁移含义一致的输入列和价值网络，重新初始化目标位置输出层和采样方差。旧版 28 维团队输入会补入朝向列。新版采用模型格式版本 5，版本号、输入配置和字段选择索引写入 PT 和 JSON，训练、评估和网页据此选择正确的输入和动作格式。相同配置的权重可完整载入，切换输入配置时按字段含义迁移编码器列，新增列填零。从版本 2、3 或 4 迁移时保留已有的前两行位置输出权重和对应采样方差，保留编码器及价值网络。Adam 优化器和更新计数从头开始。

```bash
python swarm_ppo.py --device cuda --no-preview --updates 100 \
  --init-checkpoint checkpoints/hunters/init_checkpoints.pt \
  --checkpoint checkpoints/hunters/survival_latest.pt
```

统一配置的基础阵亡扣分为 15，队友阵亡分摊比例为 0.3。至少两架同时离线时，每秒额外扣 2 分。如需较小的微调步幅，可在同一配置中调整 `learning_rate`。

**等级越高，阵亡扣分越多。** 每次阵亡扣分为 `death_penalty × (1 + death_level_weight × 阵亡前升级进度)`。升级进度沿用游戏规则。设本机本条命累计击杀 k 只虫子，k ≤ 20 时进度为 k/20，超过 20 后为 1 + ln(k/20)。重生从零重新累计。下表使用统一配置，单独列出一次阵亡带来的扣分。

| 本条命累计击杀 | 团队和阵亡单机各扣 | 其余单机每架扣 |
|---:|---:|---:|
| 0 | 15 | 4.5 |
| 10 | 22.5 | 6.75 |
| 20 | 30 | 9 |
| 40 | 约 40.40 | 约 12.12 |

可用同一组 64 局比较原权重和微调权重。

```bash
python swarm_ppo.py --device cuda --eval --checkpoint checkpoints/hunters/latest_checkpoints.pt
python swarm_ppo.py --device cuda --eval --checkpoint checkpoints/hunters/survival_latest.pt
```

网页使用采样策略，比较两次输出中的 `sample` 行。`deaths/10s` 是每 10 个游戏秒的平均三机阵亡数，`lost_upgrades/10s` 是每 10 个游戏秒因阵亡损失的平均升级进度总量，`multi_down_s/10s` 是每 10 个游戏秒至少两机同时离线的平均秒数。`kills/10s` 能反映减少阵亡时可能付出的得分代价。

### 策略每次决策能看到什么

默认每个游戏秒做一次上层决策，每次都读取当前场景。原始环境观测共 406 维，模型按配置选取字段。默认使用 `reduced`，先删去旧编组指示、目标数量、冲刺比例、旧冲刺冷却字段，以及三组可由坐标计算的机间距，再补入本机二维坐标，得到 149 维。加上当前前后射模式、射击切换冷却和闪现冷却反馈后，实际网络输入为 152 维，供上层感知底层能力状态。本机坐标用于明确标识团队中的自身位置。离线机的本机观测填零。

| 输入 | 维数 | 含义 |
|---|---:|---|
| 团队状态 | 6 | 在线比例、活虫比例、团队升级进度之和除以三、近十秒击杀数的归一化值、场地宽与高的归一化值。 |
| 三机全局位置 | 9 | 按 hunter 1、2、3 的固定顺序记录在线标记和归一化屏幕坐标。离线机坐标置零。 |
| 各机受威胁状态 | 6 | 按机号各记录两项。第一项统计 80 像素内的活虫，0、1、至少 2 只分别编码为 0、0.5、1。第二项标记该机当前是否正被游戏中的一对虫子追赶。离线时两项都为 0。 |
| 三机机身朝向 | 6 | 在原有 28 维团队字段之后，按 1、2、3 号机依次记录 `(cos θ, sin θ)`。角度从屏幕向右方向开始，向下旋转为正，离线机填 `(0, 0)`。用单位向量编码使跨越整圈时输入连续。每架均可读取三架的机身朝向。 |
| 单机在线状态 | 1 | 本机是否在线。 |
| 本机全局位置 | 2 | 本机归一化坐标，明确网络当前控制的是三机中的哪一架。 |
| 能力状态 | 3 | 当前后射标记、剩余射击切换冷却除以 3 秒、剩余闪现冷却除以 10 秒。 |
| 周围虫群的分布变化 | 16 | 半径 500 像素内所有活虫按右、下、左、上四区计数，每区计数除以 10。高频控制保留随策略决策更新的三张历史快照和当前分布，5 Hz 时历史间隔约为 0.2 秒。旧版 1 Hz 模式沿用一秒内的四张分布快照。空区域为 0，开局缺失或漏采的快照为 −1。 |
| 本机运动 | 3 | 上个物理帧的实际速度 x、速度 y 和转向速度，分别除以 250 像素/秒和 2π 弧度/秒。转向速度按最短角差计算，重生时清零。 |
| 附近虫子 | 30 | 最近十只活虫，每只用 `(存在标记, 相对 x, 相对 y)` 表示，相对坐标除以 240 像素，精确表达斜向位置。按距离排序，不足十只填零。 |
| 敌方来弹 | 70 | 十发敌弹，每发记录 `(存在标记, 相对 x, 相对 y, 速度 x, 速度 y, 最近接近时间, 最近接近距离)`。位置和距离除以 240 像素，速度除以 460 像素/秒。使用子弹与本机的相对速度，预测未来 3 秒内的最近接近情况，时间除以 3。预测会进入游戏 8 像素命中范围的子弹优先，按到达时间排序，其余按预计最近距离排序。缺少的槽位填零。预测假设双方保持当前速度。 |

显式加载旧编组权重时，游戏按旧版的集中、分头、随队、回位、向中和支援指令执行，评估附带编组和支援次数。新目标策略的网页显示三架各自的目标坐标百分比，以及底层的当前前后射模式和闪现冷却。

分层目标控制由 `pose_controller.js` 执行，高层给出编队位置，底层决定射击方向、前后射模式、闪现及避险动作。底层动作引起的实际位置、朝向、速度和能力冷却会反馈到下一次策略观测。

旧版模型可通过显式指定 `--checkpoint` 按各自的动作格式评估，网页也支持旧版格式。使用 `--init-checkpoint` 训练新版时，按字段含义迁移可兼容的编码器、位置输出权重及价值网络，新增输入列初始化为零。旧编组或三维动作模型通过原有迁移逻辑初始化位置头。旧版距离和方向分区权重会被跳过。

### 精简输入与同种子对照

默认使用 152 维的 `reduced`。其余配置通过 `--observation-profile` 或配置文件的 `observation_profile` 选择，评估和网页自动读取权重内保存的配置。

| 配置 | 单机输入 | 虫子数量 | 来弹数量 | 历史快照 |
|---|---:|---:|---:|---:|
| `full` | 160 | 10 | 10 | 4 |
| `reduced` | 152 | 10 | 10 | 4 |
| `bugs6` | 140 | 6 | 10 | 4 |
| `shots5` | 117 | 10 | 5 | 4 |
| `history2` | 144 | 10 | 10 | 2 |
| `compact` | 97 | 6 | 5 | 2 |

所有配置均补入本机二维坐标和三项能力状态。`full` 是原有 155 维加这五项信息的对照组。减少历史长度时保留最新快照，减少虫子或来弹数量时保留排序靠前的完整槽位。`compact` 同时采用三项数量精简。数量精简的效果需要通过训练对照验证。

以下示例使用同一份输入权重和种子训练六组策略，保存到 hunters 目录中的不同文件。训练器会在采样开始前重置同一种子，使不同配置的采样随机性从相同状态开始。评估也使用相同场景种子。用其他种子重复实验后，再决定长期采用的配置。

```bash
for profile in full reduced bugs6 shots5 history2 compact; do
  python swarm_ppo.py --device cuda --no-preview --seed 7 --updates 100 \
    --init-checkpoint checkpoints/hunters/latest_checkpoints.pt \
    --observation-profile "$profile" \
    --checkpoint "checkpoints/hunters/compare_$profile.pt" \
    --eval-mode sample --eval-rounds 64 --eval-seconds 120
done
```

训练采样和网页预览通过本仓库的 `game_source.cjs` 使用相同的朝向观测扩展，读取角色的 `bearing`。后射时机身朝向仍按角色机身记录。

## 配置与团队奖励

| 配置项 | 当前值 | 含义 |
|---|---:|---|
| `updates` | 2000 | PPO 更新轮数。 |
| `bug_count` | 36 | 每个场地的虫子总数（含 1 只蓝色变形虫），正整数。训练、评估和网页共用，可用 `--bug-count` 临时覆盖。 |
| `train_seconds` | 120 | 每局持续采样并用于 PPO 更新的游戏秒数。可用 `--train-seconds` 临时覆盖。 |
| `envs` | 20 | 每轮运行的长局数量，相邻两局共享初始种子，分别采样动作。 |
| `workers` | 8 | CPU 采样进程数上限。训练和评估时按对局分配，每个进程内顺序推进；设为 1 可串行对照，命令行可用 `--workers` 覆盖。 |
| `observation_profile` | `reduced` | 默认 152 维输入，其他配置见上表。评估和网页使用权重内的配置。 |
| `control_hz` | 1 | 每游戏秒的上层策略决策次数，可用 `--control-hz` 在训练时覆盖，评估和网页从权重读取。 |
| `reactive_control` | `true` | 启用逐帧底层避险，训练时可用 `--no-reactive-control` 关闭。评估和网页从权重读取。 |
| `epochs` | 4 | 每轮对已采集的数据重复优化几遍。 |
| `learning_rate` | 0.001 | Adam 优化器的学习率。 |
| `clip_ratio` | 0.2 | PPO 裁剪目标使用的新旧动作概率比区间为 0.8 至 1.2。 |
| `kill_rate_window_s` | 5 | 计算近期团队击杀率的窗口游戏秒数，正整数，可用 `--kill-rate-window-s` 覆盖。 |
| `kill_rate_reward_weight` | 1.0 | 单位时间击杀率额外奖励的权重，可用 `--kill-rate-reward-weight` 覆盖，设为 0 关闭此项。 |
| `death_penalty` | 15.0 | 升级进度为零时，每架 hunter 阵亡给团队和本机各扣的基础分数。 |
| `death_level_weight` | 1.0 | 每损失 1 单位升级进度增加几个基础扣分。设为 0 或省略此项时，每次阵亡只扣基础分。 |
| `formation_combo_bonus` | 1.0 | 每次编队连击给团队及各单机策略的额外分数。设为 0 可做普通击杀奖励的对照实验。旧配置缺少此项时按 0 处理。 |
| `teammate_death_weight` | 0.3 | 队友死亡给本机策略带来的扣分比例，取值 0 至 1。旧配置缺少此项时按 0 处理。 |
| `multi_down_penalty_per_s` | 2.0 | 至少两架同时离线时，每个游戏秒给团队和各单机策略扣的分数，按帧累计时长。设为 0 关闭。 |
| `save_interval` | 50 | 权重保存间隔，单位为更新轮数。最后一轮也保存。 |
| `seed` | 7 | 控制训练随机性并派生评估种子，用于复现和对照。 |
| `eval_rounds` | 64 | 每种策略的独立评估局数。 |
| `eval_seconds` | 10 | 每局连续评估的游戏秒数，可用 `--eval-seconds` 覆盖。 |
| `eval_report_every` | 30 | 长局每隔几个游戏秒输出一次分段统计，最后一个区段按实际长度计。 |

奖励按每个控制步新增的事件计算。记 K 为团队击杀数、C 为其中符合编队连击条件的次数，T 为本步至少两架同时离线的实际游戏秒数，默认 1 Hz 时范围为 0 至 1 秒。每次阵亡的权重为 1 + death_level_weight × 阵亡前升级进度。D 为本步全队阵亡权重之和，d 为本机阵亡权重之和。

每架额外获得近期团队击杀率奖励 E。令最近 `kill_rate_window_s` 秒的团队击杀数为 Kw，控制步时长为 Δt，则 `E = kill_rate_reward_weight × (Kw / kill_rate_window_s) × Δt`。开局不足窗口长度的历史按零击杀补齐，每局独立统计，阵亡和重生期间沿用本局窗口。击杀率越高，同样游戏时长内的额外奖励越高。

默认窗口为 5 秒、权重为 1。例如窗口内共击杀 10 只，击杀率为 2 只/秒，1 Hz 时该步额外得 2 分，5 Hz 时每步额外得 0.4 分。窗口击杀率保持相同时，每游戏秒得到的奖励相同。控制频率只改变采样粒度。

```text
团队奖励 = K + formation_combo_bonus × C + E − death_penalty × D − multi_down_penalty_per_s × T
单机奖励 = K + formation_combo_bonus × C + E − death_penalty × (d + teammate_death_weight × (D − d)) − multi_down_penalty_per_s × T
```

例如本秒有 3 次普通击杀、0 次连击，最近 5 秒共击杀 5 只，1 架升级进度为零的 hunter 阵亡且没有多机同时离线。默认 1 Hz 配置下 E 为 1，团队与阵亡单机各得 −11 分，两架存活队友各得 −0.5 分。

**编队连击**按屏幕上的 4 × 4 个等大格子计分。自动开火时，三机须全部在线且分别处于三个不同的格子。子弹消灭虫子时，虫子所在格与发射格的行号或列号须相差至少 2，并且飞行期间全队无人阵亡。符合条件的一次击杀计 1 次连击，默认共得 2 分。网页显示本局累计连击，终端的 `combos/10s` 显示每局平均连击数。对比权重时，可同时查看 `kills/10s` 和 `deaths/10s`。

可以从已有的 28 维团队策略开始训练，把新权重保存为 hunters 目录内的独立文件。优化器和更新轮数从头开始。以下命令分别用于训练、评估和网页演示。

```bash
python swarm_ppo.py --device cuda --no-preview --init-checkpoint checkpoints/hunters/latest_checkpoints.pt --checkpoint checkpoints/hunters/formation_combo_latest.pt
python swarm_ppo.py --device cuda --eval --checkpoint checkpoints/hunters/formation_combo_latest.pt
python swarm_ppo.py --simulate --checkpoint checkpoints/hunters/formation_combo_latest.pt
```

hunter 的移动速度和发射频率在单次生命累计击杀 20 只后继续增长，后续采用对数增长，死亡重生会重置等级。

对照实验可分别用相同配置和种子从头训练，把三组权重写入 hunters 目录内的不同文件。

```bash
for alpha in 0 0.1 0.25; do
  python swarm_ppo.py --device cuda --no-preview --teammate-death-weight "$alpha" \
    --checkpoint "checkpoints/hunters/compare_$alpha.pt"
done
```

比较 `sample` 行的真实击杀数、hunter 死亡数和 `multi_down_s/10s`（每局至少两架同时离线的平均秒数，三架同时离线也只计一次）。仅修改系数后评估同一份权重不会改变该策略。

## 观看与对照

### 长局生命周期评估

下面的命令让当前权重按网页的采样方式进行 16 局独立评估，每局 120 个游戏秒，每 30 秒输出一次统计。每局只在开始时初始化，分段之间继承升级进度、冷却、在途子弹和重生计时。阵亡的 hunter 按游戏规则重生并继续行动。

```bash
python swarm_ppo.py --device cuda --eval --checkpoint checkpoints/hunters/latest_checkpoints.pt \
  --eval-mode sample --eval-rounds 16 --eval-seconds 120 --eval-report-every 30
```

`[0,30)s` 等行是各阶段结果，末行是全程汇总。`deaths/game`、`respawns/game` 是本段每局平均阵亡和重生次数，`end_online/game` 是本段结束时平均在线的 hunter 数（0 到 3）。`deaths/10s`、`lost_upgrades/10s` 和其他每十秒指标都按实际时长折算，可直接比较开局与后期。比较两份权重时使用相同的局数、时长和 `--seed`。省略 `--eval-mode sample` 会在相同初始种子上依次运行全部五种策略。

### 网页演示与常规评估

```bash
python swarm_ppo.py --simulate        # 观看当前训练策略
python swarm_ppo.py --device cuda --eval
```

打开终端打印的地址。计分板显示编组方式、在线无人机数、近 10 秒与近 30 秒的团队击杀及本局累计击杀。评估时，原版、固定分头、固定集中，以及已训练策略的最高概率动作（greedy）和网页采样动作（sample）使用相同的一批独立随机种子、屏幕尺寸和回合时长，分别报告平均每 10 秒击杀数。也可用 `--eval --simulate` 在终端评估完成后打开已训练策略的实时演示。
