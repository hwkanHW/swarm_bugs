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
python swarm_ppo.py --device cuda --eval --eval-rounds 2
```

## 训练编组策略

```bash
python swarm_ppo.py --device cuda --no-preview
```

网页按 PPO 的动作概率采样，每秒为每架在线 hunter 独立选择随队、回到各自出生点、向场地中心移动或支援指定队友，同时为全队选择一次「集中」或「分头」。训练时每局连续模拟 120 个游戏秒。每局只在开场初始化，升级、阵亡、冷却和重生状态跨秒保留。PPO 每次更新使用这批对局从开场到结束的全部决策和奖励。每消灭一只虫子奖励 1 分。编组策略按团队死亡数扣分，单机策略分别承担本机和队友的死亡代价。评估分别报告真实击杀数和死亡数。每轮采集多个独立游戏，PPO 更新在指定设备上进行。采样需要 Node.js，直接执行相邻项目 `umi_physical_validation/scripts/tools/workbench_bug.js` 的游戏循环，按 60 Hz 推进。浏览器中的文字落脚和鼠标交互属于显示层，无头采样不包含这些输入。

在 [formation_config.json](formation_config.json) 统一设置训练、微调和评估参数。`train_seconds` 控制训练局长，`eval_seconds` 单独控制评估局长。默认每个 update 采集 100 局 × 120 秒，共 12,000 个决策时间步。权重保存在 `checkpoints/hunters/latest_checkpoints.pt`，同目录的 `latest_checkpoints.json` 是供浏览器推理的同一策略。省略 `--no-preview` 会在训练时提供独立演示页面；保存后刷新页面即可加载新权重。

终端进度条每完成一个 PPO update 就刷新一次。`deaths/10s` 是本轮三机阵亡总次数除以所有对局累计的游戏秒数，再乘以 10。进度条同时显示本轮的 `kills/10s` 和 `combos/10s`，写入权重后显示 `saved`。将输出重定向到文件时，每轮单独记录一行。

### 从当前权重微调，优先减少阵亡

在项目目录运行以下命令。输入权重来自 `checkpoints/hunters/`，以下示例将本次微调设为 100 个 update，新权重在第 50 和第 100 个 update 写入 `checkpoints/survival/`。`--init-checkpoint` 载入策略和价值网络的权重，Adam 优化器和本次更新计数重新开始。

```bash
python swarm_ppo.py --device cuda --no-preview --updates 100 \
  --init-checkpoint checkpoints/hunters/latest_checkpoints.pt \
  --checkpoint checkpoints/survival/latest_checkpoints.pt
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
python swarm_ppo.py --device cuda --eval --checkpoint checkpoints/survival/latest_checkpoints.pt
```

网页使用采样策略，比较两次输出中的 `sample` 行。`deaths/10s` 是每 10 个游戏秒的平均三机阵亡数，`lost_upgrades/10s` 是每 10 个游戏秒因阵亡损失的平均升级进度总量，`multi_down_s/10s` 是每 10 个游戏秒至少两机同时离线的平均秒数。`kills/10s` 能反映减少阵亡时可能付出的得分代价。

### 策略每秒能看到什么

每个游戏秒做一次控制决策，每次都读取当前场景。单机还会收到两次决策之间每隔 250 毫秒采集的虫群分布。每局观测共 154 维，团队策略读取 28 维，每架 hunter 的共享单机策略读取团队的 28 维和自己的 42 维，共 70 维。

| 输入 | 维数 | 含义 |
|---|---:|---|
| 团队状态 | 10 | 在线比例、活虫比例、不同目标数占三机的比例、冲刺比例、团队升级进度之和除以三、近十秒击杀数的归一化值、上次分头与集中指示、场地宽与高的归一化值。 |
| 实际队形 | 12 | 按 hunter 1、2、3 的固定顺序记录在线标记和归一化屏幕坐标，再记录 1–2、1–3、2–3 的间距除以屏幕对角线。离线机坐标置零，涉及它的间距记为 −1。 |
| 各机受威胁状态 | 6 | 按机号各记录两项。第一项统计 80 像素内的活虫，0、1、至少 2 只分别编码为 0、0.5、1。第二项标记该机当前是否正被游戏中的一对虫子追赶。离线时两项都为 0。 |
| 单机状态 | 4 | 在线标记、归一化屏幕坐标和剩余冲刺冷却占比。 |
| 附近虫子 | 10 | 按从近到远排列本机与最近十只活虫的直线距离，单位为 240 像素，保留超过 1 的值。不足十只时在末尾填 −1。 |
| 射击方向 | 2 | 当前枪口朝向的单位向量，向右为正 x，向下为正 y，后射时指向机尾，离线时为 (0, 0)。开火仍由游戏自动执行。 |
| 最近虫子的屏幕方位 | 10 | 与距离逐项对应，按相对本机的主要屏幕方向编码。右、下、左、上分别为 0.25、0.5、0.75、1，不足十只填 −1。 |
| 周围虫群的分布变化 | 16 | 半径 500 像素内所有活虫按右、下、左、上四区计数，每区计数除以 10。按时间顺序给出上次决策后约 0.25、0.50、0.75 秒，以及本次决策时的四张快照。空区域为 0，开局缺失、离线或漏采的快照为 −1。 |

单机可选择支援任一在线队友。选中后，本机会在这一秒内跟随队友的实时位置，接近到 40 像素内即停止靠近。紧急闪避优先，目标离线后恢复随队。网页在选中支援时显示目标机号。奖励沿用队友死亡与多机同时离线的扣分，支援动作本身得 0 分。评估中的 `support decisions` 表示选择支援的次数占有在线队友可选的单机决策次数，支援收益可结合相同种子下的死亡数和多机离线时长判断。

蓝色变形虫的来弹进入 160 像素的前向预警范围、弹道接近 hunter 时，游戏会尝试触发侧移。该动作与躲避虫群共用 650 毫秒冷却。训练采样和网页演示共用这条规则，已有权重可直接使用。

已有的 44 维单机输入权重可直接评估或通过 `--init-checkpoint` 继续训练。加载时新增输入列权重初始化为零，续训后模型可学习使用这些特征。运行训练命令会从头学习新观测和支援动作；需要保留旧权重时可用 `--checkpoint checkpoints/support/latest_checkpoints.pt` 指定另一个保存位置。

## 配置与团队奖励

| 配置项 | 当前值 | 含义 |
|---|---:|---|
| `updates` | 2000 | PPO 更新轮数。 |
| `bug_count` | 36 | 每个场地的虫子总数（含 1 只蓝色变形虫），正整数。训练、评估和网页共用，可用 `--bug-count` 临时覆盖。 |
| `train_seconds` | 120 | 每局持续采样并用于 PPO 更新的游戏秒数。可用 `--train-seconds` 临时覆盖。 |
| `envs` | 100 | 每轮运行的长局数量，相邻两局共享初始种子，分别采样动作。 |
| `workers` | 8 | CPU 采样进程数上限。训练和评估时按对局分配，每个进程内顺序推进；设为 1 可串行对照，命令行可用 `--workers` 覆盖。 |
| `epochs` | 4 | 每轮对已采集的数据重复优化几遍。 |
| `learning_rate` | 0.001 | Adam 优化器的学习率。 |
| `clip_ratio` | 0.2 | PPO 裁剪目标使用的新旧动作概率比区间为 0.8 至 1.2。 |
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

奖励按每个游戏秒新增的事件计算。记 K 为团队击杀数、C 为其中符合编队连击条件的次数，T 为这一秒内至少两架同时离线的秒数（0 至 1）。每次阵亡的权重为 1 + death_level_weight × 阵亡前升级进度。D 为本秒全队阵亡权重之和，d 为本机阵亡权重之和。

```text
团队奖励 = K + formation_combo_bonus × C − death_penalty × D − multi_down_penalty_per_s × T
单机奖励 = K + formation_combo_bonus × C − death_penalty × (d + teammate_death_weight × (D − d)) − multi_down_penalty_per_s × T
```

例如本秒有 3 次普通击杀、0 次连击、1 架升级进度为零的 hunter 阵亡且没有多机同时离线，默认配置下团队与阵亡单机各得 −12 分，两架存活队友各得 −1.5 分。

**编队连击**按屏幕上的 4 × 4 个等大格子计分。自动开火时，三机须全部在线且分别处于三个不同的格子。子弹消灭虫子时，虫子所在格与发射格的行号或列号须相差至少 2，并且飞行期间全队无人阵亡。符合条件的一次击杀计 1 次连击，默认共得 2 分。网页显示本局累计连击，终端的 `combos/10s` 显示每局平均连击数。对比权重时，可同时查看 `kills/10s` 和 `deaths/10s`。

可以从已有的 28 维团队策略开始训练，把新权重保存到单独目录。优化器和更新轮数从头开始。以下命令分别用于训练、评估和网页演示。

```bash
python swarm_ppo.py --device cuda --no-preview --init-checkpoint checkpoints/hunters/latest_checkpoints.pt --checkpoint checkpoints/formation_combo/latest_checkpoints.pt
python swarm_ppo.py --device cuda --eval --checkpoint checkpoints/formation_combo/latest_checkpoints.pt
python swarm_ppo.py --simulate --checkpoint checkpoints/formation_combo/latest_checkpoints.pt
```

hunter 的移动速度和发射频率在单次生命累计击杀 20 只后继续增长，后续采用对数增长，死亡重生会重置等级。

对照实验可分别用相同配置和种子从头训练，把三组权重写入不同目录：

```bash
for alpha in 0 0.1 0.25; do
  python swarm_ppo.py --device cuda --no-preview --teammate-death-weight "$alpha" \
    --checkpoint "checkpoints/compare/$alpha/latest_checkpoints.pt"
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
