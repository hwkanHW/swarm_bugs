# Swarm PPO

![三机流光编队与虫群](assets/cover.png)

三架无人机在虫群游戏中学习走位与协同。上层 PPO 决定目标位置，底层执行移动、自动瞄准、前后射切换、闪现和避弹。

## 安装

需要 Python 3.12、Node.js 22，以及同级目录下的 `umi_physical_validation`：

```text
code/
├── swarm_ppo/
│   ├── swarm_ppo.py       # 运行入口
│   ├── formation_ppo.py   # PPO 训练与预览服务
│   ├── game/             # 游戏逻辑、观测与采样进程
│   ├── web/              # 网页与绘制脚本
│   ├── tests/            # 回归测试
│   ├── checkpoints/      # 模型权重
│   └── assets/           # 文档图片
└── umi_physical_validation/scripts/tools/
    ├── workbench_bug.js
    └── workbench.css
```

```bash
conda create -n swarm-ppo -c conda-forge python=3.12 pip nodejs=22 -y
conda activate swarm-ppo
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128
```

CPU 环境将安装地址的 `cu128` 换成 `cpu`，训练和评估使用 `--device cpu`。

## 运行

```bash
# 从头训练
python swarm_ppo.py --device cuda --no-preview

# 从已有权重续训
python swarm_ppo.py --device cuda --no-preview \
  --init-checkpoint checkpoints/hunters/latest_checkpoints.pt

# 评估
python swarm_ppo.py --device cuda --eval --eval-mode sample

# 网页模拟
python swarm_ppo.py --simulate
```

模拟页面默认地址为 **http://127.0.0.1:8765/**，端口占用时以终端打印的地址为准。权重保存在 `checkpoints/hunters/`：`.pt` 用于训练和评估，配套 `.json` 用于网页推理。用 `--checkpoint 路径.pt` 指定其他模型。

续训会重新创建优化器和更新计数。旧共享策略可迁移为集中式网络，初始化时保留各机动作均值和采样方差，之后共同训练；网页和评估按权重元数据选择结构。修改代码或游戏规则后重启服务，更新权重后刷新页面。

## 策略与感知

默认上层 **1 Hz**，底层采样物理循环 **60 Hz**。上层使用一个集中式网络，一次读取全队信息，联合输出 `(x1, y1, x2, y2, x3, y3)`，共 **6 维动作**。位置归一化到整个场地的 `[0,1]`。

全队输入 **96 维**，不再重复三份观测或加入本机身份：

| 信息 | 维度 |
|---|---:|
| 三机在线状态、位置、速度和升级进度 | 18 |
| 场地尺寸 | 2 |
| 三机避险状态和闪现冷却 | 6 |
| 全场 8×8 虫群密度网格 | 64 |
| 三机来弹威胁摘要 | 6 |

网格覆盖整个场地，逐行排列。每格为该区域存活虫数除以开局总虫数，包含蓝色虫子。底层仍读取完整虫子与子弹信息，执行逐帧控制。

默认配置为 `central`，网络结构为 `96 → 96 → 6`，另有一个团队价值输出。旧 `formation`（每架 99 维）及其他配置保留兼容。离线无人机的坐标分量不计入联合动作概率和熵；全队离线时暂停策略梯度，价值网络继续学习。

## 配置与奖励

- [formation_config.json](formation_config.json)：训练规模、控制频率、奖励权重。默认每轮 50 局，每局 120 游戏秒，最多 8 个采样进程。
- [game_rules.json](game_rules.json)：升级弹速、虫子速度倍率，以及开火安全距离和虫群方向统计角度。

自动瞄准每帧先检查 **200 像素**安全距离：范围内有活虫时优先瞄准最近的一只；附近安全时，统计各候选目标方向 **60°**扇区内的活虫数，向数量最多的方向射击。数量相同时优先较近目标，保留预瞄、前后射切换及自动开火。可通过 `fire_safe_distance_px` 和 `fire_density_cone_degrees` 调整，重启训练或模拟服务后生效。

团队奖励叠加基础击杀、击杀率加分、编队连击，并扣除击杀率不足、全队阵亡和多机离线的代价。每次团队击杀只计一次，阵亡按各机升级进度加权求和。集中式 PPO 使用一个联合动作概率、一个团队奖励和一个团队价值训练；队友死亡权重仅用于旧版单机策略。

默认统计最近 **5 秒**的团队击杀率 `R`，目标 **1 只/秒**，步长为 `Δt`：

```text
击杀率加分 = R × Δt
不足扣分   = max(0, 1 − R) × Δt
```

开局前 5 秒免除不足扣分；阵亡和重生不重置窗口。上述权重可在配置中调整。日志中的 `kills/10s`、`deaths/10s`、`kill_rate_bonus/10s` 和 `kill_rate_penalty/10s` 均按游戏时间折算。

## 验证

```bash
python -B tests/test_kill_rate_reward.py
python -B tests/test_joint_policy.py
for test in tests/*.cjs; do node "$test"; done
```

游戏使用空间索引、距离平方筛选、帧数据复用和动画纹理缓存；网页将角色、子弹和编队特效合成到一张画布。测试覆盖高速碰撞、移动目标、浮点近似并列、奖励时间缩放及绘制生命周期。
