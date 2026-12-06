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

续训会重新创建优化器和更新计数。旧模型按兼容字段迁移，新感知需要继续训练学习；网页和评估按权重元数据选择输入格式。修改代码或游戏规则后重启服务，更新权重后刷新页面。

## 策略与感知

默认上层 **1 Hz**，底层采样物理循环 **60 Hz**。三机共享网络，分别输出归一化全局目标 `(x, y)`，全队共 **6 维动作**。

每架输入 **99 维**：

| 信息 | 维度 |
|---|---:|
| 三机在线状态、位置、速度和升级进度 | 18 |
| 本机身份 | 3 |
| 场地尺寸 | 2 |
| 三机避险状态和闪现冷却 | 6 |
| 全场 8×8 虫群密度网格 | 64 |
| 三机来弹威胁摘要 | 6 |

网格覆盖整个场地，逐行排列。每格为该区域存活虫数除以开局总虫数，包含蓝色虫子。底层仍读取完整虫子与子弹信息，执行逐帧控制。

## 配置与奖励

- [formation_config.json](formation_config.json)：训练规模、控制频率、奖励权重。默认每轮 50 局，每局 120 游戏秒，最多 8 个采样进程。
- [game_rules.json](game_rules.json)：无人机弹速随升级增长的比例，以及所有虫子的速度倍率。

奖励叠加基础击杀、击杀率加分、编队连击，并扣除击杀率不足、阵亡和多机离线的代价。三机共享击杀相关奖励，各机分别承担本机及队友阵亡惩罚。

默认统计最近 **5 秒**的团队击杀率 `R`，目标 **1 只/秒**，步长为 `Δt`：

```text
击杀率加分 = R × Δt
不足扣分   = max(0, 1 − R) × Δt
```

开局前 5 秒免除不足扣分；阵亡和重生不重置窗口。上述权重可在配置中调整。日志中的 `kills/10s`、`deaths/10s`、`kill_rate_bonus/10s` 和 `kill_rate_penalty/10s` 均按游戏时间折算。

## 验证

```bash
python -B tests/test_kill_rate_reward.py
for test in tests/*.cjs; do node "$test"; done
```

游戏使用空间索引、距离平方筛选、帧数据复用和动画纹理缓存；网页将角色、子弹和编队特效合成到一张画布。测试覆盖高速碰撞、移动目标、浮点近似并列、奖励时间缩放及绘制生命周期。
