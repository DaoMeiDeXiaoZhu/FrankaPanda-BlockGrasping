# SO-101 物块抓取与搬运

在 Isaac Lab 中用 RSL-RL 的 PPO 算法训练 SO-101 机械臂。每回合，物块在桌面一侧随机出现。策略需要对准物块、闭合夹爪、抬起物块，再把它移到桌面另一侧的目标区域并降低高度。

[![SO-101 仿真演示，前半段展示并行环境，后半段切换到单环境](docs/demo.webp)](https://daomeidexiaozhu.github.io/SO101-BlockGrasping/)

**[▶ 播放完整视频](https://daomeidexiaozhu.github.io/SO101-BlockGrasping/)** · [下载原片](https://daomeidexiaozhu.github.io/SO101-BlockGrasping/SO101.mp4) · 1280 × 720 · 30 fps · 5.1 秒

## 策略如何完成任务

| 环节 | 实现 |
|---|---|
| 初始化 | 在环境坐标系内随机采样物块位置，X 范围为 −0.30 至 0.30 m，Y 范围为 0.20 至 0.50 m。 |
| 观测 | 策略读取关节状态、物块相对夹爪中心的位置、两指间距、物块高度和上一时刻的动作等信息。 |
| 动作 | 输出 5 个机械臂关节和 1 个夹爪关节的相对位置指令，缩放系数分别为 0.10 和 0.08。 |
| 奖励 | 分阶段鼓励靠近、夹持、抬升、朝目标移动和降低高度，同时惩罚动作变化。 |
| 回合结束 | 达成目标、搬运途中掉落、物块越界或达到 20 秒时限时重置环境。 |

**怎样算成功？** 环境先记录夹持条件成立且物块底面高出桌面 3 cm 以上的时刻。此后，当物块中心的 Y 坐标距 −0.35 m 小于 5 cm，且物块底面高出桌面不足 5 cm，就触发成功判定。当前实现没有单独检查松爪后能否稳定放置，也没有要求物块落在指定的 X 坐标上。详见[终止条件](first_rl/source/first_rl/first_rl/tasks/manager_based/first_rl/mdp/terminations_cfg.py)。

## 训练与回放

先激活已配置 Isaac Sim、Isaac Lab 和 RSL-RL 的 Python 环境。以下命令在同一个终端依次执行。机械臂 USD 使用相对路径加载，请在 `first_rl/` 目录运行脚本。

### 1. 安装任务包

```bash
git clone https://github.com/DaoMeiDeXiaoZhu/SO101-BlockGrasping.git
cd SO101-BlockGrasping/first_rl
python -m pip install -e source/first_rl
```

### 2. 并行训练

```bash
python scripts/rsl_rl/train.py --task FirstRL-v0 --num_envs 3000 --max_iterations 5000 --headless
```

示例使用 3,000 个并行环境，最多训练 5,000 次迭代。显存不足时可先调低 `--num_envs`。日志与检查点保存在 `logs/rsl_rl/cube_transport_task/` 下的各次运行目录中。

### 3. 单环境回放

```bash
python scripts/rsl_rl/play.py --task FirstRL-v0 --num_envs 1
```

仓库未附训练好的 `.pt` 权重。完成训练后，回放脚本会按配置查找检查点。要比较不同训练阶段，可在命令末尾加上 `--checkpoint` 和对应的模型文件路径。

## 修改实验

| 想调整的内容 | 代码入口 |
|---|---|
| 任务注册、环境参数与仿真资产 | [FirstRL-v0](first_rl/source/first_rl/first_rl/tasks/__init__.py) · [环境](first_rl/source/first_rl/first_rl/tasks/manager_based/first_rl/first_rl_env_cfg.py) · [SO-101 与场景](first_rl/source/first_rl/first_rl/tasks/manager_based/first_rl/assets_cfg.py) |
| 初始位置、策略输入与关节控制 | [重置](first_rl/source/first_rl/first_rl/tasks/manager_based/first_rl/mdp/events_cfg.py) · [观测](first_rl/source/first_rl/first_rl/tasks/manager_based/first_rl/mdp/observations_cfg.py) · [动作](first_rl/source/first_rl/first_rl/tasks/manager_based/first_rl/mdp/actions_cfg.py) |
| 抓取和搬运奖励、PPO 超参数 | [奖励函数](first_rl/source/first_rl/first_rl/tasks/manager_based/first_rl/mdp/rewards_cfg.py) · [PPO 配置](first_rl/source/first_rl/first_rl/tasks/manager_based/first_rl/agents/rsl_rl_ppo_cfg.py) |
| 训练与模型加载 | [train.py](first_rl/scripts/rsl_rl/train.py) · [play.py](first_rl/scripts/rsl_rl/play.py) |

## 实验记录

[实验笔记](https://www.yuque.com/shidaomeidexiaozhu/zhag2h/xy035seh8rgyho7s) · [并行训练录像](https://github.com/user-attachments/assets/44541b60-4a20-45e8-8dd7-a3102af9da5c) · [策略回放录像](https://github.com/user-attachments/assets/254551b2-1e3e-4481-b3e2-d8292123df03)

![训练奖励曲线（一）](https://github.com/user-attachments/assets/5a70486d-ce2f-4a75-aed9-876cc1429b59)

![训练奖励曲线（二）](https://github.com/user-attachments/assets/95dba321-185c-486d-9a3f-8b532237e27f)

<details>
<summary>查看项目结构图</summary>

![项目目录与任务模块](https://github.com/user-attachments/assets/311a1e1e-5400-42ab-86d2-d974634d3789)

</details>
