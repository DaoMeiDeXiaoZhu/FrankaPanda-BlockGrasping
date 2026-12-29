# SO101-BlockGrasping

SO-101 机械臂物块抓取 · Isaac Lab 仿真、RSL-RL PPO 训练与策略回放。

在 Isaac Lab 中训练 SO-101 夹取物块。任务 ID 为 `FirstRL-v0`，使用 RSL-RL 的 PPO 实现。下方展示仿真训练和单环境回放。

[任务配置](first_rl/source/first_rl/first_rl/tasks/manager_based/first_rl/) · [训练入口](first_rl/scripts/rsl_rl/train.py) · [回放入口](first_rl/scripts/rsl_rl/play.py) · [实验笔记](https://www.yuque.com/shidaomeidexiaozhu/zhag2h/xy035seh8rgyho7s)

## 训练与回放

在已配置 Isaac Lab、RSL-RL 并安装本项目任务包的环境中，从仓库根目录执行。训练示例使用 3000 个并行环境，回放需要先有可加载的检查点。

```bash
cd first_rl
python scripts/rsl_rl/train.py --task FirstRL-v0 --num_envs 3000 --max_iterations 5000 --headless
python scripts/rsl_rl/play.py --task FirstRL-v0 --num_envs 1
```

## 项目结构

<img width="3419" height="1374" alt="yuque_diagram (3)" src="https://github.com/user-attachments/assets/311a1e1e-5400-42ab-86d2-d974634d3789" />

## 文件说明

1. task/__init__.py：将我们所写的强化学习配置文件first_rl_env_cfg.py与强化学习算法rsl_rl_ppo_cfg.py绑定在一起形成任务。
2. first_rl_env_cfg.py：这里面会定义仿真步长与回合持续时间，并且将马尔可夫决策mdp过程中写的配置文件进行统一注册。
3. agents/rsl_rl_ppo_cfg.py：这里存放的是rsl_rl框架下自带的 ppo 算法，可以修改里面的参数来调整算法收敛速度与稳定性等。
4. mdp/observations_cfg.py：观测空间，定义了机械臂能够观测到的数据。
5. mdp/actions_cfg.py：动作空间，定义了机械臂各个可活动关节的运动幅度。
6. mdp/rewards_cfg.py：奖励函数，定义了机械臂在当前观测空间执行动作后进入到下一观测空间后获得的奖励大小。
7. mdp/terminations_cfg.py：终止逻辑，包含时间步终止和任务失败与成功的终止。
8. mdp/events_cfg.py：当mdp/terminations_cfg.py返回值为 True 时表示环境要重置，此时需要执行该文件中定义的逻辑进行环境重置。


## 奖励曲线

<img width="1732" height="412" alt="image" src="https://github.com/user-attachments/assets/5a70486d-ce2f-4a75-aed9-876cc1429b59" />

<img width="1739" height="457" alt="image" src="https://github.com/user-attachments/assets/95dba321-185c-486d-9a3f-8b532237e27f" />

## 训练展示


https://github.com/user-attachments/assets/44541b60-4a20-45e8-8dd7-a3102af9da5c

## 效果展示


https://github.com/user-attachments/assets/254551b2-1e3e-4481-b3e2-d8292123df03
