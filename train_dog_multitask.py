import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from dog_env import DogEnv
import os
import torch
import multiprocessing

# ================= 配置区 =================
# 🔥 想练什么，就改这里！
# "sit"   -> 训练坐下 (保存为 dog_sit.zip)
# "stand" -> 训练站立 (保存为 dog_stand.zip)
# "chase" -> ❌ 别选这个！除非你想覆盖掉你完美的 dog_walker
TASK_TYPE = "sit" 

# 自动生成模型名，绝对不会覆盖你的 dog_walker
MODEL_NAME = f"dog_{TASK_TYPE}" 
LOG_DIR = f"./logs_{TASK_TYPE}/"
# ==========================================

def linear_schedule(initial_value):
    def func(progress_remaining):
        return progress_remaining * initial_value
    return func

def main():
    if not os.path.exists(LOG_DIR): os.makedirs(LOG_DIR)

    # 1. 保护机制：防止误删 dog_walker
    if TASK_TYPE == "chase":
        print("⚠️ 警告：你选择了 'chase' 任务！这会覆盖你原来的 dog_walker 模型。")
        print("如果你只是想练坐下或站立，请把 TASK_TYPE 改成 'sit' 或 'stand'。")
        confirm = input("确认要覆盖吗？(y/n): ")
        if confirm != 'y': return

    n_cores = multiprocessing.cpu_count()
    num_envs = max(1, int(n_cores * 0.75))
    print(f"🚀 正在训练新技能: 【{TASK_TYPE}】 | 环境数: {num_envs}")

    # 2. 创建环境 (传入 task 参数)
    # 这样环境就会启用"坐下"或"站立"的专用奖励函数
    env = make_vec_env(lambda: DogEnv(xml_path="dog.xml", task=TASK_TYPE), n_envs=num_envs)

    # 3. 自动断点续训 (针对新技能)
    model_path = MODEL_NAME + ".zip"
    vec_path = f"vec_normalize_{TASK_TYPE}.pkl" 
    
    model = None

    if os.path.exists(model_path) and os.path.exists(vec_path):
        print(f"✅ 检测到 {MODEL_NAME} 存档，继续训练...")
        env = VecNormalize.load(vec_path, env)
        env.training = True 
        env.norm_reward = True 
        model = PPO.load(model_path, env=env, device="auto", tensorboard_log=LOG_DIR)
    else:
        print(f"✨ 初始化新模型 {MODEL_NAME} ...")
        # 这里的 env 是新的，没有任何记忆，适合练新动作
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10., clip_reward=100.)
        
        policy_kwargs = dict(activation_fn=torch.nn.Tanh, net_arch=dict(pi=[256, 256], vf=[256, 256]))
        # 练坐下/站立这种简单动作，学习率可以用默认的 3e-4，不需要像跑步那么讲究
        model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=LOG_DIR, learning_rate=3e-4, 
                    batch_size=1024, n_steps=2048, ent_coef=0.0, policy_kwargs=policy_kwargs, device="auto")

    checkpoint_callback = CheckpointCallback(
        save_freq=500_000 // num_envs, 
        save_path=LOG_DIR, 
        name_prefix=MODEL_NAME,
        save_vecnormalize=True 
    )

    # 坐下/站立 100万步就够了
    total_steps = 1_000_000
    try:
        model.learn(total_timesteps=total_steps, callback=checkpoint_callback, reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("\n🛑 中断保存...")

    model.save(MODEL_NAME)
    env.save(vec_path) 
    print(f"✅ 技能 {TASK_TYPE} 训练完成！保存为 {MODEL_NAME}.zip")

if __name__ == "__main__":
    main()