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
# 🔥 在这里切换你想训练的任务！
# 选项: "chase" (追球), "sit" (坐下), "stand" (站立)
TASK_TYPE = "chase" 

# 模型保存名字会自动变，防止覆盖旧的
MODEL_NAME = f"dog_{TASK_TYPE}" 
LOG_DIR = f"./logs_{TASK_TYPE}/"

# 坐下和站立很简单，100万步就够了；追球需要 2000万步
TOTAL_TIMESTEPS = 1_000_000 if TASK_TYPE in ["sit", "stand"] else 20_000_000
# ==========================================

def linear_schedule(initial_value):
    def func(progress_remaining):
        return progress_remaining * initial_value
    return func

def main():
    if not os.path.exists(LOG_DIR): os.makedirs(LOG_DIR)

    n_cores = multiprocessing.cpu_count()
    num_envs = max(1, int(n_cores * 0.75))
    print(f"🚀 正在训练任务: 【{TASK_TYPE}】 | 环境数: {num_envs}")

    # 1. 创建环境 (传入 task 参数)
    env = make_vec_env(lambda: DogEnv(xml_path="dog.xml", task=TASK_TYPE), n_envs=num_envs)

    # 2. 自动断点续训
    model_path = MODEL_NAME + ".zip"
    vec_path = f"vec_normalize_{TASK_TYPE}.pkl" # 每个任务有自己的标准化参数
    
    model = None

    if os.path.exists(model_path) and os.path.exists(vec_path):
        print(f"✅ 检测到存档 {MODEL_NAME}，继续训练...")
        env = VecNormalize.load(vec_path, env)
        env.training = True 
        env.norm_reward = True 
        
        model = PPO.load(model_path, env=env, learning_rate=3e-4, ent_coef=0.0, device="auto", tensorboard_log=LOG_DIR)
    else:
        print("✨ 初始化新模型...")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10., clip_reward=100.)
        
        policy_kwargs = dict(activation_fn=torch.nn.Tanh, net_arch=dict(pi=[256, 256], vf=[256, 256]))
        model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=LOG_DIR, learning_rate=5e-4, 
                    batch_size=1024, n_steps=2048, ent_coef=0.01, policy_kwargs=policy_kwargs, device="auto")

    # 3. 保存回调
    checkpoint_callback = CheckpointCallback(
        save_freq=500_000 // num_envs, 
        save_path=LOG_DIR, 
        name_prefix=MODEL_NAME,
        save_vecnormalize=True 
    )

    try:
        model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=checkpoint_callback, reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("\n🛑 中断保存...")

    model.save(MODEL_NAME)
    env.save(vec_path) # 保存对应的标准化参数
    print(f"✅ {TASK_TYPE} 训练结束，模型已保存为 {MODEL_NAME}.zip")

if __name__ == "__main__":
    main()