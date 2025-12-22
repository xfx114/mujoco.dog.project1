import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from dog_env import DogEnv
import os

def make_env():
    # 训练时开启 sim2real (use_sim2real=True)，增加鲁棒性
    return DogEnv(xml_path="dog.xml", task="walk", use_sim2real=True)

if __name__ == "__main__":
    # 1. 目录设置
    models_dir = "models/walk_optimized"
    log_dir = "logs/walk_optimized"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 2. 并行环境 (8核加速)
    num_cpu = 8 
    env = SubprocVecEnv([make_env for _ in range(num_cpu)])
    
    # 3. 归一化 (非常重要！平滑训练)
    # 自动对 observation 和 reward 进行归一化
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # 4. 模型参数
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1,
        tensorboard_log=log_dir,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0, # 稍微降低探索熵，让它动作更收敛
        policy_kwargs=dict(net_arch=[256, 256]) # 神经网络结构
    )

    print("🚀 开始训练 Walking Task (极致优化版)...")
    
    # 5. 训练循环
    # 总共训练 3M 步 (约 1-2小时)
    TIMESTEPS = 500000 
    for i in range(1, 7):
        model.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False, tb_log_name="PPO")
        
        # 保存模型
        model.save(f"{models_dir}/{TIMESTEPS*i}")
        
        # 保存归一化参数 (测试时必须用！)
        env.save(f"{models_dir}/vec_normalize_{TIMESTEPS*i}.pkl")
        
        print(f"💾 模型已保存: {TIMESTEPS*i} 步")

    env.close()
    print("✅ 训练完成！请使用 test_walk.py 测试最新模型。")