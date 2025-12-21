import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from dog_env import DogEnv
import os
import torch
import multiprocessing

MODEL_NAME = "dog_walker"
LOG_DIR = "./logs_dog/"
TOTAL_TIMESTEPS = 20_000_000 

# 学习率策略
def linear_schedule(initial_value):
    def func(progress_remaining):
        return progress_remaining * initial_value
    return func

def main():
    if not os.path.exists(LOG_DIR): os.makedirs(LOG_DIR)

    # 1. 自动配置 CPU
    n_cores = multiprocessing.cpu_count()
    num_envs = max(1, int(n_cores * 0.9375))
    print(f"🚀 启动 {num_envs} 个并行环境...")

    # 2. 创建基础环境 (多进程)
    # 注意：这里会加载你最新的 dog_env.py (包含防自杀逻辑)
    env = make_vec_env(lambda: DogEnv(xml_path="dog.xml"), n_envs=num_envs)

    # ====================================================
    # 🔄 【核心修改】自动断点续训逻辑
    # ====================================================
    model_path = MODEL_NAME + ".zip"
    vec_path = "vec_normalize_dog.pkl"
    
    model = None

    if os.path.exists(model_path) and os.path.exists(vec_path):
        print(f"✅ 检测到存档！正在从 {MODEL_NAME} 继续训练...")
        
        # A. 加载“眼镜” (标准化参数)
        # 这步如果不做，AI 会像瞎子一样看不清数据
        env = VecNormalize.load(vec_path, env)
        
        # ⚠️ 关键：加载后的环境默认是“测试模式”，必须手动切回“训练模式”
        env.training = True 
        env.norm_reward = True # 允许更新奖励统计
        
        # B. 加载“大脑” (模型权重)
        # 这里的 learning_rate 会覆盖掉存档里的旧学习率
        # 我们用 3e-4 让它保持较好的学习劲头，去适应新的“防自杀规则”
        model = PPO.load(
            model_path, 
            env=env, 
            learning_rate=linear_schedule(3e-4), # 重置学习率
            ent_coef=0.0, # 保持一定的探索欲
            device="auto",
            tensorboard_log=LOG_DIR
        )
        print("🔄 模型加载成功！学习率已重置，准备微调...")
        
    else:
        print("✨ 未发现存档，初始化新模型从零开始...")
        # 新建标准化环境
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10., clip_reward=100.)
        
        # 新建模型
        policy_kwargs = dict(
            activation_fn=torch.nn.Tanh,
            net_arch=dict(pi=[256, 256], vf=[256, 256])
        )
        model = PPO(
            "MlpPolicy", 
            env, 
            verbose=1, 
            tensorboard_log=LOG_DIR,
            learning_rate=5e-4, # 新手期用大火猛练
            batch_size=1024,
            n_steps=2048,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.02, 
            policy_kwargs=policy_kwargs,
            device="auto"
        )

    # 3. 设置自动保存
    checkpoint_callback = CheckpointCallback(
        save_freq=1_000_000 // num_envs, 
        save_path=LOG_DIR, 
        name_prefix=MODEL_NAME,
        save_vecnormalize=True # 必须保存标准化参数
    )

    print(f"🔥 开始训练！目标步数: {TOTAL_TIMESTEPS}")
    
    # reset_num_timesteps=False 表示接在这个模型的“人生阅历”后面继续数步数
    # 这样 TensorBoard 里的曲线会连起来，而不是断崖式重头开始
    try:
        model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=checkpoint_callback, reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("\n🛑 中断保存...")

    model.save(MODEL_NAME)
    env.save("vec_normalize_dog.pkl")
    print("✅ 训练结束，已覆盖保存。")

if __name__ == "__main__":
    main()
