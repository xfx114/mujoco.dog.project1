import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from dog_env import DogEnv
import os
import torch
import multiprocessing

TASK_TYPE = "sit" 

# 基础模型 (老师傅)：我们想基于它进行微调
BASE_MODEL_NAME = "dog_walker"
BASE_VEC_PATH = "vec_normalize_dog.pkl"

# 新模型的名字 (徒弟)
MODEL_NAME = f"dog_{TASK_TYPE}" 
LOG_DIR = f"./logs_{TASK_TYPE}/"

# 训练步数建议：
# walk (走路): 300万 - 500万步
# sit/stand (动作): 100万步足够
TOTAL_TIMESTEPS = 5_000_000 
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
        print("如果你只是想练新技能，请把 TASK_TYPE 改成 'walk', 'sit' 或 'stand'。")
        confirm = input("确认要覆盖吗？(y/n): ")
        if confirm != 'y': return

    n_cores = multiprocessing.cpu_count()
    num_envs = max(1, int(n_cores * 0.75))
    print(f"🚀 正在训练新技能: 【{TASK_TYPE}】 | 环境数: {num_envs}")

    # 2. 创建环境
    env = make_vec_env(lambda: DogEnv(xml_path="dog.xml", task=TASK_TYPE), n_envs=num_envs)

    # 3. 智能加载逻辑
    current_model_path = MODEL_NAME + ".zip"
    current_vec_path = f"vec_normalize_{TASK_TYPE}.pkl"
    
    model = None

    # --- 情况 A: 已经在练新技能了，继续断点续训 ---
    if os.path.exists(current_model_path) and os.path.exists(current_vec_path):
        print(f"✅ 发现 {MODEL_NAME} 存档，继续训练...")
        env = VecNormalize.load(current_vec_path, env)
        env.training = True 
        env.norm_reward = True 
        # 加载之前的进度
        model = PPO.load(current_model_path, env=env, device="auto", tensorboard_log=LOG_DIR)
        
    # --- 情况 B: 还没练新技能，但是有老师傅 (dog_walker) ---
    elif os.path.exists(BASE_MODEL_NAME + ".zip") and os.path.exists(BASE_VEC_PATH):
        print(f"♻️ 发现基础模型 {BASE_MODEL_NAME}，将在其基础上微调！")
        print("💡 这就像让一个会跑步的人去学竞走，比从婴儿学起快得多。")
        
        # 1. 加载老师傅的“眼镜” (标准化参数)
        # 这一步极其重要，必须继承之前的数据感知能力
        env = VecNormalize.load(BASE_VEC_PATH, env)
        env.training = True # 允许更新眼镜以适应新任务
        env.norm_reward = True
        
        # 2. 加载老师傅的“大脑”
        # 我们稍微调低一点学习率 (3e-4)，防止破坏已有的平衡能力
        model = PPO.load(BASE_MODEL_NAME, env=env, device="auto", tensorboard_log=LOG_DIR,
                         learning_rate=3e-4, 
                         ent_coef=0.0) # 老师傅已经很稳了，不需要太大的探索噪音
        
        print("✅ 成功加载基础模型权重！准备进化...")

    # --- 情况 C: 啥都没有，白手起家 ---
    else:
        print(f"✨ 未发现任何模型，从零开始训练 {MODEL_NAME} ...")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10., clip_reward=100.)
        
        policy_kwargs = dict(activation_fn=torch.nn.Tanh, net_arch=dict(pi=[256, 256], vf=[256, 256]))
        model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=LOG_DIR, learning_rate=5e-4, 
                    batch_size=1024, n_steps=2048, ent_coef=0.01, policy_kwargs=policy_kwargs, device="auto")

    # 4. 设置保存回调
    checkpoint_callback = CheckpointCallback(
        save_freq=500_000 // num_envs, 
        save_path=LOG_DIR, 
        name_prefix=MODEL_NAME,
        save_vecnormalize=True 
    )

    try:
        # reset_num_timesteps=False 让日志曲线连接起来，如果是微调，这看起来会很舒服
        model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=checkpoint_callback, reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("\n🛑 中断保存...")

    model.save(MODEL_NAME)
    env.save(current_vec_path) # 保存为新任务专用的标准化参数
    print(f"✅ 技能 {TASK_TYPE} 训练完成！保存为 {MODEL_NAME}.zip")

if __name__ == "__main__":
    main()