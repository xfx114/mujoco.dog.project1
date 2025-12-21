import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor  # <--- 【新增】记分员
from dog_env import DogEnv
import os
import time

MODEL_NAME = "dog_visual"
LOG_DIR = "./logs_dog_visual/"

# --- 渲染回调函数 ---
class RenderCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        self.training_env.render()
        # time.sleep(0.005) # 如果觉得太快可以取消注释
        return True

def make_env():
    # 1. 创建环境
    env = DogEnv(xml_path="dog.xml", render_mode="human")
    # 2. 【核心修复】套上 Monitor，这样日志里才会显示 ep_rew_mean (得分) 和 ep_len_mean (存活步数)
    env = Monitor(env) 
    return env

def main():
    if not os.path.exists(LOG_DIR): os.makedirs(LOG_DIR)

    print("初始化可视环境...")
    
    # 3. 放入 DummyVecEnv
    env = DummyVecEnv([make_env])

    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1, 
        tensorboard_log=LOG_DIR,
        learning_rate=2e-4,
        batch_size=256,
        n_steps=2048, # 每 2048 步更新一次网络并打印日志
        device="auto"
    )

    if os.path.exists(MODEL_NAME + ".zip"):
        print(f"加载旧模型 {MODEL_NAME} 继续训练...")
        model = PPO.load(MODEL_NAME, env=env)

    print("🐕 狗狗开始特训！(看着它变强)")
    print("提示：因为开了渲染，每隔几分钟才会打印一次日志，请耐心等待...")
    
    try:
        model.learn(
            total_timesteps=1_000_000, 
            callback=RenderCallback() 
        )
    except KeyboardInterrupt:
        print("\n检测到中断，正在保存模型...")

    model.save(MODEL_NAME)
    print("保存完毕！")
    env.close()

if __name__ == "__main__":
    main()
