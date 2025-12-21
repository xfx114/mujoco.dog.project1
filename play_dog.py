import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from dog_env import DogEnv
import os
import time
import numpy as np

# --- 🎮 配置区域 🎮 ---
MODEL_NAME = "dog_walker"
VEC_PATH = "vec_normalize_dog.pkl"
XML_PATH = "dog.xml"
DEVICE = "cpu"

# 🔥【开关在这里】🔥
# True  = 开启地狱模式 (推力、打滑、负重变化) -> 测试抗造能力
# False = 开启展示模式 (无干扰、标准摩擦力)   -> 观看丝滑步态
USE_SIM2REAL = True 

def main():
    print(f"🎬 正在初始化演示环境... (Sim2Real模式: {USE_SIM2REAL})")

    if not os.path.exists(XML_PATH):
        print(f"❌ 严重错误：找不到 {XML_PATH}")
        return
    if not os.path.exists(MODEL_NAME + ".zip"):
        print(f"❌ 严重错误：找不到模型文件 {MODEL_NAME}.zip")
        return

    # 🔥【修改】将开关参数传递给 DogEnv
    env = DummyVecEnv([lambda: DogEnv(xml_path=XML_PATH, render_mode="human", use_sim2real=USE_SIM2REAL)])

    # 加载标准化参数
    if os.path.exists(VEC_PATH):
        print(f"👓 发现标准化参数 {VEC_PATH}，正在佩戴...")
        try:
            env = VecNormalize.load(VEC_PATH, env)
            env.training = False     
            env.norm_reward = False  
        except Exception as e:
            print(f"⚠️ 加载标准化参数失败: {e}")
    else:
        print("⚠️ 未加载标准化参数 (裸眼模式)。")

    print(f"🧠 正在加载模型 {MODEL_NAME} ...")
    model = PPO.load(MODEL_NAME, env=env, device=DEVICE)

    print("\n🚀 演示开始！(按 Ctrl+C 退出)")
    obs = env.reset()
    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            
            # 显示信息
            current_up = info[0].get('up_vec', 0.0) if isinstance(info, list) else info.get('up_vec', 0.0)
            current_vel = info[0].get('velocity', 0.0) if isinstance(info, list) else info.get('velocity', 0.0)
            
            print(f"\r🐕 速度: {current_vel:.2f} | 姿态: {current_up:.2f} | 干扰: {'开' if USE_SIM2REAL else '关'}", end="")

            env.render()
            time.sleep(0.02)

    except KeyboardInterrupt:
        print("\n🛑 停止演示")
    finally:
        env.close()

if __name__ == "__main__":
    main()