import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from dog_env import DogEnv
import os
import time
import numpy as np
import torch

# --- 配置区域 ---
MODEL_NAME = "dog_walker"
VEC_PATH = "vec_normalize_dog.pkl"
XML_PATH = "dog.xml"
DEVICE = "cpu"

def main():
    print(f"🎬 正在初始化演示环境...")

    if not os.path.exists(XML_PATH):
        print(f"❌ 严重错误：找不到 {XML_PATH}")
        return
    if not os.path.exists(MODEL_NAME + ".zip"):
        print(f"❌ 严重错误：找不到模型文件 {MODEL_NAME}.zip，请先运行 train_dog.py")
        return

    env = DummyVecEnv([lambda: DogEnv(xml_path=XML_PATH, render_mode="human")])

    use_normalize = True 
    if use_normalize and os.path.exists(VEC_PATH):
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
    try:
        model = PPO.load(MODEL_NAME, env=env, device=DEVICE)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    print("\n🚀 演示开始！(按 Ctrl+C 退出)")
    print("-------------------------------------------------")
    print("👀 监控面板：如果数值是 nan，说明模型坏了，请删档重练！")
    print("-------------------------------------------------")

    obs = env.reset()
    try:
        while True:
            # 获取动作
            action, _ = model.predict(obs, deterministic=True)

            # 🚨 故障检测
            if np.isnan(action).any():
                print("\n😱 【致命错误】检测到 NaN 动作！模型已损坏。")
                break

            # 提取单环境动作 (用于打印)
            single_action = action[0] 

            # --- 🛠️ 【修复点】这里只能接收 4 个值 ---
            # VecEnv (DummyVecEnv) 会自动处理 truncated，只返回 obs, reward, done, info
            obs, reward, done, info = env.step(action)

            # --- 🛠️ 【修复点】从 info 列表里提取数据 ---
            # 因为是 VecEnv，info 是一个列表 [info_0, info_1, ...]
            # 我们只取第 0 个环境的数据
            current_up = info[0].get('up_vec', 0.0) 
            current_height = info[0].get('height', 0.0)

            # 打印：同时显示动作和姿态
            print(f"\r🤖 动作: {single_action[0]:.2f} | ⬆️ Up_Vec: {current_up:.3f} | 📏 高度: {current_height:.3f}", end="")

            # 渲染画面
            env.render()

            # 稍微降速
            time.sleep(0.02)

    except KeyboardInterrupt:
        print("\n\n🛑 用户手动停止")
    
    except Exception as e:
        print(f"\n\n❌ 运行时发生错误: {e}")
    finally:
        env.close()

if __name__ == "__main__":
    main()
