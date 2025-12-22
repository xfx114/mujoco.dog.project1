import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from dog_env import DogEnv
import os
import time
import numpy as np
import threading
import sys

# --- 🎮 模型仓库 🎮 ---
MODELS = {
    "chase": {"model": "dog_walker", "vec": "vec_normalize_dog.pkl"},   
    "sit":   {"model": "dog_sit",    "vec": "vec_normalize_sit.pkl"},   
    "stand": {"model": "dog_stand",  "vec": "vec_normalize_stand.pkl"}  
}
XML_PATH = "dog.xml"

# 全局变量
current_command = "chase"
lock = threading.Lock()

# 🔥 新增：是否开启 Sim2Real (地狱模式)
# 如果想要展示完美的追球，建议设为 False
USE_SIM2REAL = False 

def input_thread():
    global current_command
    print("\n🎮 指令台就绪！(点击这里输入)")
    print("----------------------------")
    print("按 [1] -> 🐕 追球 (使用旧模型)")
    print("按 [2] -> 🧘 坐下 (使用新模型)")
    print("按 [3] -> 🧍 站立 (使用新模型)")
    print("按 [q] -> ❌ 退出")
    print("----------------------------\n")
    
    while True:
        cmd = input()
        with lock:
            if cmd == '1': current_command = "chase"
            elif cmd == '2': current_command = "sit"
            elif cmd == '3': current_command = "stand"
            elif cmd == 'q': os._exit(0)
            print(f"👉 收到指令: {current_command}")

def main():
    print("🧠 正在加载所有模型...")
    loaded_brains = {}     # 存模型 (Policy)
    loaded_vecs = {}       # 🔥 新增：存眼镜 (Normalizer)
    
    # 创建一个空环境用来加载参数
    dummy_env = DummyVecEnv([lambda: DogEnv(xml_path=XML_PATH, render_mode="human", task="chase")])
    
    for task_name, paths in MODELS.items():
        if os.path.exists(paths["model"] + ".zip"):
            print(f"  - 加载 {task_name} ... ", end="")
            try:
                # 1. 加载标准化参数 (眼镜)
                if os.path.exists(paths["vec"]):
                    # 注意：我们要把这个 env 存下来，因为它是标准化数据的关键！
                    vec_env = VecNormalize.load(paths["vec"], dummy_env)
                    vec_env.training = False
                    vec_env.norm_reward = False
                    loaded_vecs[task_name] = vec_env
                else:
                    loaded_vecs[task_name] = None # 裸眼模式
                
                # 2. 加载模型 (大脑)
                # 注意：这里传入 env 只是为了让 pytorch 初始化 layer，真正的 obs 处理在后面
                model = PPO.load(paths["model"], env=loaded_vecs[task_name], device="cpu")
                loaded_brains[task_name] = model
                print("✅ 成功")
            except Exception as e:
                print(f"❌ 失败 ({e})")
        else:
            if task_name == "chase":
                print(f"❌ 严重错误：找不到 {paths['model']}.zip！你的旧模型去哪了？")
            else:
                print(f"  - ⚠️  {task_name} 模型未找到 (还没训练？)")

    if "chase" not in loaded_brains:
        print("❌ 无法启动：核心的'追球'模型缺失！")
        return

    # 启动监听线程
    t = threading.Thread(target=input_thread)
    t.daemon = True
    t.start()

    # 3. 启动演示环境
    # 🔥 注意：这里设置 use_sim2real=USE_SIM2REAL，保持和 play_dog.py 一致
    real_env = DummyVecEnv([lambda: DogEnv(xml_path=XML_PATH, render_mode="human", task="chase", use_sim2real=USE_SIM2REAL)])
    raw_obs = real_env.reset() # 这里的 obs 是【原始数据】
    
    print("\n🚀 狗狗启动！默认执行：追球")
    
    try:
        while True:
            with lock:
                task = current_command
            
            brain = loaded_brains.get(task)
            vec_env = loaded_vecs.get(task)
            
            if brain:
                # 🔥🔥 核心修复 🔥🔥
                # 如果这个任务有对应的标准化参数，必须先对 raw_obs 进行标准化！
                if vec_env is not None:
                    # 使用对应任务的眼镜来处理数据
                    norm_obs = vec_env.normalize_obs(raw_obs)
                else:
                    norm_obs = raw_obs

                # 把处理过的数据喂给大脑
                action, _ = brain.predict(norm_obs, deterministic=True)
            else:
                action = [np.zeros(12)]
            
            # 执行动作
           # ... (在 real_env.step(action) 之后) ...
            
            raw_obs, reward, done, info = real_env.step(action)
            
            # 从 info 里提取真实值 (VecEnv 返回的是列表，所以取 [0])
            current_info = info[0]
            
            real_up = current_info.get("up_vec", 0.0)  # 获取刚才加进去的值
            real_h  = current_info.get("height", 0.0)
            
            # 打印出来
            print(f"\r🐕 任务: {task:<6} | ⬆️ Up(Env): {real_up:.3f} | 📏 高度: {real_h:.2f}", end="")
            real_env.render()
            time.sleep(0.02)

    except KeyboardInterrupt:
        pass
    finally:
        real_env.close()

if __name__ == "__main__":
    main()