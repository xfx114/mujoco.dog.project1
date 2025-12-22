import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from dog_env import DogEnv
import os
import time
import numpy as np
import threading
import sys
import termios
import tty

# --- 🎮 配置区域 ---
MODEL_PATH = "dog_walk"
VEC_PATH = "vec_normalize_walk.pkl"
XML_PATH = "dog.xml"

# 全局指令变量
target_cmd = np.array([0.0, 0.0]) # 目标指令
current_cmd = np.array([0.0, 0.0]) # 平滑后的实际指令
lock = threading.Lock()

def getch():
    """获取单个按键输入 (支持方向键解析)"""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(sys.stdin.fileno())
        ch = sys.stdin.read(1)
        # 如果是转义字符 (方向键通常以 \x1b 开头)
        if ch == '\x1b':
            seq = sys.stdin.read(2)
            if seq == '[A': return 'UP'
            if seq == '[B': return 'DOWN'
            if seq == '[C': return 'RIGHT'
            if seq == '[D': return 'LEFT'
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

def key_listener():
    global target_cmd
    
    print("\n🎮 键盘遥控器启动！")
    print("---------------------------------")
    print("  ⬆️  加速 (前进)")
    print("  ⬇️  减速 (后退)")
    print("  ⬅️  左转")
    print("  ➡️  右转")
    print("  SPACE 急刹车")
    print("  Q     退出")
    print("---------------------------------\n")

    while True:
        key = getch()
        step_v = 0.1 # 速度步长 (更细腻)
        step_w = 0.2 # 转向步长
        
        with lock:
            if key == 'UP':    target_cmd[0] += step_v
            elif key == 'DOWN':  target_cmd[0] -= step_v
            elif key == 'LEFT':  target_cmd[1] += step_w 
            elif key == 'RIGHT': target_cmd[1] -= step_w
            elif key == ' ':     target_cmd[:] = 0.0 # 急刹
            elif key == 'q':     os._exit(0)
            
            # 限幅
            target_cmd[0] = np.clip(target_cmd[0], -0.5, 1.0) # 前进/后退范围
            target_cmd[1] = np.clip(target_cmd[1], -1.0, 1.0) # 转向范围

def main():
    # 1. 创建环境
    # use_sim2real=False 保证演示时物理参数稳定，操控手感更好
    env = DummyVecEnv([lambda: DogEnv(xml_path=XML_PATH, render_mode="human", task="walk", use_sim2real=False)])

    # 2. 检查文件
    if not os.path.exists(MODEL_PATH + ".zip"):
        print(f"❌ 错误：找不到模型文件 {MODEL_PATH}.zip")
        print("💡 请先运行 train_dog_multitask.py 并设置 TASK_TYPE='walk'")
        return

    # 3. 加载标准化参数 (重要！)
    if os.path.exists(VEC_PATH):
        print(f"👓 加载标准化参数: {VEC_PATH}")
        env = VecNormalize.load(VEC_PATH, env)
        env.training = False    # 测试模式，不更新均值方差
        env.norm_reward = False # 不标准化奖励
    else:
        print("⚠️ 警告：未找到标准化参数，模型可能表现异常！")

    print(f"🧠 加载模型: {MODEL_PATH} ...")
    model = PPO.load(MODEL_PATH, env=env)

    # 4. 启动键盘监听线程
    t = threading.Thread(target=key_listener)
    t.daemon = True
    t.start()

    # 5. 主控制循环
    raw_obs = env.reset() # 这里的 obs 是原始物理数据
    
    # 指令平滑系数 (0.0~1.0)，越小越平滑但延迟越高
    alpha = 0.1 
    global current_cmd

    try:
        while True:
            # --- 1. 指令平滑处理 ---
            # 模拟真实的遥控杆阻尼，避免指令突变导致电机过载或打滑
            with lock:
                current_cmd = (1 - alpha) * current_cmd + alpha * target_cmd
            
            # --- 2. 注入指令到环境 ---
            # 这样 step() 里的奖励计算和下一次 obs 都会基于这个指令
            env.envs[0].commands = current_cmd.copy()
            
            # --- 3. 手动标准化 Obs ---
            # 因为我们手动修改了 commands (它是 obs 的一部分)，
            # 且 VecNormalize 包装器内部可能还没更新这部分数据的统计信息，
            # 所以我们要确保送给模型的 obs 是经过正确缩放的。
            
            # 注意：VecNormalize 自动处理了 env.step() 返回的 obs，
            # 但这里我们是先改了 env 内部变量，为了保险起见，让模型“看到”最新的指令：
            
            # 获取 VecNormalize 对象
            vec_env = env.getattr("venv")[0] if hasattr(env, "getattr") else env
            if isinstance(env, VecNormalize): vec_env = env
            
            # 简单的处理：直接用 model.predict，因为 env 已经包裹了 VecNormalize
            # 当我们 env.envs[0].commands = ... 后，
            # 下一次 env.step() 返回的 obs 就会包含这个新指令的标准化版本。
            # 但当前这一帧的 raw_obs 里的指令是旧的。
            # 为了响应极速，我们可以手动修补 raw_obs (可选，这里为了代码简单省略)

            # --- 4. 模型推理 ---
            action, _ = model.predict(raw_obs, deterministic=True)
            
            # --- 5. 物理步进 ---
            raw_obs, reward, done, info = env.step(action)
            
            # --- 6. 界面显示 ---
            v_cmd = current_cmd[0]
            w_cmd = current_cmd[1]
            
            # 简单的可视化进度条
            bar_len = 10
            v_bar = '#' * int((v_cmd + 0.5) / 1.5 * bar_len)
            w_bar = '#' * int((w_cmd + 1.0) / 2.0 * bar_len)
            
            print(f"\r🚀 速度: {v_cmd:+.2f} [{v_bar:<10}] | 🔄 转向: {w_cmd:+.2f} [{w_bar:<10}]", end="")
            
            env.render()
            time.sleep(0.02) # 限制在 50FPS 左右

    except KeyboardInterrupt:
        print("\n🛑 停止遥控")
    finally:
        env.close()

if __name__ == "__main__":
    main()