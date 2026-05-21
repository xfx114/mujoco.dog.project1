import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from dog_env import DogEnv
import os
import time
import numpy as np
import threading
import sys
import rclpy
from std_msgs.msg import String

import serial
import struct

# --- 🎮 模型仓库 🎮 ---
MODELS = {
    "chase": {"model": "dog_walker", "vec": "vec_normalize_dog.pkl"},   
    "sit":   {"model": "dog_sit",    "vec": "vec_normalize_sit.pkl"},   
    "stand": {"model": "dog_stand",  "vec": "vec_normalize_stand.pkl"},
    "walk":  {"model": "dog_walk",   "vec": "vec_normalize_walk.pkl"}  
}
XML_PATH = "dog.xml"
USE_SIM2REAL = False 

current_command = "stand"
lock = threading.Lock()

# 🌟 串口初始化 (非阻塞)
try:
    ser = serial.Serial('/dev/ttyUSB0', baudrate=115200, timeout=0)
    print("✅ 串口连接成功！神经通路已搭通。")
except Exception as e:
    print(f"⚠️ 串口连接失败，转为纯仿真模式。原因: {e}")
    ser = None

def ros_listener_thread():
    global current_command
    rclpy.init()
    node = rclpy.create_node('dog_brain_receiver')
    
    def cmd_callback(msg):
        global current_command
        with lock:
            if msg.data in ["chase", "sit", "stand", "walk", "turn_left", "turn_right"]:
                current_command = msg.data
                print(f"📡 接收到视觉指令: {current_command}")
                
    node.create_subscription(String, '/dog_cmd', cmd_callback, 10)
    print("\n📡 ROS 2 脑波接收器启动，等待视觉指令...")
    rclpy.spin(node)

def main():
    print("🧠 正在加载神经网络模型...")
    loaded_brains = {}     
    loaded_vecs = {}       
    
    for task_name, paths in MODELS.items():
        if os.path.exists(paths["model"] + ".zip"):
            print(f"  - 加载 {task_name} ... ", end="")
            try:
                temp_env = DummyVecEnv([lambda t=task_name: DogEnv(xml_path=XML_PATH, task=t)])
                if os.path.exists(paths["vec"]):
                    vec_env = VecNormalize.load(paths["vec"], temp_env)
                    vec_env.training = False
                    vec_env.norm_reward = False
                    loaded_vecs[task_name] = vec_env
                else:
                    loaded_vecs[task_name] = None 
                
                model = PPO.load(paths["model"], env=loaded_vecs[task_name], device="cpu")
                loaded_brains[task_name] = model
                print("✅ 成功")
            except Exception as e:
                print(f"❌ 失败 ({e})")

    t = threading.Thread(target=ros_listener_thread)
    t.daemon = True
    t.start()

    real_env = DummyVecEnv([lambda: DogEnv(xml_path=XML_PATH, render_mode="human", task="chase", use_sim2real=USE_SIM2REAL)])
    raw_obs = real_env.reset() 
    
    # 🌟 机器狗 12 个舵机的零位基础角度
    stand_pos = np.array([0.0, 0.3, -0.6] * 4)

    print("\n🚀 狗狗启动！请在摄像头前比划手势。")
    try:
        while True:
            with lock:
                task = current_command
            
            actual_task = "chase" if task in ["turn_left", "turn_right"] else task
            brain = loaded_brains.get(actual_task)
            vec_env = loaded_vecs.get(actual_task)
            
            if brain:
                obs_for_model = raw_obs.copy() 
                if vec_env is not None:
                    norm_obs = vec_env.normalize_obs(obs_for_model)
                else:
                    norm_obs = obs_for_model

                if task == "turn_left":   norm_obs[0, -2:] = [0.0, 3.0]
                elif task == "turn_right": norm_obs[0, -2:] = [0.0, -3.0]
                elif task == "walk":       norm_obs[0, -2:] = [3.0, 0.0]  

                # 推理得出 [-1.0, 1.0] 的动作
                action, _ = brain.predict(norm_obs, deterministic=True)

                # ====================================================
                # 🚀 Sim2Real：封包发送环节
                # ====================================================
                if ser is not None:
                    try:
                        # 1. 算出 12 个关节的真实弧度
                        target_angle_rad = stand_pos + action[0] * 0.5 
                        
                        # 2. 弧度转角度 (与 STM32 中的解析相匹配)
                        target_angle_deg = np.degrees(target_angle_rad)
                        
                        # 3. 数据打包：按小端序打包 12 个 float 浮点数 (占 48 字节)
                        data_bytes = struct.pack('<12f', *target_angle_deg)
                        
                        # 4. 拼接帧头 0xAA 0x55 和帧尾 0x0D 0x0A (总计 52 字节)
                        frame = b'\xAA\x55' + data_bytes + b'\x0D\x0A'
                        ser.write(frame)
                    except Exception as e:
                        pass
                # ====================================================
            else:
                action = [np.zeros(12)]
            
            raw_obs, reward, done, info = real_env.step(action)
            real_env.render()
            
            # 控制频率 50Hz (20ms)，严丝合缝匹配现实 PWM 频率
            time.sleep(0.02) 

    except KeyboardInterrupt:
        pass
    finally:
        real_env.close()
        if ser is not None:
            ser.close()

if __name__ == "__main__":
    main()