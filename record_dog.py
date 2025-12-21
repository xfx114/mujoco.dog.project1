import numpy as np
import time
import mujoco
from pynput import keyboard
from dog_env import DogEnv

SAVE_PATH = "expert_dog.npz"
is_walking = False
obs_list, action_list = [], []

def on_press(key):
    global is_walking
    try:
        if key.char == 'w': is_walking = True
    except: pass

def on_release(key):
    global is_walking
    if key == keyboard.Key.esc: return False
    try:
        if key.char == 'w': is_walking = False
    except: pass

def get_slow_trot(t):
    # 1. 腿部行走频率 (决定迈腿速度)
    # 之前是 6.0 或 8.0，现在降到 4.0，走得更从容
    walk_freq = 4.0
    phase = (t * walk_freq) % (2 * np.pi)
    
    # 2. 侧向微调频率 (决定重心左右摇摆速度)
    # 设置极慢 (0.5)，大约 12秒才完成一个来回，仅仅是为了保持动态平衡
    side_phase = (t * 0.5) % (2 * np.pi)
    
    # 3. 幅度设置 (小碎步)
    amp_lift = 0.25   # 抬腿高度 (降低，防摔)
    amp_swing = 0.15  # 跨步距离 (减小，防滑)
    amp_side = 0.05   # 侧向微调 (极小，仅做重心微调)
    
    # 计算相位
    s1 = np.sin(phase)
    s2 = np.sin(phase + np.pi) # 反相
    s_side = np.sin(side_phase) # 慢速侧向波
    
    # 构造动作 (叠加到 stand_pos)
    # Side: 基础值 0.0 (或微调), 叠加极慢的 s_side
    # Hip & Knee: 负责迈步
    
    # FL (Front Left)
    # Side关节: 随 s_side 慢慢向左/向右偏一点点
    fl = [s_side * amp_side, s1 * amp_swing, abs(s1) * amp_lift]
    
    # FR (Front Right)
    # Side关节反向，保持对称性
    fr = [-s_side * amp_side, s2 * amp_swing, abs(s2) * amp_lift]
    
    # BL (Back Left)
    bl = [s_side * amp_side, s2 * amp_swing, abs(s2) * amp_lift]
    
    # BR (Back Right)
    br = [-s_side * amp_side, s1 * amp_swing, abs(s1) * amp_lift]
    
    return np.concatenate([fl, fr, bl, br])

def main():
    env = DogEnv(render_mode="human")
    obs, _ = env.reset()
    
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    
    print("【慢速稳定版】按住 'W' 键录制... 按 ESC 退出")
    
    t = 0
    try:
        while True:
            if is_walking:
                action = get_slow_trot(t)
                # 时间流逝变慢，让插值更细腻
                t += 0.01 
            else:
                # 站立时，Side 关节归零，保持最稳姿态
                action = np.zeros(12)
            
            obs_list.append(obs)
            action_list.append(action)
            
            # 环境执行
            obs, reward, done, trunc, _ = env.step(action)
            env.render()
            
            # 视觉上稍微慢一点，方便你看清动作
            time.sleep(0.015)
            
            if done: obs, _ = env.reset()
            
    except KeyboardInterrupt: pass
    finally:
        env.close()
        listener.stop()
        if len(obs_list) > 0:
            np.savez_compressed(SAVE_PATH, obs=np.array(obs_list), actions=np.array(action_list))
            print(f"保存了 {len(obs_list)} 步数据！")

if __name__ == "__main__":
    main()
