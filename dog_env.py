import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer

class DogEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, xml_path="dog.xml", render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        
        # 1. 加载模型
        try:
            self.model = mujoco.MjModel.from_xml_path(xml_path)
            self.data = mujoco.MjData(self.model)
        except Exception as e:
            print(f"❌ 错误：无法加载 XML 文件 '{xml_path}'。请确保文件在当前目录下。")
            raise e
        
        # 2. 动作空间 (12个舵机)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32)
        
        # 3. 观测空间 (36个数据)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(36,), dtype=np.float32)
        
        self.viewer = None
        self.step_count = 0
        self.max_steps = 2000 
        
        # 定义标准站立姿态
        self.stand_pos = np.array([0.0, 0.3, -0.6] * 4)
        
        self.current_servo_pos = self.stand_pos.copy()
        self.last_action = np.zeros(12)
        
        # 目标的全局位置初始化
        self.target_pos_global = np.array([2.0, 0.0, 0.2])

    def _get_obs(self):
        qpos = self.data.qpos.flat[7:] 
        qvel = self.data.qvel.flat[6:] 
        
        quat = self.data.sensor("torso_quat").data
        vel = self.data.sensor("torso_vel").data
        gyro = self.data.sensor("torso_gyro").data
        
        # --- 计算目标的相对位置 (Local Target Pos) ---
        robot_pos = self.data.qpos[:2]
        diff_global = self.target_pos_global[:2] - robot_pos
        
        w, x, y, z = quat
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        
        cos_yaw = np.cos(-yaw)
        sin_yaw = np.sin(-yaw)
        local_x = diff_global[0] * cos_yaw - diff_global[1] * sin_yaw
        local_y = diff_global[0] * sin_yaw + diff_global[1] * cos_yaw
        
        target_obs = np.array([local_x, local_y])
        
        return np.concatenate([qpos, qvel, quat, vel, gyro, target_obs]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        mujoco.mj_resetData(self.model, self.data)
        
        # 📍设置出生点
        self.data.qpos[2] = 0.25 
        self.data.qpos[7:] = self.stand_pos
        
        # 🎯 随机刷新目标位置 (全方位随机，强迫它转身)
        # 范围扩大，让它必须学会寻找
        angle = np.random.uniform(0, 2 * np.pi)
        dist = np.random.uniform(1.5, 4.0)
        self.target_pos_global = np.array([dist * np.cos(angle), dist * np.sin(angle), 0.2])
        
        self.data.mocap_pos[0] = self.target_pos_global
        
        mujoco.mj_step(self.model, self.data)
        
        self.current_servo_pos = self.stand_pos.copy()
        self.last_action = np.zeros(12)
        self.step_count = 0
        
        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1
        
        # --- 1. 物理控制层 ---
        target_angle = self.stand_pos + action * 0.5
        self.current_servo_pos = target_angle 
        self.data.ctrl[:] = self.current_servo_pos
        
        for _ in range(5): 
            mujoco.mj_step(self.model, self.data)
            
        obs = self._get_obs()
        
        # --- 2. 状态获取 ---
        robot_pos = self.data.qpos[:2]
        dist_to_target = np.linalg.norm(self.target_pos_global[:2] - robot_pos)
        
        vel_x = self.data.sensor("torso_vel").data[0] # 前向速度
        vel_y = self.data.sensor("torso_vel").data[1] # 侧向速度
        height = self.data.qpos[2]
        
        quat = self.data.sensor("torso_quat").data
        up_vec = 2 * (quat[1]*quat[3] - quat[0]*quat[2])

        # --- 3. 🏆 奖励函数 (Anti-Crab Edition) ---
        is_standing = height > 0.15
        rewards = {}
        
        if is_standing:
            local_target_x = obs[-2]
            local_target_y = obs[-1]
            
            # 🔥 1. 计算对准度 (Alignment)
            # 目标在正前方时 angle_error = 0, alignment_factor = 1.0
            # 目标在正侧面时 angle_error = 1.57, alignment_factor ≈ 0.0
            angle_error = np.arctan2(local_target_y, local_target_x)
            alignment_factor = np.exp(-4.0 * (angle_error**2)) # 对准奖励
            
            # 🔥 2. 计算有效追踪速度
            # 只有当头对准目标时，前进速度 vel_x 才值钱
            # 如果是横着走 (alignment_factor低)，跑再快也没分
            rewards['tracking_target'] = vel_x * alignment_factor
            
            # 单独给一个“瞄准奖”，引导它原地转向
            rewards['heading'] = alignment_factor

            rewards['alive'] = 1.0 
            
            if dist_to_target < 0.5:
                rewards['close_bonus'] = 1.0
            else:
                rewards['close_bonus'] = 0.0
        else:
            rewards['tracking_target'] = 0.0
            rewards['heading'] = 0.0
            rewards['alive'] = -2.0 
            rewards['close_bonus'] = 0.0

        # --- 惩罚项 ---
        
        # 🔥 3. 痛击侧向移动 (No Crab Walk!)
        # 系数设为 -2.0，这在总分里占比很大，强迫它消除 vel_y
        rewards['stability'] = -2.0 * (vel_y ** 2)
        
        # 姿态控制：允许小幅度俯仰 (死区逻辑)，防止为了平而不动
        pitch_error = np.abs(up_vec)
        if pitch_error < 0.2: 
            rewards['orientation'] = 0.0
        else:
            rewards['orientation'] = -5.0 * (pitch_error - 0.2)**2

        # 动作平滑：保持较低，允许腿部活动
        rewards['smoothness'] = -0.1 * np.sum((action - self.last_action)**2)
        rewards['joint_limit'] = -0.1 * np.sum((self.data.qpos.flat[7:] - self.stand_pos)**2)
        
        # 能量消耗：稍微惩罚，防止原地乱抖
        rewards['energy'] = -0.01 * np.sum(np.abs(self.data.qvel.flat[6:]))

        # --- 总分计算 ---
        total_reward = (
            20.0 * rewards['tracking_target'] + # 核心动力
            10.0 * rewards['heading'] +         # 核心引导：先对准，再跑
            1.0  * rewards['alive'] + 
            5.0  * rewards['close_bonus'] +
            4.0  * rewards['stability'] +       # 侧移惩罚 (基础分是负的)
            1.0  * rewards['orientation'] +
            1.0  * rewards['smoothness'] +      
            0.5  * rewards['joint_limit'] +
            1.0  * rewards['energy']
        )

        # --- 4. 吃到目标处理 ---
        if dist_to_target < 0.3:
            total_reward += 5000.0
            # 随机刷新下一个点
            rand_x = np.random.uniform(robot_pos[0]-3, robot_pos[0]+3)
            rand_y = np.random.uniform(robot_pos[1]-3, robot_pos[1]+3)
            self.target_pos_global = np.array([rand_x, rand_y, 0.2])
            self.data.mocap_pos[0] = self.target_pos_global

        # --- 5. 死亡判定 (严格模式) ---
        terminated = False
        # 摔倒或严重翻车必须重开，否则学不会敬畏
        if height < 0.12 or up_vec > 0.4: 
            total_reward -= 10.0 
            terminated = True    

        # 防摆烂: 站着不动扣分
        if self.step_count > 50 and vel_x < 0.1 and is_standing:
            total_reward -= 1.0

        self.last_action = action
        truncated = self.step_count >= self.max_steps
        info = {
            "up_vec": up_vec,
            "height": height,
            "velocity": vel_x
        }
        
        return obs, total_reward, terminated, truncated, info

    def render(self):
        if self.viewer is None: 
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    def close(self):
        if self.viewer: 
            self.viewer.close()
            self.viewer = None
