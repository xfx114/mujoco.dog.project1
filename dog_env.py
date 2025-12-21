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
            print(f"❌ 错误：无法加载 XML 文件 '{xml_path}'")
            raise e
        
        # 保存初始质量和摩擦力，用于 Reset 时的随机化基准
        self.init_body_mass = self.model.body_mass.copy()
        self.init_friction = self.model.geom_friction.copy()
        
        # 2. 动作空间 (12个舵机)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32)
        
        # 3. 观测空间 (36维)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(36,), dtype=np.float32)
        
        self.viewer = None
        self.step_count = 0
        self.max_steps = 4000 # 增加单局时长，让它跑久点
        
        # 标准站立姿态 (参考)
        self.stand_pos = np.array([0.0, 0.3, -0.6] * 4)
        self.current_servo_pos = self.stand_pos.copy()
        self.last_action = np.zeros(12)
        
        # 目标位置
        self.target_pos_global = np.array([2.0, 0.0, 0.2])

    def _get_obs(self):
        qpos = self.data.qpos.flat[7:] 
        qvel = self.data.qvel.flat[6:] 
        
        quat = self.data.sensor("torso_quat").data
        vel = self.data.sensor("torso_vel").data
        gyro = self.data.sensor("torso_gyro").data
        
        # 计算局部目标坐标
        robot_pos = self.data.qpos[:2]
        diff_global = self.target_pos_global[:2] - robot_pos
        
        w, x, y, z = quat
        # 四元数转 Yaw 角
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
        
        # ==========================================
        # 🎲 Sim2Real 核心：域随机化 (Domain Randomization)
        # ==========================================
        
        # 1. 随机地面摩擦力 (模拟冰面到橡胶地)
        # 范围：[0.3, 1.5]
        random_friction = np.random.uniform(0.3, 1.5)
        self.model.geom_friction[:] = self.init_friction * random_friction
        
        # 2. 随机身体质量 (模拟电池、电线误差)
        # 范围：[0.8倍, 1.2倍]
        random_mass_scale = np.random.uniform(0.8, 1.2, size=self.model.body_mass.shape)
        self.model.body_mass[:] = self.init_body_mass * random_mass_scale

        mujoco.mj_resetData(self.model, self.data)
        
        # 📍设置出生点 (稍微随机一点高度，防止过拟合)
        self.data.qpos[2] = 0.25 + np.random.uniform(-0.02, 0.02)
        self.data.qpos[7:] = self.stand_pos
        
        # 🎯 随机刷新目标位置 (全方位，更远)
        angle = np.random.uniform(0, 2 * np.pi)
        dist = np.random.uniform(2.0, 5.0)
        self.target_pos_global = np.array([dist * np.cos(angle), dist * np.sin(angle), 0.2])
        self.data.mocap_pos[0] = self.target_pos_global
        
        mujoco.mj_step(self.model, self.data)
        
        self.current_servo_pos = self.stand_pos.copy()
        self.last_action = np.zeros(12)
        self.step_count = 0
        
        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1
        
        # ==========================================
        # 🌪️ Sim2Real 核心：上帝之推 (外力扰动)
        # ==========================================
        # 3% 的概率给躯干一个随机推力，模拟被踢或风吹
        if np.random.rand() < 0.03:
            perturbation = np.random.uniform(-8.0, 8.0, size=3) # 力度加大到 8牛
            perturbation[2] = 0 # 不推 Z 轴
            self.data.xfrc_applied[1, :3] = perturbation
        else:
            self.data.xfrc_applied[1, :3] = 0

        # --- 物理控制 ---
        target_angle = self.stand_pos + action * 0.5
        self.current_servo_pos = target_angle 
        self.data.ctrl[:] = self.current_servo_pos
        
        for _ in range(5): 
            mujoco.mj_step(self.model, self.data)
            
        obs = self._get_obs()
        
        # --- 状态数据 ---
        robot_pos = self.data.qpos[:2]
        dist_to_target = np.linalg.norm(self.target_pos_global[:2] - robot_pos)
        
        vel_x = self.data.sensor("torso_vel").data[0] # 前向速度
        vel_y = self.data.sensor("torso_vel").data[1] # 侧向速度 (也是螃蟹步的元凶)
        height = self.data.qpos[2]
        
        quat = self.data.sensor("torso_quat").data
        # 计算 Z 轴朝向 (0=平, 1=竖, -1=倒)
        up_vec = 2 * (quat[1]*quat[3] - quat[0]*quat[2])
        # 计算 Roll 轴朝向 (防止侧翻)
        roll_vec = 1 - 2*(quat[1]**2 + quat[2]**2)

        # ==========================================
        # 🏆 奖励函数 (终极版)
        # ==========================================
        is_standing = height > 0.13 # 稍微降低站立门槛
        rewards = {}
        
        if is_standing:
            local_target_x = obs[-2]
            local_target_y = obs[-1]
            
            # 1. 对准奖励 (Heading)：必须看着球
            angle_error = np.arctan2(local_target_y, local_target_x)
            alignment_factor = np.exp(-5.0 * (angle_error**2)) # 变窄，要求更准
            
            # 2. 有效速度 (Effective Velocity)：只有对准了，前进才给分
            # 这样它绝对不会横着走，因为横着走 alignment_factor 接近 0
            rewards['tracking'] = vel_x * alignment_factor
            rewards['heading'] = alignment_factor
            
            rewards['alive'] = 1.0
            rewards['close_bonus'] = 1.0 if dist_to_target < 0.5 else 0.0
        else:
            rewards['tracking'] = 0.0
            rewards['heading'] = 0.0
            rewards['alive'] = -2.0 
            rewards['close_bonus'] = 0.0

        # --- 惩罚与约束 ---
        
        # 1. 痛击螃蟹步 (Side Penalty)
        # 只要有侧向速度，就重罚。
        rewards['stability'] = -3.0 * (vel_y ** 2)
        
        # 2. 姿态约束 (Orientation)
        # 只要背部不平 (Pitch > 15度 或 Roll > 15度)，就开始扣分
        pitch_error = np.abs(up_vec)
        roll_error = np.abs(1.0 - roll_vec)
        rewards['orientation'] = -1.0 * (pitch_error**2 + roll_error**2)

        # 3. 动作平滑 (Smoothness)
        # 抑制高频抖动 (Bang-Bang Control)
        rewards['smoothness'] = -0.1 * np.sum((action - self.last_action)**2)
        
        # 4. 能量效率 (Energy)
        # 稍微惩罚关节速度，鼓励“一步到位”而不是“碎步乱动”
        # 但权重很低，防止它为了省力而不动
        rewards['energy'] = -0.005 * np.sum(np.abs(self.data.qvel.flat[6:]))
        
        # 5. 关节限位 (Joint Limit)
        rewards['joint_limit'] = -0.2 * np.sum((self.data.qpos.flat[7:] - self.stand_pos)**2)

        # --- 总分计算 ---
        total_reward = (
            25.0 * rewards['tracking'] +    # 核心动力：往前冲！
            10.0 * rewards['heading'] +     # 核心引导：看准了再冲！
            2.0  * rewards['alive'] +       # 活着就好
            5.0  * rewards['close_bonus'] + # 临门一脚
            2.0  * rewards['stability'] +   # 别横着走 (基础分负很多)
            1.0  * rewards['orientation'] + # 别翻车
            1.0  * rewards['smoothness'] +  # 别发抖
            1.0  * rewards['energy'] +      # 别乱动
            0.5  * rewards['joint_limit']
        )

        # --- 吃到目标 ---
        if dist_to_target < 0.3:
            total_reward += 1000.0 # 大奖
            # 刷新球
            angle = np.random.uniform(0, 2 * np.pi)
            dist = np.random.uniform(2.0, 5.0)
            self.target_pos_global = np.array([dist * np.cos(angle), dist * np.sin(angle), 0.2])
            self.data.mocap_pos[0] = self.target_pos_global

        # --- 死亡判定 ---
        terminated = False
        # 倒地 或 翻车 (Z轴太低 或 背部朝下)
        if height < 0.12 or up_vec > 0.5: 
            total_reward -= 20.0 # 死亡重罚
            terminated = True    

        # 防摆烂: 站着不动扣分
        if self.step_count > 100 and vel_x < 0.05 and is_standing:
            total_reward -= 2.0

        self.last_action = action
        truncated = self.step_count >= self.max_steps
        
        info = {
            "velocity": vel_x,
            "height": height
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
