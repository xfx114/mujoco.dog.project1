import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer

class DogEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    # 🔥【修改 1】增加 use_sim2real 开关，默认 True (训练时用)
    def __init__(self, xml_path="dog.xml", render_mode=None, use_sim2real=True):
        super().__init__()
        self.render_mode = render_mode
        self.use_sim2real = use_sim2real # 保存开关状态
        
        # 1. 加载模型
        try:
            self.model = mujoco.MjModel.from_xml_path(xml_path)
            self.data = mujoco.MjData(self.model)
        except Exception as e:
            print(f"❌ 错误：无法加载 XML 文件 '{xml_path}'")
            raise e
        
        # 保存初始物理参数
        self.init_body_mass = self.model.body_mass.copy()
        self.init_friction = self.model.geom_friction.copy()
        
        # 2. 动作空间
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32)
        
        # 3. 观测空间
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(36,), dtype=np.float32)
        
        self.viewer = None
        self.step_count = 0
        self.max_steps = 2000 
        
        self.stand_pos = np.array([0.0, 0.3, -0.6] * 4)
        self.current_servo_pos = self.stand_pos.copy()
        self.last_action = np.zeros(12)
        self.target_pos_global = np.array([2.0, 0.0, 0.2])

    def _get_obs(self):
        qpos = self.data.qpos.flat[7:] 
        qvel = self.data.qvel.flat[6:] 
        quat = self.data.sensor("torso_quat").data
        vel = self.data.sensor("torso_vel").data
        gyro = self.data.sensor("torso_gyro").data
        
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
        
        # --- 地形处理 ---
        hfield_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_HFIELD, "terrain_map")
        if hfield_id != -1: 
            start_idx = self.model.hfield_adr[hfield_id]
            nrow = self.model.hfield_nrow[hfield_id]
            ncol = self.model.hfield_ncol[hfield_id]
            
            random_terrain = np.random.uniform(0, 0.05, size=(nrow * ncol,))
            center_x, center_y = nrow // 2, ncol // 2
            for i in range(nrow):
                for j in range(ncol):
                    if (i - center_x)**2 + (j - center_y)**2 < 100:
                         random_terrain[i*ncol + j] = 0
            
            self.model.hfield_data[start_idx : start_idx + nrow*ncol] = random_terrain
            if self.viewer and hasattr(self.viewer, 'context'):
                try: mujoco.mjr_uploadHField(self.model, self.viewer.context, hfield_id)
                except: pass

        # ==========================================
        # 🔥【修改 2】根据开关决定是否随机化参数
        # ==========================================
        if self.use_sim2real:
            # 开启模式：随机摩擦 + 随机质量
            random_friction = np.random.uniform(0.5, 1.5)
            self.model.geom_friction[:] = self.init_friction * random_friction
            
            random_mass_scale = np.random.uniform(0.9, 1.2, size=self.model.body_mass.shape)
            self.model.body_mass[:] = self.init_body_mass * random_mass_scale
        else:
            # 关闭模式：恢复出厂设置 (非常重要！否则会残留上一次的随机值)
            self.model.geom_friction[:] = self.init_friction
            self.model.body_mass[:] = self.init_body_mass

        mujoco.mj_resetData(self.model, self.data)
        
        self.data.qpos[2] = 0.35 + np.random.uniform(-0.01, 0.01)
        self.data.qpos[7:] = self.stand_pos
        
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
        # 🔥【修改 3】根据开关决定是否推它
        # ==========================================
        if self.use_sim2real and np.random.rand() < 0.03:
            perturbation = np.random.uniform(-8.0, 8.0, size=3) 
            perturbation[2] = 0 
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
        
        # --- 状态获取 ---
        robot_pos = self.data.qpos[:2]
        dist_to_target = np.linalg.norm(self.target_pos_global[:2] - robot_pos)
        
        vel_x = self.data.sensor("torso_vel").data[0]
        vel_y = self.data.sensor("torso_vel").data[1]
        height = self.data.qpos[2]
        
        quat = self.data.sensor("torso_quat").data
        up_vec = 2 * (quat[1]*quat[3] - quat[0]*quat[2]) 
        
        # --- 奖励 ---
        is_standing = height > 0.15
        rewards = {}
        
        if is_standing:
            local_target_x = obs[-2]
            local_target_y = obs[-1]
            angle_error = np.arctan2(local_target_y, local_target_x)
            alignment_factor = np.exp(-5.0 * (angle_error**2)) 
            
            rewards['tracking'] = vel_x * alignment_factor
            rewards['heading'] = alignment_factor
            rewards['alive'] = 1.0
            rewards['close_bonus'] = 1.0 if dist_to_target < 0.5 else 0.0
        else:
            rewards['tracking'] = 0.0
            rewards['heading'] = 0.0
            rewards['alive'] = -2.0 
            rewards['close_bonus'] = 0.0

        rewards['stability'] = -3.0 * (vel_y ** 2) 
        pitch_error = np.abs(up_vec)
        if pitch_error < 0.2: rewards['orientation'] = 0 
        else: rewards['orientation'] = -5.0 * (pitch_error - 0.2)**2
        rewards['smoothness'] = -0.1 * np.sum((action - self.last_action)**2)
        rewards['energy'] = -0.005 * np.sum(np.abs(self.data.qvel.flat[6:]))
        rewards['joint_limit'] = -0.2 * np.sum((self.data.qpos.flat[7:] - self.stand_pos)**2)

        total_reward = (
            25.0 * rewards['tracking'] + 
            10.0 * rewards['heading'] + 
            2.0  * rewards['alive'] + 
            5.0  * rewards['close_bonus'] +
            2.0  * rewards['stability'] + 
            1.0  * rewards['orientation'] +
            1.0  * rewards['smoothness'] + 
            1.0  * rewards['energy'] +
            0.5  * rewards['joint_limit']
        )

        if dist_to_target < 0.3:
            total_reward += 50.0
            angle = np.random.uniform(0, 2 * np.pi)
            dist = np.random.uniform(2.0, 5.0)
            self.target_pos_global = np.array([dist * np.cos(angle), dist * np.sin(angle), 0.2])
            self.data.mocap_pos[0] = self.target_pos_global

        terminated = False
        if height < 0.10 or up_vec > 0.5: 
            total_reward -= 20.0 
            terminated = True    
        if self.step_count > 100 and vel_x < 0.05 and is_standing:
            total_reward -= 1.0

        self.last_action = action
        truncated = self.step_count >= self.max_steps
        info = {"velocity": vel_x, "height": height}
        return obs, total_reward, terminated, truncated, info

    def render(self):
        if self.viewer is None: 
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()
    def close(self):
        if self.viewer: 
            self.viewer.close(); self.viewer = None