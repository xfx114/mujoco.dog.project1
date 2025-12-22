import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer

class DogEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, xml_path="dog.xml", render_mode=None, use_sim2real=True, task="chase"):
        super().__init__()
        self.task = task 
        self.render_mode = render_mode
        self.use_sim2real = use_sim2real 
        
        # 1. 加载模型
        try:
            self.model = mujoco.MjModel.from_xml_path(xml_path)
            self.data = mujoco.MjData(self.model)
        except Exception as e:
            print(f"❌ 错误：无法加载 XML 文件 '{xml_path}'")
            raise e
        
        # 保存初始物理参数 (用于 Sim2Real 随机化)
        self.init_body_mass = self.model.body_mass.copy()
        self.init_friction = self.model.geom_friction.copy()
        
        # 2. 动作空间 (12个舵机)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32)
        
        # 3. 观测空间 (36维)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(36,), dtype=np.float32)
        
        self.viewer = None
        self.step_count = 0
        self.max_steps = 2000 
        
        # 标准站立姿态
        self.stand_pos = np.array([0.0, 0.3, -0.6] * 4)
        self.current_servo_pos = self.stand_pos.copy()
        self.last_action = np.zeros(12)
        self.target_pos_global = np.array([2.0, 0.0, 0.2])
        
        # 🔥 新增：速度指令 [前进速度(m/s), 转向速度(rad/s)]
        # 用于 walk 任务
        self.commands = np.zeros(2) 

    def _get_obs(self):
        qpos = self.data.qpos.flat[7:] 
        qvel = self.data.qvel.flat[6:] 
        quat = self.data.sensor("torso_quat").data
        vel = self.data.sensor("torso_vel").data
        gyro = self.data.sensor("torso_gyro").data
        
        # 🔥 根据任务类型切换“眼睛”看到的数据
        if self.task == "walk":
            # 走路任务：看指令 (我想去多快)
            target_obs = self.commands 
        else:
            # 追球/坐下/站立任务：看目标 (球在哪)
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
        
        # --- Sim2Real 地形处理 ---
        # 只有在不需要精确控制环境的任务中启用地形 (走路/追球)
        # 坐下/站立为了训练效率，可以暂时忽略地形
        if self.task in ["walk", "chase"]:
             hfield_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_HFIELD, "terrain_map")
             if hfield_id != -1: 
                 start_idx = self.model.hfield_adr[hfield_id]
                 nrow = self.model.hfield_nrow[hfield_id]
                 ncol = self.model.hfield_ncol[hfield_id]
                 
                 # 生成随机凹凸 (0 ~ 5cm) -> 优化：为了走直线，这里把地形改平一点 (0.05)，防止地形干扰训练初期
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

        # --- Sim2Real 参数随机化 ---
        if self.use_sim2real:
            random_friction = np.random.uniform(0.5, 1.5)
            self.model.geom_friction[:] = self.init_friction * random_friction
            
            random_mass_scale = np.random.uniform(0.9, 1.2, size=self.model.body_mass.shape)
            self.model.body_mass[:] = self.init_body_mass * random_mass_scale
        else:
            self.model.geom_friction[:] = self.init_friction
            self.model.body_mass[:] = self.init_body_mass

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = 0.35 + np.random.uniform(-0.01, 0.01)
        self.data.qpos[7:] = self.stand_pos
        
        # 🔥 根据任务初始化目标/指令
        if self.task == "walk":
            # 优化初始逻辑：初始时刻 50% 概率直接静止，50% 概率走绝对直线
            if np.random.rand() < 0.5:
                self.commands[:] = 0.0
            else:
                self.commands = np.array([np.random.uniform(0.3, 0.8), 0.0])
        else:
            # 追球/坐下/站立：随机生成球的位置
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
        
        # 扰动 (上帝之推)
        if self.use_sim2real and np.random.rand() < 0.03:
            perturbation = np.random.uniform(-5.0, 5.0, size=3); perturbation[2] = 0 
            self.data.xfrc_applied[1, :3] = perturbation
        else:
            self.data.xfrc_applied[1, :3] = 0

        # 物理控制步进
        target_angle = self.stand_pos + action * 0.5
        self.current_servo_pos = target_angle 
        self.data.ctrl[:] = self.current_servo_pos
        
        for _ in range(5): 
            mujoco.mj_step(self.model, self.data)
            
        obs = self._get_obs()
        
        # 获取状态数据
        vel_x = self.data.sensor("torso_vel").data[0]
        vel_y = self.data.sensor("torso_vel").data[1]
        gyro_z = self.data.sensor("torso_gyro").data[2]
        height = self.data.qpos[2]
        
        quat = self.data.sensor("torso_quat").data
        up_vec = 1.0 - 2.0 * (quat[1]**2 + quat[2]**2)
        
        rewards = {}
        total_reward = 0.0
        

       # various model
        if self.task == "walk":
            target_vx = self.commands[0]
            target_yaw = self.commands[1]
            
            # 1. 速度跟踪 (大幅提高精度要求，系数从2.0提升到10.0)
            rewards['tracking_vx'] = np.exp(-10.0 * (vel_x - target_vx)**2)
            rewards['tracking_yaw'] = np.exp(-10.0 * (gyro_z - target_yaw)**2)
            
            # 2. 稳定性 (横向速度必须接近0，提高走直线的约束，系数提升到50.0)
            rewards['stability_y'] = np.exp(-50.0 * (vel_y)**2)
            
            # 3. 动作平滑 (减少抖动)
            rewards['smoothness'] = -0.05 * np.sum((action - self.last_action)**2)

            rewards['alive'] = 1.0
            
            # 4. 能量与静止逻辑
            energy_cost = np.sum(np.abs(self.data.qvel.flat[6:]))
            
            # 如果指令是静止 (速度趋近0)
            if np.linalg.norm(self.commands) < 0.01:
                rewards['energy'] = -0.1 * energy_cost # 静止时重罚乱动
                # 额外奖励绝对静止
                if energy_cost < 0.5 and abs(vel_x) < 0.02:
                    rewards['still_bonus'] = 2.0
                else:
                    rewards['still_bonus'] = 0.0
            else:
                rewards['energy'] = -0.005 * energy_cost
                rewards['still_bonus'] = 0.0
            
            # 防翻车 (提高姿态要求)
            rewards['upright'] = 1.0 if up_vec > 0.8 else 0.0

            total_reward = (
                15.0 * rewards['tracking_vx'] + 
                12.0 * rewards['tracking_yaw'] +
                5.0  * rewards['stability_y'] +
                1.0  * rewards['alive'] +
                2.0  * rewards['smoothness'] + # 加入平滑权重
                1.0  * rewards['energy'] +
                1.0  * rewards['still_bonus']
            )
            
            # 定时更换指令 (Curriculum: 课程学习)
            if self.step_count % 300 == 0:
                # 概率分布: 30%静止, 40%直线, 30%转弯
                mode = np.random.choice(["stop", "straight", "turn"], p=[0.3, 0.4, 0.3])
                
                if mode == "stop":
                    self.commands[:] = 0.0
                elif mode == "straight":
                    self.commands[0] = np.random.uniform(0.3, 1.0)
                    self.commands[1] = 0.0 # 强制 Yaw 为 0，特训走直线
                else:
                    self.commands[0] = np.random.uniform(-0.5, 1.0)
                    self.commands[1] = np.random.uniform(-1.0, 1.0)

        
        elif self.task == "chase":
            robot_pos = self.data.qpos[:2]
            dist_to_target = np.linalg.norm(self.target_pos_global[:2] - robot_pos)
            is_standing = height > 0.15
            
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

        # --- 任务 C: 坐下 (Sit) [最终强力版] ---
        elif self.task == "sit":
            # 1. 定义目标关节角度 (标准坐姿)
            # 前腿 (FL, FR): 伸直支撑 (Hip=0.2, Knee=-0.4)
            target_front = np.array([0.0, 0.2, -0.4]) 
            # 后腿 (BL, BR): 彻底折叠 (Hip=0.3, Knee=-1.5) -> 膝盖弯到底
            target_back  = np.array([0.0, 0.3, -1.5]) 
            
            sit_pose_target = np.concatenate([target_front, target_front, target_back, target_back])
            
            # 2. 计算姿态误差
            current_qpos = self.data.qpos.flat[7:]
            joint_error = np.sum(np.abs(current_qpos - sit_pose_target))
            
            # --- 关键修改点 ---
            
            # [核心] 姿态奖励：指数非常陡峭，逼它必须极度接近目标
            rewards['sit_posture'] = np.exp(-3.0 * joint_error) 
            
            # [辅助] 屁股高度惩罚：如果屁股太高(>0.15)，直接给大负分！
            # 这一招最管用，逼它必须把屁股挪到地面附近
            hip_height = self.data.xpos[4, 2] # 获取后腿髋关节的全局 Z 坐标 (大约索引4和7)
            # 简单起见，我们直接用躯干高度来约束
            # 站立时高度约 0.28，坐下时应低于 0.18
            height_penalty = 0.0
            if height > 0.13: 
                height_penalty = -5.0 * (height - 0.20) # 越高扣分越狠
            
            # [辅助] 静止奖励
            qvel = self.data.qvel.flat[6:]
            rewards['stillness'] = -1.0 * (vel_x**2 + vel_y**2) - 0.05 * np.sum(qvel**2)
            
            # [辅助] 防侧翻 (正向激励)
            rewards['upright'] = up_vec 
            
            # [基础] 活着 (权重降低，防止它为了混这个分而不敢动)
            rewards['alive'] = 0.5 

            # 总分计算
            total_reward = (
                20.0 * rewards['sit_posture'] +  # 权重极大！
                1.0  * rewards['stillness'] +
                -3.0  * rewards['upright'] +
                1.0  * rewards['alive'] +
                1.0  * height_penalty            # 新增高度惩罚
            )

        # --- 任务 D: 站立 (Stand) ---
        elif self.task == "stand":
            height_error = (height - 0.35)**2
            rewards['stand_posture'] = np.exp(-20.0 * height_error)
            rewards['stillness'] = -2.0 * (vel_x**2 + vel_y**2)
            rewards['upright'] = up_vec
            rewards['alive'] = 1.0

            total_reward = (
                10.0 * rewards['stand_posture'] + 
                2.0 * rewards['upright'] + 
                1.0 * rewards['stillness'] +
                1.0 * rewards['alive']
            )

        # --- 通用处理 ---
        # 只有追球任务才需要刷新球的位置
        if self.task == "chase":
            robot_pos = self.data.qpos[:2]
            dist_to_target = np.linalg.norm(self.target_pos_global[:2] - robot_pos)
            if dist_to_target < 0.3:
                total_reward += 50.0
                angle = np.random.uniform(0, 2 * np.pi)
                dist = np.random.uniform(2.0, 5.0)
                self.target_pos_global = np.array([dist * np.cos(angle), dist * np.sin(angle), 0.2])
                self.data.mocap_pos[0] = self.target_pos_global

        terminated = False
        # 坐下任务允许高度低，所以放宽死亡判定
        min_height = 0.08 if self.task == "sit" else 0.06
        
        if height < min_height or up_vec < 0.5: 
            total_reward -= 20.0 
            terminated = True    

        if self.task == "chase" and self.step_count > 100 and vel_x < 0.05 and height > 0.15:
            total_reward -= 1.0

        self.last_action = action
        truncated = self.step_count >= self.max_steps
        info = info = {
            "velocity": vel_x,
            "height": height,
            "up_vec": up_vec,      # <--- 新增这行，实时监控姿态
            "reward": total_reward # (可选) 顺便看看这一步得了多少分
        }
        
        return obs, total_reward, terminated, truncated, info

    def render(self):
        if self.viewer is None: 
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()
    def close(self):
        if self.viewer: 
            self.viewer.close(); self.viewer = None