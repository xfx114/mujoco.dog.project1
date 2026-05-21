import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import cv2
import mediapipe as mp

class DogPoseVisionNode(Node):
    def __init__(self):
        super().__init__('dog_pose_vision')
        self.publisher_ = self.create_publisher(String, '/dog_cmd', 10)
        self.timer = self.create_timer(0.05, self.timer_callback) 

        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils 
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,  
            min_detection_confidence=0.7, 
            min_tracking_confidence=0.5
        )

        self.camera_id = 0 
        self.cap = cv2.VideoCapture(self.camera_id)
        self.get_logger().info('🧍 全身体感指挥官已上线！(已修复叉腰误判与防抖保护)')

        self.current_cmd = "stand"
        self.cmd_buffer = []

    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret: return

        # 镜像翻转
        frame = cv2.flip(frame, 1)
        results = self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        raw_cmd = "stand" 

        if results.pose_landmarks:
            # 绘制骨架
            self.mp_draw.draw_landmarks(frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
            
            lm = results.pose_landmarks.landmark
            
            # 映射关节点 (镜像后：屏幕左侧=用户的右肢，屏幕右侧=用户的左肢)
            sl_shoulder = lm[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            sr_shoulder = lm[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            sl_elbow    = lm[self.mp_pose.PoseLandmark.RIGHT_ELBOW]
            sr_elbow    = lm[self.mp_pose.PoseLandmark.LEFT_ELBOW]
            sl_wrist    = lm[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            sr_wrist    = lm[self.mp_pose.PoseLandmark.LEFT_WRIST]
            sl_hip      = lm[self.mp_pose.PoseLandmark.RIGHT_HIP]
            sr_hip      = lm[self.mp_pose.PoseLandmark.LEFT_HIP]
            sl_knee     = lm[self.mp_pose.PoseLandmark.RIGHT_KNEE]
            sr_knee     = lm[self.mp_pose.PoseLandmark.LEFT_KNEE]

            # 辅助函数：防止身体出画时产生“幽灵坐标”乱触发
            def is_visible(landmark):
                return landmark.visibility > 0.5

            # ================= 动作计算逻辑 =================
            
            # 1. 判断深蹲 (Sit): 臀部接近膝盖高度
            is_squatting = False
            if is_visible(sl_hip) and is_visible(sl_knee) and is_visible(sr_hip) and is_visible(sr_knee):
                if sl_hip.y > sl_knee.y - 0.1 or sr_hip.y > sr_knee.y - 0.1:
                    is_squatting = True

            # 2. 判断双手高举 (Chase): 手腕远高于肩膀
            both_arms_up = False
            if is_visible(sl_wrist) and is_visible(sr_wrist) and is_visible(sl_shoulder):
                if sl_wrist.y < sl_shoulder.y - 0.2 and sr_wrist.y < sr_shoulder.y - 0.2:
                    both_arms_up = True

            # 3. 判断双手叉腰 (Walk): 修复版 -> 手腕在臀部附近 + 手肘向外扩
            hands_on_hips = False
            if is_visible(sl_wrist) and is_visible(sr_wrist) and is_visible(sl_hip) and is_visible(sl_elbow) and is_visible(sr_elbow):
                wrist_near_hip = abs(sl_wrist.y - sl_hip.y) < 0.2 and abs(sr_wrist.y - sr_hip.y) < 0.2
                elbows_out = sl_elbow.x < sl_shoulder.x - 0.05 and sr_elbow.x > sr_shoulder.x + 0.05
                if wrist_near_hip and elbows_out:
                    hands_on_hips = True

            # 4. 判断左右臂平举 (Turn Left / Right)
            left_arm_out = False
            right_arm_out = False
            if is_visible(sl_wrist) and is_visible(sl_shoulder):
                left_arm_out = abs(sl_wrist.y - sl_shoulder.y) < 0.2 and sl_wrist.x < sl_shoulder.x - 0.15
            
            if is_visible(sr_wrist) and is_visible(sr_shoulder):
                right_arm_out = abs(sr_wrist.y - sr_shoulder.y) < 0.2 and sr_wrist.x > sr_shoulder.x + 0.15

            # === 动作判定树 (优先级排序) ===
            if both_arms_up:
                raw_cmd = "chase"       # 双手高举 -> 追球跑
            elif is_squatting:
                raw_cmd = "sit"         # 深蹲 -> 坐下
            elif hands_on_hips:
                raw_cmd = "walk"        # 叉腰(且手肘外扩) -> 巡逻散步
            elif left_arm_out and not right_arm_out:
                raw_cmd = "turn_left"   # 仅左臂平举 -> 左转
            elif right_arm_out and not left_arm_out:
                raw_cmd = "turn_right"  # 仅右臂平举 -> 右转
            else:
                raw_cmd = "stand"       # 默认 -> 站立

        # === 连续帧防抖滤波 (滑动窗口机制) ===
        self.cmd_buffer.append(raw_cmd)
        if len(self.cmd_buffer) > 5:
            self.cmd_buffer.pop(0)

        # 只有连续 5 帧识别出同一个动作，才确认为最终指令
        if self.cmd_buffer.count(self.cmd_buffer[0]) == len(self.cmd_buffer):
            self.current_cmd = self.cmd_buffer[0]

        # 发布 ROS 2 指令
        cmd_msg = String()
        cmd_msg.data = self.current_cmd
        self.publisher_.publish(cmd_msg)

        # === UI 动态反馈 ===
        color_map = {
            "chase": (0, 0, 255), "sit": (255, 0, 0), "stand": (0, 255, 0),
            "walk": (0, 255, 255), "turn_left": (255, 0, 255), "turn_right": (255, 128, 0)
        }
        text_color = color_map.get(self.current_cmd, (255, 255, 255))
        
        cv2.putText(frame, f"POSE CMD: {self.current_cmd.upper()}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, text_color, 3)

        cv2.imshow('Dog Pose Commander', frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = DogPoseVisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()