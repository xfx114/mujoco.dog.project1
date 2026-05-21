import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import cv2
import mediapipe as mp

class DogVisionNode(Node):
    def __init__(self):
        super().__init__('dog_vision')
        self.publisher_ = self.create_publisher(String, '/dog_cmd', 10)
        self.timer = self.create_timer(0.05, self.timer_callback) 

        # 载入 Mediapipe Hands
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        # 摄像头
        self.camera_id = 0 
        self.cap = cv2.VideoCapture(self.camera_id)
        self.get_logger().info('✋ 手势体感指挥官已升级！(支持左右转和散步)')

        # 防抖
        self.current_cmd = "stand"
        self.cmd_buffer = []

    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret: return

        # 镜像翻转，像照镜子一样
        frame = cv2.flip(frame, 1)
        results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        raw_cmd = "stand" # 默认判定

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # 绘制骨架
                self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                lm = hand_landmarks.landmark
                
                # 获取关键手指的 指尖(Tip) 和 指节(MCP/PIP)
                index_tip = lm[8]
                index_mcp = lm[5]  # 食指指根
                
                middle_tip = lm[12]
                middle_pip = lm[10]
                
                ring_tip = lm[16]
                ring_pip = lm[14]
                
                pinky_tip = lm[20]
                pinky_pip = lm[18]

                # 基础判定：中指、无名指、小拇指是否向上伸直
                middle_is_open = middle_tip.y < middle_pip.y
                ring_is_open = ring_tip.y < ring_pip.y
                pinky_is_open = pinky_tip.y < pinky_pip.y

                # 核心改进：计算食指的方向向量 (从指根到指尖)
                idx_dx = index_tip.x - index_mcp.x
                idx_dy = index_tip.y - index_mcp.y

                # === 逻辑判定树 ===
                
                # 1. 如果四个手指全张开 -> 散步 (Walk)
                if middle_is_open and ring_is_open and pinky_is_open and idx_dy < -0.05:
                    raw_cmd = "walk"
                
                # 2. 判断食指主要朝向是水平还是垂直
                elif abs(idx_dx) > abs(idx_dy): 
                    # 水平方向主导 (左右转)
                    if idx_dx < -0.06:
                        raw_cmd = "turn_left"  # 食指指向屏幕左侧
                    elif idx_dx > 0.06:
                        raw_cmd = "turn_right" # 食指指向屏幕右侧
                        
                else:
                    # 垂直方向主导 (坐下/追球/站立)
                    if idx_dy < -0.06: # 食指明确朝上
                        if middle_is_open:
                            raw_cmd = "sit"    # 剪刀手=坐
                        else:
                            raw_cmd = "chase"  # 仅食指朝上=追球
                    else:
                        raw_cmd = "stand"      # 没伸直或握拳=站立

        # === 连续帧防抖滤波 ===
        self.cmd_buffer.append(raw_cmd)
        if len(self.cmd_buffer) > 5:  # 稍微增大了一点缓冲池让切换更平滑
            self.cmd_buffer.pop(0)

        # 检查缓冲区是否全是相同的指令
        if self.cmd_buffer.count(self.cmd_buffer[0]) == len(self.cmd_buffer):
            self.current_cmd = self.cmd_buffer[0]

        # 发送真正确认的指令到 ROS 2 网络
        cmd_msg = String()
        cmd_msg.data = self.current_cmd
        self.publisher_.publish(cmd_msg)

        # === 大字报 UI 反馈 ===
        color_map = {
            "chase": (0, 0, 255), "sit": (255, 0, 0), "stand": (0, 255, 0),
            "walk": (0, 255, 255), "turn_left": (255, 0, 255), "turn_right": (255, 128, 0)
        }
        text_color = color_map.get(self.current_cmd, (255, 255, 255))
        
        cv2.putText(frame, f"HAND CMD: {self.current_cmd.upper()}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, text_color, 3)

        cv2.imshow('Dog Vision Commander', frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = DogVisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()