import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import time
import pyttsx3
import threading
from queue import Queue


# 语音播报类，使用线程安全的队列管理播报任务，由于之前出现一播放语音视频就停止的情况，检查发现是单线程和多线程控制冲突，因此这边改语音播报模块为多线程
class VoiceAssistant:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 180)
        self.queue = Queue()
        self.thread = threading.Thread(target=self._process_queue, daemon=True)
        self.thread.start()
        self._init_voice()

    def _init_voice(self):
        # 设置中文语音
        voices = self.engine.getProperty('voices')
        for voice in voices:
            if 'zh' in voice.id or 'chinese' in voice.name.lower():
                self.engine.setProperty('voice', voice.id)
                break

    def _process_queue(self):
        while True:
            text = self.queue.get()
            if text is None:
                break
            self.engine.say(text)
            self.engine.runAndWait()
            self.queue.task_done()

    def speak(self, text):
        self.queue.put(text)

    def stop(self):
        self.queue.put(None)
        self.thread.join()


# 类别中英文映射
LABEL_MAP = {
    'smoke': '吸烟',
    'drink': '喝水',
    'phone': '接打电话'
}

DISTRACTION_CLASSES = list(LABEL_MAP.keys())

# 记录状态
distraction_start_time1 = defaultdict(lambda: None)
already_warned = defaultdict(lambda: False)
distracted_labels_to_display = set()

# 加载本地训练好的模型
model = YOLO('E:\\Projectsyolo\\ultralytics-main\\runs\\best.pt')  # 训练好的yolo模型，这边需要替换自己文件夹保存的位置路径

# 初始化 MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=1,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

# 定义眼睛关键点的索引
# 左眼关键点
LEFT_EYE_CENTER = 468  # 左眼中心
LEFT_EYE_LEFT = 33  # 左眼左边缘
LEFT_EYE_RIGHT = 133  # 左眼右边缘
LEFT_EYE_TOP = 159  # 左眼上边缘
LEFT_EYE_BOTTOM = 145  # 左眼下边缘

# 右眼关键点
RIGHT_EYE_CENTER = 473  # 右眼中心
RIGHT_EYE_LEFT = 362  # 右眼左边缘
RIGHT_EYE_RIGHT = 263  # 右眼右边缘
RIGHT_EYE_TOP = 386  # 右眼上边缘
RIGHT_EYE_BOTTOM = 374  # 右眼下边缘

# 定义用于姿态估计的3D人脸模型点，这是通用的人体面部模型
face_3d = np.array([
    [0.0, 0.0, 0.0],  # 鼻尖 (4)
    [0.0, -330.0, -65.0],  # 下巴 (152)
    [-225.0, 170.0, -135.0],  # 左眼左角 (33)
    [225.0, 170.0, -135.0],  # 右眼右角 (263)
    [-150.0, -150.0, -125.0],  # 左嘴角 (61)
    [150.0, -150.0, -125.0]  # 右嘴角 (291)
], dtype=np.float64)

# 定义行为类别和对应的颜色
BEHAVIOR_COLORS = {
    'smoke': (0, 0, 255),  # 红色
    'drink': (255, 165, 0),  # 橙色
    'phone': (128, 0, 128)  # 紫色
}

# 相机参数（使用默认值)
focal_length = 1000.0  # 焦距
center = (640, 360)  # 图像中心点
camera_matrix = np.array(
    [[focal_length, 0, center[0]],
     [0, focal_length, center[1]],
     [0, 0, 1]], dtype=np.float64
)
dist_coeffs = np.zeros((4, 1))  # 假设没有镜头畸变

# 视觉分心检测参数
EYE_DISTRACTED_THRESHOLD = 0.6  # 原本设置为1s，但是由于转头时角度跳动问题，因此设置为0.6s，缩短时间减少误报
TURNLEFT_HEAD_THRESHOLD = -0.15  # 左转头阈值
TURNRIGHT_HEAD_THRESHOLD = 0.15  # 右转头阈值

# 眼部中心点偏移检测参数
EYE_MOVEMENT_THRESHOLD = 22  # 眼部中心点偏移阈值（像素）
EYE_MOVEMENT_INTERVAL = 1.0  # 记录中心点时间间隔（秒）
TURN_COUNT_THRESHOLD = 8  # 转头次数阈值

# 初始化视觉分心相关状态变量
current_state = "normal"  # 当前头部状态
state_start_time = time.time()  # 状态开始时间
is_distracted = False  # 是否分心
already_warned0 = False  # 头部转动报警标志

# 眼部转头检测状态
previous_eye_center = None  # 1秒前的双眼中心点
previous_eye_time = 0  # 1秒前的时间
turn_count = 0  # 转头次数计数器
already_warned_turn = False  # 转头报警标志
WARNING_COOLDOWN = 10  # 警告冷却时间（秒）
last_warning_time = 0  # 最后一次警报时间

# 初始化语音助手
voice_assistant = VoiceAssistant()


# 定义语音播报函数，使用多线程队列
def speakwarning(text):
    voice_assistant.speak(text)


# 打开摄像头
cap = cv2.VideoCapture(0)

while cap.isOpened():
    flag, image = cap.read()
    if not flag:
        print("failed to read！")
        continue

    # 转换为RGB格式（MediaPipe需要RGB格式）
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 处理图像(从图像中得到关键点信息）
    results = face_mesh.process(image_rgb)

    current_time = time.time()

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, num = image.shape  # num表示通道数，这里是3

            # 获取2D关键点
            face_2d = np.array([
                [face_landmarks.landmark[4].x * w, face_landmarks.landmark[4].y * h],  # 鼻尖
                [face_landmarks.landmark[152].x * w, face_landmarks.landmark[152].y * h],  # 下巴
                [face_landmarks.landmark[33].x * w, face_landmarks.landmark[33].y * h],  # 左眼左角
                [face_landmarks.landmark[263].x * w, face_landmarks.landmark[263].y * h],  # 右眼右角
                [face_landmarks.landmark[61].x * w, face_landmarks.landmark[62].y * h],  # 左嘴角
                [face_landmarks.landmark[291].x * w, face_landmarks.landmark[292].y * h]  # 右嘴角
            ], dtype=np.float64)

            # 求姿态
            success, rvec, tvec = cv2.solvePnP(face_3d, face_2d, camera_matrix, dist_coeffs)
            if success:
                # 旋转向量转旋转矩阵
                rotation_matrix, _ = cv2.Rodrigues(rvec)
                pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])  # 计算pitch角
                yaw = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])  # 计算Yaw角
                roll = np.arcsin(-rotation_matrix[2, 0])  # 计算roll角

                # 将弧度转换为度数
                if pitch < 0:
                    pitch = np.pi + np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
                else:
                    pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2]) - np.pi

                roll = np.degrees(roll) + 5
                if yaw < 0:
                    yaw = np.pi + np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0]) - 3
                else:
                    yaw = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0]) - np.pi + 3

                # 显示角度
                cv2.putText(image, f"Pitch: {pitch:.2f}", (500, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(image, f"Yaw: {yaw:.2f}", (500, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(image, f"Roll: {roll:.2f}", (500, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # 计算双眼中心点
                left_eye_center = (
                    int(face_landmarks.landmark[LEFT_EYE_CENTER].x * w),
                    int(face_landmarks.landmark[LEFT_EYE_CENTER].y * h)
                )
                right_eye_center = (
                    int(face_landmarks.landmark[RIGHT_EYE_CENTER].x * w),
                    int(face_landmarks.landmark[RIGHT_EYE_CENTER].y * h)
                )
                current_eye_center = (
                    (left_eye_center[0] + right_eye_center[0]) // 2,
                    (left_eye_center[1] + right_eye_center[1]) // 2
                )

                # 绘制当前双眼中心点
                cv2.circle(image, current_eye_center, 3, (0, 255, 0), -1)
                move = 0

                # 眼部中心点偏移与转头检测
                if previous_eye_center is not None:
                    # 计算水平偏移量（镜像关系：左移判定为右转，右移判定为左转）
                    move = current_eye_center[0] - previous_eye_center[0]
                    print(f"水平偏移量: {move}")

                # 只有在首次检测或超过时间间隔时才更新基准点
                if previous_eye_center is None or (current_time - previous_eye_time >= EYE_MOVEMENT_INTERVAL):
                    previous_eye_center = current_eye_center
                    previous_eye_time = current_time
                    print(f"已刷新初始双眼中心点：{previous_eye_center}")

                    new_eye_move_state = "normal"
                    # 判断转头方向并计数                        # 左移判定为右转，右移判定为左转
                    if move < - EYE_MOVEMENT_THRESHOLD:
                        turn_count += 1
                        new_eye_move_state = "right"
                    if move > EYE_MOVEMENT_THRESHOLD:
                        turn_count += 1
                        new_eye_move_state = "left"
                        print(f"检测到{new_eye_move_state}，转头次数: {turn_count}")

                        # 当次数超过阈值时触发报警
                    if turn_count >= TURN_COUNT_THRESHOLD and not already_warned_turn:
                        speakwarning("监测到左顾右盼行为，请司机专心开车 注意安全")
                        already_warned_turn = True
                        last_warning_time = current_time  # 记录最后一次警报时间
                        turn_count = 0  # 重置计数器
                    if already_warned_turn and (current_time - last_warning_time > WARNING_COOLDOWN):
                        already_warned_turn = False
                        print("警报冷却期结束，可再次触发")

                    eye_move_state = new_eye_move_state
                    eye_move_start_time = current_time

                    eye_move_duration = current_time - eye_move_start_time

                    # 显示双眼移动状态
                    cv2.putText(image, f"Eye Move: {eye_move_state} ({eye_move_duration:.1f}s)", (10, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

                # 检测头部转向状态 - 使用优先级判断
                new_state = "normal"
                state_text = ""
                state_color = (0, 0, 255)

                # 优先级顺序：左右转头
                if yaw > TURNRIGHT_HEAD_THRESHOLD:
                    new_state = "rightturn"
                    state_text = "rightturn"
                    state_position = (10, 110)
                elif yaw < TURNLEFT_HEAD_THRESHOLD:
                    new_state = "leftturn"
                    state_text = "leftturn"
                    state_position = (10, 110)

                # 如果检测到非normal状态，显示相应的文本
                if new_state != "normal":
                    cv2.putText(image, state_text, state_position,
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)

                # 更新状态和持续时间
                if new_state != current_state:
                    current_state = new_state
                    state_start_time = time.time()
                    is_distracted = False  # 状态改变，重置分心标志
                    already_warned0 = False  # 重置语音警告标志

                # 计算状态持续时间
                state_duration = current_time - state_start_time

                # 显示当前状态和持续时间（用于调试）
                cv2.putText(image, f"State: {current_state} ({state_duration:.1f}s)", (10, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                cv2.putText(image, f"number: {turn_count}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                cv2.putText(image, f"Eye Move: {eye_move_state} ({eye_move_duration:.1f}s)", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                # 检测是否分心
                if current_state in ["rightturn", "leftturn"]:
                    if state_duration >= EYE_DISTRACTED_THRESHOLD:
                        if not is_distracted:
                            is_distracted = True

                        # 显示分心警告文本
                        cv2.putText(image, "eye-distracted", (10, 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                        # 只在首次满足分心条件时进行语音播报
                        if not already_warned0:
                            direction_text = "向右" if current_state == "rightturn" else "向左"
                            text = f"检测到{direction_text}转头行为，请司机注意驾驶安全"
                            speakwarning(text)
                            already_warned0 = True

            # 绘制头部矩形框
            face_points = np.array([(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark])
            x, y, w_box, h_box = cv2.boundingRect(face_points)
            cv2.rectangle(image, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
            cv2.putText(image, "head", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # 左眼关键点和绘制代码（略，与原代码相同）
            left_points = [
                (int(face_landmarks.landmark[LEFT_EYE_LEFT].x * w), int(face_landmarks.landmark[LEFT_EYE_LEFT].y * h)),
                (
                    int(face_landmarks.landmark[LEFT_EYE_RIGHT].x * w),
                    int(face_landmarks.landmark[LEFT_EYE_RIGHT].y * h)),
                (int(face_landmarks.landmark[LEFT_EYE_TOP].x * w), int(face_landmarks.landmark[LEFT_EYE_TOP].y * h)),
                (int(face_landmarks.landmark[LEFT_EYE_BOTTOM].x * w),
                 int(face_landmarks.landmark[LEFT_EYE_BOTTOM].y * h))
            ]
            left_eye_points = np.array(left_points)
            left_x, left_y, left_w, left_h = cv2.boundingRect(left_eye_points)
            cv2.rectangle(image, (left_x - 2, left_y - 2), (left_x + left_w + 2, left_y + left_h + 2), (255, 0, 0), 1)
            cv2.putText(image, "right_eye", (left_x, left_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)

            # 右眼关键点和绘制代码
            right_points = [
                (
                    int(face_landmarks.landmark[RIGHT_EYE_LEFT].x * w),
                    int(face_landmarks.landmark[RIGHT_EYE_LEFT].y * h)),
                (int(face_landmarks.landmark[RIGHT_EYE_RIGHT].x * w),
                 int(face_landmarks.landmark[RIGHT_EYE_RIGHT].y * h)),
                (int(face_landmarks.landmark[RIGHT_EYE_TOP].x * w), int(face_landmarks.landmark[RIGHT_EYE_TOP].y * h)),
                (int(face_landmarks.landmark[RIGHT_EYE_BOTTOM].x * w),
                 int(face_landmarks.landmark[RIGHT_EYE_BOTTOM].y * h))
            ]
            right_eye_points = np.array(right_points, dtype=np.int32)
            right_x, right_y, right_w, right_h = cv2.boundingRect(right_eye_points)
            cv2.rectangle(image, (right_x - 2, right_y - 2), (right_x + right_w + 2, right_y + right_h + 2),
                          (255, 0, 0), 1)
            cv2.putText(image, "left_eye", (right_x, right_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)

        # 目标检测部分
        results = model(image)
        result = results[0]
        now = time.time()
        current_distractions = set()
        DISTRACTION_PARAMS = {
            "smoke": {"confidence_threshold": 0.60, "duration_threshold": 1.0, "use_pitch": False,
                      "pitch_threshold": 0},
            "phone": {"confidence_threshold": 0.50, "duration_threshold": 1.0, "use_pitch": False,
                      "pitch_threshold": 0},
            "drink": {"confidence_threshold": 0.60, "duration_threshold": 1.0, "use_pitch": True,
                      "pitch_threshold": -0.1}
        }
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = model.names[cls_id]
            confidence = float(box.conf[0].item())
            if cls_name in DISTRACTION_CLASSES:
                params = DISTRACTION_PARAMS[cls_name]
                if confidence >= params["confidence_threshold"]:
                    current_distractions.add(cls_name)
                    if distraction_start_time1[cls_name] is None:
                        distraction_start_time1[cls_name] = now

        for cls in current_distractions:
            params = DISTRACTION_PARAMS[cls]
            start_time = distraction_start_time1[cls]
            if start_time and (now - start_time >= params["duration_threshold"]):
                distracted_labels_to_display.add(cls)
                if not already_warned[cls]:
                    speakwarning(f"检测到{LABEL_MAP[cls]}行为,请司机注意驾驶安全")
                    already_warned[cls] = True

        for cls in DISTRACTION_CLASSES:
            if cls not in current_distractions:
                distraction_start_time1[cls] = None
                already_warned[cls] = False
                if cls in distracted_labels_to_display:
                    distracted_labels_to_display.remove(cls)

        image = result.plot()
        if distracted_labels_to_display:
            reason_text = ', '.join(distracted_labels_to_display)
            cv2.putText(image, f'cognitive-distracted: {reason_text}', (10, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # 重置报警标志（允许再次报警）
    if already_warned_turn and current_time - previous_eye_time > 5.0:
        already_warned_turn = False

    # 显示结果
    cv2.imshow('Driver Distraction Detection', image)

    # 按'q'退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
voice_assistant.stop()
cv2.destroyAllWindows()

