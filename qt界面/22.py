import sys
import os
import sqlite3
import random

import cv2
import numpy as np
import mediapipe as mp
import time
import pyttsx3
import requests
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, QVBoxLayout,
                             QHBoxLayout, QWidget, QLineEdit, QLabel, QGridLayout,
                             QStackedWidget, QMessageBox, QFrame, QDialog, QDialogButtonBox, QScrollArea, QSizePolicy,
                             QSplitter, QTableWidget, QHeaderView, QTableWidgetItem)
from PyQt5.QtCore import Qt, QTimer, QDateTime
from PyQt5.QtGui import QFont, QImage, QPixmap, QBrush, QColor
import logging
import threading
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='app.log',
    filemode='w'
)
logger = logging.getLogger(__name__)


# ======================== 疲劳检测类 ========================
class FatigueDetector:
    def __init__(self, driver_id=None):
        # 初始化语音引擎
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 180)
        self.engine.setProperty('volume', 1)
        voices = self.engine.getProperty('voices')
        self.engine.setProperty('voice', voices[0].id)

        # 初始化 MediaPipe 人脸网格
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=4,
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        # 头部姿态检测参数
        self.model_points = np.array([
            (0.0, 0.0, 0.0),  # 鼻尖
            (0.0, -330.0, -65.0),  # 下巴
            (-225.0, 170.0, -135.0),  # 左眼左角
            (225.0, 170.0, -135.0),  # 右眼右角
            (-150.0, -150.0, -125.0),  # 左嘴角
            (150.0, -150.0, -125.0)  # 右嘴角
        ], dtype=np.float64)

        # 对应的MediaPipe关键点索引
        self.FACE_LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]

        # 眼睛和嘴部关键点索引
        self.LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE_INDICES = [362, 385, 387, 263, 380, 374]
        self.MOUTH_TOP_INDEX = 13
        self.MOUTH_BOTTOM_INDEX = 14
        self.MOUTH_LEFT_INDEX = 61
        self.MOUTH_RIGHT_INDEX = 291

        # 疲劳判断参数
        self.EAR_THRESHOLD = 0.2  # 眼睛闭合
        self.MAR_THRESHOLD = 0.4  # 单独嘴巴阈值
        self.HEAD_DOWN_THRESHOLD = 15  # 低头的阈值设定
        self.PERCLOS_WINDOW = 200

        # 疲劳检测阈值
        self.EAR_LOW = 0.2  # 眼睛闭合阈值
        self.MAR_HIGH = 0.4  # 嘴巴闭合判断
        self.PERCLOS_MILD = 0.12  # 轻度
        self.PERCLOS_COMBO = 0.1  # 轻度组合
        self.NOD_FREQ_MILD = 40  # 轻度疲劳点头频率
        self.PERCLOS_SEVERE = 0.8  # 重度组合
        self.NOD_FREQ_SEVERE = 45  # 重度疲劳频率

        # 持续时间阈值（秒）
        self.DURATION_THRESHOLD = 3.0  # 持续触发疲劳的时间

        # 点头检测参数
        self.NOD_CONFIRM_FRAMES = 3  # 确定点头的帧数
        self.NOD_MIN_INTERVAL = 0.5  # 两次点头的最小时间
        self.NOD_ANGLE_THRESHOLD = 15  # 抬头低头的阈值判断
        self.MAX_NOD_MEMORY = 10  # 存储最近点头记录的数量

        # 初始化参数
        self.perclos_queue = []
        self.nod_times = []
        self.frame_counter = 0
        self.last_pitch = 0
        self.start_time = time.time()

        # 疲劳状态计时器
        self.ear_low_start = None
        self.mar_high_start = None
        self.fatigue_state = "Normal"
        self.last_alert_time = 0
        self.alert_interval = 1

        # 疲劳计数器
        self.ear_low_duration = 0
        self.mar_high_duration = 0

        # 点头检测参数
        self.nod_state = "normal"  # 状态：normal, down, up
        self.confirming_frames = 0
        self.peak_down_angle = 0
        self.nod_history = []  # 存储最近点头信息
        self.total_nods = 0  # 总点头次数

        # 添加点头行为的冷却时间设置（秒）
        self.NOD_COOLDOWN = 5.0
        self.last_nod_time = 0
        self.driver_id = driver_id
        self.load_state()

    def load_state(self):
        if not self.driver_id:
            return

        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()
            c.execute('''SELECT nod_count, last_nod_time
                         FROM drivers
                         WHERE id = ?''', (self.driver_id,))
            stats = c.fetchone()
            conn.close()

            if stats:
                self.total_nods = stats[0]
                self.last_nod_time = stats[1]
        except Exception as e:
            print(f"加载疲劳检测状态失败: {str(e)}")

    def save_state(self):
        if not self.driver_id:
            return

        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()
            c.execute('''UPDATE drivers
                         SET nod_count=?,
                             last_nod_time=?
                         WHERE id = ?''',
                      (self.total_nods, self.last_nod_time, self.driver_id))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"保存疲劳检测状态失败: {str(e)}")

    def get_current_state(self):
        """获取当前状态，用于保存到数据库"""
        return {
            'total_nods': self.total_nods,
            'last_nod_time': self.last_nod_time
        }

    def text_to_speech(self, text):
        """语音输出函数"""
        self.engine.say(text)
        self.engine.runAndWait()

    def calculate_ear(self, eye_points):
        """计算眼睛纵横比（EAR）"""
        p0, p1, p2, p3, p4, p5 = eye_points
        vertical1 = np.linalg.norm(p1 - p5)
        vertical2 = np.linalg.norm(p2 - p4)
        horizontal = np.linalg.norm(p0 - p3)
        return (vertical1 + vertical2) / (2.0 * horizontal + 1e-6)

    def calculate_mar(self, mouth_points):
        """计算嘴巴纵横比（MAR）"""
        top, bottom, left, right = mouth_points
        vertical = np.linalg.norm(top - bottom)
        horizontal = np.linalg.norm(left - right)
        return vertical / (horizontal + 1e-6)

    def get_head_pose(self, image_points, frame_w, frame_h):
        """计算头部姿态"""
        focal_length = frame_w
        camera_matrix = np.array([
            [focal_length, 0, frame_w / 2],
            [0, focal_length, frame_h / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        dist_coeffs = np.zeros((4, 1))

        (success, rotation_vector, translation_vector) = cv2.solvePnP(
            self.model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)

        if not success:
            return None, None, None, None, None, None, None

        rmat, _ = cv2.Rodrigues(rotation_vector)
        proj_matrix = np.hstack((rmat, translation_vector))
        euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)[6]

        pitch = euler_angles[0][0]
        yaw = euler_angles[1][0]
        roll = euler_angles[2][0]

        return pitch, yaw, roll, rotation_vector, translation_vector, camera_matrix, dist_coeffs

    def process_frame(self, frame, display=True):
        current_time = time.time()
        self.frame_counter += 1
        ear_value = 0.0
        mar_value = 0.0
        head_status = "Normal"
        head_angle = 0.0
        current_nod = 0  # 当前帧是否检测到点头

        # MediaPipe 处理
        results = self.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            h, w = frame.shape[:2]

            # 头部姿态检测
            image_points = []
            for index in self.FACE_LANDMARK_INDICES:
                landmark = landmarks[index]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                image_points.append([x, y])

            image_points = np.array(image_points, dtype=np.float64)

            # 获取头部姿态参数
            pose_results = self.get_head_pose(image_points, w, h)
            if pose_results[0] is not None:
                pitch, yaw, roll, rotation_vector, translation_vector, camera_matrix, dist_coeffs = pose_results
                head_angle = pitch
                head_status = "Head Down" if head_angle < -self.HEAD_DOWN_THRESHOLD else "Normal"

                # 点头检测状态机
                if self.nod_state == "normal":
                    if head_angle < -self.NOD_ANGLE_THRESHOLD:  # 进入低头状态
                        self.nod_state = "down"
                        self.peak_down_angle = head_angle
                elif self.nod_state == "down":
                    if head_angle > -self.NOD_ANGLE_THRESHOLD:  # 从低头转为抬头
                        self.nod_state = "up"
                        self.confirming_frames = 1
                    elif head_angle < self.peak_down_angle:  # 更新最大低头角度
                        self.peak_down_angle = head_angle
                elif self.nod_state == "up":
                    self.confirming_frames += 1
                    if self.confirming_frames >= self.NOD_CONFIRM_FRAMES:  # 连续多帧确认
                        # 计算点头幅度（从最低点到最高点）
                        nod_amplitude = abs(self.peak_down_angle) + abs(head_angle)

                        # 检查是否满足有效点头条件
                        if nod_amplitude > self.NOD_ANGLE_THRESHOLD:
                            # 检查时间间隔，避免重复计数
                            if (not self.nod_times or
                                    (current_time - self.nod_times[-1] > self.NOD_MIN_INTERVAL) and
                                    (current_time - self.last_nod_time > self.NOD_COOLDOWN)):

                                # 增加点头计数
                                self.total_nods += 1
                                self.last_nod_time = current_time

                                # 记录点头信息
                                nod_info = {
                                    "time": current_time,
                                    "amplitude": nod_amplitude,
                                    "angle": head_angle
                                }
                                self.nod_history.append(nod_info)

                                # 保持历史记录不超过MAX_NOD_MEMORY条
                                if len(self.nod_history) > self.MAX_NOD_MEMORY:
                                    self.nod_history.pop(0)

                        self.nod_state = "normal"
                        self.confirming_frames = 0
                    elif head_angle < -self.NOD_ANGLE_THRESHOLD:  # 抬头过程中又低头
                        self.nod_state = "down"
                        self.confirming_frames = 0

                self.last_pitch = pitch

            # 眼睛EAR计算
            left_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in self.LEFT_EYE_INDICES]
            right_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in self.RIGHT_EYE_INDICES]
            ear_value = (self.calculate_ear(np.array(left_eye)) + self.calculate_ear(np.array(right_eye))) / 2

            # 更新PERCLOS队列
            self.perclos_queue.append(1 if ear_value < self.EAR_THRESHOLD else 0)
            if len(self.perclos_queue) > self.PERCLOS_WINDOW:
                self.perclos_queue.pop(0)

            # 嘴部MAR计算
            mouth_top = (int(landmarks[self.MOUTH_TOP_INDEX].x * w), int(landmarks[self.MOUTH_TOP_INDEX].y * h))
            mouth_bottom = (int(landmarks[self.MOUTH_BOTTOM_INDEX].x * w),
                            int(landmarks[self.MOUTH_BOTTOM_INDEX].y * h))
            mouth_left = (int(landmarks[self.MOUTH_LEFT_INDEX].x * w), int(landmarks[self.MOUTH_LEFT_INDEX].y * h))
            mouth_right = (int(landmarks[self.MOUTH_RIGHT_INDEX].x * w), int(landmarks[self.MOUTH_RIGHT_INDEX].y * h))

            vertical = np.linalg.norm(np.array(mouth_top) - np.array(mouth_bottom))
            horizontal = np.linalg.norm(np.array(mouth_left) - np.array(mouth_right))
            mar_value = vertical / (horizontal + 1e-6)

            # 如果设置了显示标志，绘制面部关键点
            if display:
                face_oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
                             152,
                             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
                for i in face_oval:
                    p = (int(landmarks[i].x * w), int(landmarks[i].y * h))
                    cv2.circle(frame, p, 1, (0, 255, 0), -1)
                for point in left_eye + right_eye:
                    cv2.circle(frame, point, 2, (255, 0, 0), -1)
                for point in [mouth_top, mouth_bottom, mouth_left, mouth_right]:
                    cv2.circle(frame, point, 2, (0, 0, 255), -1)

        # 计算点头频率（每分钟点头次数）
        if len(self.nod_times) >= 2:
            # 计算最近点头的时间间隔（秒）
            time_window = current_time - self.nod_times[0]
            if time_window > 0:  # 避免除零错误
                nod_frequency = len(self.nod_times) / (time_window / 60.0)  # 转换为每分钟次数
            else:
                nod_frequency = 0
        else:
            nod_frequency = 0

        # 计算PERCLOS值
        perclos = (sum(self.perclos_queue) / min(len(self.perclos_queue),
                                                 self.PERCLOS_WINDOW)) if self.perclos_queue else 0

        # 更新EAR低持续时间
        if ear_value < self.EAR_LOW:
            if self.ear_low_start is None:
                self.ear_low_start = current_time
            self.ear_low_duration = current_time - self.ear_low_start
        else:
            self.ear_low_start = None
            self.ear_low_duration = 0

        # 更新MAR高持续时间
        if mar_value > self.MAR_HIGH:
            if self.mar_high_start is None:
                self.mar_high_start = current_time
            self.mar_high_duration = current_time - self.mar_high_start
        else:
            self.mar_high_start = None
            self.mar_high_duration = 0

        # 疲劳状态检测
        mild_fatigue = False
        severe_fatigue = False

        # 轻度疲劳条件
        if (self.ear_low_duration >= self.DURATION_THRESHOLD or
                self.mar_high_duration >= self.DURATION_THRESHOLD or
                perclos >= self.PERCLOS_MILD or
                nod_frequency >= self.NOD_FREQ_MILD or
                (perclos >= self.PERCLOS_COMBO and ear_value < self.EAR_LOW and mar_value > self.MAR_THRESHOLD)):
            mild_fatigue = True

        # 重度疲劳条件
        if (perclos > self.PERCLOS_SEVERE and
                ear_value < self.EAR_LOW and
                nod_frequency > self.NOD_FREQ_SEVERE and
                mar_value > self.MAR_THRESHOLD):
            severe_fatigue = True

        # 更新疲劳状态
        if severe_fatigue:
            new_state = "Severe Fatigue"
        elif mild_fatigue:
            new_state = "Mild Fatigue"
        else:
            new_state = "Normal"

        if self.fatigue_state != "Normal" and not mild_fatigue and not severe_fatigue:
            new_state = "Normal"

        # 状态变化时更新
        if new_state != self.fatigue_state:
            self.fatigue_state = new_state
            # 语音报警（避免频繁报警）
            # if current_time - self.last_alert_time > self.alert_interval:
            #     if self.fatigue_state == "Severe Fatigue":
            #         self.text_to_speech("重度疲劳")
            #     elif self.fatigue_state == "Mild Fatigue":
            #         self.text_to_speech("轻度疲劳")
            #     self.last_alert_time = current_time

        # 如果设置了显示标志，显示信息
        if display:
            info_y = 30
            cv2.putText(frame, f"PERCLOS: {perclos * 100:.2f}%", (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255), 2)
            cv2.putText(frame, f"EAR: {ear_value:.3f} ({'Open' if ear_value >= self.EAR_THRESHOLD else 'Closed'})",
                        (10, info_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0) if ear_value >= self.EAR_THRESHOLD else (0, 0, 255), 2)
            cv2.putText(frame, f"MAR: {mar_value:.3f}", (10, info_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0),
                        2)
            cv2.putText(frame, f"Nod Freq: {nod_frequency:.2f}/min", (10, info_y + 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame, f"Head: {head_status} ({head_angle:.1f} deg)", (10, info_y + 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255) if head_status == "Head Down" else (0, 0, 255), 2)

            # 显示疲劳状态
            fatigue_color = (0, 0, 255) if self.fatigue_state != "Normal" else (0, 255, 0)
            cv2.putText(frame, f"Fatigue State: {self.fatigue_state}", (10, info_y + 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, fatigue_color, 2)

            # 显示持续时间
            cv2.putText(frame, f"EAR Low: {self.ear_low_duration:.1f}s", (10, info_y + 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255) if self.ear_low_duration >= self.DURATION_THRESHOLD else (255, 255, 255), 2)
            cv2.putText(frame, f"MAR High: {self.mar_high_duration:.1f}s", (10, info_y + 280),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255) if self.mar_high_duration >= self.DURATION_THRESHOLD else (255, 255, 255), 2)

            # 显示点头统计信息
            cv2.putText(frame, f"Nod Count: {self.total_nods}", (10, info_y + 320),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            # 显示最近一次点头信息
            if self.nod_history:
                last_nod = self.nod_history[-1]
                time_ago = current_time - last_nod['time']
                cv2.putText(frame, f"Last Nod: {time_ago:.1f}s ago", (10, info_y + 360),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"Amplitude: {last_nod['amplitude']:.1f} deg", (10, info_y + 400),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        return frame

    def release(self):
        """释放资源"""
        try:
            if hasattr(self, 'face_mesh'):
                self.face_mesh.close()
                del self.face_mesh
            if hasattr(self, 'engine'):
                self.engine.stop()
                del self.engine
        except:
            pass


# ======================== 分心检测类 ========================
class DistractionDetector:
    def __init__(self, driver_id=None):
        # 类别中英文映射
        self.LABEL_MAP = {
            'smoke': '吸烟',
            'drink': '喝水',
            'phone': '接打电话'
        }

        # 添加行为冷却时间设置（秒）
        self.BEHAVIOR_COOLDOWN = 10.0  # 5秒内不会重复检测相同行为
        # 初始化计数器和最后检测时间
        self.distraction_counts = {
            'smoke': 0,
            'drink': 0,
            'phone': 0,
            'distracted': 0
        }

        self.last_behavior_time = {
            'smoke': 0,
            'drink': 0,
            'phone': 0,
            'distracted': 0
        }

        self.DISTRACTION_CLASSES = list(self.LABEL_MAP.keys())

        # 记录状态
        self.distraction_start_time1 = {}
        self.already_warned = {}
        self.distracted_labels_to_display = set()

        # 初始化模型变量
        self.model = None

        # 尝试加载本地训练好的模型
        try:
            from ultralytics import YOLO
            # 使用相对路径，避免崩溃，这里需要更换为自己的模型路径
            model_path = 'C:\\Users\\zhaoyanbo\\Desktop\\train3\\train3\\weights\\best.pt'
            if os.path.exists(model_path):
                self.model = YOLO(model_path)
                print("YOLO模型加载成功")
            else:
                print(f"模型文件未找到: {model_path}")
        except Exception as e:
            print(f"无法加载YOLO模型: {str(e)}")

        # 初始化 MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(static_image_mode=False,
                                                    max_num_faces=1,
                                                    refine_landmarks=True,
                                                    min_detection_confidence=0.5,
                                                    min_tracking_confidence=0.5)

        # 定义眼睛关键点的索引
        # 左眼关键点
        self.LEFT_EYE_CENTER = 468  # 左眼中心
        self.LEFT_EYE_LEFT = 33  # 左眼左边缘
        self.LEFT_EYE_RIGHT = 133  # 左眼右边缘
        self.LEFT_EYE_TOP = 159  # 左眼上边缘
        self.LEFT_EYE_BOTTOM = 145  # 左眼下边缘

        # 右眼关键点
        self.RIGHT_EYE_CENTER = 473  # 右眼中心
        self.RIGHT_EYE_LEFT = 362  # 右眼左边缘
        self.RIGHT_EYE_RIGHT = 263  # 右眼右边缘
        self.RIGHT_EYE_TOP = 386  # 右眼上边缘
        self.RIGHT_EYE_BOTTOM = 374  # 右眼下边缘

        # 定义用于姿态估计的3D人脸模型点
        self.face_3d = np.array([
            [0.0, 0.0, 0.0],  # 鼻尖 (4)
            [0.0, -330.0, -65.0],  # 下巴 (152)
            [-225.0, 170.0, -135.0],  # 左眼左角 (33)
            [225.0, 170.0, -135.0],  # 右眼右角 (263)
            [-150.0, -150.0, -125.0],  # 左嘴角 (61)
            [150.0, -150.0, -125.0]  # 右嘴角 (291)
        ], dtype=np.float64)

        # 相机参数（使用默认值)
        self.focal_length = 1000.0  # 焦距
        self.center = (640, 360)  # 图像中心点
        self.camera_matrix = np.array(
            [[self.focal_length, 0, self.center[0]],
             [0, self.focal_length, self.center[1]],
             [0, 0, 1]], dtype=np.float64
        )
        self.dist_coeffs = np.zeros((4, 1))  # 假设没有镜头畸变

        # 视觉分心检测参数
        self.EYE_DISTRACTED_THRESHOLD = 0.6  # 原本设置为1s，但由于转头时角度跳动问题，设置为0.6s
        self.TURNLEFT_HEAD_THRESHOLD = -0.15  # 左转头阈值
        self.TURNRIGHT_HEAD_THRESHOLD = 0.15  # 右转头阈值

        # 眼部中心点偏移检测参数
        self.EYE_MOVEMENT_THRESHOLD = 22  # 眼部中心点偏移阈值（像素）
        self.EYE_MOVEMENT_INTERVAL = 1.0  # 记录中心点时间间隔（秒）
        self.TURN_COUNT_THRESHOLD = 8  # 转头次数阈值

        # 初始化视觉分心相关状态变量
        self.current_state = "normal"  # 当前头部状态
        self.state_start_time = time.time()  # 状态开始时间
        self.is_distracted = False  # 是否分心
        self.already_warned0 = False  # 头部转动报警标志

        # 眼部转头检测状态
        self.previous_eye_center = None  # 1秒前的双眼中心点
        self.previous_eye_time = 0  # 1秒前的时间
        self.turn_count = 0  # 转头次数计数器
        self.already_warned_turn = False  # 转头报警标志
        self.WARNING_COOLDOWN = 10  # 警告冷却时间（秒）
        self.last_warning_time = 0  # 最后警告时间

        self.driver_id = driver_id  # 添加driver_id属性
        self.load_state()  # 初始化时加载状态

    def load_state(self):
        if not self.driver_id:
            return

        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()
            c.execute('''SELECT smoke_count,
                                drink_count,
                                phone_count,
                                distracted_count,
                                last_smoke_time,
                                last_drink_time,
                                last_phone_time,
                                last_distracted_time
                         FROM drivers
                         WHERE id = ?''', (self.driver_id,))
            stats = c.fetchone()
            conn.close()

            if stats:
                self.distraction_counts = {
                    'smoke': stats[0],
                    'drink': stats[1],
                    'phone': stats[2],
                    'distracted': stats[3]
                }
                self.last_behavior_time = {
                    'smoke': stats[4],
                    'drink': stats[5],
                    'phone': stats[6],
                    'distracted': stats[7]
                }
        except Exception as e:
            print(f"加载分心检测状态失败: {str(e)}")

    def save_state(self):
        if not self.driver_id:
            return

        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()
            c.execute('''UPDATE drivers
                         SET smoke_count=?,
                             drink_count=?,
                             phone_count=?,
                             distracted_count=?,
                             last_smoke_time=?,
                             last_drink_time=?,
                             last_phone_time=?,
                             last_distracted_time=?
                         WHERE id = ?''',
                      (self.distraction_counts['smoke'],
                       self.distraction_counts['drink'],
                       self.distraction_counts['phone'],
                       self.distraction_counts['distracted'],
                       self.last_behavior_time['smoke'],
                       self.last_behavior_time['drink'],
                       self.last_behavior_time['phone'],
                       self.last_behavior_time['distracted'],
                       self.driver_id))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"保存分心检测状态失败: {str(e)}")

    def get_current_state(self):
        """获取当前状态，用于保存到数据库"""
        return {
            'distraction_counts': self.distraction_counts.copy(),
            'last_behavior_time': self.last_behavior_time.copy()
        }

    def speakwarning(self, text):
        """语音报警"""
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 180)
            # 设置中文语音（仅在支持中文语音的系统中有效）
            voices = engine.getProperty('voices')
            for voice in voices:
                if 'zh' in voice.id or 'chinese' in voice.name.lower():
                    engine.setProperty('voice', voice.id)
                    break

            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"语音报警失败: {str(e)}")

    def process_frame(self, frame):
        current_time = time.time()
        # 确保所有状态变量都有值
        state_duration = 0.0
        move = 0
        roll = 0  # 添加默认值
        # 初始化行为检测状态
        self.distraction_start_time1 = {}
        self.already_warned = {}
        current_distractions = set()
        distracted_labels_to_display = set()

        # MediaPipe 处理
        results = self.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                h, w, num = frame.shape  # num表示通道数，这里是3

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
                success, rvec, tvec = cv2.solvePnP(self.face_3d, face_2d, self.camera_matrix, self.dist_coeffs)
                pitch = 0
                try:
                    if success:
                        # 旋转向量转旋转矩阵
                        rotation_matrix, _ = cv2.Rodrigues(rvec)
                        pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])  # 计算pitch角
                        yaw = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])  # 计算Yaw角
                        roll = np.arcsin(-rotation_matrix[2, 0])  # 计算roll角

                except Exception as e:
                    print(f"计算头部姿态错误: {str(e)}")
                    roll = 0  # 出错时设置为默认值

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
                    cv2.putText(frame, f"Pitch: {pitch:.2f}", (500, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, f"Yaw: {yaw:.2f}", (500, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, f"Roll: {roll:.2f}", (500, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # 计算双眼中心点
                left_eye_center = (
                    int(face_landmarks.landmark[self.LEFT_EYE_CENTER].x * w),
                    int(face_landmarks.landmark[self.LEFT_EYE_CENTER].y * h)
                )
                right_eye_center = (
                    int(face_landmarks.landmark[self.RIGHT_EYE_CENTER].x * w),
                    int(face_landmarks.landmark[self.RIGHT_EYE_CENTER].y * h)
                )
                current_eye_center = (
                    (left_eye_center[0] + right_eye_center[0]) // 2,
                    (left_eye_center[1] + right_eye_center[1]) // 2
                )

                # 绘制当前双眼中心点
                cv2.circle(frame, current_eye_center, 3, (0, 255, 0), -1)
                move = 0

                # 眼部中心点偏移与转头检测
                if self.previous_eye_center is not None:
                    # 计算水平偏移量（镜像关系：左移判定为右转，右移判定为左转）
                    move = current_eye_center[0] - self.previous_eye_center[0]
                else:
                    move = 0

                # 只有在首次检测或超过时间间隔时才更新基准点
                if (self.previous_eye_center is None or
                        (current_time - self.previous_eye_time >= self.EYE_MOVEMENT_INTERVAL)):
                    self.previous_eye_center = current_eye_center
                    self.previous_eye_time = current_time

                    new_eye_move_state = "normal"
                    # 判断转头方向并计数
                    if move < -self.EYE_MOVEMENT_THRESHOLD:
                        self.turn_count += 1
                        new_eye_move_state = "right"
                    if move > self.EYE_MOVEMENT_THRESHOLD:
                        self.turn_count += 1
                        new_eye_move_state = "left"

                    # 当次数超过阈值时触发报警
                    if (self.turn_count >= self.TURN_COUNT_THRESHOLD and
                            not self.already_warned_turn and
                            current_time - self.last_warning_time > self.WARNING_COOLDOWN):
                        # self.speakwarning("监测到左顾右盼行为，请司机专心开车 注意安全")
                        self.already_warned_turn = True
                        self.last_warning_time = current_time
                        self.turn_count = 0  # 重置计数器

                        self.distraction_counts['distracted'] += 1

                    # 显示双眼移动状态
                    cv2.putText(frame, f"Turns: {self.turn_count}", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                # 检测头部转向状态 - 使用优先级判断
                new_state = "normal"
                state_text = ""
                state_color = (0, 0, 255)

                # 优先级顺序：左右转头
                try:
                    if yaw < self.TURNLEFT_HEAD_THRESHOLD:
                        new_state = "leftturn"
                        state_text = "leftturn"
                        state_position = (10, 110)
                    elif yaw > self.TURNRIGHT_HEAD_THRESHOLD:
                        new_state = "rightturn"
                        state_text = "rightturn"
                        state_position = (10, 110)
                except Exception as e:
                    print(f"头部转向检测错误: {str(e)}")
                    new_state = "normal"

                # 如果检测到非normal状态，显示相应的文本
                if new_state != "normal":
                    cv2.putText(frame, state_text, state_position,
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)

                # 更新状态和持续时间
                if new_state != self.current_state:
                    self.current_state = new_state
                    self.state_start_time = time.time()
                    self.is_distracted = False  # 状态改变，重置分心标志
                    self.already_warned0 = False  # 重置语音警告标志

                # 计算状态持续时间
                state_duration = current_time - self.state_start_time

                # 显示当前状态和持续时间（用于调试）
                cv2.putText(frame, f"State: {self.current_state} ({state_duration:.1f}s)", (10, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                cv2.putText(frame, f"Turns: {self.turn_count}", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                # 检测是否分心
                try:
                    if self.current_state in ["rightturn", "leftturn"]:
                        state_duration = current_time - self.state_start_time
                        if state_duration >= self.EYE_DISTRACTED_THRESHOLD:
                            if not self.is_distracted:
                                self.is_distracted = True

                            # 显示分心警告文本
                            cv2.putText(frame, "eye-distracted", (10, 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                            # 只在首次满足分心条件时进行语音播报
                            if not self.already_warned0:
                                direction_text = "向右" if self.current_state == "rightturn" else "向左"
                                text = f"检测到{direction_text}转头行为，请司机注意驾驶安全"
                                # self.speakwarning(text)
                                self.already_warned0 = True
                except Exception as e:
                    print(f"分心检测错误: {str(e)}")

                # 绘制头部矩形框
                face_points = np.array([(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark])
                x, y, w_box, h_box = cv2.boundingRect(face_points)
                cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
                cv2.putText(frame, "head", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 在检测到分心行为时更新计数器（添加冷却时间检查）
        if self.model:
            try:
                results = self.model(frame)
                result = results[0]

                for box in result.boxes:
                    cls_id = int(box.cls[0].item())
                    cls_name = self.model.names[cls_id]
                    if cls_name in self.DISTRACTION_CLASSES:
                        # 检查冷却时间
                        if current_time - self.last_behavior_time[cls_name] > self.BEHAVIOR_COOLDOWN:
                            # 增加相应行为的计数
                            self.distraction_counts[cls_name] += 1
                            # 更新最后一次检测时间
                            self.last_behavior_time[cls_name] = current_time
                            # 显示检测到的行为
                            self.distracted_labels_to_display.add(self.LABEL_MAP.get(cls_name, cls_name))

                # 更新显示
                frame = result.plot()
                if current_distractions:
                    reason_text = ', '.join([self.LABEL_MAP[cls] for cls in current_distractions])
                    cv2.putText(frame, f'cognitive-distracted: {reason_text}', (10, 220),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            except Exception as e:
                print(f"目标检测错误: {e}")

        if self.current_state in ["rightturn", "leftturn"]:
            if state_duration >= self.EYE_DISTRACTED_THRESHOLD:
                if not self.is_distracted:
                    self.is_distracted = True

                    # 检查冷却时间
                    if current_time - self.last_behavior_time['distracted'] > self.BEHAVIOR_COOLDOWN:
                        self.distraction_counts['distracted'] += 1
                        self.last_behavior_time['distracted'] = current_time
                        self.distracted_labels_to_display.add("左顾右盼")

        # 重置报警标志（允许再次报警）
        if self.already_warned_turn and current_time - self.previous_eye_time > 5.0:
            self.already_warned_turn = False

        return frame

    def release(self):
        """释放资源"""
        try:
            if hasattr(self, 'face_mesh'):
                self.face_mesh.close()
                del self.face_mesh
            if hasattr(self, 'model'):
                del self.model
        except:
            pass

class KeyboardWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_focused_line_edit = None
        self.is_numeric = False
        self.initUI()

    def initUI(self):
        layout = QGridLayout()
        layout.setSpacing(5)

        # 字母键盘布局
        self.letter_buttons = []
        letters = ['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P',
                   'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L',
                   'Z', 'X', 'C', 'V', 'B', 'N', 'M']
        row = 0
        col = 0
        for letter in letters:
            btn = QPushButton(letter)
            btn.setMinimumHeight(60)
            btn.setFont(QFont('Arial', 18))
            btn.clicked.connect(lambda checked, char=letter: self.append_to_line_edit(char))
            layout.addWidget(btn, row, col)
            self.letter_buttons.append(btn)
            col += 1
            if (row == 0 and col == 10) or (row == 1 and col == 9):
                col = 0
                row += 1

        # 数字键盘布局
        self.numeric_buttons = []
        numbers = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '0',
                   '/', '.', '-', '+', '*', '=', '(', ')', '%']
        row = 0
        col = 0
        for number in numbers:
            btn = QPushButton(number)
            btn.setMinimumHeight(60)
            btn.setFont(QFont('Arial', 18))
            btn.clicked.connect(lambda checked, char=number: self.append_to_line_edit(char))
            btn.hide()
            layout.addWidget(btn, row, col)
            self.numeric_buttons.append(btn)
            col += 1
            if col == 5:
                col = 0
                row += 1

        # 切换键盘按钮
        switch_btn = QPushButton("切换键盘")
        switch_btn.setMinimumHeight(60)
        switch_btn.setFont(QFont('Arial', 18))
        switch_btn.clicked.connect(self.toggle_keyboard)
        layout.addWidget(switch_btn, 3, 0, 1, 5)

        # 删除按钮
        delete_btn = QPushButton("删除")
        delete_btn.setMinimumHeight(60)
        delete_btn.setFont(QFont('Arial', 18))
        delete_btn.clicked.connect(self.delete_char)
        layout.addWidget(delete_btn, 3, 5, 1, 5)

        self.setLayout(layout)

    def toggle_keyboard(self):
        self.is_numeric = not self.is_numeric
        for btn in self.letter_buttons:
            btn.setVisible(not self.is_numeric)
        for btn in self.numeric_buttons:
            btn.setVisible(self.is_numeric)

    def set_focused_line_edit(self, line_edit):
        self.current_focused_line_edit = line_edit

    def append_to_line_edit(self, char):
        if self.current_focused_line_edit:
            current_text = self.current_focused_line_edit.text()
            self.current_focused_line_edit.setText(current_text + char)

    def delete_char(self):
        if self.current_focused_line_edit:
            current_text = self.current_focused_line_edit.text()
            self.current_focused_line_edit.setText(current_text[:-1])


class BasePage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.initUI()

    def initUI(self):
        main_layout = QVBoxLayout()

        # 主内容区域，由子类实现
        self.content_widget = self.create_content_widget()
        main_layout.addWidget(self.content_widget, 9)

        # 底部按钮区域
        bottom_layout = QHBoxLayout()
        return_btn = QPushButton("返回")
        return_btn.setMinimumHeight(60)
        return_btn.setFont(QFont('Arial', 18))
        return_btn.clicked.connect(self.on_return)

        exit_btn = QPushButton("退出")
        exit_btn.setMinimumHeight(60)
        exit_btn.setFont(QFont('Arial', 18))
        exit_btn.clicked.connect(self.on_exit)

        bottom_layout.addWidget(return_btn)
        bottom_layout.addWidget(exit_btn)
        main_layout.addLayout(bottom_layout, 1)

        self.setLayout(main_layout)

    def create_content_widget(self):
        # 由子类实现
        return QWidget()

    def on_return(self):
        if self.parent and hasattr(self.parent, 'stack'):
            current_index = self.parent.stack.currentIndex()
            if current_index > 0:
                self.parent.stack.setCurrentIndex(current_index - 1)

    def on_exit(self):
        if self.parent and hasattr(self.parent, 'stack'):
            self.parent.stack.setCurrentIndex(0)


class InitialPage(BasePage):
    def __init__(self, parent=None):
        super().__init__(parent)

    def create_content_widget(self):
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setSpacing(80)  # 调整间距
        layout.setContentsMargins(50, 120, 50, 50)

        # 添加标题
        title_label = QLabel("基于yolov8的驾驶者管理系统")
        title_label.setFont(QFont("Noto Sans", 48, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #3a0ca3; margin: 30px 0px;")
        layout.addWidget(title_label)

        # 调整按钮样式，使用统一的淡蓝色系
        button_width = 400  # 设置固定宽度
        button_style = """
            QPushButton {
                background-color: #4cc9f0;
                color: white;
                border-radius: 15px;
                font-weight: bold;
                border: 2px solid #4361ee;
                min-width: %dpx;
            }
            QPushButton:hover {
                background-color: #4361ee;
            }
            QPushButton:pressed {
                background-color: #3a0ca3;
            }
        """ % button_width

        # 注册驾驶者按钮
        register_driver_btn = QPushButton("注册驾驶者")
        register_driver_btn.setMinimumHeight(120)  # 保持高度
        register_driver_btn.setMaximumWidth(button_width)  # 限制最大宽度
        register_driver_btn.setFont(QFont('Arial', 24))
        register_driver_btn.setStyleSheet(button_style)
        register_driver_btn.clicked.connect(self.on_register_driver)

        # 驾驶者登录按钮
        driver_login_btn = QPushButton("驾驶者登录")
        driver_login_btn.setMinimumHeight(120)  # 保持高度
        driver_login_btn.setMaximumWidth(button_width)  # 限制最大宽度
        driver_login_btn.setFont(QFont('Arial', 24))
        driver_login_btn.setStyleSheet(button_style)
        driver_login_btn.clicked.connect(self.on_driver_login)

        # 管理员登录按钮
        admin_login_btn = QPushButton("管理员登录")
        admin_login_btn.setMinimumHeight(120)  # 保持高度
        admin_login_btn.setMaximumWidth(button_width)  # 限制最大宽度
        admin_login_btn.setFont(QFont('Arial', 24))
        admin_login_btn.setStyleSheet(button_style)
        admin_login_btn.clicked.connect(self.on_admin_login)

        # 使用水平布局居中按钮
        for btn in [register_driver_btn, driver_login_btn, admin_login_btn]:
            h_layout = QHBoxLayout()
            h_layout.addStretch(1)
            h_layout.addWidget(btn)
            h_layout.addStretch(1)
            layout.addLayout(h_layout)

        layout.addStretch(0)  # 在底部添加拉伸，使内容居上
        widget.setLayout(layout)
        return widget

    def on_register_driver(self):
        if self.parent and hasattr(self.parent, 'stack'):
            self.parent.stack.setCurrentIndex(1)  # 跳转到注册页面

    def on_driver_login(self):
        if self.parent and hasattr(self.parent, 'stack'):
            self.parent.stack.setCurrentIndex(2)  # 跳转到驾驶者登录页面

    def on_admin_login(self):
        if self.parent and hasattr(self.parent, 'stack'):
            self.parent.stack.setCurrentIndex(3)  # 跳转到管理员登录页面


class DriverRegistrationPage(BasePage):
    def __init__(self, parent=None):
        super().__init__(parent)

    def create_content_widget(self):
        widget = QWidget()
        layout = QVBoxLayout()

        # 输入区域
        input_widget = QWidget()
        input_layout = QVBoxLayout()
        input_widget.setStyleSheet("""
            QWidget {
                background-color: #e8f4f8;
                border-radius: 10px;
                padding: 15px;
            }
            QLabel {
                font-size: 18px;
                font-weight: bold;
            }
            QLineEdit {
                font-size: 24px;
                border: 1px solid #ccc;
                border-radius: 5px;
                padding: 5px;
                background-color: #f8f9fa;
            }
        """)

        name_label = QLabel("姓名:")
        self.name_input = QLineEdit()
        self.name_input.setFont(QFont('Arial', 24))
        self.name_input.setMinimumHeight(60)
        self.name_input.mousePressEvent = lambda event: self.set_focused_line_edit(self.name_input)

        id_label = QLabel("编号:")
        self.id_input = QLineEdit()
        self.id_input.setFont(QFont('Arial', 24))
        self.id_input.setMinimumHeight(60)
        self.id_input.mousePressEvent = lambda event: self.set_focused_line_edit(self.id_input)

        input_layout.addWidget(name_label)
        input_layout.addWidget(self.name_input)
        input_layout.addWidget(id_label)
        input_layout.addWidget(self.id_input)
        input_widget.setLayout(input_layout)

        # 键盘区域
        self.keyboard = KeyboardWidget()
        self.keyboard.setStyleSheet("""
            QPushButton {
                background-color: #d1e7dd;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #b6d4fe;
            }
            QPushButton:pressed {
                background-color: #9fcdff;
            }
        """)

        # 注册按钮
        register_btn = QPushButton("注册")
        register_btn.setMinimumHeight(80)
        register_btn.setFont(QFont('Arial', 24))
        register_btn.setStyleSheet("""
            QPushButton {
                background-color: #2a9d8f;
                color: white;
                border-radius: 10px;
            }
            QPushButton:hover {
                background-color: #264653;
            }
            QPushButton:pressed {
                background-color: #2a9d8f;
            }
        """)
        register_btn.clicked.connect(self.register_driver)

        layout.addWidget(input_widget, 2)
        layout.addWidget(self.keyboard, 6)
        layout.addWidget(register_btn, 1)

        widget.setLayout(layout)
        return widget

    def set_focused_line_edit(self, line_edit):
        self.keyboard.set_focused_line_edit(line_edit)

    # 在DriverRegistrationPage的register_driver方法中，初始化计数器
    def register_driver(self):
        name = self.name_input.text().strip()
        driver_id = self.id_input.text().strip()

        if not name or not driver_id:
            QMessageBox.warning(self, "警告", "姓名和编号不能为空!")
            return

        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()
            # 初始化所有计数器和最后检测时间
            c.execute('''INSERT INTO drivers
                         (id, name, smoke_count, drink_count, phone_count, distracted_count, nod_count,
                          last_smoke_time, last_drink_time, last_phone_time, last_distracted_time, last_nod_time)
                         VALUES (?, ?, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)''',
                      (driver_id, name))
            conn.commit()
            conn.close()

            QMessageBox.information(self, "成功", "注册成功!")
            self.name_input.clear()
            self.id_input.clear()
            self.on_exit()
        except sqlite3.IntegrityError:
            QMessageBox.warning(self, "警告", "该编号已被注册!")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"注册失败: {str(e)}")


class DriverLoginPage(BasePage):
    def __init__(self, parent=None):
        super().__init__(parent)

    def create_content_widget(self):
        widget = QWidget()
        layout = QVBoxLayout()

        # 输入区域
        input_widget = QWidget()
        input_layout = QVBoxLayout()
        input_widget.setStyleSheet("""
            QWidget {
                background-color: #e8f4f8;
                border-radius: 10px;
                padding: 15px;
            }
            QLabel {
                font-size: 18px;
                font-weight: bold;
                color: #555;
            }
            QLineEdit {
                font-size: 24px;
                border: 1px solid #ccc;
                border-radius: 5px;
                padding: 5px;
                background-color: #f8f9fa;
            }
        """)

        id_label = QLabel("编号:")
        self.id_input = QLineEdit()
        self.id_input.setFont(QFont('Arial', 24))
        self.id_input.setMinimumHeight(60)
        self.id_input.mousePressEvent = lambda event: self.set_focused_line_edit(self.id_input)

        input_layout.addWidget(id_label)
        input_layout.addWidget(self.id_input)
        input_widget.setLayout(input_layout)

        # 键盘区域
        self.keyboard = KeyboardWidget()
        self.keyboard.setStyleSheet("""
            QPushButton {
                background-color: #d1e7dd;
                border-radius: 5px;
                color: #333;
                font-size: 16px;
            }
            QPushButton:hover {
                background-color: #b6d4fe;
            }
            QPushButton:pressed {
                background-color: #9fcdff;
            }
        """)

        # 登录按钮
        login_btn = QPushButton("登录")
        login_btn.setMinimumHeight(80)
        login_btn.setFont(QFont('Arial', 24))
        login_btn.setStyleSheet("""
            QPushButton {
                background-color: #2a9d8f;
                color: white;
                border-radius: 10px;
            }
            QPushButton:hover {
                background-color: #264653;
            }
            QPushButton:pressed {
                background-color: #2a9d8f;
            }
        """)
        login_btn.clicked.connect(self.driver_login)

        layout.addWidget(input_widget, 2)
        layout.addWidget(self.keyboard, 6)
        layout.addWidget(login_btn, 1)

        widget.setLayout(layout)
        return widget

    def set_focused_line_edit(self, line_edit):
        self.keyboard.set_focused_line_edit(line_edit)

    def driver_login(self):
        driver_id = self.id_input.text().strip()

        if not driver_id:
            QMessageBox.warning(self, "警告", "编号不能为空!")
            return

        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()
            c.execute("SELECT * FROM drivers WHERE id=?", (driver_id,))
            driver = c.fetchone()
            conn.close()

            if driver:
                # 确保设置驾驶员ID
                if hasattr(self.parent, 'driving_page'):
                    self.parent.driving_page.driver_id = driver_id
                    self.parent.driving_page.update_detection_display(f"欢迎驾驶员 {driver[1]}")

                QMessageBox.information(self, "成功", f"欢迎回来，{driver[1]}!")
                self.id_input.clear()
                self.parent.stack.setCurrentIndex(4)  # 跳转到驾驶界面
            else:
                reply = QMessageBox.question(
                    self, "信息错误",
                    "未找到该驾驶者，是否要注册新的驾驶者？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
                )
                if reply == QMessageBox.Yes:
                    self.parent.stack.setCurrentIndex(1)  # 跳转到注册界面
        except Exception as e:
            QMessageBox.critical(self, "错误", f"登录失败: {str(e)}")

    def on_return(self):
        # 修改返回逻辑，直接返回初始界面
        if self.parent and hasattr(self.parent, 'stack'):
            self.parent.stack.setCurrentIndex(0)

class AdminLoginPage(BasePage):
    def __init__(self, parent=None):
        super().__init__(parent)

    def create_content_widget(self):
        widget = QWidget()
        layout = QVBoxLayout()

        # 输入区域
        input_widget = QWidget()
        input_layout = QVBoxLayout()
        input_widget.setStyleSheet("""
            QWidget {
                background-color: #e8f4f8;
                border-radius: 10px;
                padding: 15px;
            }
            QLabel {
                font-size: 18px;
                font-weight: bold;
                color: #555;
            }
            QLineEdit {
                font-size: 24px;
                border: 1px solid #ccc;
                border-radius: 5px;
                padding: 5px;
                background-color: #f8f9fa;
            }
        """)

        username_label = QLabel("姓名:")
        self.username_input = QLineEdit()
        self.username_input.setFont(QFont('Arial', 24))
        self.username_input.setMinimumHeight(60)
        self.username_input.mousePressEvent = lambda event: self.set_focused_line_edit(self.username_input)

        id_label = QLabel("编号:")
        self.id_input = QLineEdit()
        self.id_input.setFont(QFont('Arial', 24))
        self.id_input.setMinimumHeight(60)
        self.id_input.mousePressEvent = lambda event: self.set_focused_line_edit(self.id_input)

        password_label = QLabel("密码:")
        self.password_input = QLineEdit()
        self.password_input.setFont(QFont('Arial', 24))
        self.password_input.setMinimumHeight(60)
        self.password_input.setEchoMode(QLineEdit.Password)
        self.password_input.mousePressEvent = lambda event: self.set_focused_line_edit(self.password_input)

        input_layout.addWidget(username_label)
        input_layout.addWidget(self.username_input)
        input_layout.addWidget(id_label)
        input_layout.addWidget(self.id_input)
        input_layout.addWidget(password_label)
        input_layout.addWidget(self.password_input)
        input_widget.setLayout(input_layout)

        # 键盘区域
        self.keyboard = KeyboardWidget()
        self.keyboard.setStyleSheet("""
            QPushButton {
                background-color: #d1e7dd;
                border-radius: 5px;
                color: #333;
                font-size: 16px;
            }
            QPushButton:hover {
                background-color: #b6d4fe;
            }
            QPushButton:pressed {
                background-color: #9fcdff;
            }
        """)

        # 登录按钮
        login_btn = QPushButton("登录")
        login_btn.setMinimumHeight(80)
        login_btn.setFont(QFont('Arial', 24))
        login_btn.setStyleSheet("""
            QPushButton {
                background-color: #2a9d8f;
                color: white;
                border-radius: 10px;
            }
            QPushButton:hover {
                background-color: #264653;
            }
            QPushButton:pressed {
                background-color: #2a9d8f;
            }
        """)
        login_btn.clicked.connect(self.admin_login)

        layout.addWidget(input_widget, 2)
        layout.addWidget(self.keyboard, 6)
        layout.addWidget(login_btn, 1)

        widget.setLayout(layout)
        return widget

    def set_focused_line_edit(self, line_edit):
        self.keyboard.set_focused_line_edit(line_edit)

    def admin_login(self):
        username = self.username_input.text().strip()
        admin_id = self.id_input.text().strip()  # 添加ID输入验证
        password = self.password_input.text().strip()

        if not username or not admin_id or not password:
            QMessageBox.warning(self, "警告", "姓名、编号和密码不能为空!")
            return

        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()
            c.execute("SELECT * FROM admins WHERE id=? AND name=? AND password=?", (admin_id, username, password))
            admin = c.fetchone()
            conn.close()

            if admin:
                QMessageBox.information(self, "成功", "管理员登录成功!")
                self.username_input.clear()
                self.id_input.clear()
                self.password_input.clear()
                self.parent.stack.setCurrentIndex(5)  # 跳转到管理员界面
            else:
                QMessageBox.warning(self, "警告", "用户名、编号或密码错误!")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"登录失败: {str(e)}")

    def on_return(self):
        # 修改返回逻辑，直接返回初始界面
        if self.parent and hasattr(self.parent, 'stack'):
            self.parent.stack.setCurrentIndex(0)


class AdminInterfacePage(BasePage):
    def __init__(self, parent=None):
        # 先初始化属性
        self.drivers = []
        self.driving_status = {}

        # 然后再调用父类构造函数（会调用initUI和create_content_widget）
        super().__init__(parent)

        # 加载数据
        self.init_drivers()

        # 设置定时器
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_driving_status)
        self.timer.start(2000)  # 每2秒更新一次驾驶状态

    def init_drivers(self):
        print("正在加载驾驶员数据...")
        try:
            db_path = 'drivers.db'
            print(f"数据库路径: {db_path}")

            # 检查数据库文件是否存在
            if not os.path.exists(db_path):
                print("数据库文件不存在，创建新的数据库文件")
                conn = sqlite3.connect(db_path)
                conn.close()

            conn = sqlite3.connect(db_path)
            c = conn.cursor()

            # 确保drivers表存在
            c.execute('''CREATE TABLE IF NOT EXISTS drivers
                         (
                             id
                             TEXT
                             PRIMARY
                             KEY,
                             name
                             TEXT
                         )''')
            conn.commit()

            # 查询数据
            c.execute("SELECT id, name FROM drivers")
            self.drivers = c.fetchall()
            conn.close()

            print(f"成功加载 {len(self.drivers)} 个驾驶员")

            # 添加模拟驾驶状态
            self.driving_status = {}
            for driver in self.drivers:
                driver_id = driver[0]
                # 随机模拟驾驶状态
                if random.randint(0, 2) == 0:
                    self.driving_status[driver_id] = "正在驾驶 - 状态正常"
                else:
                    self.driving_status[driver_id] = "未驾驶"
        except Exception as e:
            # 确保即使出错也有空列表
            self.drivers = []
            self.driving_status = {}
            print(f"加载驾驶员数据失败: {str(e)}")
            QMessageBox.critical(self, "错误", f"加载驾驶员数据失败: {str(e)}")

        # 如果已经创建了表格，立即更新
        if hasattr(self, 'table'):
            self.update_table()

    # 下面是所有必要的方法定义，确保它们在create_content_widget之前

    def show_selected_driver_detail(self):
        """显示选中的驾驶员详情"""
        selected_row = self.table.currentRow()
        if selected_row >= 0:
            driver_id = self.table.item(selected_row, 0).text()
            driver_name = self.table.item(selected_row, 1).text()
            self.show_driver_detail(driver_id, driver_name)
        else:
            QMessageBox.warning(self, "提示", "请先选择一个驾驶员")

    def show_driver_detail(self, driver_id, driver_name):
        """显示驾驶员详情对话框"""
        dialog = DriverDetailDialog(driver_id, driver_name, self)
        dialog.exec_()

    def on_return(self):
        if self.parent and hasattr(self.parent, 'stack'):
            self.parent.stack.setCurrentIndex(3)  # 管理员登录界面索引为3

    def on_exit(self):
        if self.parent and hasattr(self.parent, 'stack'):
            self.parent.stack.setCurrentIndex(0)  # 初始界面索引为0

    def showEvent(self, event):
        # 刷新数据
        self.init_drivers()
        super().showEvent(event)

    def update_table(self):
        """更新表格数据"""
        print(f"更新表格，驾驶员数量: {len(self.drivers)}")

        # 设置表格行数
        self.table.setRowCount(len(self.drivers))

        # 填充表格数据
        for i, driver in enumerate(self.drivers):
            driver_id, name = driver

            # 获取状态，如果状态不存在则默认为"未驾驶"
            status = self.driving_status.get(driver_id, "未驾驶")

            id_item = QTableWidgetItem(driver_id)
            name_item = QTableWidgetItem(name)
            status_item = QTableWidgetItem(status)

            # 设置字体
            font = QFont('Arial', 14)
            id_item.setFont(font)
            name_item.setFont(font)
            status_item.setFont(font)

            # 设置状态文本颜色
            if "正在驾驶" in status:
                status_item.setForeground(QBrush(QColor("#2a9d8f")))
            else:
                status_item.setForeground(QBrush(QColor("#6c757d")))

            self.table.setItem(i, 0, id_item)
            self.table.setItem(i, 1, name_item)
            self.table.setItem(i, 2, status_item)

    def update_driving_status(self):
        """更新驾驶状态"""
        # 随机更新驾驶状态
        for driver in self.drivers:
            driver_id = driver[0]

            # 1/5的概率改变状态
            if random.randint(0, 4) == 0:
                # 确保状态存在
                current_status = self.driving_status.get(driver_id, "未驾驶")

                if "正在驾驶" in current_status:
                    # 随机生成一种状态
                    statuses = ["正在驾驶 - 状态正常", "正在驾驶 - 轻度疲劳", "正在驾驶 - 请休息"]
                    self.driving_status[driver_id] = random.choice(statuses)
                else:
                    self.driving_status[driver_id] = "未驾驶"

        # 更新表格
        self.update_table()

    def create_content_widget(self):
        """创建页面内容"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # 标题
        title_label = QLabel("驾驶员管理")
        title_label.setFont(QFont('Arial', 24, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("margin: 20px; color: #2a9d8f;")

        # 创建表格
        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(['驾驶员编号', '姓名', '驾驶状态'])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setStyleSheet("""
            QTableWidget {
                background-color: white;
                alternate-background-color: #f0f8ff;
                gridline-color: #dee2e6;
            }
            QHeaderView::section {
                background-color: #4cc9f0;
                color: white;
                padding: 5px;
                font-size: 16px;
                font-weight: bold;
            }
            QTableWidget::item {
                padding: 10px;
            }
        """)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)

        # 填充表格
        self.update_table()

        # 详情按钮
        detail_btn = QPushButton("查看详情")
        detail_btn.setFont(QFont('Arial', 16))
        detail_btn.setStyleSheet("""
            QPushButton {
                background-color: #2a9d8f;
                color: white;
                border-radius: 8px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #264653;
            }
            QPushButton:pressed {
                background-color: #2a9d8f;
            }
        """)
        detail_btn.clicked.connect(self.show_selected_driver_detail)

        layout.addWidget(title_label)
        layout.addWidget(self.table, 1)
        layout.addWidget(detail_btn, 0, Qt.AlignCenter)

        return widget


class DrivingPage(BasePage):
    def __init__(self, parent=None):
        # 先调用父类构造函数
        self.location_info = "正在获取位置信息..."
        super().__init__(parent)

        # 初始化属性
        self.timer = QTimer()
        self.start_time = None
        self.elapsed_time = 0
        self.cap = None
        self.is_camera_on = False
        self.timer.timeout.connect(self.update_timer)  # 连接信号和槽

        self.frame_counter = 0
        self.last_processed_time = 0

        # 添加检测器
        self.fatigue_detector = None
        self.distraction_detector = None
        self.driver_id = None

        # 检测状态变量
        self.fatigue_state = "正常"
        self.distraction_state = "正常"
        self.smoke_count = 0
        self.drink_count = 0
        self.phone_count = 0
        self.distracted_count = 0
        self.nod_count = 0

        # 生理信号模拟
        self.heart_rate = 75
        self.grip_strength = 50
        self.heart_rate_warning = False
        self.grip_strength_warning = False

        # 启动时立即获取位置信息
        self.get_location_by_ip()
        self.timer.timeout.connect(self.update_timer)

        # 生理信号更新定时器
        self.health_timer = QTimer(self)
        self.health_timer.timeout.connect(self.update_health_data)
        self.health_timer.start(3000)

        # 添加摄像头处理定时器
        self.camera_timer = QTimer(self)
        self.camera_timer.timeout.connect(self.update_camera)
        self.camera_timer.setInterval(50)  # 20fps

        # 添加处理标志位
        self.processing_frame = False

        self.processing_lock = threading.Lock()  # 添加线程锁

    def get_location_by_ip(self):
        """使用百度地图API获取IP位置信息"""
        self.location_info = "正在获取位置信息..."
        try:
            # 这里使用免费IP定位API
            response = requests.get('https://ipinfo.io/json', timeout=5)
            if response.status_code == 200:
                data = response.json()
                city = data.get('city', '未知')
                region = data.get('region', '未知')
                country = data.get('country', '未知')
                self.location_info = f"位置: {city}, {region}, {country}"
            else:
                self.location_info = "获取位置信息失败"
        except Exception as e:
            self.location_info = f"位置信息获取错误: {str(e)}"

        # 更新位置显示
        if hasattr(self, 'map_label'):
            self.map_label.setText(self.location_info)

    def update_health_data(self):
        """更新模拟生理数据"""
        if not self.is_camera_on:
            return

        # 随机变化心率（±5）
        self.heart_rate += random.randint(-5, 5)
        # 确保心率在合理范围内
        self.heart_rate = max(60, min(self.heart_rate, 100))

        # 随机变化握力（±3%）
        self.grip_strength += random.randint(-3, 3)
        # 确保握力在合理范围内
        self.grip_strength = max(40, min(self.grip_strength, 70))

        # 检查警告条件
        self.heart_rate_warning = self.heart_rate < 65
        self.grip_strength_warning = self.grip_strength < 45

        # 更新显示
        self.update_detection_display()

    def set_driver_id(self, driver_id):
        """设置当前驾驶员ID"""
        self.driver_id = driver_id
        # 初始化检测器
        self.fatigue_detector = FatigueDetector(driver_id)
        self.distraction_detector = DistractionDetector(driver_id)

    def create_content_widget(self):
        widget = QWidget()
        main_layout = QHBoxLayout()

        # 左侧导航系统 - 修改这里
        left_widget = QWidget()
        left_layout = QVBoxLayout()
        left_widget.setStyleSheet("""
            QWidget {
                background-color: #f0f0f0;
                border-radius: 10px;
                margin: 5px;
            }
            QLabel {
                font-size: 24px;
                font-weight: bold;
            }
        """)

        # 添加导航标题
        nav_title = QLabel("导航系统")
        nav_title.setAlignment(Qt.AlignCenter)
        nav_title.setFont(QFont('Arial', 24, QFont.Bold))
        nav_title.setStyleSheet("color: #3a0ca3; margin-bottom: 20px;")

        # 添加导航图片
        nav_image = QLabel()
        nav_image.setAlignment(Qt.AlignCenter)
        nav_image.setStyleSheet("border: 0px solid #ccc;")

        # 尝试加载桌面上的导航图片
        try:
            # 获取桌面路径
            desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")
            image_path = os.path.join(desktop_path, "daohang.png")

            if os.path.exists(image_path):
                pixmap = QPixmap(image_path)
                # 设置最大尺寸
                pixmap = pixmap.scaled(450, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                nav_image.setPixmap(pixmap)
                nav_image.setText("")
            else:
                nav_image.setText("导航图片未找到")
        except Exception as e:
            nav_image.setText(f"加载图片失败: {str(e)}")

        # 添加位置信息标签（现在放在偏下位置）
        self.map_label = QLabel("位置信息加载中...")
        self.map_label.setAlignment(Qt.AlignCenter)
        self.map_label.setFont(QFont('Arial', 18))
        self.map_label.setStyleSheet("""
            border: 2px solid #aaa; 
            border-radius: 5px; 
            background-color: #e8f4f8;
            padding: 10px;
            margin-top: 20px;
        """)
        self.map_label.setWordWrap(True)

        # 刷新位置按钮
        refresh_btn = QPushButton("刷新位置")
        refresh_btn.setFont(QFont('Arial', 16))
        refresh_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a6572;
                color: white;
                border-radius: 5px;
                padding: 10px;
                margin-top: 10px;
            }
            QPushButton:hover {
                background-color: #344955;
            }
        """)
        refresh_btn.clicked.connect(self.refresh_location)

        # 添加组件到左侧布局
        left_layout.addWidget(nav_title)
        left_layout.addWidget(nav_image, 1)  # 图片部分占据更多空间
        left_layout.addWidget(self.map_label)
        left_layout.addWidget(refresh_btn)

        left_layout.setStretch(1, 3)  # 图片部分弹性因子为3
        left_layout.setStretch(2, 1)  # 位置信息弹性因子为1
        left_layout.setStretch(3, 0)  # 按钮固定高度

        left_widget.setLayout(left_layout)

        # 右侧区域保持不变...
        right_widget = QWidget()
        right_layout = QVBoxLayout()
        right_widget.setStyleSheet("background-color: #ffffff; margin: 5px;")

        # 右侧上部区域
        right_top_widget = QWidget()
        right_top_layout = QHBoxLayout()
        right_top_widget.setStyleSheet("border-bottom: 2px solid #ccc; padding-bottom: 10px;")

        # 右上部分：摄像头控制
        camera_control_widget = QWidget()
        camera_control_layout = QVBoxLayout()
        camera_control_widget.setStyleSheet("""
            QWidget {
                background-color: #e8f4f8;
                border-radius: 10px;
                padding: 10px;
            }
            QPushButton {
                background-color: #2196F3;
                color: white;
                border-radius: 5px;
                padding: 10px;
                font-size: 18px;
            }
            QPushButton:hover {
                background-color: #0b7dda;
            }
            QPushButton:pressed {
                background-color: #0a69b7;
            }
            QPushButton:disabled {
                background-color: #a0c4e2;
            }
        """)

        self.open_camera_btn = QPushButton("打开摄像头")
        self.open_camera_btn.setMinimumHeight(100)
        self.open_camera_btn.setFont(QFont('Arial', 18))
        self.open_camera_btn.clicked.connect(self.open_camera)

        self.close_camera_btn = QPushButton("关闭摄像头")
        self.close_camera_btn.setMinimumHeight(100)
        self.close_camera_btn.setFont(QFont('Arial', 18))
        self.close_camera_btn.clicked.connect(self.close_camera)
        self.close_camera_btn.setEnabled(False)

        camera_control_layout.addWidget(self.open_camera_btn)
        camera_control_layout.addWidget(self.close_camera_btn)
        camera_control_widget.setLayout(camera_control_layout)

        # 右中部分：摄像头显示
        self.camera_display = QLabel("摄像头显示区域\n点击打开摄像头后即可显示拍摄内容")
        self.camera_display.setAlignment(Qt.AlignCenter)
        self.camera_display.setFont(QFont('Arial', 16))
        self.camera_display.setStyleSheet("""
            border: 2px solid #ccc;
            border-radius: 10px;
            background-color: #f9f9f9;
        """)
        self.camera_display.setMinimumSize(320, 240)  # 设置最小尺寸，防止挤压

        # 检测结果显示区域（替换原来的文本提醒）
        detection_widget = QWidget()
        detection_layout = QVBoxLayout()
        detection_widget.setStyleSheet("""
            QWidget {
                background-color: #f0f8ff;
                border-radius: 10px;
                border: 1px solid #b3d9ff;
                padding: 10px;
            }
        """)

        # 检测标题
        detection_title = QLabel("实时检测结果")
        detection_title.setFont(QFont('Arial', 18, QFont.Bold))
        detection_title.setAlignment(Qt.AlignCenter)
        detection_title.setStyleSheet("color: #0066cc; margin-bottom: 10px;")

        # 检测结果内容
        self.detection_content = QLabel()
        self.detection_content.setFont(QFont('Arial', 14))
        self.detection_content.setWordWrap(True)
        self.detection_content.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.detection_content.setStyleSheet("padding: 10px;")

        detection_layout.addWidget(detection_title)
        detection_layout.addWidget(self.detection_content, 1)
        detection_widget.setLayout(detection_layout)

        right_top_layout.addWidget(camera_control_widget, 1)
        right_top_layout.addWidget(self.camera_display, 3)
        right_top_layout.addWidget(detection_widget, 2)  # 使用检测区域替换文本提醒
        right_top_widget.setLayout(right_top_layout)

        # 右侧下部区域：计时装置
        timer_widget = QWidget()
        timer_layout = QVBoxLayout()
        timer_widget.setStyleSheet("""
            QWidget {
                background-color: #fff8e1;
                border-radius: 10px;
                padding: 15px;
            }
            QLabel {
                font-weight: bold;
            }
        """)

        timer_title = QLabel("驾驶时间")
        timer_title.setAlignment(Qt.AlignCenter)
        timer_title.setFont(QFont('Arial', 24, QFont.Bold))

        self.time_label = QLabel("00:00:00")
        self.time_label.setAlignment(Qt.AlignCenter)
        self.time_label.setFont(QFont('Arial', 48, QFont.Bold))
        self.time_label.setStyleSheet("""
            background-color: #ffecb3;
            border-radius: 10px;
            padding: 20px;
            color: #333;
        """)

        timer_layout.addWidget(timer_title)
        timer_layout.addWidget(self.time_label)
        timer_widget.setLayout(timer_layout)

        # 将右侧顶部和计时装置添加到布局
        right_layout.addWidget(right_top_widget, 3)
        right_layout.addWidget(timer_widget, 1)

        right_widget.setLayout(right_layout)

        main_layout.addWidget(left_widget, 1)
        main_layout.addWidget(right_widget, 2)
        widget.setLayout(main_layout)

        # 初始化检测结果显示内容
        self.update_detection_display()
        # 初始获取位置信息
        self.get_location_by_ip()

        return widget

    def refresh_location(self):
        """刷新位置信息"""
        self.location_info = "正在获取位置信息..."
        self.map_label.setText(self.location_info)
        self.get_location_by_ip()

    def update_location_display(self):
        """更新位置信息显示"""
        self.map_label.setText(self.location_info)
        # 设置文本自动换行
        self.map_label.setWordWrap(True)
        # 设置文本居中对齐
        self.map_label.setAlignment(Qt.AlignCenter)

    def open_camera(self):
        if not self.is_camera_on:
            # 检查是否已设置驾驶员ID
            if not hasattr(self, 'driver_id') or not self.driver_id:
                QMessageBox.warning(self, "错误", "请先登录驾驶员!")
                return

            try:
                # 初始化检测器
                self.fatigue_detector = FatigueDetector(self.driver_id)
                self.distraction_detector = DistractionDetector(self.driver_id)

                # 禁用YOLO模型以节省资源
                self.distraction_detector.model = None

                self.cap = cv2.VideoCapture(0)
                if self.cap.isOpened():
                    # 设置较低分辨率减轻处理负担
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

                    self.is_camera_on = True
                    self.frame_counter = 0
                    self.last_processed_time = 0
                    self.open_camera_btn.setEnabled(False)
                    self.close_camera_btn.setEnabled(True)
                    self.start_time = QDateTime.currentDateTime()
                    self.elapsed_time = 0  # 重置已用时间
                    self.timer.start(1000)  # 每秒更新一次计时器

                    # 启动摄像头处理定时器
                    self.camera_timer.start(40)  # 25 FPS (1000/40=25)

                    # 更新显示
                    self.update_detection_display("摄像头已开启，正在检测...")
                else:
                    QMessageBox.warning(self, "错误", "无法打开摄像头!")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"打开摄像头失败: {str(e)}")

    def update_camera(self):
        """处理摄像头帧并更新检测状态"""
        if not self.is_camera_on or not self.cap.isOpened():
            return

            # 获取线程锁，防止同时处理多个帧
        if not self.processing_lock.acquire(blocking=False):
            return  # 如果另一个线程正在处理，跳过当前帧

        try:
            ret, frame = self.cap.read()
            if not ret:
                return

            # 显示原始帧
            self.display_frame(frame)

            # 控制处理频率（每3帧处理一次）
            self.frame_counter += 1
            if self.frame_counter % 3 != 0:
                return

            # 创建处理用的帧副本
            processed_frame = frame.copy()

            # 疲劳检测 - 不显示结果
            if hasattr(self, 'fatigue_detector'):
                try:
                    # 处理帧但不显示结果
                    processed_frame = self.fatigue_detector.process_frame(processed_frame, display=False)
                    self.update_fatigue_state()
                except Exception as e:
                    print(f"疲劳检测失败: {str(e)}")

            # 分心检测（简化版） - 不显示结果
            if hasattr(self, 'distraction_detector'):
                try:
                    # 处理帧但不显示结果
                    processed_frame = self.distraction_detector.process_frame(processed_frame)
                    self.update_distraction_state()
                except Exception as e:
                    print(f"分心检测失败: {str(e)}")

            # 更新检测结果显示
            self.update_detection_display()

        except Exception as e:
            print(f"处理摄像头帧时出错: {str(e)}")
            self.close_camera()  # 出错时关闭摄像头
        finally:
            if hasattr(self, 'processing_lock') and self.processing_lock.locked():
                self.processing_lock.release()  # 释放锁

    def display_frame(self, frame):
        """显示原始图像帧而不处理"""
        try:
            # 转换为Qt可显示的格式
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)

            # 使用固定大小缩放，保持比例
            p = convert_to_Qt_format.scaled(
                self.camera_display.width(),
                self.camera_display.height(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.camera_display.setPixmap(QPixmap.fromImage(p))
        except Exception as e:
            print(f"显示帧失败: {str(e)}")

    def update_fatigue_state(self):
        """更新疲劳检测状态"""
        if self.fatigue_detector:
            # 获取当前疲劳状态
            state = self.fatigue_detector.fatigue_state
            # 将英文状态转换为中文
            state_map = {
                "Normal": "正常",
                "Mild Fatigue": "轻度疲劳",
                "Severe Fatigue": "重度疲劳"
            }
            self.fatigue_state = state_map.get(state, state)

            # 获取点头次数
            self.nod_count = self.fatigue_detector.total_nods

    def update_distraction_state(self):
        """更新分心检测状态"""
        if self.distraction_detector:
            # 确保获取分心状态
            distraction_counts = self.distraction_detector.distraction_counts
            self.smoke_count = distraction_counts.get('smoke', 0)
            self.drink_count = distraction_counts.get('drink', 0)
            self.phone_count = distraction_counts.get('phone', 0)
            self.distracted_count = distraction_counts.get('distracted', 0)

            # 根据分心次数判断状态
            if self.distracted_count > 0 or self.phone_count > 0:
                self.distraction_state = "分心驾驶"
            elif self.smoke_count > 0 or self.drink_count > 0:
                self.distraction_state = "轻度分心"
            else:
                self.distraction_state = "正常"

    def simplified_distraction_detection(self, frame, display=False):
        """简化的分心检测，只使用头部姿态检测"""
        try:
            # 使用MediaPipe Face Mesh进行头部姿态检测
            results = self.distraction_detector.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if results.multi_face_landmarks:
                # 这里只进行头部姿态检测，不进行YOLO目标检测
                for face_landmarks in results.multi_face_landmarks:
                    h, w, _ = frame.shape

                    # 只绘制面部轮廓点（如果设置为显示）
                    if display:
                        face_oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
                                     377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103,
                                     67, 109]
                        for i in face_oval:
                            p = (int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h))
                            cv2.circle(frame, p, 1, (0, 255, 0), -1)

                    # 头部姿态检测代码（提取姿态信息但不绘制）
                    # 这里可以添加姿态分析代码，但不修改帧
        except Exception as e:
            print(f"简化分心检测失败: {str(e)}")

        return frame

    def update_detection_display(self, message=None):
        """更新检测结果显示"""
        # 如果提供了特定消息，直接显示
        if message:
            self.detection_content.setText(message)
            return

        # 正常检测结果显示
        if not hasattr(self, 'fatigue_detector') or not hasattr(self, 'distraction_detector'):
            text = "请先登录驾驶员并打开摄像头开始检测"
            self.detection_content.setText(text)
            return

        text = f"<b>疲劳状态:</b> {self.fatigue_state}<br>"
        text += f"<b>分心状态:</b> {self.distraction_state}<br><br>"

        text += "<b>分心行为统计:</b><br>"
        text += f"抽烟: {self.smoke_count} 次<br>"
        text += f"喝水: {self.drink_count} 次<br>"
        text += f"打电话: {self.phone_count} 次<br>"
        text += f"左顾右盼: {self.distracted_count} 次<br>"
        text += f"点头: {self.nod_count} 次<br><br>"

        text += "<b>生理信号:</b><br>"
        text += f"心率: {self.heart_rate} bpm<br>"
        text += f"握力: {self.grip_strength}%<br><br>"

        # 添加警告信息
        warnings = []
        if self.fatigue_state != "正常":
            warnings.append(f"检测到{self.fatigue_state}!")

        if self.distraction_state != "正常":
            warnings.append(f"检测到{self.distraction_state}!")

        if self.heart_rate_warning:
            warnings.append("心率过低!")

        if self.grip_strength_warning:
            warnings.append("握力下降!")

        if warnings:
            text += "<b>警告:</b><br>"
            text += "<font color='red'>" + "<br>".join(warnings) + "</font>"
            # 设置警告样式
            self.detection_content.setStyleSheet("""
                background-color: #fff3e0;
                border: 1px solid #ff9800;
                border-radius: 5px;
                padding: 10px;
                color: #e65100;
            """)
        else:
            text += "<b>状态:</b> 驾驶员状态良好"
            # 设置正常样式
            self.detection_content.setStyleSheet("""
                background-color: #e8f4f8;
                border: 1px solid #b3d9ff;
                border-radius: 5px;
                padding: 10px;
                color: #333;
            """)

        self.detection_content.setText(text)

    def close_camera(self):
        if self.is_camera_on:
            self.is_camera_on = False
            self.open_camera_btn.setEnabled(True)
            self.close_camera_btn.setEnabled(False)

            # 停止所有定时器
            if hasattr(self, 'timer') and self.timer.isActive():
                self.timer.stop()

            # 释放摄像头资源
            if hasattr(self, 'cap') and self.cap:
                try:
                    self.cap.release()
                except:
                    pass
                self.cap = None

            # 释放检测器资源
            if hasattr(self, 'fatigue_detector'):
                try:
                    self.fatigue_detector.release()
                except Exception as e:
                    logger.error(f"释放疲劳检测器资源时出错: {str(e)}")
                finally:
                    del self.fatigue_detector

            if hasattr(self, 'distraction_detector'):
                try:
                    self.fatigue_detector.release()
                except Exception as e:
                    logger.error(f"释放分心检测器资源时出错: {str(e)}")
                finally:
                    del self.fatigue_detector


            # 重置检测状态
            self.reset_detection_state()

            # 重置帧计数器
            self.frame_counter = 0
            self.last_processed_time = 0

            self.camera_display.setText("摄像头显示区域\n点击打开摄像头后即可显示拍摄内容")
            self.update_detection_display("摄像头已关闭")

    def update_timer(self):
        """更新计时器显示"""
        try:
            if self.start_time:
                current_time = QDateTime.currentDateTime()
                # 计算已用时间（秒）
                self.elapsed_time = self.start_time.secsTo(current_time)

                # 格式化时间显示
                hours = self.elapsed_time // 3600
                minutes = (self.elapsed_time % 3600) // 60
                seconds = self.elapsed_time % 60

                time_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

                # 更新UI显示
                if hasattr(self, 'time_label'):
                    self.time_label.setText(time_str)

                # 每5分钟显示一次休息提醒
                if self.elapsed_time % 300 == 0:  # 300秒 = 5分钟
                    self.update_detection_display("驾驶时间较长，请适当休息!")
        except Exception as e:
            print(f"更新计时器时出错: {str(e)}")

    def reset_detection_state(self):
        """重置检测状态"""
        self.fatigue_state = "正常"
        self.distraction_state = "正常"
        self.smoke_count = 0
        self.drink_count = 0
        self.phone_count = 0
        self.distracted_count = 0
        self.nod_count = 0
        self.heart_rate = 75
        self.grip_strength = 50
        self.heart_rate_warning = False
        self.grip_strength_warning = False

    def on_exit(self):
        self.close_camera()
        super().on_exit()

        # 保存检测数据到数据库
        self.save_detection_data()

    def save_detection_data(self):
        """保存检测数据到数据库"""
        if not self.driver_id:
            return

        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()
            c.execute('''UPDATE drivers
                         SET smoke_count=?,
                             drink_count=?,
                             phone_count=?,
                             distracted_count=?,
                             nod_count=?
                         WHERE id = ?''',
                      (self.smoke_count,
                       self.drink_count,
                       self.phone_count,
                       self.distracted_count,
                       self.nod_count,
                       self.driver_id))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"保存检测数据失败: {str(e)}")

    def on_return(self):
        # 修改返回逻辑，返回到驾驶者登录界面
        if self.parent and hasattr(self.parent, 'stack'):
            self.parent.stack.setCurrentIndex(2)  # 索引2是驾驶者登录界面

        # 关闭摄像头（如果已打开）
        self.close_camera()


class DriverDetailDialog(QDialog):
    def __init__(self, driver_id, driver_name, parent=None):
        super().__init__(parent)
        self.driver_id = driver_id
        self.driver_name = driver_name
        self.fatigue_detector = FatigueDetector()
        self.distraction_detector = DistractionDetector()
        self.initUI()

        self.fatigue_state = "未知"
        self.ear_value = 0.0
        self.mar_value = 0.0
        self.perclos = 0.0
        self.nod_frequency = 0.0
        self.head_angle = 0.0
        self.head_status = "未知"

        # 从数据库加载统计数据
        self.load_behavior_stats()

        # 创建检测器并传递driver_id
        self.fatigue_detector = FatigueDetector(driver_id)
        self.distraction_detector = DistractionDetector(driver_id)

        # 初始化统计变量
        self.smoke_count = 0
        self.drink_count = 0
        self.phone_count = 0
        self.distracted_count = 0
        self.nod_count = 0
        self.fatigue_state = "正常"
        self.last_update_time = time.time()

        # 模拟数据
        self.heart_rate = 75  # 初始心率
        self.grip_strength = 50  # 初始握力
        self.heart_rate_warning = False
        self.grip_strength_warning = False

        # 初始化为全屏
        self.setWindowState(Qt.WindowFullScreen)

        # 数据更新定时器
        self.data_timer = QTimer(self)
        self.data_timer.timeout.connect(self.update_simulated_data)
        self.data_timer.start(1000)  # 每秒更新一次模拟数据

    def load_behavior_stats(self):
        """从数据库加载该驾驶员的统计数据"""
        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()
            c.execute('''SELECT smoke_count,
                                drink_count,
                                phone_count,
                                distracted_count,
                                nod_count,
                                last_smoke_time,
                                last_drink_time,
                                last_phone_time,
                                last_distracted_time,
                                last_nod_time
                         FROM drivers
                         WHERE id = ?''',
                      (self.driver_id,))
            stats = c.fetchone()
            conn.close()

            if stats:
                # 解包所有值
                (self.smoke_count, self.drink_count, self.phone_count, self.distracted_count, self.nod_count,
                 self.last_smoke_time, self.last_drink_time, self.last_phone_time,
                 self.last_distracted_time, self.last_nod_time) = stats
            else:
                # 如果未找到记录，初始化所有值
                self.reset_behavior_stats()
                self.save_behavior_stats()

        except Exception as e:
            print(f"加载行为统计数据失败: {str(e)}")
            self.reset_behavior_stats()

    def reset_behavior_stats(self):
        """重置所有行为统计数据"""
        self.smoke_count = 0
        self.drink_count = 0
        self.phone_count = 0
        self.distracted_count = 0
        self.nod_count = 0
        self.last_smoke_time = 0
        self.last_drink_time = 0
        self.last_phone_time = 0
        self.last_distracted_time = 0
        self.last_nod_time = 0

    def save_behavior_stats(self):
        """保存行为统计数据到数据库"""
        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()
            c.execute('''UPDATE drivers
                         SET smoke_count=?,
                             drink_count=?,
                             phone_count=?,
                             distracted_count=?,
                             nod_count=?,
                             last_smoke_time=?,
                             last_drink_time=?,
                             last_phone_time=?,
                             last_distracted_time=?,
                             last_nod_time=?
                         WHERE id = ?''',
                      (self.smoke_count, self.drink_count, self.phone_count,
                       self.distracted_count, self.nod_count,
                       self.last_smoke_time, self.last_drink_time, self.last_phone_time,
                       self.last_distracted_time, self.last_nod_time,
                       self.driver_id))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"保存行为统计数据失败: {str(e)}")

    def initUI(self):
        self.setWindowTitle(f"驾驶员详情: {self.driver_name}")
        self.setMinimumSize(1000, 700)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # 顶部标题 - 调整字体大小确保显示完整
        title_widget = QWidget()
        title_layout = QHBoxLayout(title_widget)
        title_widget.setStyleSheet("background-color: #f8f9fa; padding: 10px;")
        title_widget.setFixedHeight(80)  # 增加高度以适应字体

        title_label = QLabel(f"驾驶员: {self.driver_name} ({self.driver_id})")
        title_label.setFont(QFont('Arial', 20))  # 调整字体大小确保显示完整

        # 添加全屏切换按钮
        fullscreen_btn = QPushButton("全屏/窗口")
        fullscreen_btn.setFont(QFont('Arial', 12))
        fullscreen_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a6572;
                color: white;
                border-radius: 5px;
                padding: 5px 10px;
            }
            QPushButton:hover {
                background-color: #344955;
            }
        """)
        fullscreen_btn.clicked.connect(self.toggle_fullscreen)

        back_btn = QPushButton("返回")
        back_btn.setFont(QFont('Arial', 14))
        back_btn.setStyleSheet("""
            QPushButton {
                background-color: #e63946;
                color: white;
                border-radius: 8px;
                padding: 8px 15px;
            }
            QPushButton:hover {
                background-color: #d62828;
            }
            QPushButton:pressed {
                background-color: #e63946;
            }
        """)
        back_btn.clicked.connect(self.accept)

        title_layout.addWidget(title_label)
        title_layout.addStretch()
        title_layout.addWidget(fullscreen_btn)
        title_layout.addWidget(back_btn)

        # 内容区域 - 使用QSplitter提供可调整的分隔条
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(10)
        splitter.setStyleSheet("QSplitter::handle { background-color: #d1d1d1; }")

        # 左侧：摄像头区域
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(5, 5, 5, 5)
        left_layout.setSpacing(10)
        left_widget.setStyleSheet("background-color: #f8f9fa; border-radius: 10px;")

        # 摄像头1区域
        camera1_widget = QWidget()
        camera1_layout = QVBoxLayout(camera1_widget)
        camera1_layout.setContentsMargins(5, 5, 5, 5)

        camera1_label = QLabel("疲劳检测")
        camera1_label.setAlignment(Qt.AlignCenter)
        camera1_label.setFont(QFont('Arial', 16))

        self.camera1_display = QLabel("摄像头1画面")
        self.camera1_display.setAlignment(Qt.AlignCenter)
        self.camera1_display.setMinimumSize(320, 240)  # 设置最小尺寸
        self.camera1_display.setStyleSheet("""
            border: 2px solid #ccc; 
            background-color: #e9ecef;
        """)

        camera1_layout.addWidget(camera1_label)
        camera1_layout.addWidget(self.camera1_display, 1)  # 添加伸缩因子

        # 摄像头2区域
        camera2_widget = QWidget()
        camera2_layout = QVBoxLayout(camera2_widget)
        camera2_layout.setContentsMargins(5, 5, 5, 5)

        camera2_label = QLabel("分心检测")
        camera2_label.setAlignment(Qt.AlignCenter)
        camera2_label.setFont(QFont('Arial', 16))

        self.camera2_display = QLabel("摄像头2画面")
        self.camera2_display.setAlignment(Qt.AlignCenter)
        self.camera2_display.setMinimumSize(320, 240)  # 设置最小尺寸
        self.camera2_display.setStyleSheet("""
            border: 2px solid #ccc; 
            background-color: #e9ecef;
        """)

        camera2_layout.addWidget(camera2_label)
        camera2_layout.addWidget(self.camera2_display, 1)  # 添加伸缩因子

        # 将两个摄像头区域放入垂直布局
        left_layout.addWidget(camera1_widget, 1)
        left_layout.addWidget(camera2_widget, 1)

        # 右侧：计数器和分析结果
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(15)
        right_widget.setStyleSheet("""
            background-color: #f8f9fa; 
            border-radius: 10px;
            padding: 10px;
        """)
        right_widget.setMinimumWidth(350)  # 设置最小宽度

        # 计数器区域
        counter_widget = QWidget()
        counter_layout = QVBoxLayout(counter_widget)
        counter_layout.setContentsMargins(10, 10, 10, 10)
        counter_widget.setStyleSheet("""
            border: 2px solid #dee2e6; 
            border-radius: 10px; 
            padding: 10px;
        """)

        counter_title = QLabel("行为统计")
        counter_title.setFont(QFont('Arial', 18, QFont.Bold))
        counter_title.setAlignment(Qt.AlignCenter)

        self.smoking_counter = QLabel("抽烟: 0")
        self.smoking_counter.setFont(QFont('Arial', 16))
        self.drinking_counter = QLabel("喝水: 0")
        self.drinking_counter.setFont(QFont('Arial', 16))
        self.phoning_counter = QLabel("打电话: 0")
        self.phoning_counter.setFont(QFont('Arial', 16))
        self.distracted_counter = QLabel("左顾右盼: 0")
        self.distracted_counter.setFont(QFont('Arial', 16))
        self.other_counter = QLabel("点头: 0")
        self.other_counter.setFont(QFont('Arial', 16))

        counter_layout.addWidget(counter_title)
        counter_layout.addWidget(self.smoking_counter)
        counter_layout.addWidget(self.drinking_counter)
        counter_layout.addWidget(self.phoning_counter)
        counter_layout.addWidget(self.distracted_counter)
        counter_layout.addWidget(self.other_counter)

        # 生理数据区域
        health_widget = QWidget()
        health_layout = QVBoxLayout(health_widget)
        health_layout.setContentsMargins(10, 10, 10, 10)
        health_widget.setStyleSheet("""
            border: 2px solid #dee2e6; 
            border-radius: 10px; 
            padding: 10px;
        """)

        health_title = QLabel("生理数据")
        health_title.setFont(QFont('Arial', 18, QFont.Bold))
        health_title.setAlignment(Qt.AlignCenter)

        # 心率数据
        heart_rate_widget = QWidget()
        heart_rate_layout = QHBoxLayout(heart_rate_widget)
        heart_rate_layout.setContentsMargins(0, 0, 0, 0)

        heart_rate_label = QLabel("心率:")
        heart_rate_label.setFont(QFont('Arial', 16))
        self.heart_rate_value = QLabel("75 bpm")
        self.heart_rate_value.setFont(QFont('Arial', 16))

        heart_rate_layout.addWidget(heart_rate_label)
        heart_rate_layout.addWidget(self.heart_rate_value)

        # 握力数据
        grip_widget = QWidget()
        grip_layout = QHBoxLayout(grip_widget)
        grip_layout.setContentsMargins(0, 0, 0, 0)

        grip_label = QLabel("握力:")
        grip_label.setFont(QFont('Arial', 16))
        self.grip_strength_value = QLabel("50%")
        self.grip_strength_value.setFont(QFont('Arial', 16))

        grip_layout.addWidget(grip_label)
        grip_layout.addWidget(self.grip_strength_value)

        health_layout.addWidget(health_title)
        health_layout.addWidget(heart_rate_widget)
        health_layout.addWidget(grip_widget)

        # 分析结果区域
        analysis_widget = QWidget()
        analysis_layout = QVBoxLayout(analysis_widget)
        analysis_layout.setContentsMargins(10, 10, 10, 10)
        analysis_widget.setStyleSheet("""
            border: 2px solid #dee2e6; 
            border-radius: 10px; 
            padding: 10px; 
        """)

        analysis_title = QLabel("分析结果")
        analysis_title.setFont(QFont('Arial', 18, QFont.Bold))
        analysis_title.setAlignment(Qt.AlignCenter)

        self.analysis_result = QLabel("正在分析驾驶员行为...")
        self.analysis_result.setFont(QFont('Arial', 14))
        self.analysis_result.setWordWrap(True)
        self.analysis_result.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.analysis_result.setStyleSheet("""
            color: #333; 
            padding: 10px;
            background-color: #ffffff;
            border-radius: 5px;
        """)

        analysis_layout.addWidget(analysis_title)
        analysis_layout.addWidget(self.analysis_result, 1)  # 添加伸缩因子

        right_layout.addWidget(counter_widget)
        right_layout.addWidget(health_widget)
        right_layout.addWidget(analysis_widget, 1)  # 分析结果区域占据剩余空间

        # 添加控件到分隔条
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 3)  # 左侧摄像头区域占3份
        splitter.setStretchFactor(1, 1)  # 右侧统计区域占1份

        # 底部：添加注销按钮 - 调整字体大小
        bottom_widget = QWidget()
        bottom_layout = QHBoxLayout(bottom_widget)
        bottom_widget.setFixedHeight(70)  # 固定高度

        delete_btn = QPushButton("注销驾驶员")
        delete_btn.setFont(QFont('Arial', 14))  # 减小字体大小
        delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #e63946;
                color: white;
                border-radius: 10px;
                padding: 8px 15px;  # 减小内边距
            }
            QPushButton:hover {
                background-color: #d62828;
            }
            QPushButton:pressed {
                background-color: #e63946;
            }
        """)
        delete_btn.clicked.connect(self.delete_driver)

        bottom_layout.addStretch()
        bottom_layout.addWidget(delete_btn)
        bottom_layout.addStretch()

        # 添加到主布局
        main_layout.addWidget(title_widget)
        main_layout.addWidget(splitter, 1)  # 分隔条占据主要空间
        main_layout.addWidget(bottom_widget)

        # 打开摄像头
        self.cap1 = cv2.VideoCapture(1)  # 主摄像头用于疲劳检测
        self.cap2 = cv2.VideoCapture(0)  # 辅助摄像头用于分心检测
        if not self.cap2.isOpened():
            self.cap2 = cv2.VideoCapture(0)  # 如果没有第二个摄像头，使用同一个

        # 设置关闭对话框时释放摄像头
        self.finished.connect(self.release_cameras)

        # 启动定时器更新摄像头画面
        self.camera_timer = QTimer(self)
        self.camera_timer.timeout.connect(self.update_camera_display)
        self.camera_timer.start(30)  # 30ms更新一次

    def toggle_fullscreen(self):
        """切换全屏模式"""
        if self.isFullScreen():
            self.showNormal()
            self.setMinimumSize(1000, 700)
            self.resize(1200, 800)
        else:
            self.showFullScreen()

    def update_camera_display(self):
        current_time = time.time()

        # 处理摄像头1（疲劳检测）
        if self.cap1.isOpened():
            ret, frame1 = self.cap1.read()
            if ret:
                # 使用疲劳检测器处理画面
                processed_frame1 = self.fatigue_detector.process_frame(frame1)

                # 只获取和存储疲劳状态
                if hasattr(self.fatigue_detector, 'fatigue_state'):
                    state = self.fatigue_detector.fatigue_state
                    # 将英文状态转换为中文
                    state_map = {
                        "Normal": "正常",
                        "Mild Fatigue": "轻度疲劳",
                        "Severe Fatigue": "重度疲劳"
                    }
                    self.fatigue_state = state_map.get(state, state)

                # 转换图像格式并显示
                rgb_image1 = cv2.cvtColor(processed_frame1, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image1.shape
                bytes_per_line = ch * w
                convert_to_Qt_format = QImage(rgb_image1.data, w, h, bytes_per_line, QImage.Format_RGB888)
                p = convert_to_Qt_format.scaled(
                    self.camera1_display.width(),
                    self.camera1_display.height(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                self.camera1_display.setPixmap(QPixmap.fromImage(p))

                # 收集疲劳检测数据
                if hasattr(self.fatigue_detector, 'total_nods'):
                    # 检测点头次数是否有增加
                    new_nod_count = self.fatigue_detector.total_nods
                    if new_nod_count > self.nod_count:
                        self.nod_count = new_nod_count
                        self.last_nod_time = current_time
                        # 保存到数据库
                        self.save_behavior_stats()

        # 处理摄像头2（分心检测）
        if self.cap2.isOpened():
            ret, frame2 = self.cap2.read()
            if ret:
                # 使用分心检测器处理画面
                processed_frame2 = self.distraction_detector.process_frame(frame2)

                # 转换图像格式并显示
                rgb_image2 = cv2.cvtColor(processed_frame2, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image2.shape
                bytes_per_line = ch * w
                convert_to_Qt_format = QImage(rgb_image2.data, w, h, bytes_per_line, QImage.Format_RGB888)
                p = convert_to_Qt_format.scaled(
                    self.camera2_display.width(),
                    self.camera2_display.height(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                self.camera2_display.setPixmap(QPixmap.fromImage(p))

                # 收集分心检测数据
                if hasattr(self.distraction_detector, 'distraction_counts'):
                    counts = self.distraction_detector.distraction_counts

                    if counts.get('smoke', 0) > self.smoke_count:
                        self.smoke_count = counts['smoke']
                        self.last_smoke_time = current_time
                        self.save_behavior_stats()

                        # 检测喝水行为
                    if counts.get('drink', 0) > self.drink_count:
                        self.drink_count = counts['drink']
                        self.last_drink_time = current_time
                        self.save_behavior_stats()

                        # 检测打电话行为
                    if counts.get('phone', 0) > self.phone_count:
                        self.phone_count = counts['phone']
                        self.last_phone_time = current_time
                        self.save_behavior_stats()

                        # 检测左顾右盼行为
                    if counts.get('distracted', 0) > self.distracted_count:
                        self.distracted_count = counts['distracted']
                        self.last_distracted_time = current_time
                        self.save_behavior_stats()

        # 更新右侧统计信息（每0.5秒更新一次，避免过于频繁）
        if current_time - self.last_update_time > 0.5:
            self.update_statistics()
            self.last_update_time = current_time

    def update_simulated_data(self):
        """更新模拟的心率和握力数据"""
        # 随机变化心率（±5）
        self.heart_rate += random.randint(-5, 5)
        # 确保心率在合理范围内
        self.heart_rate = max(60, min(self.heart_rate, 100))

        # 随机变化握力（±3%）
        self.grip_strength += random.randint(-3, 3)
        # 确保握力在合理范围内
        self.grip_strength = max(40, min(self.grip_strength, 70))

        # 更新显示
        self.heart_rate_value.setText(f"{self.heart_rate} bpm")
        self.grip_strength_value.setText(f"{self.grip_strength}%")

        # 检查警告条件
        self.heart_rate_warning = self.heart_rate < 65
        self.grip_strength_warning = self.grip_strength < 45

        # 更新分析结果
        self.update_statistics()

    def update_statistics(self):
        """更新右侧统计信息"""
        # 更新行为统计
        self.smoking_counter.setText(f"抽烟: {self.smoke_count}")
        self.drinking_counter.setText(f"喝水: {self.drink_count}")
        self.phoning_counter.setText(f"打电话: {self.phone_count}")
        self.distracted_counter.setText(f"左顾右盼: {self.distracted_count}")
        self.other_counter.setText(f"点头: {self.nod_count}")

        # 更新分析结果
        analysis_text = f"疲劳状态: {self.fatigue_state}\n"
        analysis_text += f"心率: {self.heart_rate} bpm | 握力: {self.grip_strength}%\n\n"

        # 根据生理数据添加警告
        if self.heart_rate_warning and self.grip_strength_warning:
            analysis_text += "警告: 心率和握力同时异常! 驾驶员可能处于极度疲劳状态!"
        elif self.heart_rate_warning:
            analysis_text += "警告: 心率过低! 驾驶员可能处于疲劳状态。"
        elif self.grip_strength_warning:
            analysis_text += "警告: 握力下降! 驾驶员可能处于疲劳状态。"
        else:
            analysis_text += "生理指标正常。"

        # 根据疲劳状态添加建议
        if "疲劳" in self.fatigue_state:
            analysis_text += "\n\n警告: 驾驶员可能处于疲劳状态，建议立即休息！"
            # 设置警告样式
            self.analysis_result.setStyleSheet("color: #d32f2f; background-color: #ffebee; padding: 10px;")
        elif self.heart_rate_warning or self.grip_strength_warning:
            analysis_text += "\n\n警告: 驾驶员生理指标异常，建议关注！"
            self.analysis_result.setStyleSheet("color: #d32f2f; background-color: #ffebee; padding: 10px;")
        else:
            analysis_text += "\n\n驾驶员状态良好，注意力集中。"
            # 设置正常样式
            self.analysis_result.setStyleSheet("color: #388e3c; background-color: #e8f5e9; padding: 10px;")

        self.analysis_result.setText(analysis_text)

    # 在DriverDetailDialog关闭时保存最终数据
    def release_cameras(self):
        """释放摄像头和定时器资源"""
        try:
            # 停止所有定时器
            if hasattr(self, 'camera_timer') and self.camera_timer.isActive():
                self.camera_timer.stop()
            if hasattr(self, 'data_timer') and self.data_timer.isActive():
                self.data_timer.stop()

            # 保存状态
            if hasattr(self, 'fatigue_detector'):
                self.fatigue_detector.save_state()
            if hasattr(self, 'distraction_detector'):
                self.distraction_detector.save_state()

            # 释放摄像头
            if hasattr(self, 'cap1'):
                self.cap1.release()
            if hasattr(self, 'cap2'):
                self.cap2.release()
        except Exception as e:
            print(f"释放资源时出错: {str(e)}")

    def delete_driver(self):
        """删除当前驾驶员"""
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要注销驾驶员 {self.driver_name} ({self.driver_id}) 吗？\n此操作不可撤销！",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            try:
                conn = sqlite3.connect('drivers.db')
                c = conn.cursor()
                c.execute("DELETE FROM drivers WHERE id=?", (self.driver_id,))
                conn.commit()
                conn.close()

                QMessageBox.information(self, "成功", f"驾驶员 {self.driver_name} 已被注销！")
                self.accept()  # 关闭对话框
            except Exception as e:
                QMessageBox.critical(self, "错误", f"注销驾驶员失败: {str(e)}")

    def get_fatigue_state(self):
        """获取当前疲劳状态信息"""
        if not hasattr(self.fatigue_detector, 'fatigue_state'):
            return "未知"

        state = self.fatigue_detector.fatigue_state
        # 将英文状态转换为中文
        state_map = {
            "Normal": "正常",
            "Mild Fatigue": "轻度疲劳",
            "Severe Fatigue": "重度疲劳"
        }
        return state_map.get(state, state)

    def get_fatigue_details(self):
        """获取疲劳检测的详细数据"""
        details = []

        details.append(f"眼睛纵横比(EAR): {self.ear_value:.3f}")
        details.append(f"嘴巴纵横比(MAR): {self.mar_value:.3f}")
        details.append(f"眼睑闭合时间占比(PERCLOS): {self.perclos * 100:.1f}%")
        details.append(f"点头频率: {self.nod_frequency:.1f}/分钟")
        details.append(f"头部状态: {self.head_status} ({self.head_angle:.1f}度)")

        return "\n".join(details)

    def closeEvent(self, event):
        """重写关闭事件处理"""
        self.release_cameras()
        event.accept()


# ======================== 主窗口 ========================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.current_driver = None
        self.initUI()
        self.create_database()

    def initUI(self):
        self.setWindowTitle('驾驶者管理系统')
        self.setGeometry(100, 100, 800, 600)
        self.showFullScreen()

        # 创建数据库连接
        self.create_database()

        # 创建页面栈
        self.stack = QStackedWidget()

        # 添加各个页面
        self.initial_page = InitialPage(self)
        self.register_page = DriverRegistrationPage(self)
        self.driver_login_page = DriverLoginPage(self)
        self.admin_login_page = AdminLoginPage(self)
        self.driving_page = DrivingPage(self)  # 确保传递self作为父对象
        self.admin_interface_page = AdminInterfacePage(self)

        self.stack.addWidget(self.initial_page)  # 0
        self.stack.addWidget(self.register_page)  # 1
        self.stack.addWidget(self.driver_login_page)  # 2
        self.stack.addWidget(self.admin_login_page)  # 3
        self.stack.addWidget(self.driving_page)  # 4
        self.stack.addWidget(self.admin_interface_page)  # 5

        self.setCentralWidget(self.stack)

    def create_database(self):
        try:
            conn = sqlite3.connect('drivers.db')
            c = conn.cursor()

            # 创建drivers表，包含所有行为统计字段
            c.execute('''CREATE TABLE IF NOT EXISTS drivers
                         (
                             id
                             TEXT
                             PRIMARY
                             KEY,
                             name
                             TEXT,
                             smoke_count
                             INTEGER
                             DEFAULT
                             0,
                             drink_count
                             INTEGER
                             DEFAULT
                             0,
                             phone_count
                             INTEGER
                             DEFAULT
                             0,
                             distracted_count
                             INTEGER
                             DEFAULT
                             0,
                             nod_count
                             INTEGER
                             DEFAULT
                             0,
                             last_smoke_time
                             REAL
                             DEFAULT
                             0,
                             last_drink_time
                             REAL
                             DEFAULT
                             0,
                             last_phone_time
                             REAL
                             DEFAULT
                             0,
                             last_distracted_time
                             REAL
                             DEFAULT
                             0,
                             last_nod_time
                             REAL
                             DEFAULT
                             0
                         )''')

            # ... 其余表创建代码 ...

            conn.commit()
            conn.close()
        except Exception as e:
            QMessageBox.critical(self, "错误", f"数据库初始化失败: {str(e)}")

    # ======================== 程序入口 ========================

if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # 使用Fusion风格，更加现代
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())