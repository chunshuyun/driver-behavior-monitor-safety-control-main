import cv2
import numpy as np
import mediapipe as mp
import pyttsx3
import time

# 初始化语音引擎
engine = pyttsx3.init()
engine.setProperty('rate', 180)
engine.setProperty('volume', 1)
voices = engine.getProperty('voices')
engine.setProperty('voice', voices[0].id)


def text_to_speech(text):
    """语音输出函数"""
    engine.say(text)
    engine.runAndWait()


# 初始化 MediaPipe 人脸网格
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=4,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# 头部姿态检测参数
model_points = np.array([
    (0.0, 0.0, 0.0),  # 鼻尖
    (0.0, -330.0, -65.0),  # 下巴
    (-225.0, 170.0, -135.0),  # 左眼左角
    (225.0, 170.0, -135.0),  # 右眼右角
    (-150.0, -150.0, -125.0),  # 左嘴角
    (150.0, -150.0, -125.0)  # 右嘴角
], dtype=np.float64)

# 对应的MediaPipe关键点索引
FACE_LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]


def calculate_ear(eye_points):
    """计算眼睛纵横比（EAR）"""
    p0, p1, p2, p3, p4, p5 = eye_points
    vertical1 = np.linalg.norm(p1 - p5)
    vertical2 = np.linalg.norm(p2 - p4)
    horizontal = np.linalg.norm(p0 - p3)
    return (vertical1 + vertical2) / (2.0 * horizontal + 1e-6)


def calculate_mar(mouth_points):
    """计算嘴巴纵横比（MAR）"""
    top, bottom, left, right = mouth_points
    vertical = np.linalg.norm(top - bottom)
    horizontal = np.linalg.norm(left - right)
    return vertical / (horizontal + 1e-6)


def get_head_pose(image_points, frame_w, frame_h):
    """计算头部姿态"""
    focal_length = frame_w
    camera_matrix = np.array([
        [focal_length, 0, frame_w / 2],
        [0, focal_length, frame_h / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))

    (success, rotation_vector, translation_vector) = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)

    if not success:
        return None, None, None, None, None, None, None

    rmat, _ = cv2.Rodrigues(rotation_vector)
    proj_matrix = np.hstack((rmat, translation_vector))
    euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)[6]

    pitch = euler_angles[0][0]
    yaw = euler_angles[1][0]
    roll = euler_angles[2][0]

    return pitch, yaw, roll, rotation_vector, translation_vector, camera_matrix, dist_coeffs


# 眼睛和嘴部关键点索引
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 380, 374]
MOUTH_TOP_INDEX = 13
MOUTH_BOTTOM_INDEX = 14
MOUTH_LEFT_INDEX = 61
MOUTH_RIGHT_INDEX = 291

# 新增适应期参数
ADAPTATION_FRAMES = 1000
adaptation_complete = False


# 疲劳判断参数
EAR_THRESHOLD = 0.2 # 眼睛闭合
MAR_THRESHOLD = 0.4 # 单独嘴巴阈值
HEAD_DOWN_THRESHOLD = 15 # 低头的阈值设定
PERCLOS_WINDOW = 200

# 疲劳检测阈值
EAR_LOW = 0.2 # 眼睛闭合阈值
MAR_HIGH = 0.4 # 嘴巴闭合判断
PERCLOS_MILD = 0.12 # 单独设定
PERCLOS_COMBO = 0.1 # 轻度组合
NOD_FREQ_MILD = 40 # 轻度疲劳点头频率
PERCLOS_SEVERE = 0.8 # 重度组合
NOD_FREQ_SEVERE = 45 # 重度疲劳频率

# 持续时间阈值（秒）
DURATION_THRESHOLD = 3.0 # 持续触发疲劳的时间

# 点头检测参数
NOD_CONFIRM_FRAMES = 3 # 确定点头的帧数
NOD_MIN_INTERVAL = 0.5 # 两次点头的最小时间
NOD_ANGLE_THRESHOLD = 15 # 抬头低头的阈值判断
MAX_NOD_MEMORY = 10 # 存储最近点头记录的数量

# 初始化参数
perclos_queue = []
nod_times = []
frame_counter = 0
last_pitch = 0
start_time = time.time()

# 疲劳状态计时器
ear_low_start = None
mar_high_start = None
fatigue_state = "Normal"
last_alert_time = 0
alert_interval = 1

# 疲劳计数器
ear_low_duration = 0
mar_high_duration = 0

# 点头检测参数
nod_state = "normal"  # 状态：normal, down, up
confirming_frames = 0
peak_down_angle = 0
nod_history = []  # 存储最近点头信息
total_nods = 0  # 总点头次数

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()
    frame_counter += 1
    ear_value = 0.0
    mar_value = 0.0
    head_status = "Normal"
    head_angle = 0.0
    current_nod = 0  # 当前帧是否检测到点头

    # MediaPipe 处理
    results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]

        # 头部姿态检测
        image_points = []
        for index in FACE_LANDMARK_INDICES:
            landmark = landmarks[index]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            image_points.append([x, y])

        image_points = np.array(image_points, dtype=np.float64)

        # 获取头部姿态参数
        pose_results = get_head_pose(image_points, w, h)
        if pose_results[0] is not None:
            pitch, yaw, roll, rotation_vector, translation_vector, camera_matrix, dist_coeffs = pose_results
            head_angle = pitch
            head_status = "Head Down" if head_angle < -HEAD_DOWN_THRESHOLD else "Normal"

            # 点头检测状态机
            if nod_state == "normal":
                if head_angle < -NOD_ANGLE_THRESHOLD:  # 进入低头状态
                    nod_state = "down"
                    peak_down_angle = head_angle
            elif nod_state == "down":
                if head_angle > -NOD_ANGLE_THRESHOLD:  # 从低头转为抬头
                    nod_state = "up"
                    confirming_frames = 1
                elif head_angle < peak_down_angle:  # 更新最大低头角度
                    peak_down_angle = head_angle
            elif nod_state == "up":
                confirming_frames += 1
                if confirming_frames >= NOD_CONFIRM_FRAMES:  # 连续多帧确认
                    # 计算点头幅度（从最低点到最高点）
                    nod_amplitude = abs(peak_down_angle) + abs(head_angle)

                    # 检查是否满足有效点头条件
                    if nod_amplitude > NOD_ANGLE_THRESHOLD:
                        # 检查时间间隔，避免重复计数
                        if not nod_times or (current_time - nod_times[-1] > NOD_MIN_INTERVAL):
                            current_nod = 1  # 有效点头
                            total_nods += 1
                            nod_times.append(current_time)

                            # 记录点头信息
                            nod_info = {
                                "time": current_time,
                                "amplitude": nod_amplitude,
                                "angle": head_angle
                            }
                            nod_history.append(nod_info)

                            # 保持历史记录不超过MAX_NOD_MEMORY条
                            if len(nod_history) > MAX_NOD_MEMORY:
                                nod_history.pop(0)

                            print(f"Detected nod #{total_nods} at {time.strftime('%H:%M:%S')}")

                    nod_state = "normal"
                    confirming_frames = 0
                elif head_angle < -NOD_ANGLE_THRESHOLD:  # 抬头过程中又低头
                    nod_state = "down"
                    confirming_frames = 0

            last_pitch = pitch

        # 绘制3D轴线（可选）
        if rotation_vector is not None and translation_vector is not None and camera_matrix is not None and dist_coeffs is not None:
            axis = np.float32([[50, 0, 0], [0, 50, 0], [0, 0, 50]]).reshape(-1, 3)
            nose_tip = tuple(image_points[0].astype(int))
            imgpts, _ = cv2.projectPoints(
                axis,
                rotation_vector,
                translation_vector,
                camera_matrix,
                dist_coeffs
            )
            cv2.line(frame, nose_tip, tuple(imgpts[0].ravel().astype(int)), (255, 0, 0), 3)
            cv2.line(frame, nose_tip, tuple(imgpts[1].ravel().astype(int)), (0, 255, 0), 3)
            cv2.line(frame, nose_tip, tuple(imgpts[2].ravel().astype(int)), (0, 0, 255), 3)

        # 眼睛EAR计算
        left_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in LEFT_EYE_INDICES]
        right_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in RIGHT_EYE_INDICES]
        ear_value = (calculate_ear(np.array(left_eye)) + calculate_ear(np.array(right_eye))) / 2

        # 更新PERCLOS队列
        perclos_queue.append(1 if ear_value < EAR_THRESHOLD else 0)
        if len(perclos_queue) > PERCLOS_WINDOW:
            perclos_queue.pop(0)

        # 嘴部MAR计算
        mouth_top = (int(landmarks[MOUTH_TOP_INDEX].x * w), int(landmarks[MOUTH_TOP_INDEX].y * h))
        mouth_bottom = (int(landmarks[MOUTH_BOTTOM_INDEX].x * w), int(landmarks[MOUTH_BOTTOM_INDEX].y * h))
        mouth_left = (int(landmarks[MOUTH_LEFT_INDEX].x * w), int(landmarks[MOUTH_LEFT_INDEX].y * h))
        mouth_right = (int(landmarks[MOUTH_RIGHT_INDEX].x * w), int(landmarks[MOUTH_RIGHT_INDEX].y * h))

        vertical = np.linalg.norm(np.array(mouth_top) - np.array(mouth_bottom))
        horizontal = np.linalg.norm(np.array(mouth_left) - np.array(mouth_right))
        mar_value = vertical / (horizontal + 1e-6)

        # 绘制面部关键点
        face_oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
                     148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
        for i in face_oval:
            p = (int(landmarks[i].x * w), int(landmarks[i].y * h))
            cv2.circle(frame, p, 1, (0, 255, 0), -1)
        for point in left_eye + right_eye:
            cv2.circle(frame, point, 2, (255, 0, 0), -1)
        for point in [mouth_top, mouth_bottom, mouth_left, mouth_right]:
            cv2.circle(frame, point, 2, (0, 0, 255), -1)

    # 计算点头频率（每分钟点头次数）
    if len(nod_times) >= 2:
        # 计算最近点头的时间间隔（秒）
        time_window = current_time - nod_times[0]
        if time_window > 0:  # 避免除零错误
            nod_frequency = len(nod_times) / (time_window / 60.0)  # 转换为每分钟次数
        else:
            nod_frequency = 0
    else:
        nod_frequency = 0

    # 计算PERCLOS值
    perclos = (sum(perclos_queue) / min(len(perclos_queue), PERCLOS_WINDOW)) if perclos_queue else 0

    # 更新EAR低持续时间
    if ear_value < EAR_LOW:
        if ear_low_start is None:
            ear_low_start = current_time
        ear_low_duration = current_time - ear_low_start
    else:
        ear_low_start = None
        ear_low_duration = 0

    # 更新MAR高持续时间
    if mar_value > MAR_HIGH:
        if mar_high_start is None:
            mar_high_start = current_time
        mar_high_duration = current_time - mar_high_start
    else:
        mar_high_start = None
        mar_high_duration = 0

    # 疲劳状态检测
    mild_fatigue = False
    severe_fatigue = False

    # 轻度疲劳条件
    if (ear_low_duration >= DURATION_THRESHOLD or
            mar_high_duration >= DURATION_THRESHOLD or
            perclos >= PERCLOS_MILD or
            nod_frequency >= NOD_FREQ_MILD or
            (perclos >= PERCLOS_COMBO and ear_value < EAR_LOW and mar_value > MAR_THRESHOLD)):
        mild_fatigue = True

    # 重度疲劳条件
    if (perclos > PERCLOS_SEVERE and
            ear_value < EAR_LOW and
            nod_frequency > NOD_FREQ_SEVERE and
            mar_value > MAR_THRESHOLD):
        severe_fatigue = True

    # 更新疲劳状态
    if severe_fatigue:
        new_state = "Severe Fatigue"
    elif mild_fatigue:
        new_state = "Mild Fatigue"
    else:
        new_state = "Normal"

    if fatigue_state != "Normal" and not mild_fatigue and not severe_fatigue:
        new_state = "Normal"

    # 状态变化时更新
    if new_state != fatigue_state:
        fatigue_state = new_state
        # 语音报警（避免频繁报警）
        if current_time - last_alert_time > alert_interval:
            if fatigue_state == "Severe Fatigue":
                text_to_speech("重度疲劳")
                print("ALERT: Severe Fatigue! Please stop and rest immediately.")
            elif fatigue_state == "Mild Fatigue":
                text_to_speech("轻度疲劳")
                print("ALERT: Mild Fatigue! Please take a break.")
            last_alert_time = current_time

    # 显示信息
    info_y = 30
    cv2.putText(frame, f"PERCLOS: {perclos * 100:.2f}%", (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, f"EAR: {ear_value:.3f} ({'Open' if ear_value >= EAR_THRESHOLD else 'Closed'})",
                (10, info_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0) if ear_value >= EAR_THRESHOLD else (0, 0, 255), 2)
    cv2.putText(frame, f"MAR: {mar_value:.3f}", (10, info_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.putText(frame, f"Nod Freq: {nod_frequency:.2f}/min", (10, info_y + 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.putText(frame, f"Head: {head_status} ({head_angle:.1f} deg)", (10, info_y + 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255) if head_status == "Head Down" else (0, 0, 255), 2)

    # 显示疲劳状态
    fatigue_color = (0, 0, 255) if fatigue_state != "Normal" else (0, 255, 0)
    cv2.putText(frame, f"Fatigue State: {fatigue_state}", (10, info_y + 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1, fatigue_color, 2)

    # 显示持续时间
    cv2.putText(frame, f"EAR Low: {ear_low_duration:.1f}s", (10, info_y + 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255) if ear_low_duration >= DURATION_THRESHOLD else (255, 255, 255), 2)
    cv2.putText(frame, f"MAR High: {mar_high_duration:.1f}s", (10, info_y + 280),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255) if mar_high_duration >= DURATION_THRESHOLD else (255, 255, 255), 2)

    # 显示点头统计信息
    cv2.putText(frame, f"Nod Count: {total_nods}", (10, info_y + 320),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # 显示最近一次点头信息
    if nod_history:
        last_nod = nod_history[-1]
        time_ago = current_time - last_nod['time']
        cv2.putText(frame, f"Last Nod: {time_ago:.1f}s ago", (10, info_y + 360),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Amplitude: {last_nod['amplitude']:.1f} deg", (10, info_y + 400),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Fatigue Detection System", frame)
    if cv2.waitKey(1) == 27:  # 按ESC退出
        break

cap.release()
cv2.destroyAllWindows()