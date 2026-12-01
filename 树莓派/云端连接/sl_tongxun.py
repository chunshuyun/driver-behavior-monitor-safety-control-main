#=========树莓派和arduino的USB通讯===============#
import serial
import time
import sys
import signal
from datetime import datetime


class SensorDataMonitor:
    def __init__(self, port='/dev/ttyUSB', baudrate=115200):
        """初始化传感器数据监控"""
        self.port = port
        self.baudrate = baudrate
        self.serial = None
        self.is_running = False

        # 数据统计
        self.pressure_data = []
        self.heart_rate_data = []
        self.start_time = datetime.now()

    def connect(self):
        """连接到串口"""
        try:
            self.serial = serial.Serial(self.port, self.baudrate, timeout=1)
            time.sleep(2)  # 等待串口初始化
            print(f"成功连接到 {self.port}，波特率 {self.baudrate}")
            print("按 Ctrl+C 退出程序")
            return True
        except Exception as e:
            print(f"连接失败: {str(e)}")
            return False

    def start_monitoring(self):
        """开始监控数据"""
        if not self.serial or not self.serial.is_open:
            print("未连接到串口")
            return

        self.is_running = True
        try:
            while self.is_running:
                if self.serial.in_waiting > 0:
                    line = self.serial.readline().decode('utf-8').strip()
                    if line:
                        self.process_data(line)

                # 定期显示统计信息
                if len(self.heart_rate_data) > 0 and time.time() % 10 < 0.1:
                    self.show_statistics()

                time.sleep(0.1)  # 减轻CPU负载

        except KeyboardInterrupt:
            print("\n程序被用户中断")
        except Exception as e:
            print(f"监控过程中出错: {str(e)}")
        finally:
            self.stop_monitoring()

    def process_data(self, line):
        """处理接收到的数据"""
        try:
            if "压力:" in line and "心率:" in line:
                # 解析压力和心率
                parts = line.split("|")
                pressure_part = parts[0].strip()
                heart_rate_part = parts[1].strip()

                pressure = float(pressure_part.split(":")[1].split("N")[0].strip())
                heart_rate = int(heart_rate_part.split(":")[1].split("BPM")[0].strip())

                # 记录数据
                self.pressure_data.append(pressure)
                self.heart_rate_data.append(heart_rate)

                # 打印实时数据
                timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                print(f"[{timestamp}] 压力: {pressure:.2f} N, 心率: {heart_rate} BPM")

        except Exception as e:
            print(f"解析数据出错: {line} ({str(e)})")

    def show_statistics(self):
        """显示数据统计信息"""
        if not self.pressure_data or not self.heart_rate_data:
            return

        # 计算统计值
        duration = (datetime.now() - self.start_time).total_seconds()
        pressure_avg = sum(self.pressure_data[-20:]) / min(20, len(self.pressure_data))
        heart_rate_avg = sum(self.heart_rate_data[-20:]) / min(20, len(self.heart_rate_data))
        heart_rate_min = min(self.heart_rate_data[-60:]) if len(self.heart_rate_data) >= 60 else "N/A"
        heart_rate_max = max(self.heart_rate_data[-60:]) if len(self.heart_rate_data) >= 60 else "N/A"

        # 打印统计信息
        print("\n===== 统计信息 =====")
        print(f"运行时间: {duration:.1f} 秒")
        print(f"最近20次压力平均值: {pressure_avg:.2f} N")
        print(f"最近20次心率平均值: {heart_rate_avg:.1f} BPM")
        if isinstance(heart_rate_min, int):
            print(f"最近60次心率范围: {heart_rate_min} - {heart_rate_max} BPM")
        print("====================\n")

    def stop_monitoring(self):
        """停止监控并清理资源"""
        self.is_running = False
        if self.serial and self.serial.is_open:
            self.serial.close()
        print("监控已停止")


def main():
    port = '/dev/ttyUSB0'
    baudrate = 115200

    if len(sys.argv) > 1:
        port = sys.argv[1]
    if len(sys.argv) > 2:
        baudrate = int(sys.argv[2])

    monitor = SensorDataMonitor(port, baudrate)

    if monitor.connect():
        monitor.start_monitoring()


if __name__ == "__main__":
    main()