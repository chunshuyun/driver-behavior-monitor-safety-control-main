// 握力传感器配置
const int fsrPin = 36;
float calibrationFactor = 0.1;
int zeroOffset = 0;
bool fsrCalibrated = false;
const int fsrCalibrationSamples = 100;
int fsrCalibrationValues[fsrCalibrationSamples];
int fsrCalibrationIndex = 0;

// 心率传感器配置
const int heartRatePin = 39;
unsigned long heartRateSampleTime = 0;
unsigned long heartRatePreviousMillis = 0;
const int heartRateSampleRate = 200;
const int heartRateBufferSize = 100;
int heartRateBuffer[heartRateBufferSize];
int heartRateBufferIndex = 0;
int heartRateValue = 0;
int heartRatePeakCount = 0;
int heartRateLastPeak = 0;
int heartRateThreshold = 1500;
int heartRateMin = 4095;
int heartRateMax = 0;
bool heartBeatDetected = false;
int heartRateConsecutiveBeats = 0;
int heartRateBpmBuffer[10];
int heartRateBpmBufferIndex = 0;
int heartRateFilteredBPM = 0;

// 通信协议常量定义
#define START_BYTE 0xAA
#define END_BYTE 0x55
#define CMD_PING 0x01
#define CMD_SET_CALIB 0x02
#define CMD_GET_DATA 0x03

// 通信缓冲区
#define BUFFER_SIZE 64
uint8_t rxBuffer[BUFFER_SIZE];
int rxBufferIndex = 0;
bool inFrame = false;

void setup() {
  // 原有初始化代码...
  Serial.begin(115200);
  Serial.println("握力和心率监测系统启动中...");
  
  // 配置传感器引脚
  pinMode(fsrPin, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(heartRatePin, ADC_11db);
  
  // 初始化缓冲区
  for (int i = 0; i < fsrCalibrationSamples; i++) {
    fsrCalibrationValues[i] = 0;
  }
  
  for (int i = 0; i < heartRateBufferSize; i++) {
    heartRateBuffer[i] = 0;
  }
  
  for (int i = 0; i < 10; i++) {
    heartRateBpmBuffer[i] = 0;
  }
  
  Serial.println("握力传感器校准开始，请保持无压力状态...");
}

void loop() {
  // 握力传感器校准
  if (!fsrCalibrated) {
    if (fsrCalibrationIndex < fsrCalibrationSamples) {
      fsrCalibrationValues[fsrCalibrationIndex] = analogRead(fsrPin);
      fsrCalibrationIndex++;
      delay(10);
    } else {
      // 计算零点偏移
      zeroOffset = 0;
      for (int i = 0; i < fsrCalibrationSamples; i++) {
        zeroOffset += fsrCalibrationValues[i];
      }
      zeroOffset /= fsrCalibrationSamples;
      
      fsrCalibrated = true;
      Serial.print("握力传感器校准完成，偏移值: ");
      Serial.println(zeroOffset);
    }
    return;
  }
  
  // 心率传感器采样控制
  if (millis() - heartRateSampleTime >= (1000 / heartRateSampleRate)) {
    heartRateSampleTime = millis();
    
    // 读取心率传感器数据
    int heartRateSensorValue = analogRead(heartRatePin);
    
    // 更新心率信号范围
    if (heartRateSensorValue < heartRateMin) heartRateMin = heartRateSensorValue;
    if (heartRateSensorValue > heartRateMax) heartRateMax = heartRateSensorValue;
    
    // 存入心率缓冲区
    heartRateBuffer[heartRateBufferIndex] = heartRateSensorValue;
    heartRateBufferIndex = (heartRateBufferIndex + 1) % heartRateBufferSize;
    
    // 心率信号处理
    int heartRateFilteredValue = applyHighPassFilter(heartRateBuffer, heartRateBufferIndex);
    detectHeartBeat(heartRateFilteredValue);
    
    // 每秒计算一次心率
    if (millis() - heartRatePreviousMillis >= 1000) {
      calculateHeartRate();
      heartRatePreviousMillis = millis();
    }
  }
  
  // 握力传感器数据读取（与心率采样异步）
  static unsigned long fsrLastRead = 0;
  if (millis() - fsrLastRead >= 100) {  // 10Hz采样率
    fsrLastRead = millis();
    
    int fsrRawValue = analogRead(fsrPin);
    int fsrAdjustedValue = zeroOffset - fsrRawValue;
    if (fsrAdjustedValue < 0) fsrAdjustedValue = 0;
    
    float fsrVoltage = fsrAdjustedValue * 3.3 / 4095;
    float pressure = fsrVoltage * calibrationFactor;
    
    // 输出合并数据
    Serial.print("压力: ");
    Serial.print(pressure, 2);
    Serial.print(" N | 心率: ");
    Serial.print(heartRateFilteredBPM);
    Serial.println(" BPM");
  }
  
  // 通信处理
  processIncomingCommands();
}

// 心率高通滤波函数
int applyHighPassFilter(int buffer[], int index) {
  static int highPass = 0;
  const float alphaHP = 0.95;
  
  highPass = alphaHP * (highPass + buffer[(index - 1 + heartRateBufferSize) % heartRateBufferSize] - 
                        buffer[(index - 5 + heartRateBufferSize) % heartRateBufferSize]);
  
  return highPass;
}

// 心率检测函数
void detectHeartBeat(int filteredValue) {
  heartRateThreshold = heartRateMin + (heartRateMax - heartRateMin) / 2;
  
  if (filteredValue > heartRateThreshold && filteredValue > heartRateLastPeak) {
    heartRateLastPeak = filteredValue;
  }
  
  if (filteredValue < heartRateThreshold && heartRateLastPeak > heartRateThreshold && !heartBeatDetected) {
    heartRatePeakCount++;
    heartBeatDetected = true;
    
    static unsigned long lastBeatTime = 0;
    unsigned long currentTime = millis();
    if (lastBeatTime > 0) {
      unsigned long beatInterval = currentTime - lastBeatTime;
      if (beatInterval > 250 && beatInterval < 2000) {
        int currentBPM = 60000 / beatInterval;
        
        heartRateBpmBuffer[heartRateBpmBufferIndex] = currentBPM;
        heartRateBpmBufferIndex = (heartRateBpmBufferIndex + 1) % 10;
        
        heartRateConsecutiveBeats++;
      }
    }
    lastBeatTime = currentTime;
  }
  
  if (filteredValue < heartRateThreshold) {
    heartRateLastPeak = 0;
    heartBeatDetected = false;
  }
  
  static unsigned long resetTime = 0;
  if (millis() - resetTime > 10000) {
    heartRateMin = filteredValue;
    heartRateMax = filteredValue;
    resetTime = millis();
  }
}

// 心率计算函数
void calculateHeartRate() {
  if (heartRateConsecutiveBeats >= 3) {
    int sum = 0;
    int count = 0;
    for (int i = 0; i < 10; i++) {
      if (heartRateBpmBuffer[i] > 0) {
        sum += heartRateBpmBuffer[i];
        count++;
      }
    }
    
    if (count > 0) {
      heartRateValue = sum / count;
      
      if (heartRateFilteredBPM == 0) {
        heartRateFilteredBPM = heartRateValue;
      } else {
        heartRateFilteredBPM = (int)(0.2 * heartRateValue + 0.8 * heartRateFilteredBPM);
      }
    }
  }
  
  heartRatePeakCount = 0;
}

// 处理来自树莓派的命令
void processIncomingCommands() {
  while (Serial.available() > 0) {
    uint8_t byte = Serial.read();
    
    if (!inFrame) {
      if (byte == START_BYTE) {
        inFrame = true;
        rxBufferIndex = 0;
      }
    } else {
      if (byte == END_BYTE) {
        // 完整帧接收完成，处理命令
        if (rxBufferIndex >= 2) {  // 至少有命令和长度字节
          uint8_t length = rxBuffer[0];
          uint8_t cmd = rxBuffer[1];
          
          // 校验长度
          if (length == rxBufferIndex - 1) {
            // 计算校验和（简单异或）
            uint8_t checksum = 0;
            for (int i = 0; i < rxBufferIndex; i++) {
              checksum ^= rxBuffer[i];
            }
            
            // 处理命令
            handleCommand(cmd, rxBuffer + 2, length - 1);
          }
        }
        inFrame = false;
      } else {
        // 存储数据字节
        if (rxBufferIndex < BUFFER_SIZE) {
          rxBuffer[rxBufferIndex++] = byte;
        } else {
          // 缓冲区溢出，丢弃帧
          inFrame = false;
        }
      }
    }
  }
}

// 处理命令
void handleCommand(uint8_t cmd, uint8_t* data, uint8_t length) {
  float pressure;
  uint32_t pressureInt;
  
  switch (cmd) {
    case CMD_PING:
      sendResponse(CMD_PING, NULL, 0);
      break;
      
    case CMD_SET_CALIB:
      if (length >= 4) {
        calibrationFactor = ((float)((data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3])) / 1000.0;
        sendResponse(CMD_SET_CALIB, (uint8_t*)&calibrationFactor, 4);
      }
      break;
      
    case CMD_GET_DATA:
      // 构建数据帧
      uint8_t responseData[10];
      
      // 添加压力数据（浮点数转换为4字节）
      pressure = calculatePressure();
      pressureInt = (uint32_t)(pressure * 1000);
      responseData[0] = (pressureInt >> 24) & 0xFF;
      responseData[1] = (pressureInt >> 16) & 0xFF;
      responseData[2] = (pressureInt >> 8) & 0xFF;
      responseData[3] = pressureInt & 0xFF;
      
      // 添加心率数据
      responseData[4] = (heartRateFilteredBPM >> 8) & 0xFF;
      responseData[5] = heartRateFilteredBPM & 0xFF;
      
      // 添加状态信息
      responseData[6] = fsrCalibrated ? 1 : 0;
      responseData[7] = heartRateConsecutiveBeats;
      
      sendResponse(CMD_GET_DATA, responseData, 8);
      break;
      
    default:
      // 未知命令
      sendErrorResponse(cmd, 0x01);
      break;
  }
}

// 发送响应
void sendResponse(uint8_t cmd, uint8_t* data, uint8_t length) {
  Serial.write(START_BYTE);
  Serial.write(length + 2);  // 命令字节和校验和字节
  Serial.write(cmd);
  
  // 发送数据
  if (data && length > 0) {
    for (int i = 0; i < length; i++) {
      Serial.write(data[i]);
    }
  }
  
  // 计算并发送校验和
  uint8_t checksum = length + 2;
  checksum ^= cmd;
  if (data && length > 0) {
    for (int i = 0; i < length; i++) {
      checksum ^= data[i];
    }
  }
  Serial.write(checksum);
  
  Serial.write(END_BYTE);
}

// 发送错误响应
void sendErrorResponse(uint8_t cmd, uint8_t errorCode) {
  uint8_t data[2] = { cmd, errorCode };
  sendResponse(0xFF, data, 2);
}

// 计算压力
float calculatePressure() {
  int fsrRawValue = analogRead(fsrPin);
  int fsrAdjustedValue = zeroOffset - fsrRawValue;
  if (fsrAdjustedValue < 0) fsrAdjustedValue = 0;
  
  float fsrVoltage = fsrAdjustedValue * 3.3 / 4095;
  float pressure = fsrVoltage * calibrationFactor;
  return pressure;
}