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

void setup() {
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