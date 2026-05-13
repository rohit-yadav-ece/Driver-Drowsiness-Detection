# 👁️ Driver Drowsiness Detection System

![Python](https://img.shields.io/badge/Python-3.14-blue?style=flat&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-Real--time-green?style=flat&logo=opencv)
![Status](https://img.shields.io/badge/Status-Working-brightgreen?style=flat)

> **Real-time driver drowsiness detection using webcam,
> OpenCV Haar Cascades, and eye-state classification —
> triggers audio and visual alerts to prevent accidents.**

---

## 🎯 Problem Statement

Driver drowsiness causes **20% of all road accidents**
globally. This system detects early signs of drowsiness
in real time using a standard webcam — no special
hardware required.

---

## ⚡ How It Works
---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Face Detection | OpenCV Haar Cascades |
| Eye Detection | OpenCV Haar Cascades |
| Image Processing | OpenCV, NumPy |
| Alert System | Windows Sound (winsound) |
| Language | Python 3.14 |

---

## 📊 System Performance

| Metric | Value |
|--------|-------|
| Detection method | Haar Cascade Classifier |
| Alert threshold | 2 seconds eyes closed |
| Processing speed | ~30 FPS real-time |
| Alert type | Audio beep + Red visual banner |

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/rohit-yadav-ece/Driver-Drowsiness-Detection.git
cd Driver-Drowsiness-Detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run detection
```bash
python drowsiness_detector.py
```

### 4. Controls
- **Look at camera** — system detects your face and eyes
- **Close eyes 2+ seconds** — triggers drowsiness alert
- **Press Q** — quit the application

---

## 🔍 Detection Logic

```python
if eyes_detected == 0:
    start_timer()
    if timer >= 2.0 seconds:
        trigger_alert()  # Beep + Red banner
else:
    reset_timer()
    status = "AWAKE"
```

---

## 📁 Project Structure
---

## 🔮 Future Improvements

- Add MPU6050 head tilt detection
- Deploy on Raspberry Pi / ESP32
- Add heart rate monitoring (MAX30100)
- GPS-based emergency alert system
- Mobile app integration via MQTT/Firebase

---

## 💡 Real-World Application

This system is directly extensible to:
- **Smart helmet** systems for two-wheeler riders
- **Fleet management** drowsiness monitoring
- **ADAS** (Advanced Driver Assistance Systems)
- **IoT integration** with ESP32 for vehicle-level alerts

---

## 👨‍💻 Author

**Rohit Yadav**
B.Tech Electronics & Communication Engineering
Birla Institute of Technology, Mesra (CGPA: 8.7/10.00)
Research Intern — IIT Guwahati

🔗 [GitHub](https://github.com/rohit-yadav-ece) |
📧 btech15094.23@bitmesra.ac.in
