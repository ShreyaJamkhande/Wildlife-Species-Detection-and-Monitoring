# 🐾 AI-Powered Wildlife Species Detection and Monitoring System
An AI-powered wildlife species detection and monitoring system that uses deep learning and computer vision to identify and classify animals from images, supporting biodiversity conservation and automated wildlife monitoring.

A computer vision-based wildlife monitoring system that detects, identifies, and tracks wildlife species in images and videos using YOLOv8, DeepSORT, and PyTorch.

---

## 📌 Project Overview

The **AI-Powered Wildlife Species Detection and Monitoring System** is designed to automate wildlife observation using deep learning and computer vision techniques. The system detects multiple animal species in real-time, tracks their movement across video frames, and records observations for wildlife monitoring and biodiversity conservation.

The project integrates **YOLOv8** for object detection, **DeepSORT** for multi-object tracking, **PyTorch** for deep learning inference, **PyQt6** for the graphical user interface, and **SQLite** for storing detection records.

---

## 🚀 Features

- Real-time wildlife species detection using **YOLOv8**
- Multi-object tracking using **DeepSORT**
- Detection of multiple wildlife species from images and videos
- GPU acceleration with **CUDA** (if available)
- Interactive desktop application built with **PyQt6**
- Automatic wildlife observation logging using **SQLite**
- Confidence-based filtering to improve detection accuracy
- Live monitoring dashboard with detection statistics

---

## 🛠️ Technologies Used

- Python
- PyTorch
- YOLOv8 (Ultralytics)
- OpenCV
- DeepSORT
- PyQt6
- SQLite
- NumPy

---

## 🎯 Supported Animal Classes

The model is trained to detect the following wildlife species:

- Lion
- Tiger
- Elephant
- Deer
- Zebra
- Bear
- Giraffe
- Leopard
- Wolf
- Fox
- Dog
- Cat
- Cow
- Horse
- Buffalo

---

## 🏗️ System Workflow

1. Load image or video input.
2. Perform wildlife detection using YOLOv8.
3. Filter detections based on confidence score.
4. Track detected animals across frames using DeepSORT.
5. Display bounding boxes with species labels.
6. Store detection information in SQLite database.
7. Present live monitoring statistics through the GUI.

---

## 📂 Project Structure

```
Wildlife-Species-Detection-and-Monitoring/
│
├── run_gui.py                 # Application entry point
├── src/
│   ├── pipeline.py            # Detection pipeline
│   ├── detection/             # YOLOv8 detection module
│   ├── tracking/              # DeepSORT tracking
│   ├── preprocessing/         # Image preprocessing
│   ├── database/              # SQLite database
│   ├── gui/                   # PyQt6 interface
│   └── utils/                 # Utility functions
│
├── configs/
├── data/
├── models/
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/Wildlife-Species-Detection-and-Monitoring.git

cd Wildlife-Species-Detection-and-Monitoring
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
python run_gui.py
```

---

## 📊 Key Functionalities

- Wildlife Species Detection
- Real-Time Object Tracking
- Image and Video Processing
- GPU-Accelerated Inference
- Wildlife Activity Logging
- Interactive Monitoring Dashboard

---

## 📈 Future Enhancements

- Bird species detection
- Animal behavior analysis
- Heatmap visualization
- Cloud database integration
- Mobile application support
- GPS-enabled wildlife monitoring

---

## 👩‍💻 Developed By

**Shreya Ganesh Jamkhande**

Computer Science Engineering Student

---

## 📄 License

This project is developed for educational and research purposes.
