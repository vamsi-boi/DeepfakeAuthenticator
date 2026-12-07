# Multi-Modal Deepfake Video and Audio Authenticator (Phase 1 Baseline)

**Domain:** Computer Vision, Audio Signal Processing, Deep Learning & Digital Forensics  
**Academic Level:** CSE-AIML Minor Project (Phase 1 Setup & Preprocessing Engine)

---

## 📌 Project Overview
This project provides a robust, multi-modal preprocessing architecture to evaluate digital media authenticity. 

### Key Capabilities (Phase 1):
1. **Video Frame Extraction:** OpenCV stream parsing & configurable temporal frame sampling ($5\text{ FPS}$ default).
2. **Facial ROI Localization:** MediaPipe Face Detection (with Haar Cascade fallback), bounding box padding ($+15\%$), and $224 \times 224 \times 3$ RGB spatial normalization.
3. **Audio Track Isolation:** MoviePy audio demuxing into standardized $16\text{ kHz}$ Mono PCM WAV signals.
4. **Acoustic Signal Processing:** Librosa computation of 20-dimensional Mel-Frequency Cepstral Coefficients (MFCCs) and STFT Log-Mel Spectrogram arrays (`.npy`).
5. **Modern Web Interface:** Flask backend controller with Bootstrap 5 drag-and-drop video upload dashboard and visual preprocessing inspection preview.

---

## 📁 Repository Directory Layout

```
DeepfakeAuthenticator/
├── app.py                      # Flask Application Controller & Route Handlers
├── config.py                   # Global Configuration & Parameter Settings
├── requirements.txt            # Python Dependency Specification
├── README.md                   # Technical Documentation
│
├── utils/                      # Modular Processing Engines
│   ├── __init__.py
│   ├── logger.py               # Structured Application Logger
│   ├── video_proc.py           # OpenCV Video Stream & Frame Slicing Engine
│   ├── face_detect.py          # MediaPipe Face Localization & Bounding Box Engine
│   └── audio_proc.py           # MoviePy Demuxing & Librosa MFCC Generator
│
├── templates/                  # Frontend HTML Layouts
│   ├── base.html               # Master Layout (Bootstrap 5 & Dark Theme)
│   ├── index.html              # Drag-and-Drop Video Ingestion Dashboard
│   └── preview.html            # Preprocessing Results & Matrix Inspector View
│
├── static/                     # Assets & Client-Side Scripts
│   ├── css/
│   │   └── style.css           # Custom Glassmorphism UI Styling
│   └── js/
│       └── main.js             # Asynchronous Upload & Progress Handler
│
├── uploads/                    # Temporary Storage for Uploaded Media Files
├── extracted_frames/           # Output Directory for Sliced & Cropped Face ROIs
├── extracted_audio/            # Output Directory for WAV Audio & .npy Feature Matrices
├── models/                     # Reserved for Phase 2 Deep Learning Weights
└── dataset/                    # Benchmark Dataset Storage (FF++, Celeb-DF, ASVspoof)
    └── raw_videos/
        ├── real/
        └── fake/
```

---

## 🚀 Environment Setup & Execution Guide

### 1. Prerequisites
- Python 3.10+
- Virtual Environment tool (`venv` or `conda`)

### 2. Virtual Environment Setup
```bash
# Clone the repository
git clone https://github.com/vamsi-boi/DeepfakeAuthenticator.git
cd DeepfakeAuthenticator

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# Upgrade pip & install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Running the Flask Server
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000` to interact with the Phase 1 upload and preprocessing dashboard.


## 👥 Contributors

- [Vamsi Krishna Patnaik](https://github.com/vamsi-boi)
- Srusti Padhy
