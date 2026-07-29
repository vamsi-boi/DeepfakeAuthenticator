# Multi-Modal Deepfake Video & Audio Authenticator
## Technical Architecture, Module Specifications & Operational Breakdown

---

### Document Overview
This document provides an in-depth technical reference for the **Multi-Modal Deepfake Video and Audio Authenticator using Deep Learning (Phase 1 Baseline)**. It details every technology used, system module, mathematical transformation, operational pipeline step, and output data structure with concrete examples.

---

# 1. System Overview & Data Flow Architecture

```
[ User Input Video (.mp4/.avi/.mov) ]
                 │
                 ▼
    ┌─────────────────────────┐
    │   Flask Upload Handler  │  --> File Validation & UUID Assignment (e.g., a1b2c3d4)
    └────────────┬────────────┘
                 │
      ┌──────────┴──────────┐
      ▼                     ▼
┌───────────┐         ┌───────────┐
│  Visual   │         │   Audio   │
│  Stream   │         │  Stream   │
└─────┬─────┘         └─────┬─────┘
      │                     │
      ▼                     ▼
┌───────────┐         ┌───────────┐
│  OpenCV   │         │  MoviePy  │  --> Frame Slicing (5 FPS) & Audio Demuxing (16kHz WAV)
└─────┬─────┘         └─────┬─────┘
      │                     │
      ▼                     ▼
┌───────────┐         ┌───────────┐
│ MediaPipe │         │  Librosa  │  --> Face Bounding, 15% Padding, 224x224 Crop
└─────┬─────┘         └─────┬─────┘      & STFT / 20-MFCC Feature Matrix Generation
      │                     │
      └──────────┬──────────┘
                 ▼
┌─────────────────────────────┐
│  Preprocessed Data Storage  │  --> Output Cropped JPEGs & .npy Tensor Matrices
└─────────────────────────────┘
```

---

# 2. Module Specifications & Operational Mechanics

## Module 1: Web Controller & Session Management

### 1. Technologies Used
- **Flask (v2.3+):** Python WSGI framework handling HTTP routing, session endpoints, and template rendering.
- **Werkzeug (`secure_filename`):** Sanitizes user-uploaded filenames to prevent path traversal security vulnerabilities.
- **Python `uuid` Module:** Generates cryptographically unique 8-character session keys.

### 2. How It Works
1. Client uploads a video file via an HTTP `POST` request to `/upload`.
2. Flask checks file extension against allowed formats: `.mp4`, `.avi`, `.mov`, `.mkv`.
3. Assigns a unique UUID prefix (e.g., `a1b2c3d4`) to isolate concurrent processing sessions into separate directories:
   - `uploads/a1b2c3d4_sample.mp4`
   - `extracted_frames/a1b2c3d4/`
   - `extracted_frames/a1b2c3d4_faces/`
   - `extracted_audio/a1b2c3d4/`

### 3. Example Output
```json
{
  "success": true,
  "session_id": "a1b2c3d4",
  "redirect_url": "/preview/a1b2c3d4"
}
```

---

## Module 2: Video Stream Processing & Frame Sampling

### 1. Technologies Used
- **OpenCV (`cv2.VideoCapture`, `cv2.imwrite`):** High-performance computer vision library used for stream decoding and frame rendering.

### 2. How It Works
1. `cv2.VideoCapture` opens the uploaded video stream and extracts metadata:
   - Original FPS ($FPS_{orig}$)
   - Total Frame Count ($N_{total}$)
   - Total Video Duration ($T = N_{total} / FPS_{orig}$)
2. Calculates the frame sampling interval:
   $$\text{Sample Interval} = \left\lfloor \frac{FPS_{orig}}{FPS_{target}} \right\rfloor$$
3. Sequentially reads video frames. When `frame_idx % Sample_Interval == 0`, the frame is encoded and written to disk as `frame_XXXX.jpg`.

### 3. Concrete Example
- **Input Video Specs:** 10-second clip recorded at 30 FPS ($N_{total} = 300$ frames).
- **Target Sampling Rate:** 5 FPS.
- **Interval Calculation:** $\lfloor 30 / 5 \rfloor = 6$ (Saves 1 frame every 6 frames).
- **Output:** **50 raw sampled JPEG frames** (`frame_0000.jpg` through `frame_0049.jpg`).

---

## Module 3: Facial ROI Detection & Spatial Normalization

### 1. Technologies Used
- **MediaPipe Face Detection (BlazeFace Model):** Sub-millisecond single-stage deep learning face detector.
- **OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`):** Feature-based algorithmic fallback detector.

### 2. How It Works
1. MediaPipe analyzes each sampled frame image and computes face bounding box coordinates $(x, y, w, h)$ and confidence score $S \in [0, 1]$.
2. Filters out low-confidence detections ($S < 0.70$).
3. **Context Padding Addition:** Expands bounding box boundaries by $15\%$ so critical facial boundary context (forehead hairline, jawline, ears) is retained:
   $$x_1 = \max(0, x - 0.15 \cdot w), \quad y_1 = \max(0, y - 0.15 \cdot h)$$
   $$x_2 = \min(W_{orig}, x + 1.15 \cdot w), \quad y_2 = \min(H_{orig}, y + 1.15 \cdot h)$$
4. **Spatial Normalization:** Crops the padded facial ROI and resizes it using bilinear interpolation to standardized dimensions ($224 \times 224 \times 3$ RGB).

### 3. Concrete Example
- **Original Frame Dimensions:** $1920 \times 1080$ pixels.
- **Raw Face Bounding Box:** $(x=500, y=200, w=300, h=300)$.
- **Padded Crop Coordinates:** $(x_1=455, y_1=155, x_2=845, y_2=545)$ (Box size: $390 \times 390$).
- **Normalized Output:** $224 \times 224 \times 3$ image saved as `crop_frame_0001.jpg`.

---

## Module 4: Audio Track Isolation & Demuxing

### 1. Technologies Used
- **MoviePy (`VideoFileClip.audio`):** Python multimedia engine used for audio track demuxing.

### 2. How It Works
1. Parses container demuxing headers for MP4, AVI, or MOV files.
2. Demuxes raw audio stream from visual stream without quality degradation.
3. Encodes and writes single-channel (Mono) uncompressed **16 kHz PCM WAV** format (`audio.wav`).

### 3. Concrete Example
- **Container Input:** Stereo $44.1\text{ kHz}$ AAC audio inside `.mp4` container.
- **Output File:** `audio.wav` ($16,000\text{ Hz}$, 16-bit PCM Mono signal).

---

## Module 5: Acoustic Feature Matrix Generation

### 1. Technologies Used
- **Librosa (v0.10+):** Audio signal processing library used for Short-Time Fourier Transforms (STFT) and Mel-filterbank analysis.
- **NumPy:** Numerical array library used for exporting feature tensors to compressed `.npy` files.

### 2. How It Works
1. **Short-Time Fourier Transform (STFT):** Computes time-frequency spectrum over short overlapping Hann windows ($N_{fft} = 2048$, $N_{hop} = 512$).
2. **Log-Mel Spectrogram Generation:** Converts linear frequency spectrum to non-linear human auditory **Mel Scale**:
   $$M(f) = 2595 \log_{10}\left(1 + \frac{f}{700}\right)$$
3. **Mel-Frequency Cepstral Coefficients (MFCCs):** Applies Discrete Cosine Transform (DCT-II) to log-Mel spectrogram to derive 20 acoustic coefficients per temporal frame window.

### 3. Concrete Example
For a **10-second** audio clip at $16,000\text{ Hz}$ ($160,000$ audio samples):
- **MFCC Matrix (`mfcc_features.npy`):**
  - **Array Shape:** `(20, 313)` $\rightarrow$ 20 acoustic coefficients across 313 temporal windows.
- **Log-Mel Spectrogram Matrix (`mel_spectrogram.npy`):**
  - **Array Shape:** `(128, 313)` $\rightarrow$ 128 Mel frequency channels across 313 temporal windows.

---

## Module 6: Responsive Web User Dashboard

### 1. Technologies Used
- **HTML5 & Bootstrap 5.3:** Modern responsive layout framework and dark-mode styling tokens.
- **Custom CSS3 (Glassmorphic Theme):** Translucent frosted cards, subtle gradients, and micro-animations.
- **Vanilla JavaScript (Fetch API):** Drag-and-drop file listener, client-size validation ($<100\text{ MB}$), asynchronous HTTP POST requests, and real-time progress bar tracking.

### 2. How It Works
1. User drops video file onto drop zone element `#dropZone`.
2. Client JS validates file size ($<100\text{ MB}$) and file extension.
3. User clicks "Run Phase 1 Preprocessing". JS sends asynchronous `fetch('/upload')` request and animates progress bar ($0\% \rightarrow 100\%$).
4. Server completes preprocessing and returns session URL. JS redirects browser to `/preview/a1b2c3d4`.
5. Preview page renders extracted face thumbnail grid ($224 \times 224$) and acoustic matrix shape summaries.

---

# 3. Summary Table of Operations

| Module | Core Tool / Library | Input Format | Operational Process | Output Product |
| :--- | :--- | :--- | :--- | :--- |
| **Session Control** | Flask & Werkzeug | HTTP POST Upload | Format validation, UUID assignment | Session folders in `/uploads` |
| **Frame Extraction** | OpenCV | Raw Video (`.mp4`) | Stream decoding, 5 FPS sampling | Sliced JPEGs (`frame_XXXX.jpg`) |
| **Face Detection** | MediaPipe & Haar | Raw frame JPEGs | BlazeFace localization, 15% padding, resize | Normal Cropped faces ($224\times224\times3$) |
| **Audio Demuxing** | MoviePy | Raw Video (`.mp4`) | Audio track isolation, 16kHz resampling | Mono WAV audio (`audio.wav`) |
| **Acoustic Processing**| Librosa & NumPy | `.wav` Audio file | STFT, Mel-filterbank, 20-MFCC calculation | `mfcc_features.npy` & `mel_spectrogram.npy` |
| **User Dashboard** | Bootstrap 5 & JS | Browser events | Drag & drop, async upload, visual preview | Interactive web inspection dashboard |

---
*Document prepared for Academic Supervisor Review and Project Viva Presentation.*
