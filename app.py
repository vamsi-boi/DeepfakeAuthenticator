import os
import uuid
import json
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from werkzeug.utils import secure_filename

from config import Config
from utils import setup_logger, VideoProcessor, FaceDetector, AudioProcessor

logger = setup_logger("AppController")

app = Flask(__name__)
app.config.from_object(Config)

# Initialize application directories
Config.init_directories()

# Instantiate preprocessing engines
video_processor = VideoProcessor(target_fps=Config.DEFAULT_SAMPLE_FPS)
face_detector = FaceDetector(target_size=Config.TARGET_FACE_SIZE, min_confidence=Config.FACE_CONFIDENCE_THRESHOLD)
audio_processor = AudioProcessor(sample_rate=Config.AUDIO_SAMPLE_RATE, n_mfcc=Config.NUM_MFCC)

def allowed_file(filename):
    """Check if uploaded file has an allowed video extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Render main drag-and-drop file upload dashboard."""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """
    Handle video file upload and initiate Phase 1 preprocessing pipeline:
    1. Video Frame Extraction (OpenCV)
    2. Facial ROI Detection & Normalization (MediaPipe/Haar Cascade)
    3. Audio Extraction & Demuxing (MoviePy)
    4. MFCC & Log-Mel Spectrogram Feature Generation (Librosa)
    """
    if 'video_file' not in request.files:
        return jsonify({'error': 'No file part in request'}), 400

    file = request.files['video_file']
    if file.filename == '':
        return jsonify({'error': 'No video file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': f'Invalid file format. Allowed formats: {", ".join(Config.ALLOWED_EXTENSIONS)}'}), 400

    # 1. Save uploaded file with unique UUID session prefix
    session_id = str(uuid.uuid4())[:8]
    safe_name = secure_filename(file.filename)
    filename = f"{session_id}_{safe_name}"
    video_path = os.path.join(Config.UPLOAD_FOLDER, filename)
    file.save(video_path)

    logger.info(f"Session [{session_id}]: Saved video upload to {video_path}")

    # Create session-specific output directories
    session_frames_dir = os.path.join(Config.EXTRACTED_FRAMES_FOLDER, session_id)
    session_faces_dir = os.path.join(Config.EXTRACTED_FRAMES_FOLDER, f"{session_id}_faces")
    session_audio_dir = os.path.join(Config.EXTRACTED_AUDIO_FOLDER, session_id)

    os.makedirs(session_frames_dir, exist_ok=True)
    os.makedirs(session_faces_dir, exist_ok=True)
    os.makedirs(session_audio_dir, exist_ok=True)

    try:
        # Step A: Video Frame Extraction
        logger.info(f"Session [{session_id}]: Step 1 - Extracting Video Frames...")
        video_meta = video_processor.extract_frames(video_path, session_frames_dir)

        # Step B: Face Detection & Spatial Normalization (Cropping to 224x224)
        logger.info(f"Session [{session_id}]: Step 2 - Detecting and Cropping Facial ROIs...")
        face_results = face_detector.process_frames_directory(session_frames_dir, session_faces_dir)

        # Step C: Audio Demuxing & Conversion to 16kHz WAV
        logger.info(f"Session [{session_id}]: Step 3 - Extracting Audio Track...")
        wav_path = os.path.join(session_audio_dir, "audio.wav")
        audio_meta = audio_processor.extract_audio_from_video(video_path, wav_path)

        # Step D: Librosa Acoustic Feature Extraction
        acoustic_meta = {'status': False, 'reason': 'No audio track'}
        if audio_meta.get('has_audio') and audio_meta.get('wav_path'):
            logger.info(f"Session [{session_id}]: Step 4 - Generating MFCCs and Spectrograms...")
            acoustic_meta = audio_processor.compute_acoustic_features(audio_meta['wav_path'], session_audio_dir)

        # Save session metadata log
        summary = {
            'session_id': session_id,
            'filename': safe_name,
            'video_meta': video_meta,
            'faces_detected_count': sum(1 for r in face_results if r.get('face_detected')),
            'audio_meta': audio_meta,
            'acoustic_meta': acoustic_meta
        }
        
        metadata_file = os.path.join(session_frames_dir, "metadata.json")
        with open(metadata_file, 'w') as f:
            json.dump(summary, f, indent=4)

        return jsonify({
            'success': True,
            'session_id': session_id,
            'redirect_url': url_for('preview', session_id=session_id)
        })

    except Exception as e:
        logger.error(f"Session [{session_id}] processing error: {e}", exc_info=True)
        return jsonify({'error': f"Preprocessing pipeline failed: {str(e)}"}), 500

@app.route('/preview/<session_id>')
def preview(session_id):
    """Render Phase 1 preprocessing results preview dashboard."""
    session_frames_dir = os.path.join(Config.EXTRACTED_FRAMES_FOLDER, session_id)
    metadata_file = os.path.join(session_frames_dir, "metadata.json")

    if not os.path.exists(metadata_file):
        flash("Processing session not found or expired.", "danger")
        return redirect(url_for('index'))

    with open(metadata_file, 'r') as f:
        meta = json.load(f)

    # Get sample cropped face frame paths for display
    session_faces_dir = os.path.join(Config.EXTRACTED_FRAMES_FOLDER, f"{session_id}_faces")
    cropped_faces = []
    if os.path.exists(session_faces_dir):
        cropped_faces = [f for f in sorted(os.listdir(session_faces_dir)) if f.endswith('.jpg')][:12]

    return render_template('preview.html', meta=meta, faces=cropped_faces, session_id=session_id)

@app.route('/static_frames/<session_id>/<filename>')
def serve_frame(session_id, filename):
    """Serve preprocessed frame images."""
    from flask import send_from_directory
    folder = os.path.join(Config.EXTRACTED_FRAMES_FOLDER, f"{session_id}_faces")
    return send_from_directory(folder, filename)

if __name__ == '__main__':
    logger.info("Starting Multi-Modal Deepfake Authenticator (Phase 1 Dev Server)...")
    app.run(host='0.0.0.0', port=5000, debug=os.environ.get('FLASK_DEBUG', '0') == '1')
