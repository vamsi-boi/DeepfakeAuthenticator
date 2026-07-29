import os

class Config:
    """Central configuration for Deepfake Authenticator application."""
    SECRET_KEY = os.environ.get('SECRET_KEY', 'deepfake_authenticator_secret_key_2026')
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))

    # Media Storage Paths
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    EXTRACTED_FRAMES_FOLDER = os.path.join(BASE_DIR, 'extracted_frames')
    EXTRACTED_AUDIO_FOLDER = os.path.join(BASE_DIR, 'extracted_audio')
    MODELS_FOLDER = os.path.join(BASE_DIR, 'models')
    DATASET_FOLDER = os.path.join(BASE_DIR, 'dataset')

    # Upload Constraints
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB max file size
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

    # Video Preprocessing Configuration
    DEFAULT_SAMPLE_FPS = 5  # Sample 5 frames per second
    TARGET_FACE_SIZE = (224, 224)  # Width, Height for face cropping
    FACE_CONFIDENCE_THRESHOLD = 0.70  # MediaPipe confidence score

    # Audio Preprocessing Configuration
    AUDIO_SAMPLE_RATE = 16000  # 16 kHz Mono WAV
    NUM_MFCC = 20  # Number of MFCC coefficients to extract
    N_FFT = 2048
    HOP_LENGTH = 512

    @classmethod
    def init_directories(cls):
        """Ensure all required runtime directories exist."""
        directories = [
            cls.UPLOAD_FOLDER,
            cls.EXTRACTED_FRAMES_FOLDER,
            cls.EXTRACTED_AUDIO_FOLDER,
            cls.MODELS_FOLDER,
            cls.DATASET_FOLDER,
            os.path.join(cls.DATASET_FOLDER, 'raw_videos', 'real'),
            os.path.join(cls.DATASET_FOLDER, 'raw_videos', 'fake'),
            os.path.join(cls.BASE_DIR, 'docs')
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
