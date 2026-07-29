"""Utility package for Deepfake Authenticator."""
from .logger import setup_logger
from .video_proc import VideoProcessor
from .face_detect import FaceDetector
from .audio_proc import AudioProcessor

__all__ = ['setup_logger', 'VideoProcessor', 'FaceDetector', 'AudioProcessor']
