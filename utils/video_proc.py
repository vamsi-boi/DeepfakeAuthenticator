import os
import cv2
from .logger import setup_logger

logger = setup_logger("VideoProcessor")

class VideoProcessor:
    """Handles video frame extraction and sampling using OpenCV."""

    def __init__(self, target_fps=5):
        self.target_fps = target_fps

    def extract_frames(self, video_path, output_dir):
        """
        Extracts sampled video frames at `target_fps` rate.
        
        Args:
            video_path (str): Path to the input video file.
            output_dir (str): Output directory to store extracted raw frames.
            
        Returns:
            dict: Metadata including total frames, sampled frame count, FPS, and frame file paths.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found at: {video_path}")

        os.makedirs(output_dir, exist_ok=True)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {video_path}")

        original_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / original_fps if original_fps > 0 else 0

        # Calculate sampling interval
        sample_interval = max(1, int(round(original_fps / self.target_fps)))

        extracted_paths = []
        frame_idx = 0
        saved_count = 0

        logger.info(f"Processing video: {video_path} (FPS: {original_fps:.2f}, Duration: {duration:.2f}s)")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_interval == 0:
                frame_filename = f"frame_{saved_count:04d}.jpg"
                frame_path = os.path.join(output_dir, frame_filename)
                
                # Save frame image as JPEG
                cv2.imwrite(frame_path, frame)
                extracted_paths.append(frame_path)
                saved_count += 1

            frame_idx += 1

        cap.release()
        logger.info(f"Extracted {saved_count} frames out of {total_frames} total frames.")

        return {
            'video_path': video_path,
            'original_fps': original_fps,
            'total_frames': total_frames,
            'duration_sec': round(duration, 2),
            'sampled_frames_count': saved_count,
            'extracted_paths': extracted_paths
        }
