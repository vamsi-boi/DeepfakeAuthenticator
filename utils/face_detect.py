import os
import cv2
import numpy as np
from .logger import setup_logger

logger = setup_logger("FaceDetector")

class FaceDetector:
    """
    Face detection and spatial normalization module.
    Utilizes MediaPipe Face Detection if available, with a reliable OpenCV Haar Cascade fallback.
    """

    def __init__(self, target_size=(224, 224), min_confidence=0.70, padding=0.15):
        self.target_size = target_size
        self.min_confidence = min_confidence
        self.padding = padding
        self.mp_face_detection = None

        try:
            import mediapipe as mp
            self.mp_face_detection = mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=self.min_confidence
            )
            logger.info("MediaPipe Face Detection initialized successfully.")
        except Exception as e:
            logger.warning(f"MediaPipe initialization warning: {e}. Fallback enabled.")

        # Load OpenCV Haar Cascade as fallback
        self.haar_cascade = None
        try:
            cascade_path = os.path.join(getattr(cv2, 'data', None).haarcascades, 'haarcascade_frontalface_default.xml') if hasattr(cv2, 'data') else ''
            if cascade_path and os.path.exists(cascade_path):
                cascade = cv2.CascadeClassifier(cascade_path)
                if not cascade.empty():
                    self.haar_cascade = cascade
        except Exception as e:
            logger.warning(f"Haar cascade load warning: {e}")

    def process_frame(self, frame_path, output_crop_path):
        """
        Detects facial ROI in `frame_path`, crops with padding, resizes to target_size, and saves image.

        Args:
            frame_path (str): Source image frame path.
            output_crop_path (str): Target crop file path.

        Returns:
            dict: Detection status, bounding box coordinates, and cropped image path.
        """
        if not os.path.exists(frame_path):
            raise FileNotFoundError(f"Frame image not found: {frame_path}")

        img = cv2.imread(frame_path)
        if img is None:
            return {'status': False, 'reason': 'Invalid image format'}

        h, w, c = img.shape
        bbox = None

        # 1. Try MediaPipe Detection first
        if self.mp_face_detection is not None:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self.mp_face_detection.process(rgb_img)

            if results and results.detections:
                detection = max(results.detections, key=lambda d: d.score[0])
                bbox_relative = detection.location_data.relative_bounding_box
                
                xmin = int(bbox_relative.xmin * w)
                ymin = int(bbox_relative.ymin * h)
                box_w = int(bbox_relative.width * w)
                box_h = int(bbox_relative.height * h)
                bbox = (xmin, ymin, box_w, box_h)

        # 2. Fallback to Haar Cascade if MediaPipe found no face
        if bbox is None and self.haar_cascade is not None and not self.haar_cascade.empty():
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            if len(faces) > 0:
                bbox = max(faces, key=lambda b: b[2] * b[3])  # Pick largest face

        if bbox is None:
            # No face detected: Fallback to centered square crop
            side = min(w, h)
            xmin = (w - side) // 2
            ymin = (h - side) // 2
            cropped = img[ymin:ymin+side, xmin:xmin+side]
            detected = False
        else:
            xmin, ymin, box_w, box_h = bbox
            detected = True

            # Apply padding around face ROI
            pad_w = int(box_w * self.padding)
            pad_h = int(box_h * self.padding)

            x1 = max(0, xmin - pad_w)
            y1 = max(0, ymin - pad_h)
            x2 = min(w, xmin + box_w + pad_w)
            y2 = min(h, ymin + box_h + pad_h)

            cropped = img[y1:y2, x1:x2]

        # Resize cropped facial region to standard model dimensions (224x224)
        resized_face = cv2.resize(cropped, self.target_size, interpolation=cv2.INTER_AREA)

        # Save cropped normalized face image
        os.makedirs(os.path.dirname(output_crop_path), exist_ok=True)
        cv2.imwrite(output_crop_path, resized_face)

        return {
            'status': True,
            'face_detected': detected,
            'output_path': output_crop_path,
            'target_size': self.target_size
        }

    def process_frames_directory(self, input_dir, output_dir):
        """Processes all frame images in a directory."""
        os.makedirs(output_dir, exist_ok=True)
        results = []
        
        frames = [f for f in sorted(os.listdir(input_dir)) if f.lower().endswith(('.jpg', '.png'))]
        for f in frames:
            inp_path = os.path.join(input_dir, f)
            out_path = os.path.join(output_dir, f"crop_{f}")
            res = self.process_frame(inp_path, out_path)
            results.append(res)

        detected_count = sum(1 for r in results if r.get('face_detected', False))
        logger.info(f"Processed {len(frames)} frames. Detected faces in {detected_count} frames.")
        return results
