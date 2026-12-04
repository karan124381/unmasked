"""YuNet face detection and alignment for Unmaskd inference.

Matches the preprocessing used in training (prepare_ffpp.py aligned_face function).
"""
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("unmaskd.face_detection")

# YuNet 5-point landmark target coordinates (matches training)
# Order: right eye, left eye, nose, right mouth, left mouth
YUNET_TARGET_POINTS = np.array([
    [76.5892, 103.3926],
    [147.0636, 103.0028],
    [112.0504, 143.4732],
    [83.0986, 184.731],
    [141.4598, 184.4082]
], dtype=np.float32)

# Expected output size after alignment
ALIGNED_SIZE = (224, 224)

# YuNet detector input size for detection (can be different from aligned size)
DETECTION_INPUT_SIZE = (320, 320)

# YuNet confidence threshold and NMS settings
YUNET_SCORE_THRESHOLD = 0.8
YUNET_NMS_THRESHOLD = 0.3
YUNET_TOP_K = 5000


class FaceDetector:
    """YuNet face detector with alignment for deepfake inference."""

    def __init__(self, model_path: Path, input_size: Tuple[int, int] = DETECTION_INPUT_SIZE):
        self.model_path = model_path
        self.input_size = input_size
        self._detector: Optional[cv2.FaceDetectorYN] = None
        self._load_model()

    def _load_model(self):
        """Load YuNet ONNX model."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"YuNet model not found at {self.model_path}")
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            self.input_size,
            YUNET_SCORE_THRESHOLD,
            YUNET_NMS_THRESHOLD,
            YUNET_TOP_K
        )
        logger.info("YuNet face detector loaded from %s", self.model_path)

    def set_input_size(self, size: Tuple[int, int]):
        """Update detector input size for current frame dimensions."""
        if self._detector is not None:
            self._detector.setInputSize(size)

    def detect_faces(self, frame: np.ndarray) -> List[np.ndarray]:
        """Detect faces in frame. Returns list of face bounding boxes with landmarks.

        Each face is a 1D array: [x, y, w, h, l0_x, l0_y, l1_x, l1_y, l2_x, l2_y, l3_x, l3_y, l4_x, l4_y, score]
        """
        if self._detector is None:
            raise RuntimeError("Detector not initialized")
        h, w = frame.shape[:2]
        self.set_input_size((w, h))
        _, faces = self._detector.detect(frame)
        if faces is None:
            return []
        return faces

    def get_largest_face(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Get the largest face (by area) from the frame."""
        faces = self.detect_faces(frame)
        if not faces:
            return None
        # Face format: [x, y, w, h, score, landmarks...]
        largest = max(faces, key=lambda f: f[2] * f[3])
        return largest

    def align_face(self, frame: np.ndarray, face: np.ndarray) -> Optional[np.ndarray]:
        """Align a detected face to the canonical 224x224 pose.

        Args:
            frame: Input BGR frame
            face: Face detection result from get_largest_face()

        Returns:
            Aligned 224x224 RGB face crop, or None if alignment fails
        """
        # YuNet stores the five landmark pairs at indices 4:14; confidence is last.
        points = face[4:14].reshape(5, 2).astype(np.float32)

        # Estimate affine transform from detected landmarks to target points
        matrix, _ = cv2.estimateAffinePartial2D(points, YUNET_TARGET_POINTS, method=cv2.LMEDS)
        if matrix is None:
            logger.debug("Failed to estimate affine transform for face alignment")
            return None

        # Warp frame to aligned size
        aligned = cv2.warpAffine(frame, matrix, ALIGNED_SIZE, borderMode=cv2.BORDER_REPLICATE)
        return aligned

    def detect_and_align_largest(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect faces, select largest, and align it. Returns aligned 224x224 RGB or None."""
        face = self.get_largest_face(frame)
        if face is None:
            return None
        aligned_bgr = self.align_face(frame, face)
        if aligned_bgr is None:
            return None
        # Convert BGR to RGB for model input
        return cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)

    def detect_and_align_all(self, frame: np.ndarray) -> List[np.ndarray]:
        """Detect all faces and align each. Returns list of aligned 224x224 RGB faces."""
        faces = self.detect_faces(frame)
        aligned_faces = []
        for face in faces:
            aligned_bgr = self.align_face(frame, face)
            if aligned_bgr is not None:
                aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
                aligned_faces.append(aligned_rgb)
        return aligned_faces


# Global detector instance (lazy loaded)
_detector: Optional[FaceDetector] = None
_detector_lock = __import__("threading").Lock()


def get_face_detector(model_path: Optional[Path] = None) -> FaceDetector:
    """Get or create the global YuNet face detector instance."""
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                if model_path is None:
                    # Default to yunet.onnx in backend directory
                    model_path = Path(__file__).resolve().parent / "yunet.onnx"
                _detector = FaceDetector(model_path)
    return _detector


def aligned_face(frame: np.ndarray, detector: Optional[FaceDetector] = None) -> Optional[np.ndarray]:
    """Convenience function matching training's aligned_face() signature.

    Args:
        frame: BGR frame from OpenCV
        detector: Optional FaceDetector instance (uses global if not provided)

    Returns:
        Aligned 224x224 RGB face or None if no face detected/alignment failed
    """
    if detector is None:
        detector = get_face_detector()
    return detector.detect_and_align_largest(frame)


def validate_model_exists(model_path: Path) -> bool:
    """Check if YuNet model file exists and is valid."""
    return model_path.exists() and model_path.stat().st_size > 100000  # ~100KB minimum


def download_yunet_model(model_path: Path, url: str = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx") -> bool:
    """Download YuNet model if not present."""
    try:
        import urllib.request
        logger.info("Downloading YuNet model from %s", url)
        urllib.request.urlretrieve(url, model_path)
        return validate_model_exists(model_path)
    except Exception as e:
        logger.error("Failed to download YuNet model: %s", e)
        return False