# VÖRR Gaze Overlay Module
# MediaPipe Tasks API + OpenCV Gaze Tracking with Visual Ghost Reticle
# Updated for Python 3.14 compatibility using FaceLandmarker Tasks API
# Improved: Uses head pose + eye position for better gaze estimation

import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from termcolor import colored

# Import MediaPipe Tasks API
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Path to the face landmarker model
MODEL_PATH = Path(__file__).parent.parent / "data" / "face_landmarker.task"

# Check if model exists
MEDIAPIPE_AVAILABLE = MODEL_PATH.exists()
if not MEDIAPIPE_AVAILABLE:
    print(colored(f"[VORR-LOG]: WARNING - Face landmarker model not found at {MODEL_PATH}", "yellow"))
    print(colored("[VORR-LOG]: Using Gaze SIMULATION mode.", "yellow"))

# Key face landmarks for gaze estimation
# Nose tip - used for head pose
NOSE_TIP = 1
# Eye corners
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
RIGHT_EYE_OUTER = 362
RIGHT_EYE_INNER = 263
# Iris centers (if available)
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473
# Eye top/bottom
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
# Face contours for head pose
FACE_TOP = 10
FACE_BOTTOM = 152


class GazeTracker:
    """Tracks user gaze direction using MediaPipe FaceLandmarker with head pose compensation."""
    
    def __init__(self, frame_width: int = 1280, frame_height: int = 720):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.last_valid_gaze: Optional[Tuple[int, int]] = None
        self.confidence = "high"
        self.landmarker = None
        
        # Gaze sensitivity - higher = more responsive to eye movement
        self.gaze_sensitivity_x = 4.5  # Increased for more responsive horizontal
        self.gaze_sensitivity_y = 3.5  # Increased for more responsive vertical
        
        # Head pose influence - how much head turn affects gaze
        self.head_pose_weight = 0.7
        
        # Smoothing - reduces jitter
        self.smoothing_factor = 0.3  # 0 = no smoothing, 1 = max smoothing
        self.smoothed_gaze: Optional[Tuple[float, float]] = None
        
        # Has iris landmarks?
        self.has_iris = True  # Will be set based on detection
        
        # Simulation state
        self.sim_angle = 0
        
        # Initialize FaceLandmarker if available
        if MEDIAPIPE_AVAILABLE:
            self._init_landmarker()
    
    def _init_landmarker(self):
        """Initialize MediaPipe FaceLandmarker."""
        try:
            base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                min_face_detection_confidence=0.4,  # Lowered for better detection
                min_face_presence_confidence=0.4,
                min_tracking_confidence=0.4
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(options)
            print(colored("[VORR-LOG]: FaceLandmarker initialized successfully.", "green"))
        except Exception as e:
            print(colored(f"[VORR-LOG]: Failed to initialize FaceLandmarker: {e}", "red"))
            self.landmarker = None
    
    def _get_head_pose(self, landmarks) -> Tuple[float, float]:
        """
        Estimate head pose from face landmarks.
        Returns (yaw, pitch) as normalized values -1 to 1.
        """
        # Get key points
        nose = landmarks[NOSE_TIP]
        left_eye_outer = landmarks[LEFT_EYE_OUTER]
        right_eye_outer = landmarks[RIGHT_EYE_OUTER]
        
        # Calculate eye center
        eye_center_x = (left_eye_outer.x + right_eye_outer.x) / 2
        eye_center_y = (left_eye_outer.y + right_eye_outer.y) / 2
        
        # Yaw: nose offset from eye center (horizontal head turn)
        yaw = (nose.x - eye_center_x) * 2  # Normalized roughly to -1 to 1
        
        # Pitch: nose offset from eye center vertically
        pitch = (nose.y - eye_center_y) * 4  # Scaled up for sensitivity
        
        return (yaw, pitch)
    
    def _get_eye_gaze_ratio(self, landmarks) -> Tuple[float, float]:
        """
        Calculate gaze direction from eye landmarks.
        Uses iris if available, otherwise uses eye geometry.
        """
        # Check if we have iris landmarks
        if len(landmarks) >= 478 and self.has_iris:
            # Use iris landmarks for precise gaze
            left_iris = landmarks[LEFT_IRIS_CENTER]
            right_iris = landmarks[RIGHT_IRIS_CENTER]
            
            left_outer = landmarks[LEFT_EYE_OUTER]
            left_inner = landmarks[LEFT_EYE_INNER]
            right_outer = landmarks[RIGHT_EYE_OUTER]
            right_inner = landmarks[RIGHT_EYE_INNER]
            
            # Calculate iris position within eye bounds
            left_eye_width = left_inner.x - left_outer.x
            right_eye_width = right_outer.x - right_inner.x
            
            if abs(left_eye_width) > 0.001 and abs(right_eye_width) > 0.001:
                # Left eye: iris position from outer to inner
                left_h = (left_iris.x - left_outer.x) / left_eye_width
                # Right eye: iris position from inner to outer
                right_h = (right_iris.x - right_inner.x) / right_eye_width
                
                h_ratio = (left_h + right_h) / 2
            else:
                h_ratio = 0.5
            
            # Vertical gaze
            left_eye_height = landmarks[LEFT_EYE_BOTTOM].y - landmarks[LEFT_EYE_TOP].y
            right_eye_height = landmarks[RIGHT_EYE_BOTTOM].y - landmarks[RIGHT_EYE_TOP].y
            
            if abs(left_eye_height) > 0.001 and abs(right_eye_height) > 0.001:
                left_v = (left_iris.y - landmarks[LEFT_EYE_TOP].y) / left_eye_height
                right_v = (right_iris.y - landmarks[RIGHT_EYE_TOP].y) / right_eye_height
                v_ratio = (left_v + right_v) / 2
            else:
                v_ratio = 0.5
                
            return (h_ratio, v_ratio)
        else:
            # No iris landmarks - use simplified eye-based estimation
            # This is less accurate but still functional
            self.has_iris = False
            
            # Use eye center position relative to face center
            left_eye_center_x = (landmarks[LEFT_EYE_OUTER].x + landmarks[LEFT_EYE_INNER].x) / 2
            right_eye_center_x = (landmarks[RIGHT_EYE_OUTER].x + landmarks[RIGHT_EYE_INNER].x) / 2
            eye_center_x = (left_eye_center_x + right_eye_center_x) / 2
            
            # Approximate gaze based on eye opening
            left_eye_open = landmarks[LEFT_EYE_BOTTOM].y - landmarks[LEFT_EYE_TOP].y
            right_eye_open = landmarks[RIGHT_EYE_BOTTOM].y - landmarks[RIGHT_EYE_TOP].y
            
            h_ratio = 0.5  # Default to center without iris
            v_ratio = 0.5
            
            return (h_ratio, v_ratio)
    
    def _smooth_gaze(self, gaze_y: float, gaze_x: float) -> Tuple[float, float]:
        """Apply exponential smoothing to reduce jitter."""
        if self.smoothed_gaze is None:
            self.smoothed_gaze = (gaze_y, gaze_x)
            return (gaze_y, gaze_x)
        
        smooth_y = self.smoothed_gaze[0] * self.smoothing_factor + gaze_y * (1 - self.smoothing_factor)
        smooth_x = self.smoothed_gaze[1] * self.smoothing_factor + gaze_x * (1 - self.smoothing_factor)
        
        self.smoothed_gaze = (smooth_y, smooth_x)
        return (smooth_y, smooth_x)
    
    def get_gaze_point(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Extract gaze DIRECTION combining head pose and eye position.
        
        Returns:
            Tuple (y, x) in normalized 0-1000 range.
        """
        if not MEDIAPIPE_AVAILABLE or self.landmarker is None:
            return self._simulate_gaze()
        
        try:
            # Convert to MediaPipe Image format
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            # Detect face landmarks
            result = self.landmarker.detect(mp_image)
            
            if not result.face_landmarks:
                self.confidence = "low"
                return self.last_valid_gaze
            
            self.confidence = "high"
            landmarks = result.face_landmarks[0]
            
            # Get head pose (yaw, pitch)
            head_yaw, head_pitch = self._get_head_pose(landmarks)
            
            # Get eye-based gaze ratio
            eye_h, eye_v = self._get_eye_gaze_ratio(landmarks)
            
            # Combine head pose and eye gaze
            # Head pose gives coarse direction, eye gaze gives fine adjustment
            combined_h = (head_yaw * self.head_pose_weight) + ((eye_h - 0.5) * 2 * (1 - self.head_pose_weight))
            combined_v = (head_pitch * self.head_pose_weight) + ((eye_v - 0.5) * 2 * (1 - self.head_pose_weight))
            
            # Apply sensitivity and convert to screen coordinates
            # Invert X for natural mapping (look left = reticle left)
            gaze_offset_x = -combined_h * self.gaze_sensitivity_x
            gaze_offset_y = combined_v * self.gaze_sensitivity_y
            
            # Convert to 0-1000 range (center = 500)
            gaze_x = 500 + (gaze_offset_x * 200)
            gaze_y = 500 + (gaze_offset_y * 200)
            
            # Apply smoothing
            gaze_y, gaze_x = self._smooth_gaze(gaze_y, gaze_x)
            
            # Clamp to valid range
            gaze_x = max(0, min(1000, int(gaze_x)))
            gaze_y = max(0, min(1000, int(gaze_y)))
            
            self.last_valid_gaze = (gaze_y, gaze_x)
            return (gaze_y, gaze_x)
            
        except Exception as e:
            print(colored(f"[VORR-DEBUG]: Error processing frame: {e}", "red"))
            return self.last_valid_gaze
        
    def _simulate_gaze(self) -> Tuple[int, int]:
        """Simulate gaze movement for testing."""
        import math
        self.sim_angle += 0.05
        
        cx, cy = 500, 500
        radius = 300
        
        x = cx + radius * math.cos(self.sim_angle)
        y = cy + radius * math.sin(self.sim_angle * 2) / 2
        
        return (int(y), int(x))
    
    def get_pixel_coords(self, gaze_pt: Tuple[int, int], frame_shape: Tuple) -> Tuple[int, int]:
        """Convert normalized gaze point to pixel coordinates."""
        y = int(gaze_pt[0] * frame_shape[0] / 1000)
        x = int(gaze_pt[1] * frame_shape[1] / 1000)
        return (y, x)
    
    def close(self):
        """Clean up resources."""
        if self.landmarker:
            self.landmarker.close()


def overlay_vorr_reticle(
    frame: np.ndarray, 
    gaze_pt: Optional[Tuple[int, int]],
    outer_radius: int = 20,
    inner_radius: int = 5,
    outer_color: Tuple[int, int, int] = (255, 0, 0),
    inner_color: Tuple[int, int, int] = (255, 255, 255),
    confidence: str = "high"
) -> np.ndarray:
    """
    Draw the VÖRR "Visual Ghost" reticle at gaze position.
    """
    if gaze_pt is None:
        return frame
    
    # Convert normalized coords to pixel coords
    y = int(gaze_pt[0] * frame.shape[0] / 1000)
    x = int(gaze_pt[1] * frame.shape[1] / 1000)
    
    # Adjust reticle appearance based on confidence
    if confidence == "low":
        outer_color = (0, 165, 255)  # Orange for low confidence
        outer_radius = 30
    
    # Draw outer ring
    cv2.circle(frame, (x, y), outer_radius, outer_color, 2)
    
    # Draw inner dot
    cv2.circle(frame, (x, y), inner_radius, inner_color, -1)
    
    # Draw crosshairs
    cv2.line(frame, (x - outer_radius - 5, y), (x - outer_radius + 5, y), outer_color, 1)
    cv2.line(frame, (x + outer_radius - 5, y), (x + outer_radius + 5, y), outer_color, 1)
    cv2.line(frame, (x, y - outer_radius - 5), (x, y - outer_radius + 5), outer_color, 1)
    cv2.line(frame, (x, y + outer_radius - 5), (x, y + outer_radius + 5), outer_color, 1)
    
    return frame


def get_gaze_zone(gaze_pt: Tuple[int, int]) -> str:
    """
    Map gaze point to zone for SOP logic.
    """
    y, x = gaze_pt
    
    if y < 500 and x < 500:
        return "Zone A (Busbars)"
    elif y >= 500 and x >= 500:
        return "Zone B (Control Toggle)"
    elif y < 500 and x >= 500:
        return "Zone C (Upper Right)"
    else:
        return "Zone D (Lower Left)"


def test_gaze_overlay():
    """Run standalone gaze tracking test with debug info."""
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    tracker = GazeTracker()
    
    print(colored("[VORR-LOG]: Gaze overlay test started. Press 'q' to quit.", "green"))
    print(colored("[VORR-LOG]: Turn your head left/right and up/down to test tracking.", "cyan"))
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get gaze point
        gaze_pt = tracker.get_gaze_point(frame)
        
        # Overlay reticle
        frame = overlay_vorr_reticle(frame, gaze_pt, confidence=tracker.confidence)
        
        # Display zone info and debug
        if gaze_pt:
            zone = get_gaze_zone(gaze_pt)
            if frame_count % 30 == 0:
                has_iris_str = "with iris" if tracker.has_iris else "no iris"
                print(colored(f"[VORR-LOG]: Gaze [{gaze_pt[0]}, {gaze_pt[1]}] {zone} ({has_iris_str})", "cyan"))
            
            cv2.putText(frame, f"Gaze: {zone}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Pos: [{gaze_pt[0]}, {gaze_pt[1]}]", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        cv2.imshow("VORR Gaze Test", frame)
        frame_count += 1
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_gaze_overlay()
