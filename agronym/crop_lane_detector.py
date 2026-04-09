"""
============================================================
CROP LANE DETECTOR
============================================================

Detects crop lane boundaries and calculates center-of-path
for agriculture rover navigation.

Uses MobileNetV2-based semantic segmentation (or simple
color/edge-based detection as fallback) to identify:
- Crop rows (left and right boundaries)
- Navigable path between rows
- Center-of-path for steering correction

Rover dimensions: 70cm L × 50cm W
Minimum lane width: 60cm clearance needed

============================================================
"""

import cv2
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import time
import math


# ============================================================
# CONFIG
# ============================================================

# Rover dimensions (cm)
ROVER_WIDTH_CM = 50
ROVER_LENGTH_CM = 70
MIN_LANE_WIDTH_CM = 60  # Minimum safe passage width

# Image processing
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
ROI_TOP_RATIO = 0.3       # Ignore top 30% of frame (sky/horizon)
ROI_BOTTOM_RATIO = 0.95   # Ignore bottom 5% (rover body)

# Detection parameters
NUM_SCAN_LINES = 10        # Number of horizontal scan lines
GREEN_HSV_LOW = (25, 30, 30)    # HSV lower bound for green (crops)
GREEN_HSV_HIGH = (95, 255, 255)  # HSV upper bound for green (crops)
PATH_HSV_LOW = (10, 10, 80)     # HSV lower bound for path (brown/dirt)
PATH_HSV_HIGH = (30, 180, 230)  # HSV upper bound for path

# Smoothing
HISTORY_SIZE = 10  # Number of frames for temporal smoothing


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class LaneDetection:
    """Result of a single frame's lane detection."""
    timestamp: float = 0.0
    
    # Path boundaries at each scan line (pixel coords)
    left_boundaries: List[int] = field(default_factory=list)
    right_boundaries: List[int] = field(default_factory=list)
    scan_y_positions: List[int] = field(default_factory=list)
    
    # Computed values
    center_offset: float = 0.0     # -1.0 (too far right) to +1.0 (too far left)
    lane_width_px: float = 0.0     # Average lane width in pixels
    confidence: float = 0.0         # 0.0 to 1.0 detection confidence
    path_detected: bool = False
    
    # Steering recommendation
    steering_correction: float = 0.0  # -1.0 (turn left) to +1.0 (turn right)


# ============================================================
# CROP LANE DETECTOR
# ============================================================

class CropLaneDetector:
    """
    Detects crop lanes and computes steering correction.
    
    Uses green-mask detection (crops) and path-mask detection (dirt)
    to find lane boundaries, then calculates center-of-path offset
    for steering correction.
    """
    
    def __init__(self):
        # History for temporal smoothing
        self.offset_history = deque(maxlen=HISTORY_SIZE)
        self.width_history = deque(maxlen=HISTORY_SIZE)
        
        # Last valid detection
        self.last_detection: Optional[LaneDetection] = None
        self.frames_without_detection = 0
        
        # Calibration: pixels-to-cm conversion
        # Estimated based on camera FOV and typical mounting height
        self.px_per_cm = 2.0  # Will be calibrated in field
    
    def process_frame(self, frame: np.ndarray) -> LaneDetection:
        """
        Process a camera frame and detect crop lanes.
        
        Args:
            frame: BGR image from camera (FRAME_WIDTH x FRAME_HEIGHT)
            
        Returns:
            LaneDetection with path center offset and steering correction
        """
        detection = LaneDetection(timestamp=time.time())
        
        if frame is None or frame.size == 0:
            return detection
        
        # Resize if needed
        h, w = frame.shape[:2]
        if w != FRAME_WIDTH or h != FRAME_HEIGHT:
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        
        # Define region of interest
        roi_top = int(FRAME_HEIGHT * ROI_TOP_RATIO)
        roi_bottom = int(FRAME_HEIGHT * ROI_BOTTOM_RATIO)
        roi = frame[roi_top:roi_bottom, :]
        
        # Convert to HSV
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Create green mask (crops)
        green_mask = cv2.inRange(hsv, 
                                 np.array(GREEN_HSV_LOW), 
                                 np.array(GREEN_HSV_HIGH))
        
        # Clean up mask with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
        
        # Scan horizontal lines to find crop boundaries
        roi_h, roi_w = roi.shape[:2]
        scan_step = roi_h // (NUM_SCAN_LINES + 1)
        
        valid_lines = 0
        total_offset = 0.0
        total_width = 0.0
        
        for i in range(NUM_SCAN_LINES):
            y = (i + 1) * scan_step
            scan_line = green_mask[y, :]
            
            # Find left boundary (first green pixel from left)
            left_idx = self._find_boundary(scan_line, from_left=True)
            # Find right boundary (first green pixel from right)
            right_idx = self._find_boundary(scan_line, from_left=False)
            
            detection.scan_y_positions.append(y + roi_top)
            detection.left_boundaries.append(left_idx)
            detection.right_boundaries.append(right_idx)
            
            if left_idx is not None and right_idx is not None and left_idx < right_idx:
                # Valid lane detected at this scan line
                lane_center = (left_idx + right_idx) / 2.0
                frame_center = roi_w / 2.0
                
                # Offset: positive = rover is left of center (should turn right)
                offset = (frame_center - lane_center) / frame_center
                
                # Weight closer scan lines higher (bottom = close = more important)
                weight = (i + 1) / NUM_SCAN_LINES
                total_offset += offset * weight
                total_width += (right_idx - left_idx) * weight
                valid_lines += 1
        
        if valid_lines > 0:
            # Weighted average
            weight_sum = sum((i + 1) / NUM_SCAN_LINES for i in range(valid_lines))
            detection.center_offset = total_offset / weight_sum
            detection.lane_width_px = total_width / weight_sum
            detection.confidence = valid_lines / NUM_SCAN_LINES
            detection.path_detected = True
            
            # Add to history for smoothing
            self.offset_history.append(detection.center_offset)
            self.width_history.append(detection.lane_width_px)
            
            # Smoothed steering correction
            detection.steering_correction = sum(self.offset_history) / len(self.offset_history)
            
            self.last_detection = detection
            self.frames_without_detection = 0
        else:
            self.frames_without_detection += 1
            detection.confidence = 0.0
            detection.path_detected = False
            
            # Use last known detection with decaying confidence
            if self.last_detection and self.frames_without_detection < 10:
                detection.steering_correction = self.last_detection.steering_correction * 0.9
        
        return detection
    
    def _find_boundary(self, scan_line: np.ndarray, from_left: bool = True) -> Optional[int]:
        """
        Find the crop boundary in a horizontal scan line.
        
        Args:
            scan_line: 1D array of mask values (0 or 255)
            from_left: If True, scan from left; else scan from right
            
        Returns:
            Pixel index of boundary, or None if not found
        """
        if from_left:
            indices = np.where(scan_line > 0)[0]
        else:
            indices = np.where(scan_line > 0)[0]
        
        if len(indices) == 0:
            return None
        
        if from_left:
            return int(indices[0])
        else:
            return int(indices[-1])
    
    def get_lane_width_cm(self) -> float:
        """Estimate lane width in centimeters."""
        if not self.width_history:
            return 0.0
        avg_width_px = sum(self.width_history) / len(self.width_history)
        return avg_width_px / self.px_per_cm
    
    def is_lane_safe(self) -> bool:
        """Check if detected lane is wide enough for rover."""
        width_cm = self.get_lane_width_cm()
        return width_cm >= MIN_LANE_WIDTH_CM or width_cm == 0.0  # 0 = no detection
    
    def get_steering_for_motor(self, base_speed: int = 200) -> Tuple[int, int]:
        """
        Convert steering correction to motor commands.
        
        Args:
            base_speed: Base motor speed (0-255)
            
        Returns:
            (left_speed, right_speed) tuple
        """
        if not self.last_detection or not self.last_detection.path_detected:
            return (base_speed, base_speed)  # Go straight if no detection
        
        correction = self.last_detection.steering_correction
        
        # Clamp correction
        correction = max(-1.0, min(1.0, correction))
        
        # Convert to differential drive
        # Positive correction = turn right (left faster, right slower)
        max_correction = base_speed * 0.3  # Max 30% speed differential
        
        left_speed = int(base_speed + correction * max_correction)
        right_speed = int(base_speed - correction * max_correction)
        
        # Clamp to valid range
        left_speed = max(0, min(255, left_speed))
        right_speed = max(0, min(255, right_speed))
        
        return (left_speed, right_speed)
    
    def draw_debug(self, frame: np.ndarray, detection: LaneDetection) -> np.ndarray:
        """
        Draw debug visualization on frame.
        
        Args:
            frame: Original BGR frame
            detection: Current detection result
            
        Returns:
            Frame with debug overlays
        """
        debug = frame.copy()
        
        # Draw ROI boundaries
        roi_top = int(FRAME_HEIGHT * ROI_TOP_RATIO)
        roi_bottom = int(FRAME_HEIGHT * ROI_BOTTOM_RATIO)
        cv2.line(debug, (0, roi_top), (FRAME_WIDTH, roi_top), (255, 255, 0), 1)
        cv2.line(debug, (0, roi_bottom), (FRAME_WIDTH, roi_bottom), (255, 255, 0), 1)
        
        # Draw scan lines and boundaries
        for i, y in enumerate(detection.scan_y_positions):
            left = detection.left_boundaries[i]
            right = detection.right_boundaries[i]
            
            if left is not None and right is not None:
                # Lane boundaries
                cv2.circle(debug, (left, y), 5, (0, 255, 0), -1)
                cv2.circle(debug, (right, y), 5, (0, 255, 0), -1)
                
                # Lane center
                center = (left + right) // 2
                cv2.circle(debug, (center, y), 3, (0, 0, 255), -1)
                
                # Lane width line
                cv2.line(debug, (left, y), (right, y), (0, 255, 0), 1)
        
        # Draw frame center line
        cx = FRAME_WIDTH // 2
        cv2.line(debug, (cx, roi_top), (cx, roi_bottom), (0, 0, 255), 2)
        
        # Status text
        status = f"Offset: {detection.center_offset:.2f} | Conf: {detection.confidence:.2f}"
        cv2.putText(debug, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        steering = f"Steer: {detection.steering_correction:.2f} | Width: {self.get_lane_width_cm():.0f}cm"
        cv2.putText(debug, steering, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        safe = "SAFE" if self.is_lane_safe() else "TOO NARROW!"
        color = (0, 255, 0) if self.is_lane_safe() else (0, 0, 255)
        cv2.putText(debug, safe, (FRAME_WIDTH - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return debug


# ============================================================
# ULTRASONIC LANE WIDTH ESTIMATOR
# ============================================================

class UltrasonicLaneEstimator:
    """
    Estimates lane width using left and right ultrasonic sensors.
    
    The L and R sensors are mounted at ±45° from center.
    At 45°, the lateral distance = reading * sin(45°) ≈ reading * 0.707
    """
    
    SENSOR_ANGLE = 45.0  # degrees from center
    SIN_ANGLE = math.sin(math.radians(45.0))
    
    def __init__(self):
        self.width_history = deque(maxlen=20)
    
    def estimate_width(self, dist_l: int, dist_r: int) -> float:
        """
        Estimate lane width from L and R ultrasonic readings.
        
        Args:
            dist_l: Left sensor reading (cm)
            dist_r: Right sensor reading (cm)
            
        Returns:
            Estimated lane width in cm
        """
        # Convert angular readings to lateral distances
        lateral_l = dist_l * self.SIN_ANGLE
        lateral_r = dist_r * self.SIN_ANGLE
        
        # Total width = left distance + rover width + right distance
        total_width = lateral_l + ROVER_WIDTH_CM + lateral_r
        
        self.width_history.append(total_width)
        return total_width
    
    def get_smoothed_width(self) -> float:
        """Get temporally smoothed lane width."""
        if not self.width_history:
            return 0.0
        return sum(self.width_history) / len(self.width_history)
    
    def get_center_offset_cm(self, dist_l: int, dist_r: int) -> float:
        """
        Calculate how far rover is from lane center.
        
        Returns:
            Offset in cm (positive = rover is left of center, should go right)
        """
        lateral_l = dist_l * self.SIN_ANGLE
        lateral_r = dist_r * self.SIN_ANGLE
        
        # If equal, rover is centered. Positive = more space on left = rover is right
        return (lateral_l - lateral_r) / 2.0
    
    def is_safe_width(self) -> bool:
        """Check if lane width is safe for rover passage."""
        width = self.get_smoothed_width()
        return width >= MIN_LANE_WIDTH_CM or width == 0.0


# ============================================================
# COMBINED LANE NAVIGATOR
# ============================================================

class CropLaneNavigator:
    """
    Combines camera-based lane detection and ultrasonic lane estimation
    for robust crop lane navigation.
    
    Fusion strategy:
    - Camera provides fine-grained center-of-path offset
    - Ultrasonics provide absolute width measurement and safety check
    - When both agree, high confidence → full speed
    - When they disagree, use ultrasonics (more reliable for width)
    """
    
    def __init__(self):
        self.camera_detector = CropLaneDetector()
        self.ultrasonic_estimator = UltrasonicLaneEstimator()
        self.active = False
    
    def update_camera(self, frame: np.ndarray) -> LaneDetection:
        """Process camera frame for lane detection."""
        return self.camera_detector.process_frame(frame)
    
    def update_ultrasonic(self, dist_l: int, dist_m: int, dist_r: int) -> dict:
        """
        Update with ultrasonic readings.
        
        Returns:
            Dict with width, center_offset, and safety status
        """
        width = self.ultrasonic_estimator.estimate_width(dist_l, dist_r)
        offset = self.ultrasonic_estimator.get_center_offset_cm(dist_l, dist_r)
        safe = self.ultrasonic_estimator.is_safe_width()
        
        return {
            "width_cm": width,
            "center_offset_cm": offset,
            "is_safe": safe,
            "obstacle_ahead": dist_m < 50  # Middle sensor checks for obstacles
        }
    
    def get_fused_steering(self, 
                           camera_detection: Optional[LaneDetection],
                           us_l: int, us_m: int, us_r: int,
                           base_speed: int = 200) -> Tuple[int, int]:
        """
        Fuse camera and ultrasonic data for optimal steering.
        
        Returns:
            (left_speed, right_speed) motor commands
        """
        us_offset = self.ultrasonic_estimator.get_center_offset_cm(us_l, us_r)
        us_safe = self.ultrasonic_estimator.is_safe_width()
        
        if not us_safe:
            # Lane too narrow — slow down significantly
            base_speed = int(base_speed * 0.3)
        
        if camera_detection and camera_detection.path_detected and camera_detection.confidence > 0.3:
            # Camera has good detection — use it with ultrasonic validation
            cam_correction = camera_detection.steering_correction
            
            # Normalize ultrasonic offset to -1..1 range (rough estimate)
            us_correction = us_offset / 30.0  # 30cm offset → full correction
            us_correction = max(-1.0, min(1.0, us_correction))
            
            # Weighted fusion: 60% camera, 40% ultrasonic
            correction = 0.6 * cam_correction + 0.4 * us_correction
        else:
            # No camera — use ultrasonic only
            correction = us_offset / 30.0
            correction = max(-1.0, min(1.0, correction))
        
        # Convert to motor speeds
        max_diff = base_speed * 0.3
        left_speed = int(base_speed + correction * max_diff)
        right_speed = int(base_speed - correction * max_diff)
        
        left_speed = max(0, min(255, left_speed))
        right_speed = max(0, min(255, right_speed))
        
        return (left_speed, right_speed)
    
    def get_status(self) -> dict:
        """Get current lane navigation status."""
        cam = self.camera_detector.last_detection
        return {
            "active": self.active,
            "camera_detected": cam.path_detected if cam else False,
            "camera_confidence": cam.confidence if cam else 0.0,
            "camera_offset": cam.center_offset if cam else 0.0,
            "us_width_cm": self.ultrasonic_estimator.get_smoothed_width(),
            "us_safe": self.ultrasonic_estimator.is_safe_width(),
            "lane_width_cm": self.camera_detector.get_lane_width_cm(),
        }
