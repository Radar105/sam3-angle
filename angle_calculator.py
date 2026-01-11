"""
Angle Calculation Module for SAM Angle Measurement
Handles line fitting, angle computation, and failsafe logic
"""
import numpy as np
import math
from typing import Tuple, Dict, Optional
import logging

from config import FAILSAFE_THRESHOLD

logger = logging.getLogger(__name__)


class AngleCalculator:
    """Calculates angles from line segments with failsafe mirroring"""

    def __init__(self, failsafe_threshold: float = FAILSAFE_THRESHOLD):
        """
        Initialize angle calculator

        Args:
            failsafe_threshold: Degrees of asymmetry before failsafe triggers
        """
        self.failsafe_threshold = failsafe_threshold
        logger.info(f"AngleCalculator initialized (failsafe={failsafe_threshold}°)")

    def fit_line(self, points: np.ndarray) -> Tuple[float, float]:
        """
        Fit a line to points using least squares

        Args:
            points: (N, 2) array of (x, y) coordinates

        Returns:
            (slope, intercept) tuple for line y = mx + c
        """
        if len(points) < 2:
            raise ValueError(f"Need at least 2 points to fit line, got {len(points)}")

        x = points[:, 0]
        y = points[:, 1]

        # Fit line: y = mx + c
        m, c = np.polyfit(x, y, 1)

        logger.debug(f"Line fit: y = {m:.4f}x + {c:.2f} ({len(points)} points)")
        return m, c

    def calculate_intersection(self, m1: float, c1: float,
                               m2: float, c2: float) -> Tuple[float, float]:
        """
        Calculate intersection point of two lines

        Args:
            m1, c1: Slope and intercept of line 1
            m2, c2: Slope and intercept of line 2

        Returns:
            (x, y) intersection coordinates
        """
        if abs(m1 - m2) < 1e-9:
            raise ValueError("Lines are parallel (no intersection)")

        # Solve: m1*x + c1 = m2*x + c2
        x_intersect = (c2 - c1) / (m1 - m2)
        y_intersect = m1 * x_intersect + c1

        logger.debug(f"Intersection at ({x_intersect:.1f}, {y_intersect:.1f})")
        return x_intersect, y_intersect

    def slope_to_angle(self, slope: float) -> float:
        """
        Convert line slope to angle in degrees

        Args:
            slope: Line slope (rise/run)

        Returns:
            Angle in degrees from horizontal
        """
        return math.degrees(math.atan(slope))

    def calculate_v_angle(self, angle1: float, angle2: float) -> float:
        """
        Calculate the V-angle (apex angle) between two lines

        Args:
            angle1: First line angle (degrees from horizontal)
            angle2: Second line angle (degrees from horizontal)

        Returns:
            V-angle in degrees (0-180)
        """
        diff = abs(angle2 - angle1)

        if diff > 180:
            diff = 360 - diff

        v_angle = 180 - diff
        logger.debug(f"V-angle: {v_angle:.1f}° (from angles {angle1:.1f}°, {angle2:.1f}°)")
        return v_angle

    def check_symmetry(self, angle1: float, angle2: float) -> float:
        """
        Check vertical symmetry of two angles

        Args:
            angle1: First line angle
            angle2: Second line angle

        Returns:
            Asymmetry in degrees (0 = perfect vertical mirror)
        """
        # For vertical mirror symmetry: angle1 + angle2 should ≈ 0
        asymmetry = abs(angle1 + angle2)
        logger.debug(f"Symmetry check: {asymmetry:.1f}° off vertical mirror")
        return asymmetry

    def apply_failsafe(self, m1: float, c1: float,
                       xi: float, yi: float) -> Tuple[float, float]:
        """
        Apply failsafe mirroring to create symmetric right line

        Args:
            m1: Slope of left line
            c1: Intercept of left line
            xi, yi: Apex intersection point

        Returns:
            (m2_new, c2_new) for mirrored right line
        """
        # Mirror slope: m2 = -m1
        m2_new = -m1

        # Ensure line passes through apex: c = y - mx
        c2_new = yi - (m2_new * xi)

        logger.info(f"Failsafe applied: mirrored slope {m1:.4f} -> {m2_new:.4f}")
        return m2_new, c2_new

    def calculate_angle_from_points(self, left_points: np.ndarray,
                                     right_points: np.ndarray,
                                     apply_failsafe: bool = False) -> Dict:
        """
        Calculate angle from left and right point groups

        Args:
            left_points: Points on left side
            right_points: Points on right side
            apply_failsafe: Force failsafe application

        Returns:
            Dictionary with calculation results:
                - 'angle': Measured V-angle
                - 'angle1', 'angle2': Individual line angles
                - 'm1', 'c1', 'm2', 'c2': Line parameters
                - 'apex': Intersection point (x, y)
                - 'failsafe_triggered': Boolean
                - 'failsafe_active': Boolean
                - 'asymmetry': Degrees off vertical mirror
                - 'failsafe_data': Optional dict with failsafe values
        """
        # Fit lines
        m1, c1 = self.fit_line(left_points)
        m2, c2 = self.fit_line(right_points)

        # Calculate intersection
        xi, yi = self.calculate_intersection(m1, c1, m2, c2)

        # Calculate angles
        angle1 = self.slope_to_angle(m1)
        angle2 = self.slope_to_angle(m2)
        v_angle = self.calculate_v_angle(angle1, angle2)

        # Check symmetry
        asymmetry = self.check_symmetry(angle1, angle2)

        # Failsafe logic
        failsafe_triggered = asymmetry > self.failsafe_threshold or apply_failsafe
        failsafe_data = None

        if failsafe_triggered:
            m2_fs, c2_fs = self.apply_failsafe(m1, c1, xi, yi)
            angle2_fs = self.slope_to_angle(m2_fs)
            v_angle_fs = self.calculate_v_angle(angle1, angle2_fs)

            failsafe_data = {
                'angle': v_angle_fs,
                'angle2': angle2_fs,
                'm2': m2_fs,
                'c2': c2_fs,
                'apex': (xi, yi),
            }

            logger.warning(f"Failsafe triggered: asymmetry {asymmetry:.1f}° > {self.failsafe_threshold}°")

        result = {
            'angle': v_angle,
            'angle1': angle1,
            'angle2': angle2,
            'm1': m1,
            'c1': c1,
            'm2': m2,
            'c2': c2,
            'apex': (xi, yi),
            'failsafe_triggered': failsafe_triggered,
            'failsafe_active': failsafe_triggered,  # Auto-enable if triggered
            'asymmetry': asymmetry,
            'failsafe_data': failsafe_data,
        }

        logger.info(f"Angle calculated: {v_angle:.1f}° (failsafe={'ON' if failsafe_triggered else 'OFF'})")
        return result


if __name__ == "__main__":
    # Test angle calculator
    logging.basicConfig(level=logging.DEBUG)

    calc = AngleCalculator()

    # Test with symmetric V (90 degree angle)
    left_pts = np.array([[0, 100], [50, 50]])  # slope = -1
    right_pts = np.array([[100, 50], [150, 100]])  # slope = +1

    result = calc.calculate_angle_from_points(left_pts, right_pts)
    print(f"Angle: {result['angle']:.1f}°")
    print(f"Failsafe: {result['failsafe_triggered']}")
