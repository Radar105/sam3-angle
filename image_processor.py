"""
Image Processing Module for SAM Angle Measurement
Handles mask processing, edge detection, and point extraction
"""
import numpy as np
import cv2
from typing import Tuple, Dict
import logging

from config import DEFAULT_PARAMS

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Processes masks and extracts edge points for angle calculation"""

    def __init__(self, **params):
        """
        Initialize image processor with parameters

        Args:
            **params: Processing parameters (morph_kernel_size, canny thresholds, etc.)
        """
        self.params = {**DEFAULT_PARAMS, **params}
        logger.info(f"ImageProcessor initialized with params: {self.params}")

    def process_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Process mask with morphological operations

        Args:
            mask: Binary mask as (H, W) boolean or uint8 array

        Returns:
            Processed binary mask as uint8
        """
        mask_bin = (mask.astype(np.uint8)) * 255
        kernel_size = self.params['morph_kernel_size']
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

        # Morphological closing to fill small holes
        closed_mask = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel)

        logger.debug(f"Mask processed with kernel size {kernel_size}")
        return closed_mask

    def detect_edges(self, mask: np.ndarray) -> np.ndarray:
        """
        Detect edges using Canny edge detection

        Args:
            mask: Binary mask as uint8

        Returns:
            Edge map as uint8
        """
        low = self.params['canny_low_threshold']
        high = self.params['canny_high_threshold']

        edges = cv2.Canny(mask, low, high)

        # Dilate edges slightly for better connectivity
        edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                          iterations=1)

        logger.debug(f"Edges detected with thresholds ({low}, {high})")
        return edges

    def extract_bottom_points(self, edges: np.ndarray, step: int = None) -> np.ndarray:
        """
        Extract bottom-most edge points across the image width

        Args:
            edges: Binary edge map
            step: Sampling step (pixels). Auto-calculated if None.

        Returns:
            Array of (x, y) coordinates of bottom points
        """
        h, w = edges.shape
        if step is None:
            step = max(1, w // 500)  # Sample ~500 points

        bottom_points = []

        for x in range(0, w, step):
            # Find all edge pixels in this column
            ys = np.where(edges[:, x] > 0)[0]

            if len(ys) > 0:
                # Take bottom-most point
                yb = ys.max()
                bottom_points.append((x, yb))

        if not bottom_points:
            logger.warning("No bottom edge points found")
            return np.array([])

        bottom_points = np.array(bottom_points)
        logger.debug(f"Extracted {len(bottom_points)} bottom points")
        return bottom_points

    def filter_bottom_points(self, points: np.ndarray) -> np.ndarray:
        """
        Filter bottom points by removing absolute bottom margin

        Args:
            points: (N, 2) array of (x, y) coordinates

        Returns:
            Filtered points array
        """
        if len(points) == 0:
            return points

        margin = self.params['bottom_margin']
        abs_bottom = points[:, 1].max()

        # Filter points above the margin
        filtered = points[points[:, 1] < (abs_bottom - margin)]

        if filtered.size == 0:
            logger.warning("Margin filtering removed all points, using original")
            return points

        logger.debug(f"Filtered {len(points)} -> {len(filtered)} points (margin={margin})")
        return filtered

    def split_points_at_x(self, points: np.ndarray, x_split: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split points into left and right groups at x coordinate

        Args:
            points: (N, 2) array of points
            x_split: X coordinate to split at

        Returns:
            (left_points, right_points) tuple
        """
        left_pts = points[points[:, 0] < x_split]
        right_pts = points[points[:, 0] >= x_split]

        logger.debug(f"Split {len(points)} points at x={x_split:.0f}: left={len(left_pts)}, right={len(right_pts)}")
        return left_pts, right_pts

    def filter_by_percentile(self, points: np.ndarray, percentile: float = None) -> np.ndarray:
        """
        Keep only top percentile of points by Y coordinate (highest/topmost points)

        Args:
            points: (N, 2) array of points
            percentile: Percentile threshold (0-100). Uses default if None.

        Returns:
            Filtered points array
        """
        if len(points) < 2:
            return points

        if percentile is None:
            percentile = self.params['percentile']

        threshold = np.percentile(points[:, 1], percentile)
        filtered = points[points[:, 1] <= threshold]

        if len(filtered) < 2:
            logger.warning(f"Percentile filtering left <2 points, using original")
            return points

        logger.debug(f"Percentile filter ({percentile}%): {len(points)} -> {len(filtered)} points")
        return filtered

    def process_full_pipeline(self, mask: np.ndarray, prompt_x: float = None) -> Dict:
        """
        Complete processing pipeline from mask to filtered point groups

        Args:
            mask: Binary segmentation mask
            prompt_x: X coordinate to split points. Uses image center if None.

        Returns:
            Dictionary with processed data:
                - 'left_points': Left side points
                - 'right_points': Right side points
                - 'edges': Edge map
                - 'processed_mask': Cleaned mask
        """
        # Process mask
        processed_mask = self.process_mask(mask)

        # Detect edges
        edges = self.detect_edges(processed_mask)

        # Extract bottom points
        bottom_points = self.extract_bottom_points(edges)

        if len(bottom_points) == 0:
            raise ValueError("No edge points detected in mask")

        # Filter by margin
        filtered_points = self.filter_bottom_points(bottom_points)

        # Split at prompt or center
        if prompt_x is None:
            prompt_x = mask.shape[1] // 2

        left_pts, right_pts = self.split_points_at_x(filtered_points, prompt_x)

        # Apply percentile filtering
        left_pts = self.filter_by_percentile(left_pts)
        right_pts = self.filter_by_percentile(right_pts)

        return {
            'left_points': left_pts,
            'right_points': right_pts,
            'all_points': filtered_points,
            'edges': edges,
            'processed_mask': processed_mask,
        }


if __name__ == "__main__":
    # Test image processor
    logging.basicConfig(level=logging.DEBUG)
    processor = ImageProcessor()
    print(processor.params)
