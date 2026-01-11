#!/usr/bin/env python3
"""
SAM3 Angle Measurement System
Text-prompted segmentation for press brake angle measurement

Usage:
    python main.py --image bend.jpg
    python main.py --image bend.jpg --prompt "V-shaped metal"
    python main.py --image bend.jpg --point 512,384
"""
import os
import sys
import argparse
import logging
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from config import (
    DEFAULT_PROMPTS, DEFAULT_PARAMS, FAILSAFE_THRESHOLD,
    LOG_LEVEL, LOG_FORMAT, DEVICE
)
from sam3_model import SAM3AngleModel
from image_processor import ImageProcessor
from angle_calculator import AngleCalculator

# Setup logging
logging.basicConfig(level=getattr(logging, LOG_LEVEL), format=LOG_FORMAT)
logger = logging.getLogger(__name__)


class SAM3AngleMeasurement:
    """Complete angle measurement pipeline using SAM3"""

    def __init__(self,
                 device: str = DEVICE,
                 processing_params: dict = None,
                 failsafe_threshold: float = FAILSAFE_THRESHOLD):
        """
        Initialize the angle measurement system

        Args:
            device: 'cuda' or 'cpu'
            processing_params: Override default image processing params
            failsafe_threshold: Angle asymmetry threshold for failsafe
        """
        self.sam3 = SAM3AngleModel(device=device)
        self.processor = ImageProcessor(**(processing_params or DEFAULT_PARAMS))
        self.calculator = AngleCalculator(failsafe_threshold=failsafe_threshold)

        logger.info(f"SAM3AngleMeasurement initialized on {device}")

    def measure_from_image(self,
                           image_path: str,
                           prompt: str = None,
                           point_coords: np.ndarray = None,
                           visualize: bool = False,
                           output_path: str = None) -> dict:
        """
        Measure angle from an image

        Args:
            image_path: Path to image file
            prompt: Text prompt (uses default if None)
            point_coords: Optional point for refinement/training
            visualize: Show visualization
            output_path: Save visualization to file

        Returns:
            Dict with angle measurement results
        """
        logger.info(f"Processing: {image_path}")

        # Load image
        image = Image.open(image_path).convert('RGB')
        image_np = np.array(image)

        # Set image in SAM3
        self.sam3.set_image(image)

        # Get segmentation mask
        if prompt is not None or point_coords is None:
            mask = self.sam3.get_best_mask(prompt=prompt or DEFAULT_PROMPTS[0])
        else:
            mask = self.sam3.get_best_mask(point_coords=point_coords)

        if mask is None:
            logger.error("No mask found")
            return {'error': 'No segmentation mask found'}

        # Determine split point (center of mask or provided point)
        if point_coords is not None:
            split_x = point_coords[0, 0]
        else:
            # Use centroid of mask
            ys, xs = np.where(mask)
            split_x = np.mean(xs) if len(xs) > 0 else mask.shape[1] // 2

        # Process mask to get edge points
        processed = self.processor.process_full_pipeline(mask, prompt_x=split_x)

        left_pts = processed['left_points']
        right_pts = processed['right_points']

        if len(left_pts) < 2 or len(right_pts) < 2:
            logger.error(f"Insufficient points: left={len(left_pts)}, right={len(right_pts)}")
            return {'error': 'Insufficient edge points for angle calculation'}

        # Calculate angle
        result = self.calculator.calculate_angle_from_points(left_pts, right_pts)

        # Add metadata
        result['image_path'] = image_path
        result['prompt'] = prompt or DEFAULT_PROMPTS[0]
        result['left_point_count'] = len(left_pts)
        result['right_point_count'] = len(right_pts)

        # Use failsafe angle if triggered
        final_angle = result['angle']
        if result['failsafe_triggered'] and result['failsafe_data']:
            final_angle = result['failsafe_data']['angle']
            logger.warning(f"Using failsafe angle: {final_angle:.2f}° (original: {result['angle']:.2f}°)")

        result['final_angle'] = final_angle

        logger.info(f"Angle: {final_angle:.2f}° (failsafe: {'ON' if result['failsafe_triggered'] else 'OFF'})")

        # Visualization
        if visualize or output_path:
            self._visualize(image_np, mask, processed, result, output_path)

        return result

    def _visualize(self, image: np.ndarray, mask: np.ndarray,
                   processed: dict, result: dict, output_path: str = None):
        """Generate visualization of the measurement"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Original with mask overlay
        axes[0].imshow(image)
        axes[0].imshow(mask, alpha=0.4, cmap='Blues')
        axes[0].set_title('Segmentation')
        axes[0].axis('off')

        # Edge detection
        axes[1].imshow(processed['edges'], cmap='gray')
        axes[1].set_title('Edge Detection')
        axes[1].axis('off')

        # Angle measurement
        axes[2].imshow(image)
        left_pts = processed['left_points']
        right_pts = processed['right_points']

        # Plot points
        if len(left_pts) > 0:
            axes[2].scatter(left_pts[:, 0], left_pts[:, 1], c='red', s=2, label='Left')
        if len(right_pts) > 0:
            axes[2].scatter(right_pts[:, 0], right_pts[:, 1], c='blue', s=2, label='Right')

        # Plot fitted lines
        apex = result['apex']
        axes[2].plot(apex[0], apex[1], 'go', markersize=10, label='Apex')

        # Draw lines from apex
        h, w = image.shape[:2]
        for m, c, color in [(result['m1'], result['c1'], 'red'),
                            (result['m2'], result['c2'], 'blue')]:
            x_range = np.linspace(0, w, 100)
            y_line = m * x_range + c
            valid = (y_line >= 0) & (y_line < h)
            axes[2].plot(x_range[valid], y_line[valid], color=color, linewidth=2)

        final_angle = result.get('final_angle', result['angle'])
        title = f"Angle: {final_angle:.1f}°"
        if result['failsafe_triggered']:
            title += " (failsafe)"
        axes[2].set_title(title)
        axes[2].legend(loc='upper right')
        axes[2].axis('off')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved: {output_path}")
        else:
            plt.show()

        plt.close()


def main():
    parser = argparse.ArgumentParser(description='SAM3 Angle Measurement')
    parser.add_argument('--image', '-i', required=True, help='Input image path')
    parser.add_argument('--prompt', '-p', default=None,
                        help='Text prompt (default: "bent metal sheet")')
    parser.add_argument('--point', type=str, default=None,
                        help='Point coords as "x,y" for training mode')
    parser.add_argument('--output', '-o', default=None,
                        help='Output visualization path')
    parser.add_argument('--visualize', '-v', action='store_true',
                        help='Show visualization')
    parser.add_argument('--device', '-d', default=None,
                        help='Device: cuda or cpu')
    args = parser.parse_args()

    # Parse point if provided
    point_coords = None
    if args.point:
        x, y = map(float, args.point.split(','))
        point_coords = np.array([[x, y]])

    # Initialize system
    system = SAM3AngleMeasurement(device=args.device or DEVICE)

    # Measure
    result = system.measure_from_image(
        args.image,
        prompt=args.prompt,
        point_coords=point_coords,
        visualize=args.visualize,
        output_path=args.output
    )

    if 'error' in result:
        print(f"Error: {result['error']}")
        sys.exit(1)

    # Print results
    print(f"\n{'='*50}")
    print(f"Image: {args.image}")
    print(f"Prompt: {result.get('prompt', 'N/A')}")
    print(f"{'='*50}")
    print(f"ANGLE: {result['final_angle']:.2f}°")
    print(f"{'='*50}")
    print(f"Left line angle:  {result['angle1']:.2f}°")
    print(f"Right line angle: {result['angle2']:.2f}°")
    print(f"Asymmetry: {result['asymmetry']:.2f}°")
    print(f"Failsafe: {'ACTIVE' if result['failsafe_triggered'] else 'OFF'}")
    if result['failsafe_triggered'] and result['failsafe_data']:
        print(f"  Original angle: {result['angle']:.2f}°")
        print(f"  Corrected angle: {result['failsafe_data']['angle']:.2f}°")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
