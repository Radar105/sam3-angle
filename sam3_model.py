"""
SAM3 Model Wrapper for Angle Measurement System
Supports text prompts (primary) and optional point prompts (training)
"""
import os
import sys
import numpy as np
import torch
from typing import Tuple, Optional, Dict, List
from PIL import Image
import logging

# Add SAM3 to path if needed
SAM3_PATH = os.environ.get('SAM3_PATH', os.path.expanduser('~/aurora_vision/sam3'))
if SAM3_PATH not in sys.path:
    sys.path.insert(0, SAM3_PATH)

try:
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
except ImportError as e:
    raise ImportError(f"SAM3 not found. Set SAM3_PATH or install from github.com/facebookresearch/sam3: {e}")

logger = logging.getLogger(__name__)


class SAM3AngleModel:
    """SAM3 wrapper for angle measurement with text and point prompts"""

    # Default prompts for bent metal detection
    DEFAULT_PROMPTS = [
        "bent metal sheet",
        "V-shaped metal bend",
        "press brake bend",
        "folded sheet metal",
    ]

    def __init__(self,
                 device: str = None,
                 resolution: int = 1008,
                 confidence_threshold: float = 0.5):
        """
        Initialize SAM3 model for angle measurement

        Args:
            device: 'cuda' or 'cpu' (auto-detected if None)
            resolution: Image resolution for processing (default 1008)
            confidence_threshold: Minimum confidence for detections
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.resolution = resolution
        self.confidence_threshold = confidence_threshold

        self.model = None
        self.processor = None
        self._state = None
        self._image_set = False

        logger.info(f"SAM3AngleModel initializing on {self.device}")

    def load_model(self):
        """Load SAM3 model (lazy loading for memory efficiency)"""
        if self.model is not None:
            return

        logger.info("Loading SAM3 model...")
        self.model = build_sam3_image_model()

        if self.device == 'cuda':
            self.model = self.model.cuda()

        self.processor = Sam3Processor(
            self.model,
            resolution=self.resolution,
            device=self.device,
            confidence_threshold=self.confidence_threshold
        )
        logger.info("SAM3 model loaded successfully")

    def set_image(self, image) -> Dict:
        """
        Set image for segmentation

        Args:
            image: PIL Image, numpy array (H,W,3 RGB), or file path

        Returns:
            State dict for subsequent operations
        """
        if self.model is None:
            self.load_model()

        # Handle different input types
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            if image.ndim == 3 and image.shape[2] == 3:
                image = Image.fromarray(image)
            else:
                raise ValueError(f"Image must be RGB (H,W,3), got shape {image.shape}")

        self._state = self.processor.set_image(image)
        self._image_set = True
        self._original_image = image

        logger.debug(f"Image set: {image.size}")
        return self._state

    def segment_text(self, prompt: str = None) -> Dict:
        """
        Segment using text prompt

        Args:
            prompt: Text description (e.g., "bent metal sheet")
                   Uses default prompt if None

        Returns:
            Dict with 'masks', 'boxes', 'scores'
        """
        if not self._image_set:
            raise RuntimeError("Must call set_image() first")

        if prompt is None:
            prompt = self.DEFAULT_PROMPTS[0]

        logger.info(f"Segmenting with text prompt: '{prompt}'")

        result = self.processor.set_text_prompt(prompt, self._state)

        masks = result.get('masks', [])
        return {
            'masks': masks,
            'boxes': result.get('boxes', []),
            'scores': result.get('scores', []),
            'prompt': prompt,
            'count': len(masks) if hasattr(masks, '__len__') else (masks.shape[0] if hasattr(masks, 'shape') else 0)
        }

    def segment_point(self,
                      point_coords: np.ndarray,
                      point_labels: np.ndarray = None,
                      multimask_output: bool = True) -> Dict:
        """
        Segment using point prompt (for training/refinement)

        Args:
            point_coords: (N, 2) array of (x, y) coordinates
            point_labels: (N,) array of labels (1=foreground, 0=background)
                         Defaults to all foreground
            multimask_output: Return multiple mask candidates

        Returns:
            Dict with 'masks', 'scores', 'best_mask'
        """
        if not self._image_set:
            raise RuntimeError("Must call set_image() first")

        if point_labels is None:
            point_labels = np.ones(len(point_coords), dtype=np.int32)

        # Use interactive predictor for point prompts
        if not hasattr(self, '_interactive_predictor') or self._interactive_predictor is None:
            self._setup_interactive_predictor()

        masks, scores, low_res = self._interactive_predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=multimask_output
        )

        best_idx = np.argmax(scores)

        return {
            'masks': masks,
            'scores': scores,
            'low_res_masks': low_res,
            'best_mask': masks[best_idx],
            'best_score': scores[best_idx]
        }

    def _setup_interactive_predictor(self):
        """Setup interactive predictor for point prompts"""
        from sam3.model.sam1_task_predictor import SAM3InteractiveImagePredictor

        # Get the tracker from the model
        if hasattr(self.model, 'inst_interactive_predictor') and self.model.inst_interactive_predictor is not None:
            self._interactive_predictor = self.model.inst_interactive_predictor
        else:
            # Fallback - create predictor from tracker base
            self._interactive_predictor = SAM3InteractiveImagePredictor(
                self.model.tracker if hasattr(self.model, 'tracker') else self.model
            )

        # Set the current image
        if self._original_image is not None:
            self._interactive_predictor.set_image(np.array(self._original_image))

    def get_best_mask(self,
                      prompt: str = None,
                      point_coords: np.ndarray = None,
                      point_labels: np.ndarray = None) -> np.ndarray:
        """
        Get the best segmentation mask using text or point prompt

        Args:
            prompt: Text prompt (takes precedence if provided)
            point_coords: Point coordinates (used if no text prompt)
            point_labels: Point labels

        Returns:
            Best mask as (H, W) boolean array
        """
        if prompt is not None:
            result = self.segment_text(prompt)
            if result['count'] > 0:
                # Get highest confidence mask
                scores = result['scores']
                if isinstance(scores, torch.Tensor):
                    scores = scores.cpu().numpy()
                best_idx = np.argmax(scores)
                mask = result['masks'][best_idx]
                if isinstance(mask, torch.Tensor):
                    mask = mask.cpu().numpy()
                # Squeeze to 2D if needed (SAM3 returns [1, H, W] per mask)
                while mask.ndim > 2:
                    mask = mask.squeeze(0)
                return mask > 0.5
            else:
                logger.warning(f"No masks found for prompt '{prompt}'")
                return None

        elif point_coords is not None:
            result = self.segment_point(point_coords, point_labels)
            return result['best_mask'] > 0.5

        else:
            raise ValueError("Must provide either prompt or point_coords")

    def segment_with_fallback(self,
                              prompts: List[str] = None,
                              point_coords: np.ndarray = None) -> Dict:
        """
        Try multiple prompts with fallback to point prompt

        Args:
            prompts: List of text prompts to try (uses defaults if None)
            point_coords: Fallback point coordinates

        Returns:
            Best result dict
        """
        if prompts is None:
            prompts = self.DEFAULT_PROMPTS

        best_result = None
        best_score = 0

        for prompt in prompts:
            try:
                result = self.segment_text(prompt)
                if result['count'] > 0:
                    scores = result['scores']
                    if isinstance(scores, torch.Tensor):
                        scores = scores.cpu().numpy()
                    max_score = float(np.max(scores))
                    if max_score > best_score:
                        best_score = max_score
                        best_result = result
                        logger.info(f"Best prompt so far: '{prompt}' (score: {max_score:.3f})")
            except Exception as e:
                logger.warning(f"Prompt '{prompt}' failed: {e}")
                continue

        # Fallback to point if no text prompt worked
        if best_result is None and point_coords is not None:
            logger.info("Falling back to point prompt")
            best_result = self.segment_point(point_coords)

        return best_result

    @property
    def is_cuda(self) -> bool:
        return self.device == 'cuda'

    def __repr__(self):
        return f"SAM3AngleModel(device={self.device}, resolution={self.resolution})"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test model loading
    model = SAM3AngleModel()
    print(model)
    print(f"CUDA available: {torch.cuda.is_available()}")

    # Test with a sample image if available
    test_image = "test_bend.jpg"
    if os.path.exists(test_image):
        model.set_image(test_image)
        result = model.segment_text("bent metal sheet")
        print(f"Found {result['count']} masks")
