"""
Configuration for SAM3 Angle Measurement System
"""
import os
from pathlib import Path
import torch

# === Paths ===
PROJECT_ROOT = Path(__file__).parent
SAM3_PATH = os.environ.get('SAM3_PATH', os.path.expanduser('~/aurora_vision/sam3'))
DATA_DIR = PROJECT_ROOT / 'data'
LOGS_DIR = PROJECT_ROOT / 'logs'

# Create directories
DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# === Device ===
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# === SAM3 Settings ===
SAM3_RESOLUTION = 1008  # Default SAM3 resolution
SAM3_CONFIDENCE_THRESHOLD = 0.5

# Default text prompts for bent metal detection (in order of preference)
DEFAULT_PROMPTS = [
    "bent metal sheet",
    "V-shaped metal bend",
    "sheet metal fold",
    "press brake bend",
]

# === Image Processing ===
DEFAULT_PARAMS = {
    'morph_kernel_size': 5,      # Morphological closing kernel
    'canny_low_threshold': 50,   # Canny edge detection
    'canny_high_threshold': 150,
    'bottom_margin': 30,         # Exclude bottom N pixels
    'percentile': 80,            # Keep top N% of points by Y
}

# === Angle Calculation ===
FAILSAFE_THRESHOLD = 5.0  # Degrees - trigger failsafe if asymmetry exceeds this

# === Logging ===
LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
