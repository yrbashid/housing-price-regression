"""
utils.py
Configuration and helper functions.
"""

import os

# Default paths
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets")


def ensure_dirs():
    """Create output directories if they don't exist."""
    for d in [RESULTS_DIR, ASSETS_DIR]:
        os.makedirs(d, exist_ok=True)
