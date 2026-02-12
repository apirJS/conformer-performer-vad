"""
Pytest configuration and shared fixtures.
"""

import pytest
import os
from pathlib import Path


def pytest_configure(config):
    """Configure test environment."""
    # Set environment variables for testing BEFORE importing any modules
    os.environ["VAD_DEVICE"] = "cpu"
    os.environ["VAD_MODEL_PATH"] = str(Path(__file__).parent.parent / "best_model.pth")
    os.environ["VAD_TEMP_DIR"] = str(Path(__file__).parent / "temp")
    
    # Clear the settings cache to pick up new environment variables
    try:
        from app.config import get_settings
        get_settings.cache_clear()
    except ImportError:
        pass


@pytest.fixture(scope="session", autouse=True)
def cleanup_temp():
    """Clean up temp directory after tests."""
    import shutil
    temp_dir = Path(__file__).parent / "temp"
    
    yield
    
    # Cleanup after all tests
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)
