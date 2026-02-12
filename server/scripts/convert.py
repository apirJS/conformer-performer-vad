#!/usr/bin/env python3
"""
Convert PyTorch .pth model files to SafeTensors format.

Usage:
    uv run python scripts/convert.py

This script converts both full.pth and small.pth models in the models/ directory
to SafeTensors format (.safetensors).
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from safetensors.torch import save_file


def convert_pth_to_safetensors(pth_path: Path, output_path: Path = None) -> Path:
    """
    Convert a .pth file to .safetensors format.
    
    Args:
        pth_path: Path to the .pth file
        output_path: Output path (defaults to same name with .safetensors extension)
        
    Returns:
        Path to the saved .safetensors file
    """
    if output_path is None:
        output_path = pth_path.with_suffix(".safetensors")
    
    print(f"Loading {pth_path}...")
    checkpoint = torch.load(pth_path, map_location="cpu", weights_only=True)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            # Assume it's already a state dict
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    # Convert all tensors to contiguous format (required by safetensors)
    state_dict = {k: v.contiguous() for k, v in state_dict.items()}
    
    print(f"Saving to {output_path}...")
    save_file(state_dict, str(output_path))
    
    # Verify file size
    pth_size = pth_path.stat().st_size / 1024 / 1024
    safetensors_size = output_path.stat().st_size / 1024 / 1024
    
    print(f"  Original: {pth_size:.2f} MB")
    print(f"  Converted: {safetensors_size:.2f} MB")
    print(f"  Savings: {(1 - safetensors_size/pth_size) * 100:.1f}%")
    
    return output_path


def main():
    models_dir = Path(__file__).parent.parent / "models"
    
    if not models_dir.exists():
        print(f"Error: Models directory not found: {models_dir}")
        sys.exit(1)
    
    # Find all .pth files
    pth_files = list(models_dir.glob("*.pth"))
    
    if not pth_files:
        print(f"No .pth files found in {models_dir}")
        sys.exit(1)
    
    print(f"Found {len(pth_files)} model(s) to convert:\n")
    
    for pth_file in pth_files:
        print(f"Converting {pth_file.name}...")
        try:
            output_path = convert_pth_to_safetensors(pth_file)
            print(f"Successfully converted to {output_path.name}\n")
        except Exception as e:
            print(f"Failed to convert {pth_file.name}: {e}\n")
    
    print("Done!")


if __name__ == "__main__":
    main()
