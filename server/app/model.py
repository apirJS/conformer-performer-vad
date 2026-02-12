"""
VAD Model architecture and loading utilities.
Implements the Conformer-Performer architecture matching the training code.
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Union
import logging

# Try to import performer attention
try:
    from performer_pytorch import SelfAttention as PerformerSelfAttention
except ImportError:
    PerformerSelfAttention = None
    logging.warning("performer-pytorch not installed, using standard attention fallback")

# Try to import safetensors
try:
    from safetensors.torch import load_file as load_safetensors
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False
    logging.warning("safetensors not installed, only .pth format supported")

from app.config import settings

logger = logging.getLogger(__name__)


class Swish(nn.Module):
    """Swish activation function."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class ConformerConvModule(nn.Module):
    """Conformer convolution module."""
    
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.swish = Swish()
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        y = self.ln(x)
        y = y.transpose(1, 2)  # [B, D, T]
        y = self.pw1(y)
        y = self.glu(y)  # [B, D, T]
        y = self.dw(y)
        y = self.bn(y)
        y = self.swish(y)
        y = self.pw2(y)
        y = y.transpose(1, 2)  # [B, T, D]
        return self.dropout(y)


class FeedForward(nn.Module):
    """Feed-forward module with pre-norm."""
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.ln(x))


class ConformerPerformerBlock(nn.Module):
    """Conformer block with Performer attention (FAVOR+)."""
    
    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 4,
        d_ff: int = 768,
        kernel_size: int = 31,
        dropout: float = 0.1,
        nb_features: Optional[int] = None,
    ):
        super().__init__()
        self.ff1 = FeedForward(d_model, d_ff, dropout)
        self.attn_ln = nn.LayerNorm(d_model)
        
        if PerformerSelfAttention is not None:
            self.attn = PerformerSelfAttention(
                dim=d_model,
                heads=n_heads,
                causal=False,
                dropout=dropout,
                nb_features=nb_features,
            )
            self.use_performer = True
        else:
            # Fallback to standard multi-head attention
            self.attn = nn.MultiheadAttention(
                d_model, n_heads, dropout=dropout, batch_first=True
            )
            self.use_performer = False
            
        self.conv = ConformerConvModule(d_model, kernel_size, dropout)
        self.ff2 = FeedForward(d_model, d_ff, dropout)
        self.final_ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Macaron-FFN (half-step)
        x = x + 0.5 * self.ff1(x)

        # Attention
        h = self.attn_ln(x)
        if self.use_performer:
            with torch.autocast(device_type=h.device.type, enabled=False):
                a = self.attn(h.float(), mask=mask)
            a = a.to(x.dtype)
        else:
            # Standard attention fallback
            a, _ = self.attn(h, h, h, key_padding_mask=~mask if mask is not None else None)
        x = x + a

        # Convolution module
        x = x + self.conv(x)

        # Second FFN (half-step)
        x = x + 0.5 * self.ff2(x)

        # Final LayerNorm
        x = self.final_ln(x)
        return x


class VADConformerPerformer(nn.Module):
    """
    Conformer-Performer model for Voice Activity Detection.
    
    Architecture:
    - Input projection (n_mels -> d_model)
    - Stack of Conformer-Performer blocks
    - Output projection (d_model -> 1)
    """
    
    def __init__(
        self,
        n_mels: int = 64,
        d_model: int = 192,
        n_heads: int = 4,
        d_ff: int = 768,
        n_layers: int = 8,
        kernel_size: int = 31,
        dropout: float = 0.1,
        nb_features: Optional[int] = None,
    ):
        super().__init__()
        self.inp = nn.Linear(n_mels, d_model)
        self.inp_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            ConformerPerformerBlock(
                d_model, n_heads, d_ff, kernel_size, dropout, nb_features
            )
            for _ in range(n_layers)
        ])
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 1)

    def forward(
        self, 
        feats: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            feats: Input features [B, T, n_mels]
            mask: Valid frame mask [B, T], True for valid frames
            
        Returns:
            logits: Frame-level speech logits [B, T]
        """
        x = self.inp(feats)
        x = self.inp_dropout(x)
        for blk in self.layers:
            x = blk(x, mask=mask)
        x = self.ln(x)
        logits = self.out(x).squeeze(-1)
        return logits


# Global model instance
_model: Optional[VADConformerPerformer] = None
_device: Optional[torch.device] = None
_current_model_name: str = "unknown"
_current_model_params: int = 0

# Model architecture presets
MODEL_PRESETS = {
    "small": {
        "path": "models/small.pth",
        "safetensors_path": "models/small.safetensors",
        "d_model": 64,
        "n_heads": 2,
        "d_ff": 256,
        "n_layers": 4,
        "nb_features": 32,
        "params": 461569,
    },
    "full": {
        "path": "models/full.pth",
        "safetensors_path": "models/full.safetensors",
        "d_model": 128,
        "n_heads": 4,
        "d_ff": 256,
        "n_layers": 4,
        "nb_features": 64,
        "params": 1281537,
    },
}


def get_device() -> torch.device:
    """Get the compute device based on settings."""
    global _device
    if _device is not None:
        return _device
        
    device_str = settings.VAD_DEVICE.lower()
    if device_str == "auto":
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device_str == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            _device = torch.device("cpu")
        else:
            _device = torch.device("cuda")
    else:
        _device = torch.device("cpu")
    
    logger.info(f"Using device: {_device}")
    return _device


def load_model(
    model_path: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
) -> VADConformerPerformer:
    """
    Load the VAD model with weights.
    
    Args:
        model_path: Path to model weights. Uses settings default if None.
        device: Device to load model on. Uses auto-detection if None.
        
    Returns:
        Loaded model in evaluation mode.
    """
    global _model, _device
    
    if device is None:
        device = get_device()
    _device = device
    
    if model_path is None:
        model_path = Path(settings.VAD_MODEL_PATH)
    else:
        model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Create model with architecture from settings
    model = VADConformerPerformer(
        n_mels=settings.VAD_N_MELS,
        d_model=settings.VAD_D_MODEL,
        n_heads=settings.VAD_N_HEADS,
        d_ff=settings.VAD_D_FF,
        n_layers=settings.VAD_N_LAYERS,
        kernel_size=settings.VAD_KERNEL_SIZE,
        dropout=settings.VAD_DROPOUT,
        nb_features=settings.VAD_NB_FEATURES,
    )
    
    # Load weights based on file format
    logger.info(f"Loading model from {model_path}")
    
    if model_path.suffix.lower() == ".safetensors":
        if not SAFETENSORS_AVAILABLE:
            raise ImportError("safetensors package required to load .safetensors files. Install with: uv add safetensors")
        state_dict = load_safetensors(str(model_path), device=str(device))
    else:
        # Load .pth file
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            elif "model" in checkpoint:
                state_dict = checkpoint["model"]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
    
    # Load with strict=False for compatibility with older checkpoints
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    
    # Set to evaluation mode
    model.eval()
    
    # Apply optimizations
    if device.type == "cuda":
        # Enable cuDNN benchmark for faster convolutions (good for fixed input sizes)
        torch.backends.cudnn.benchmark = True
        logger.info("Enabled cuDNN benchmark mode")
    
    # Try to compile model with torch.compile (PyTorch 2.0+, Linux only - requires Triton)
    import sys
    if sys.platform != "win32":
        try:
            model = torch.compile(model, mode="reduce-overhead")
            logger.info("Applied torch.compile() optimization")
        except Exception as e:
            logger.warning(f"torch.compile not available (using eager mode): {e}")
    else:
        logger.info("Skipping torch.compile on Windows (Triton not supported)")
    
    _model = model
    logger.info(f"Model loaded successfully on {device}")
    
    # Log model info and set current model name/params
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")
    
    # Detect model name from path
    global _current_model_name, _current_model_params
    model_path_str = str(model_path).lower()
    if "full" in model_path_str:
        _current_model_name = "full"
        _current_model_params = MODEL_PRESETS["full"]["params"]
    elif "small" in model_path_str:
        _current_model_name = "small"
        _current_model_params = MODEL_PRESETS["small"]["params"]
    else:
        _current_model_name = "custom"
        _current_model_params = total_params
    
    return model


def get_model() -> VADConformerPerformer:
    """Get the loaded model instance, loading if necessary."""
    global _model
    if _model is None:
        _model = load_model()
    return _model


def is_model_loaded() -> bool:
    """Check if model is loaded."""
    return _model is not None


def get_current_model_name() -> str:
    """Get the name of the currently loaded model."""
    return _current_model_name


def get_current_model_params() -> int:
    """Get the parameter count of the currently loaded model."""
    return _current_model_params


def load_model_by_name(
    model_name: str,
    device: Optional[torch.device] = None,
) -> VADConformerPerformer:
    """
    Load a model by preset name.
    
    Args:
        model_name: 'small' or 'full'
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    global _model, _device, _current_model_name, _current_model_params
    
    model_name = model_name.lower()
    if model_name not in MODEL_PRESETS:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_PRESETS.keys())}")
    
    preset = MODEL_PRESETS[model_name]
    
    if device is None:
        device = get_device()
    _device = device
    
    # Try safetensors first, fall back to pth
    safetensors_path = Path(preset.get("safetensors_path", ""))
    pth_path = Path(preset["path"])
    
    if SAFETENSORS_AVAILABLE and safetensors_path.exists():
        model_path = safetensors_path
    elif pth_path.exists():
        model_path = pth_path
    else:
        raise FileNotFoundError(f"Model file not found: {pth_path} or {safetensors_path}")
    
    # Create model with preset architecture
    model = VADConformerPerformer(
        n_mels=settings.VAD_N_MELS,
        d_model=preset["d_model"],
        n_heads=preset["n_heads"],
        d_ff=preset["d_ff"],
        n_layers=preset["n_layers"],
        kernel_size=settings.VAD_KERNEL_SIZE,
        dropout=settings.VAD_DROPOUT,
        nb_features=preset["nb_features"],
    )
    
    # Load weights based on file format
    logger.info(f"Loading {model_name} model from {model_path}")
    
    if model_path.suffix.lower() == ".safetensors":
        state_dict = load_safetensors(str(model_path), device=str(device))
    else:
        # Load .pth file
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            elif "model" in checkpoint:
                state_dict = checkpoint["model"]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    
    # Apply optimizations
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    
    _model = model
    _current_model_name = model_name
    _current_model_params = preset["params"]
    
    logger.info(f"Loaded {model_name} model ({_current_model_params:,} params) on {device}")
    
    return model

