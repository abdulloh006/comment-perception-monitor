"""Exit 0 if PyTorch 2.6 or newer is installed (needed by current transformers), else 1. Used by setup.bat."""
import sys

try:
    import torch
except ImportError:
    sys.exit(1)
major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
print(f"PyTorch {torch.__version__}, GPU available: {torch.cuda.is_available()}")
sys.exit(0 if (major, minor) >= (2, 6) else 1)
