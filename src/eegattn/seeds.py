"""Make random steps repeatable."""
import random

import numpy as np


def set_seed(seed):
    """Seed the global generators and return a NumPy generator to pass around."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # installed in Phase 8
        torch.manual_seed(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)
