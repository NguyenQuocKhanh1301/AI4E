from __future__ import annotations

import random


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        return
    np.random.seed(seed)
