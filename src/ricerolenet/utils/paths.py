"""Keep local runs, splits and branch checkpoints outside the source tree."""

import os
from pathlib import Path


def project_root(start=None) -> Path:
    """Resolve the writable study directory used by training and evaluation."""
    return Path(os.environ.get("RICEROLENET_WORKDIR", "work")).expanduser().resolve()
