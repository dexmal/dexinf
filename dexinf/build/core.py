"""Compatibility module for existing OpenDM build integrations and test hooks.

Public build_model still dispatches through the model registry.
"""

import sys
from dexinf.models.dm05 import build as _implementation

sys.modules[__name__] = _implementation
