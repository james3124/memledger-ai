"""Synthetic long-context generators with exact ground truth."""

from .niah_id import Needle, NiahSample, generate_niah_id
from .state_machine import Event, StateSample, generate_register_machine, replay

__all__ = [
    "Event",
    "Needle",
    "NiahSample",
    "StateSample",
    "generate_niah_id",
    "generate_register_machine",
    "replay",
]
