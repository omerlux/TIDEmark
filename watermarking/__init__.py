"""Standalone mathematical core; no production imports or global settings."""

from .scores import pair_reward, parent_map, side_state, token_reward
from .transport import (
    CouplingResult,
    TransportConfig,
    couple,
    retained_probabilities,
)

__all__ = [
    "CouplingResult",
    "TransportConfig",
    "couple",
    "pair_reward",
    "parent_map",
    "retained_probabilities",
    "side_state",
    "token_reward",
]
