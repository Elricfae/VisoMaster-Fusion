"""Reusable Card & Thumbnail Manager for Target Media (16:9) and Face Panels (1:1)."""

from __future__ import annotations

from app.ui.widgets.cards.card_delegate import (
    CARD_BADGE_ROLE,
    CARD_CHECKED_ROLE,
    GROUP_COUNTS_ROLE,
    GROUP_EXPANDED_ROLE,
    GROUP_PROGRESS_ROLE,
    IS_GROUP_HEADER_ROLE,
    SQUARE_1_1_PRESETS,
    THUMBNAIL_BYTES_ROLE,
    THUMBNAIL_KEY_ROLE,
    WIDESCREEN_16_9_PRESETS,
    CardDimensions,
    CardLayoutMode,
    CardSizePreset,
    MediaCardDelegate,
)
from app.ui.widgets.cards.card_manager import CardManager

__all__ = [
    "CARD_BADGE_ROLE",
    "CARD_CHECKED_ROLE",
    "CardDimensions",
    "CardLayoutMode",
    "CardManager",
    "CardSizePreset",
    "GROUP_COUNTS_ROLE",
    "GROUP_EXPANDED_ROLE",
    "GROUP_PROGRESS_ROLE",
    "IS_GROUP_HEADER_ROLE",
    "MediaCardDelegate",
    "SQUARE_1_1_PRESETS",
    "THUMBNAIL_BYTES_ROLE",
    "THUMBNAIL_KEY_ROLE",
    "WIDESCREEN_16_9_PRESETS",
]
