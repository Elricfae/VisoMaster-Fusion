"""NLE transition geometry and wedge/bowtie painting helpers for ``TimelineCanvas``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from PySide6 import QtCore, QtGui
from PySide6.QtCore import Qt

from app.core.models import ThemeTokens, TimelineClip, TimelineTransition
from app.media.timeline_ops import TransitionKind

TRANSITION_MENU_PRESETS: tuple[tuple[str, TransitionKind, int], ...] = (
    ("Fade In (15f)", "fade_in", 15),
    ("Fade Out (15f)", "fade_out", 15),
    ("Fade to Black (20f)", "fade_to_black", 20),
    ("Crossfade (20f)", "crossfade", 20),
)

_TRANSITION_LABELS: dict[str, str] = {
    "fade_in": "Fade In",
    "fade_out": "Fade Out",
    "fade_to_black": "Fade -> Black",
    "crossfade": "Crossfade",
}


def compute_transition_rect(
    transition: TimelineTransition,
    clips_by_id: Mapping[str, TimelineClip],
    frame_to_x: Callable[[int], int],
    pixels_per_frame: float,
    track_top_px: int,
    track_height_px: int,
) -> QtCore.QRect | None:
    """Compute the interactive bounding box for a transition on the video track."""
    width_px = max(24, int(round(transition.duration_frames * pixels_per_frame)))
    height_px = max(26, track_height_px - 22)
    anchor_x: int | None = None

    in_id = transition.incoming_clip_id
    out_id = transition.outgoing_clip_id
    if transition.kind == "fade_in" and in_id is not None and in_id in clips_by_id:
        in_clip = clips_by_id[in_id]
        anchor_x = frame_to_x(in_clip.timeline_start_frame)
    elif transition.kind == "fade_out" and out_id is not None and out_id in clips_by_id:
        out_clip = clips_by_id[out_id]
        end_x = frame_to_x(out_clip.timeline_start_frame + out_clip.duration_frames)
        anchor_x = end_x - width_px
    elif (
        transition.kind == "crossfade"
        and out_id is not None
        and in_id is not None
        and out_id in clips_by_id
        and in_id in clips_by_id
    ):
        out_clip = clips_by_id[out_id]
        in_clip = clips_by_id[in_id]
        out_end = out_clip.timeline_start_frame + out_clip.duration_frames
        if in_clip.timeline_start_frame < out_end:
            left_x = frame_to_x(in_clip.timeline_start_frame)
            right_x = frame_to_x(out_end)
            actual_w = max(0, right_x - left_x)
            if actual_w >= 24:
                return QtCore.QRect(left_x, track_top_px + 2, actual_w, height_px)
            center_x = (left_x + right_x) // 2
            return QtCore.QRect(center_x - 12, track_top_px + 2, 24, height_px)
        cut_x = frame_to_x(out_end)
        anchor_x = cut_x - (width_px // 2)
    elif out_id is not None and out_id in clips_by_id:
        out_clip = clips_by_id[out_id]
        cut_x = frame_to_x(out_clip.timeline_start_frame + out_clip.duration_frames)
        anchor_x = cut_x - (width_px // 2)

    if anchor_x is None:
        return None
    return QtCore.QRect(anchor_x, track_top_px + 2, width_px, height_px)


def paint_timeline_transitions(
    painter: QtGui.QPainter,
    transitions: Sequence[TimelineTransition],
    clips_by_id: Mapping[str, TimelineClip],
    selected_transition_id: str | None,
    tokens: ThemeTokens,
    frame_to_x: Callable[[int], int],
    pixels_per_frame: float,
    track_top_px: int,
    track_height_px: int,
) -> dict[str, QtCore.QRect]:
    """Paint clear NLE fade ramps & seam bowties, returning hit-test rectangles."""
    hit_rects: dict[str, QtCore.QRect] = {}
    accent = QtGui.QColor(tokens.accent)
    danger = QtGui.QColor(tokens.danger)
    label_font = QtGui.QFont(tokens.font_family, 8)
    label_font.setBold(True)
    painter.setFont(label_font)

    for transition in transitions:
        rect = compute_transition_rect(
            transition,
            clips_by_id,
            frame_to_x,
            pixels_per_frame,
            track_top_px,
            track_height_px,
        )
        if rect is None:
            continue
        hit_rects[transition.id] = rect
        is_selected = transition.id == selected_transition_id

        base_color = danger if transition.kind == "fade_to_black" else accent
        fill_color = QtGui.QColor(base_color)
        fill_color.setAlpha(185 if is_selected else 125)
        border_color = (
            QtGui.QColor("#ffffff") if is_selected else QtGui.QColor(base_color)
        )
        border_width = 2.0 if is_selected else 1.2

        # Paint recognizable NLE ramp triangles (fade in/out) or seam bowties.
        shape = QtGui.QPainterPath()
        if transition.kind == "fade_in":
            shape.moveTo(rect.left(), rect.top())
            shape.lineTo(rect.right(), rect.top())
            shape.lineTo(rect.left(), rect.bottom())
            shape.closeSubpath()
        elif transition.kind == "fade_out":
            shape.moveTo(rect.left(), rect.top())
            shape.lineTo(rect.right(), rect.top())
            shape.lineTo(rect.right(), rect.bottom())
            shape.closeSubpath()
        else:
            mid_x = rect.center().x()
            shape.moveTo(rect.left(), rect.top())
            shape.lineTo(rect.right(), rect.top())
            shape.lineTo(rect.right(), rect.bottom())
            shape.lineTo(mid_x, rect.center().y())
            shape.lineTo(rect.left(), rect.bottom())
            shape.closeSubpath()

        painter.fillPath(shape, fill_color)
        painter.setPen(QtGui.QPen(border_color, border_width))
        painter.drawPath(shape)

        # Compact readable label pill at top of the transition region.
        label_text = _TRANSITION_LABELS.get(transition.kind, transition.kind)
        pill_rect = QtCore.QRect(rect.left() + 2, rect.top() + 2, rect.width() - 4, 16)
        painter.setPen(QtGui.QColor("#ffffff"))
        painter.drawText(
            pill_rect,
            int(Qt.AlignmentFlag.AlignCenter),
            QtGui.QFontMetrics(label_font).elidedText(
                label_text, Qt.TextElideMode.ElideRight, max(10, pill_rect.width())
            ),
        )

    return hit_rects
