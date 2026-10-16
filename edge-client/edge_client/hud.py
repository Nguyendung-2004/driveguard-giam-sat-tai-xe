from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dgcore.constants import AUXILIARY_SIGNALS, EVENT_LEVELS, EVENT_TYPES, SIGNALS, TELEMETRY_STATES
from dgcore.face_geometry import FACE_REJECTION_REASONS, LEFT_EYE, RIGHT_EYE, eye_box, face_box, mouth_box

from edge_client import EDGE_ROOT
from edge_client.analyzer import EYE_IGNORE_LABELS

FONT_DIR = EDGE_ROOT / "assets" / "fonts"
FALLBACK_FONTS = (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/segoeui.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))


def hex_to_rgb(value):
    value = value.lstrip("#")
    return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))


PALETTE = {
    "asphalt": hex_to_rgb("#16202A"),
    "ink": hex_to_rgb("#1F2A36"),
    "slate": hex_to_rgb("#5B6875"),
    "line": hex_to_rgb("#D8DEE5"),
    "mist": hex_to_rgb("#EEF1F4"),
    "paper": hex_to_rgb("#FFFFFF"),
    "signal": hex_to_rgb("#1D5FA8"),
    "safe": hex_to_rgb("#2E7D4F"),
    "amber": hex_to_rgb("#B7791F"),
    "orange": hex_to_rgb("#C4551A"),
    "red": hex_to_rgb("#B42318"),
    "offline": hex_to_rgb("#8A94A0"),
}

STATE_COLORS = {
    "normal": "safe",
    "level1": "amber",
    "level2": "orange",
    "level3": "red",
    "no_face": "slate",
    "calibrating": "slate",
}

LEVEL_COLORS = {1: "amber", 2: "orange", 3: "red"}


def rgb_to_bgr(color):
    return (color[2], color[1], color[0])


def format_number(value, digits=2, suffix=""):
    if value is None:
        return "—"
    return f"{value:.{digits}f}".replace(".", ",") + suffix


def find_font_file(bold=False):
    preferred = FONT_DIR / ("BeVietnamPro-SemiBold.ttf" if bold else "BeVietnamPro-Regular.ttf")
    candidates = [preferred, FONT_DIR / "BeVietnamPro-Regular.ttf", *FALLBACK_FONTS]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


class HudRenderer:
    def __init__(self):
        self._fonts = {}
        self.font_file = find_font_file(False)
        self.bold_font_file = find_font_file(True)

    def font(self, size, bold=False):
        key = (int(size), bold)
        if key not in self._fonts:
            path = self.bold_font_file if bold else self.font_file
            try:
                self._fonts[key] = ImageFont.truetype(str(path), int(size)) if path else ImageFont.load_default()
            except OSError:
                self._fonts[key] = ImageFont.load_default()
        return self._fonts[key]

    def render(self, frame, telemetry, frame_result=None, fps=None, latency_ms=None, calibrating=False, yawn_count=None, smoothed=None, neutral=None, eye_ignored=None):
        canvas = frame.copy()
        height, width = canvas.shape[:2]
        scale = max(0.75, width / 640.0)
        state = telemetry.get("state", "normal")
        state_color = PALETTE[STATE_COLORS.get(state, "slate")]
        bar_height = int(34 * scale)
        padding = int(10 * scale)

        observation = getattr(frame_result, "observation", None) if frame_result is not None else None
        if observation is not None:
            self._draw_face(canvas, observation, state_color, scale)
        rejected = getattr(frame_result, "rejected_observation", None) if frame_result is not None else None
        rejected_label = None
        if rejected is not None:
            rejected_label = self._draw_rejected_face(canvas, rejected, getattr(frame_result, "rejection_reason", None), scale, bool(getattr(frame_result, "turned_face", False)))
        detections = (getattr(frame_result, "detections", None) or []) if frame_result is not None else []
        detection_labels = [self._draw_detection(canvas, detection, scale) for detection in detections]

        panel_lines = self._panel_lines(telemetry, yawn_count, smoothed, neutral, eye_ignored)
        line_height = int(19 * scale)
        panel_width = int(210 * scale)
        panel_height = padding * 2 + line_height * len(panel_lines)
        panel_top = bar_height + padding
        self._blend_rect(canvas, (padding, panel_top), (padding + panel_width, panel_top + panel_height), PALETTE["asphalt"], 0.72)

        alerts = telemetry.get("active_alerts") or []
        alert_height = int(26 * scale)
        alert_gap = int(4 * scale)
        alert_width = min(width - 2 * padding, int(360 * scale))
        alerts_top = height - padding - len(alerts) * (alert_height + alert_gap)
        for index, alert in enumerate(alerts):
            top = alerts_top + index * (alert_height + alert_gap)
            color = PALETTE[LEVEL_COLORS.get(alert["level"], "slate")]
            self._blend_rect(canvas, (padding, top), (padding + alert_width, top + alert_height), PALETTE["asphalt"], 0.78)
            cv2.rectangle(canvas, (padding, top), (padding + int(4 * scale), top + alert_height), rgb_to_bgr(color), -1)

        cv2.rectangle(canvas, (0, 0), (width, bar_height), rgb_to_bgr(state_color), -1)

        image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        title_font = self.font(15 * scale, bold=True)
        body_font = self.font(13 * scale)
        small_font = self.font(12 * scale)

        for label_position, label_text, label_color in [item for item in detection_labels if item] + ([rejected_label] if rejected_label else []):
            box = draw.textbbox(label_position, label_text, font=small_font, anchor="lb")
            draw.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill=label_color)
            draw.text(label_position, label_text, font=small_font, fill=PALETTE["paper"], anchor="lb")

        state_label = TELEMETRY_STATES.get(state, state)
        draw.text((padding, bar_height / 2), f"DriveGuard · {state_label}", font=title_font, fill=PALETTE["paper"], anchor="lm")
        right_text = f"FPS {format_number(fps, 1)} · {format_number(latency_ms, 0)} ms"
        draw.text((width - padding, bar_height / 2), right_text, font=body_font, fill=PALETTE["paper"], anchor="rm")

        for index, (label, value) in enumerate(panel_lines):
            y = panel_top + padding + index * line_height + line_height / 2
            draw.text((padding * 2, y), label, font=small_font, fill=PALETTE["line"], anchor="lm")
            draw.text((padding + panel_width - padding, y), value, font=body_font, fill=PALETTE["paper"], anchor="rm")

        for index, alert in enumerate(alerts):
            top = alerts_top + index * (alert_height + alert_gap)
            level = alert["level"]
            text = f"M{level} · {EVENT_LEVELS.get(level, '')} — {EVENT_TYPES.get(alert['event_type'], alert['event_type'])}"
            draw.text((padding + int(12 * scale), top + alert_height / 2), text, font=body_font, fill=PALETTE["paper"], anchor="lm")

        if calibrating:
            message = "Đang hiệu chỉnh tư thế đầu — hãy nhìn thẳng về phía trước"
            box = draw.textbbox((0, 0), message, font=body_font)
            text_width = box[2] - box[0]
            center_x = width - padding - text_width / 2
            y = height - padding - int(12 * scale)
            draw.rectangle((center_x - text_width / 2 - padding, y - int(13 * scale), center_x + text_width / 2 + padding, y + int(13 * scale)), fill=PALETTE["ink"])
            draw.text((center_x, y), message, font=body_font, fill=PALETTE["paper"], anchor="mm")

        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _draw_detection(canvas, detection, scale):
        x1, y1, x2, y2 = (int(round(value)) for value in detection["box"])
        oversize = bool(detection.get("oversize"))
        color = PALETTE["offline"] if oversize else (PALETTE["signal"] if detection.get("signal") else PALETTE["slate"])
        thickness = max(1, int(round(2 * scale)))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), rgb_to_bgr(color), thickness)
        signal = detection.get("signal")
        name = SIGNALS.get(signal, detection["class_name"]) if signal else detection["class_name"]
        label_y = y1 - 3 if y1 > int(18 * scale) else y1 + int(18 * scale)
        if oversize:
            return (x1 + 2, label_y), f"Bỏ qua {name.lower()}: quá lớn so với mặt", color
        return (x1 + 2, label_y), f"{name} {format_number(detection['confidence'], 2)}", color

    @staticmethod
    def _draw_rejected_face(canvas, observation, reason, scale, turned_face=False):
        center_x, center_y, size = face_box(observation.points, 1.0)
        half = size / 2.0
        x1, y1 = int(center_x - half), int(center_y - half)
        x2, y2 = int(center_x + half), int(center_y + half)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), rgb_to_bgr(PALETTE["offline"]), 1)
        text = "Mặt quay ngang: chỉ dùng tư thế đầu" if turned_face else f"Bỏ qua: {FACE_REJECTION_REASONS.get(reason, reason or 'không hợp lệ')}"
        height, width = canvas.shape[:2]
        label_x = min(max(2, x1), max(2, width - int(200 * scale)))
        label_y = min(max(int(52 * scale), y1 - 3), height - 4)
        return (label_x, label_y), text, PALETTE["offline"]

    def _panel_lines(self, telemetry, yawn_count, smoothed, neutral, eye_ignored=None):
        yaw = telemetry.get("yaw")
        pitch = telemetry.get("pitch")
        lines = [
            ("Khuôn mặt", "Có" if telemetry.get("face_detected") else "Không"),
            ("EAR", format_number(telemetry.get("ear"), 3)),
            ("MAR", format_number(telemetry.get("mar"), 3)),
            ("Yaw", format_number(yaw, 1, "°")),
            ("Pitch", format_number(pitch, 1, "°")),
        ]
        if neutral is not None and yaw is not None and pitch is not None:
            lines.append(("Lệch yaw / pitch", f"{format_number(yaw - neutral[0], 1, '°')} / {format_number(pitch - neutral[1], 1, '°')}"))
        perclos = telemetry.get("perclos")
        lines.append(("PERCLOS", format_number(perclos * 100 if perclos is not None else None, 1, "%")))
        if eye_ignored:
            lines.append(("Bỏ qua mắt nhắm", EYE_IGNORE_LABELS.get(eye_ignored, eye_ignored)))
        if yawn_count is not None:
            lines.append(("Số lần ngáp", str(yawn_count)))
        for signal, value in sorted((smoothed or {}).items()):
            lines.append((SIGNALS.get(signal) or AUXILIARY_SIGNALS.get(signal, signal), format_number(value, 2)))
        return lines

    @staticmethod
    def _blend_rect(canvas, top_left, bottom_right, color_rgb, alpha):
        x1, y1 = max(0, top_left[0]), max(0, top_left[1])
        x2, y2 = min(canvas.shape[1], bottom_right[0]), min(canvas.shape[0], bottom_right[1])
        if x2 <= x1 or y2 <= y1:
            return
        region = canvas[y1:y2, x1:x2].astype(np.float32)
        overlay = np.array(rgb_to_bgr(color_rgb), dtype=np.float32)
        canvas[y1:y2, x1:x2] = (region * (1.0 - alpha) + overlay * alpha).astype(np.uint8)

    @staticmethod
    def _draw_face(canvas, observation, color_rgb, scale):
        points = observation.points
        thickness = max(1, int(round(2 * scale)))
        center_x, center_y, size = face_box(points, 1.1)
        half = size / 2.0
        cv2.rectangle(canvas, (int(center_x - half), int(center_y - half)), (int(center_x + half), int(center_y + half)), rgb_to_bgr(color_rgb), thickness)
        detail_color = rgb_to_bgr(PALETTE["line"])
        for box in (eye_box(points, LEFT_EYE), eye_box(points, RIGHT_EYE), mouth_box(points)):
            box_x, box_y, box_size = box
            box_half = box_size / 2.0
            cv2.rectangle(canvas, (int(box_x - box_half), int(box_y - box_half)), (int(box_x + box_half), int(box_y + box_half)), detail_color, 1)
