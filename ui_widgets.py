from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QBrush,
    QColor,
    QCursor,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from config import ASR_MODE_SENSEVOICE, ASR_MODE_WHISPER_CPU, ASR_MODE_WHISPER_GPU_LAZY


def populate_asr_mode_menu(menu: QMenu, current_mode: str, on_select) -> None:  # noqa: ANN001
    """Populate the 3-mode offline recognition submenu on a QMenu."""
    mode_menu = menu.addMenu("识别模型")
    mode_group = QActionGroup(mode_menu)
    mode_group.setExclusive(True)

    options = (
        ("高精度 GPU 极速 (闲置自动清显存)", ASR_MODE_WHISPER_GPU_LAZY),
        ("高精度纯 CPU (全程 0 显存)", ASR_MODE_WHISPER_CPU),
        ("极速轻量模型 (SenseVoice · 0 显存)", ASR_MODE_SENSEVOICE),
    )
    for label, mode_val in options:
        act = QAction(label, mode_menu)
        act.setCheckable(True)
        act.setChecked(current_mode == mode_val)
        act.triggered.connect(lambda _checked=False, m=mode_val: on_select(m))
        mode_group.addAction(act)
        mode_menu.addAction(act)


def paint_mic_glyph(painter: QPainter, center: QPointF, scale: float, color: QColor) -> None:
    """Draw a crisp vector microphone icon centered at `center`."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    pen = QPen(color, max(1.6, 2.1 * scale))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)

    # Mic capsule body
    cap_w = 7.4 * scale
    cap_h = 12.0 * scale
    cap_rect = QRectF(
        center.x() - cap_w / 2.0,
        center.y() - 9.8 * scale,
        cap_w,
        cap_h,
    )
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(cap_rect, cap_w / 2.0, cap_w / 2.0)

    # Outer cradle arc
    arc_w = 14.0 * scale
    arc_h = 13.0 * scale
    arc_rect = QRectF(
        center.x() - arc_w / 2.0,
        center.y() - 7.8 * scale,
        arc_w,
        arc_h,
    )
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawArc(arc_rect, 200 * 16, 140 * 16)

    # Stem & base
    stem_top = center.y() + 5.3 * scale
    stem_bottom = center.y() + 9.2 * scale
    painter.drawLine(QPointF(center.x(), stem_top), QPointF(center.x(), stem_bottom))
    painter.drawLine(
        QPointF(center.x() - 4.3 * scale, stem_bottom),
        QPointF(center.x() + 4.3 * scale, stem_bottom),
    )
    painter.restore()


def create_app_icon(size: int = 64) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    rect = QRectF(3, 3, size - 6, size - 6)
    grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
    grad.setColorAt(0.0, QColor("#3B82F6"))
    grad.setColorAt(1.0, QColor("#1D4ED8"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(grad)
    painter.drawEllipse(rect)

    paint_mic_glyph(painter, rect.center(), scale=size / 42.0, color=QColor("#FFFFFF"))
    painter.end()
    return QIcon(pixmap)


def create_mic_button_icon(color: str = "#CBD5E1", size: int = 20) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    paint_mic_glyph(painter, QPointF(size / 2.0, size / 2.0), scale=size / 27.0, color=QColor(color))
    painter.end()
    return QIcon(pixmap)


def create_stop_button_icon(color: str = "#FFFFFF", size: int = 16) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    inset = size * 0.22
    painter.drawRoundedRect(QRectF(inset, inset, size - inset * 2, size - inset * 2), 2.5, 2.5)
    painter.end()
    return QIcon(pixmap)


def clamp_window_to_desktop(pos: QPoint, size: QSize) -> QPoint:
    """Keep a floating window inside the closest monitor's available geometry."""
    center = QPoint(pos.x() + size.width() // 2, pos.y() + size.height() // 2)
    screen = QApplication.screenAt(center) or QApplication.primaryScreen()
    if screen is None:
        return pos
    avail = screen.availableGeometry()
    x = max(avail.left(), min(pos.x(), avail.right() - size.width() + 1))
    y = max(avail.top(), min(pos.y(), avail.bottom() - size.height() + 1))
    return QPoint(x, y)


class ElidedLabel(QLabel):
    """Single-line label that elides overflow with '…' instead of widening its parent window."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None, shrink_only: bool = False) -> None:
        super().__init__(parent)
        self._full_text = text or ""
        h_policy = QSizePolicy.Policy.Maximum if shrink_only else QSizePolicy.Policy.Ignored
        self.setSizePolicy(h_policy, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self._sync_tooltip()

    def text(self) -> str:
        return self._full_text

    def setText(self, text: str) -> None:  # noqa: N802
        self._full_text = text or ""
        self._sync_tooltip()
        self.updateGeometry()
        self.update()

    def _single_line_text(self) -> str:
        return " ".join(self._full_text.splitlines()).strip()

    def _sync_tooltip(self) -> None:
        display = self._single_line_text()
        if not display:
            self.setToolTip("")
            return
        avail = self.contentsRect().width()
        if (avail > 0 and self.fontMetrics().horizontalAdvance(display) > avail) or "\n" in self._full_text:
            self.setToolTip(self._full_text)
        else:
            self.setToolTip("")

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(0, max(16, self.fontMetrics().height() + 2))

    def sizeHint(self) -> QSize:  # noqa: N802
        fm = self.fontMetrics()
        display = self._single_line_text()
        return QSize(fm.horizontalAdvance(display) + 2, max(18, fm.height() + 2))

    def resizeEvent(self, event) -> None:  # noqa: ANN001, N802
        super().resizeEvent(event)
        self._sync_tooltip()

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        painter = QPainter(self)
        rect = self.contentsRect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        elided = self.fontMetrics().elidedText(
            self._single_line_text(),
            Qt.TextElideMode.ElideRight,
            rect.width(),
        )
        self.style().drawItemText(
            painter,
            rect,
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextSingleLine),
            self.palette(),
            self.isEnabled(),
            elided,
            self.foregroundRole(),
        )


class VoiceLevelBar(QWidget):
    """Compact live 7-bar audio level indicator shown while listening."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(46, 18)
        self._level = 0.0
        self._phase = 0.0
        self._active = False

    def set_state(self, active: bool, level: float) -> None:
        self._active = active
        self._level = max(0.0, min(1.0, level))
        if active:
            self._phase += 0.35
        self.update()

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        if not self._active:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)

        bar_count = 7
        bar_w = 3.2
        gap = 3.2
        total_w = bar_count * bar_w + (bar_count - 1) * gap
        start_x = (self.width() - total_w) / 2.0
        mid_y = self.height() / 2.0

        weights = [0.45, 0.72, 0.92, 1.0, 0.92, 0.72, 0.45]
        for i in range(bar_count):
            wave = 0.5 + 0.5 * math.sin(self._phase + i * 0.85)
            energy = max(0.18, min(1.0, self._level * 1.15 * weights[i] + 0.16 * wave))
            h = max(3.5, energy * (self.height() - 2.0))
            x = start_x + i * (bar_w + gap)
            rect = QRectF(x, mid_y - h / 2.0, bar_w, h)
            painter.setBrush(QColor("#F87171"))
            painter.drawRoundedRect(rect, bar_w / 2.0, bar_w / 2.0)


class FloatingOrbWidget(QWidget):
    """Collapsed floating circular microphone icon — draggable anywhere, click to expand."""

    clicked = Signal()
    position_changed = Signal(int, int)
    reset_position_requested = Signal()
    file_recording_enabled_toggled = Signal(bool)
    open_recordings_folder_requested = Signal()
    asr_mode_selected = Signal(str)
    edit_hotwords_requested = Signal()
    quit_requested = Signal()

    ORB_DIAMETER = 54
    CANVAS_SIZE = 74

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(self.CANVAS_SIZE, self.CANVAS_SIZE)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setToolTip("点击展开语音转文字 · 按住拖动位置")

        self._hovered = False
        self._pressed = False
        self._recording = False
        self._file_recording_enabled = True
        self._asr_mode = ASR_MODE_WHISPER_GPU_LAZY
        self._dragging = False
        self._allow_close = False
        self._press_global = QPoint()
        self._drag_offset = QPoint()
        self._pulse = 0.0

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(45)
        self._pulse_timer.timeout.connect(self._tick_pulse)

    def set_recording(self, recording: bool) -> None:
        self._recording = recording
        if recording:
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self._pulse = 0.0
        self.update()

    def _tick_pulse(self) -> None:
        self._pulse = (self._pulse + 0.06) % 1.0
        self.update()

    def enterEvent(self, event) -> None:  # noqa: ANN001, N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: ANN001, N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self._dragging = False
            self._press_global = event.globalPosition().toPoint()
            self._drag_offset = self._press_global - self.frameGeometry().topLeft()
            self.update()
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001, N802
        if self._pressed and (event.buttons() & Qt.MouseButton.LeftButton):
            cur = event.globalPosition().toPoint()
            if not self._dragging and (cur - self._press_global).manhattanLength() >= 6:
                self._dragging = True
                self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            if self._dragging:
                target = clamp_window_to_desktop(cur - self._drag_offset, self.size())
                self.move(target)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.LeftButton and self._pressed:
            was_dragging = self._dragging
            self._pressed = False
            self._dragging = False
            self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            self.update()
            if was_dragging:
                self.position_changed.emit(self.x(), self.y())
            else:
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def set_file_recording_enabled(self, enabled: bool) -> None:
        self._file_recording_enabled = enabled

    def set_asr_mode(self, mode: str) -> None:
        self._asr_mode = mode

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            """
            QMenu {
                background-color: #1A2232;
                color: #F1F5F9;
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 10px;
                padding: 5px;
                font-family: "Microsoft YaHei UI";
                font-size: 13px;
            }
            QMenu::item {
                padding: 6px 16px;
                border-radius: 6px;
            }
            QMenu::item:selected {
                background-color: #2563EB;
                color: #FFFFFF;
            }
            """
        )
        act_open = QAction("展开语音窗", menu)
        act_open.triggered.connect(self.clicked.emit)
        menu.addAction(act_open)

        populate_asr_mode_menu(menu, self._asr_mode, self.asr_mode_selected.emit)

        act_hotwords = QAction("编辑常用热词 (hotwords.txt)", menu)
        act_hotwords.triggered.connect(self.edit_hotwords_requested.emit)
        menu.addAction(act_hotwords)

        menu.addSeparator()

        act_rec_toggle = QAction("启用录音功能", menu)
        act_rec_toggle.setCheckable(True)
        act_rec_toggle.setChecked(self._file_recording_enabled)
        act_rec_toggle.triggered.connect(
            lambda _checked=False, a=act_rec_toggle: self.file_recording_enabled_toggled.emit(a.isChecked())
        )
        menu.addAction(act_rec_toggle)

        act_open_dir = QAction("打开录音文件夹", menu)
        act_open_dir.triggered.connect(self.open_recordings_folder_requested.emit)
        menu.addAction(act_open_dir)

        act_reset = QAction("重置到右下角", menu)
        act_reset.triggered.connect(self.reset_position_requested.emit)
        menu.addAction(act_reset)

        menu.addSeparator()

        act_quit = QAction("退出程序", menu)
        act_quit.triggered.connect(self.quit_requested.emit)
        menu.addAction(act_quit)

        menu.exec(global_pos)

    def allow_close(self) -> None:
        self._allow_close = True

    def closeEvent(self, event) -> None:  # noqa: ANN001, N802
        if not self._allow_close:
            event.ignore()
            self.show()
            return
        super().closeEvent(event)

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        cx = self.width() / 2.0
        cy = self.height() / 2.0
        r = self.ORB_DIAMETER / 2.0

        # Soft painted elevation shadow
        shadow_grad = QRadialGradient(QPointF(cx, cy + 3.0), r + 9.0)
        shadow_grad.setColorAt(0.0, QColor(0, 0, 0, 125))
        shadow_grad.setColorAt(0.68, QColor(0, 0, 0, 55))
        shadow_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(shadow_grad)
        painter.drawEllipse(QPointF(cx, cy + 3.0), r + 9.0, r + 9.0)

        # Recording pulse ring
        if self._recording:
            pulse_r = r + 2.0 + self._pulse * 8.0
            alpha = int(170 * (1.0 - self._pulse))
            painter.setPen(QPen(QColor(248, 113, 113, alpha), 2.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), pulse_r, pulse_r)

        # Main circular orb
        orb_rect = QRectF(cx - r, cy - r, self.ORB_DIAMETER, self.ORB_DIAMETER)
        grad = QLinearGradient(orb_rect.topLeft(), orb_rect.bottomRight())
        if self._recording:
            grad.setColorAt(0.0, QColor("#F87171"))
            grad.setColorAt(1.0, QColor("#DC2626"))
        elif self._pressed:
            grad.setColorAt(0.0, QColor("#2563EB"))
            grad.setColorAt(1.0, QColor("#1E40AF"))
        elif self._hovered:
            grad.setColorAt(0.0, QColor("#60A5FA"))
            grad.setColorAt(1.0, QColor("#2563EB"))
        else:
            grad.setColorAt(0.0, QColor("#3B82F6"))
            grad.setColorAt(1.0, QColor("#1D4ED8"))

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawEllipse(orb_rect)

        # Crisp translucent inner rim
        rim_alpha = 115 if self._hovered else 72
        painter.setPen(QPen(QColor(255, 255, 255, rim_alpha), 1.3))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(orb_rect.adjusted(0.8, 0.8, -0.8, -0.8))

        # Vector microphone icon
        paint_mic_glyph(painter, QPointF(cx, cy), scale=1.18, color=QColor("#FFFFFF"))


class RecordPillButton(QPushButton):
    """28x28 record icon button that expands leftward to ~2x width with an independent timer while recording."""

    open_folder_requested = Signal()
    disable_feature_requested = Signal()

    IDLE_WIDTH = 28
    ACTIVE_WIDTH = 64
    ACTIVE_WIDTH_LONG = 76
    BTN_HEIGHT = 28

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._recording = False
        self._hovered = False
        self._pressed = False
        self._elapsed_sec = 0.0
        self._blink_phase = 0.0

        self.setFixedSize(self.IDLE_WIDTH, self.BTN_HEIGHT)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setToolTip("开始录音（右键可打开录音文件夹或关闭此功能）")

        self._width_anim = QVariantAnimation(self)
        self._width_anim.setDuration(180)
        self._width_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._width_anim.valueChanged.connect(self._on_anim_width)

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(60)
        self._pulse_timer.timeout.connect(self._tick_blink)

    def _on_anim_width(self, value) -> None:  # noqa: ANN001
        self.setFixedWidth(int(round(float(value))))
        self.update()

    def _tick_blink(self) -> None:
        self._blink_phase = (self._blink_phase + 0.14) % (2.0 * math.pi)
        self.update()

    def _animate_to_width(self, target_w: int) -> None:
        if self.width() == target_w and self._width_anim.state() != QVariantAnimation.State.Running:
            return
        self._width_anim.stop()
        self._width_anim.setStartValue(float(self.width()))
        self._width_anim.setEndValue(float(target_w))
        self._width_anim.start()

    def set_recording_state(self, recording: bool, elapsed_sec: float = 0.0) -> None:
        prev = self._recording
        self._recording = recording
        self._elapsed_sec = max(0.0, elapsed_sec)

        if recording:
            target_w = self.ACTIVE_WIDTH_LONG if int(self._elapsed_sec) >= 3600 else self.ACTIVE_WIDTH
            if not prev or (
                self._width_anim.state() != QVariantAnimation.State.Running and self.width() != target_w
            ):
                self._animate_to_width(target_w)
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
            self.setToolTip("正在录音 · 点击停止并保存")
        else:
            self._pulse_timer.stop()
            self._blink_phase = 0.0
            if prev or self.width() != self.IDLE_WIDTH:
                self._animate_to_width(self.IDLE_WIDTH)
            self.setToolTip("开始录音（右键可打开录音文件夹或关闭此功能）")
        self.update()

    def enterEvent(self, event) -> None:  # noqa: ANN001, N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: ANN001, N802
        self._hovered = False
        self._pressed = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            """
            QMenu {
                background-color: #1A2232;
                color: #F1F5F9;
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 10px;
                padding: 5px;
                font-family: "Microsoft YaHei UI";
                font-size: 12.5px;
            }
            QMenu::item {
                padding: 6px 14px;
                border-radius: 6px;
            }
            QMenu::item:selected {
                background-color: #2563EB;
                color: #FFFFFF;
            }
            """
        )
        act_open = QAction("打开录音文件夹", menu)
        act_open.triggered.connect(self.open_folder_requested.emit)
        menu.addAction(act_open)

        act_hide = QAction("关闭录音功能", menu)
        act_hide.triggered.connect(self.disable_feature_requested.emit)
        menu.addAction(act_hide)

        menu.exec(global_pos)

    def _format_timer(self) -> str:
        total = int(self._elapsed_sec)
        hours = total // 3600
        mins = (total % 3600) // 60
        secs = total % 60
        if hours > 0:
            return f"{hours}:{mins:02d}:{secs:02d}"
        return f"{mins:02d}:{secs:02d}"

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0.6, 0.6, self.width() - 1.2, self.height() - 1.2)
        if self._recording:
            if self._pressed:
                bg = QColor(185, 28, 28, 125)
            elif self._hovered:
                bg = QColor(220, 38, 38, 105)
            else:
                bg = QColor(220, 38, 38, 72)
            border = QColor(248, 113, 113, 175)
        else:
            if self._pressed:
                bg = QColor(255, 255, 255, 52)
            elif self._hovered:
                bg = QColor(255, 255, 255, 36)
            else:
                bg = QColor(255, 255, 255, 16)
            border = QColor(255, 255, 255, 22)

        painter.setBrush(bg)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(rect, 8.0, 8.0)

        cy = self.height() / 2.0
        if not self._recording or self.width() < 42:
            # Compact 28x28 record icon: subtle outer ring + crisp red center dot
            cx = self.width() / 2.0
            ring_color = QColor("#F8FAFC") if self._hovered else QColor("#CBD5E1")
            painter.setPen(QPen(ring_color, 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), 6.2, 6.2)

            dot_color = QColor("#F87171") if self._hovered else QColor("#EF4444")
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(dot_color)
            painter.drawEllipse(QPointF(cx, cy), 3.1, 3.1)
        else:
            # Expanded pill: breathing red dot on left + independent timer
            pulse_alpha = int(165 + 90 * (0.5 + 0.5 * math.sin(self._blink_phase)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(248, 113, 113, pulse_alpha))
            painter.drawEllipse(QPointF(11.5, cy), 3.5, 3.5)

            font = QFont("Segoe UI", 9)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("#FEE2E2"))
            text_rect = QRectF(17.5, 0.0, self.width() - 21.5, self.height())
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self._format_timer())


class ExpandedPanelWidget(QWidget):
    """Expanded rounded-rectangle card occupying ~1/16 of the screen."""

    collapse_requested = Signal()
    toggle_recording_requested = Signal()
    toggle_file_recording_requested = Signal()
    open_recordings_folder_requested = Signal()
    file_recording_enabled_toggled = Signal(bool)
    copy_requested = Signal()
    clear_requested = Signal()
    mic_selected = Signal(object)  # device_name: Optional[str]
    asr_mode_selected = Signal(str)
    edit_hotwords_requested = Signal()
    panel_moved = Signal(int, int)
    user_edited = Signal(str)

    SHADOW_MARGIN = 12
    CORNER_RADIUS = 18

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._dragging = False
        self._allow_close = False
        self._drag_offset = QPoint()
        self._recording = False
        self._file_recording = False
        self._file_recording_enabled = True
        self._asr_mode = ASR_MODE_WHISPER_GPU_LAZY
        self._model_ready = False
        self._busy = False
        self._updating_programmatically = False
        self._devices: list[tuple[str, Optional[int]]] = [("系统默认麦克风", None)]
        self._selected_device_name: Optional[str] = None
        self._mic_icon_white = create_mic_button_icon("#FFFFFF", 18)
        self._mic_icon_muted = create_mic_button_icon("#CBD5E1", 18)
        self._stop_icon_white = create_stop_button_icon("#FFFFFF", 15)

        self._copy_feedback_timer = QTimer(self)
        self._copy_feedback_timer.setSingleShot(True)
        self._copy_feedback_timer.setInterval(1800)
        self._copy_feedback_timer.timeout.connect(self._reset_copy_button)

        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.setInterval(2600)
        self._notice_timer.timeout.connect(self._restore_idle_status)

        self._build_ui()
        self._apply_styles()

        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setFixedSize(self.compute_target_size(screen.geometry()))

    def compute_target_size(self, screen_geo: QRect) -> QSize:
        """Compute rounded-rectangle dimensions equal to ~1/16 screen area (1/4 W x 1/4 H)."""
        card_w = max(390, min(560, int(round(screen_geo.width() / 4.0))))
        card_h = max(236, min(340, int(round(screen_geo.height() / 4.0))))
        return QSize(card_w + self.SHADOW_MARGIN * 2, card_h + self.SHADOW_MARGIN * 2)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        m = self.SHADOW_MARGIN
        outer.setContentsMargins(m + 14, m + 11, m + 14, m + 13)
        outer.setSpacing(10)

        # Header row (draggable)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        self._status_dot = QLabel()
        self._status_dot.setFixedSize(9, 9)
        self._status_dot.setObjectName("statusDot")

        self._status_label = ElidedLabel("正在加载中文语音模型…", shrink_only=True)
        self._status_label.setObjectName("statusLabel")

        self._level_bar = VoiceLevelBar()

        self._record_btn = RecordPillButton()
        self._record_btn.clicked.connect(self.toggle_file_recording_requested.emit)
        self._record_btn.open_folder_requested.connect(self.open_recordings_folder_requested.emit)
        self._record_btn.disable_feature_requested.connect(
            lambda: self.file_recording_enabled_toggled.emit(False)
        )

        self._mic_btn = QPushButton()
        self._mic_btn.setObjectName("iconBtn")
        self._mic_btn.setIcon(self._mic_icon_muted)
        self._mic_btn.setIconSize(QSize(15, 15))
        self._mic_btn.setFixedSize(28, 28)
        self._mic_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._mic_btn.setToolTip("选择麦克风")
        self._mic_btn.clicked.connect(self._open_mic_menu)

        self._collapse_btn = QPushButton("—")
        self._collapse_btn.setObjectName("iconBtn")
        self._collapse_btn.setFixedSize(28, 28)
        self._collapse_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._collapse_btn.setToolTip("收起为圆形麦克风图标 (Esc)")
        self._collapse_btn.clicked.connect(self.collapse_requested.emit)

        header.addWidget(self._status_dot)
        header.addWidget(self._status_label)
        header.addWidget(self._level_bar)
        header.addStretch(1)
        header.addWidget(self._record_btn)
        header.addWidget(self._mic_btn)
        header.addWidget(self._collapse_btn)
        outer.addLayout(header)

        # Editable transcript area
        self._text_edit = QPlainTextEdit()
        self._text_edit.setObjectName("transcriptEdit")
        self._text_edit.setPlaceholderText("点击下方「开始说话」，说中文会自动转成文字…")
        self._text_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._text_edit.textChanged.connect(self._on_text_changed)
        outer.addWidget(self._text_edit, 1)

        # Bottom action buttons: [复制 (~50%)] [开始/停止说话] [清空]
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(8)

        self._copy_btn = QPushButton("复制")
        self._copy_btn.setObjectName("copyBtn")
        self._copy_btn.setFixedHeight(38)
        self._copy_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._copy_btn.clicked.connect(self.copy_requested.emit)

        self._speak_btn = QPushButton(" 开始说话")
        self._speak_btn.setObjectName("speakBtn")
        self._speak_btn.setIcon(self._mic_icon_white)
        self._speak_btn.setIconSize(QSize(16, 16))
        self._speak_btn.setFixedHeight(38)
        self._speak_btn.setMinimumWidth(116)
        self._speak_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._speak_btn.clicked.connect(self.toggle_recording_requested.emit)

        self._clear_btn = QPushButton("清空")
        self._clear_btn.setObjectName("clearBtn")
        self._clear_btn.setFixedHeight(38)
        self._clear_btn.setFixedWidth(56)
        self._clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._clear_btn.clicked.connect(self.clear_requested.emit)

        actions.addWidget(self._copy_btn, 5)
        actions.addWidget(self._speak_btn, 4)
        actions.addWidget(self._clear_btn, 0)
        outer.addLayout(actions)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
            }
            #statusLabel {
                color: #CBD5E1;
                font-size: 12.5px;
                font-weight: 500;
            }
            #iconBtn {
                background-color: rgba(255, 255, 255, 0.06);
                color: #CBD5E1;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 8px;
                font-size: 13px;
                font-weight: 600;
            }
            #iconBtn:hover {
                background-color: rgba(255, 255, 255, 0.14);
                color: #FFFFFF;
            }
            #iconBtn:pressed {
                background-color: rgba(255, 255, 255, 0.2);
            }
            #transcriptEdit {
                background-color: rgba(9, 13, 21, 215);
                color: #F8FAFC;
                border: 1px solid rgba(255, 255, 255, 0.09);
                border-radius: 12px;
                padding: 9px 11px;
                font-size: 14.5px;
                selection-background-color: #2563EB;
                selection-color: #FFFFFF;
            }
            #transcriptEdit:focus {
                border: 1px solid rgba(96, 165, 250, 0.55);
            }
            QScrollBar:vertical {
                background: transparent;
                width: 6px;
                margin: 4px 1px 4px 1px;
            }
            QScrollBar::handle:vertical {
                background: rgba(148, 163, 184, 0.35);
                border-radius: 3px;
                min-height: 24px;
            }
            QScrollBar::handle:vertical:hover {
                background: rgba(148, 163, 184, 0.6);
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            #speakBtn {
                background-color: #2563EB;
                color: #FFFFFF;
                border: none;
                border-radius: 10px;
                font-size: 14px;
                font-weight: 600;
                padding: 0 14px;
            }
            #speakBtn:hover {
                background-color: #3B82F6;
            }
            #speakBtn:pressed {
                background-color: #1D4ED8;
            }
            #speakBtn:disabled {
                background-color: #334155;
                color: #94A3B8;
            }
            #speakBtn[recording="true"] {
                background-color: #DC2626;
            }
            #speakBtn[recording="true"]:hover {
                background-color: #EF4444;
            }
            #speakBtn[recording="true"]:pressed {
                background-color: #B91C1C;
            }
            #copyBtn {
                background-color: #243044;
                color: #F8FAFC;
                border: 1px solid rgba(255, 255, 255, 0.11);
                border-radius: 10px;
                font-size: 13.5px;
                font-weight: 600;
                padding: 0 14px;
            }
            #copyBtn:hover {
                background-color: #30405A;
            }
            #copyBtn:pressed {
                background-color: #1E293B;
            }
            #copyBtn[copied="true"] {
                background-color: #059669;
                border-color: #10B981;
                color: #FFFFFF;
            }
            #clearBtn {
                background-color: rgba(255, 255, 255, 0.05);
                color: #94A3B8;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 10px;
                font-size: 13px;
                padding: 0 10px;
            }
            #clearBtn:hover {
                background-color: rgba(255, 255, 255, 0.12);
                color: #E2E8F0;
            }
            """
        )
        self._set_dot_color("#F59E0B")

    def _set_dot_color(self, hex_color: str) -> None:
        self._status_dot.setStyleSheet(
            f"background-color: {hex_color}; border-radius: 4px;"
        )

    def set_devices(
        self,
        devices: list[tuple[str, Optional[int]]],
        selected_name: Optional[str],
    ) -> None:
        self._devices = devices
        self._selected_device_name = selected_name
        label = selected_name if selected_name else "系统默认麦克风"
        self._mic_btn.setToolTip(f"切换麦克风（当前：{label}）")

    def _open_mic_menu(self) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            """
            QMenu {
                background-color: #1A2232;
                color: #F1F5F9;
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 10px;
                padding: 5px;
                font-family: "Microsoft YaHei UI";
                font-size: 12.5px;
            }
            QMenu::item {
                padding: 6px 14px;
                border-radius: 6px;
            }
            QMenu::item:selected {
                background-color: #2563EB;
                color: #FFFFFF;
            }
            """
        )
        for name, dev_idx in self._devices:
            act = QAction(name, menu)
            act.setCheckable(True)
            is_selected = (
                (self._selected_device_name is None and dev_idx is None)
                or (self._selected_device_name == name)
            )
            act.setChecked(is_selected)
            chosen_name = None if dev_idx is None else name
            act.triggered.connect(lambda _checked=False, n=chosen_name: self.mic_selected.emit(n))
            menu.addAction(act)

        pos = self._mic_btn.mapToGlobal(QPoint(0, self._mic_btn.height() + 4))
        menu.exec(pos)

    def set_asr_mode(self, mode: str) -> None:
        self._asr_mode = mode

    def set_model_ready(self, ready: bool, error: Optional[str] = None) -> None:
        self._model_ready = ready
        if error:
            self._set_dot_color("#EF4444")
            self._status_label.setText(error)
            self._speak_btn.setEnabled(False)
            return
        if ready:
            self._set_dot_color("#10B981")
            self._status_label.setText("就绪 · 点击开始说话")
            self._speak_btn.setEnabled(True)
        else:
            self._set_dot_color("#F59E0B")
            if self._asr_mode == ASR_MODE_WHISPER_GPU_LAZY:
                self._status_label.setText("正在准备语音引擎…")
            elif self._asr_mode == ASR_MODE_WHISPER_CPU:
                self._status_label.setText("正在加载高精度离线模型…")
            else:
                self._status_label.setText("正在加载轻量语音模型…")
            self._speak_btn.setEnabled(False)

    def set_recording_state(self, recording: bool, elapsed_sec: float = 0.0, level: float = 0.0) -> None:
        self._recording = recording
        self._speak_btn.setProperty("recording", "true" if recording else "false")
        self._speak_btn.style().unpolish(self._speak_btn)
        self._speak_btn.style().polish(self._speak_btn)
        self._level_bar.set_state(recording, level)

        if recording:
            mins = int(elapsed_sec) // 60
            secs = int(elapsed_sec) % 60
            self._set_dot_color("#EF4444")
            self._status_label.setText(f"正在聆听 {mins:02d}:{secs:02d}")
            self._speak_btn.setIcon(self._stop_icon_white)
            self._speak_btn.setIconSize(QSize(14, 14))
            self._speak_btn.setText(" 停止说话")
            self._speak_btn.setEnabled(True)
        elif not self._busy and self._model_ready:
            self._set_dot_color("#10B981")
            self._status_label.setText("就绪 · 点击开始说话")
            self._speak_btn.setIcon(self._mic_icon_white)
            self._speak_btn.setIconSize(QSize(16, 16))
            self._speak_btn.setText(" 开始说话")
            self._speak_btn.setEnabled(True)

    def set_transcribing(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._set_dot_color("#F59E0B")
            if self._asr_mode == ASR_MODE_WHISPER_GPU_LAZY:
                self._status_label.setText("GPU 高精度识别中…")
            elif self._asr_mode == ASR_MODE_WHISPER_CPU:
                self._status_label.setText("高精度离线识别中（约需几秒）…")
            else:
                self._status_label.setText("正在整理文字…")
            self._speak_btn.setIcon(QIcon())
            self._speak_btn.setText("识别中…")
            self._speak_btn.setEnabled(False)
            self._level_bar.set_state(False, 0.0)
        elif self._model_ready and not self._recording:
            self._set_dot_color("#10B981")
            self._status_label.setText("转写完成 · 可直接复制")
            self._speak_btn.setIcon(self._mic_icon_white)
            self._speak_btn.setIconSize(QSize(16, 16))
            self._speak_btn.setText(" 开始说话")
            self._speak_btn.setEnabled(True)

    def set_file_recording_enabled(self, enabled: bool) -> None:
        self._file_recording_enabled = enabled
        self._record_btn.setVisible(enabled)

    def set_file_recording_state(self, recording: bool, elapsed_sec: float = 0.0) -> None:
        self._file_recording = recording
        self._record_btn.set_recording_state(recording, elapsed_sec)

    def show_temp_notice(self, message: str) -> None:
        if self._recording or self._busy:
            return
        self._set_dot_color("#10B981")
        self._status_label.setText(message)
        self._notice_timer.start()

    def _restore_idle_status(self) -> None:
        if not self._recording and not self._busy and self._model_ready:
            self._set_dot_color("#10B981")
            self._status_label.setText("就绪 · 点击开始说话")

    def show_error(self, message: str) -> None:
        self._notice_timer.stop()
        self._set_dot_color("#EF4444")
        self._status_label.setText(message)

    def _on_text_changed(self) -> None:
        if not self._updating_programmatically:
            self.user_edited.emit(self._text_edit.toPlainText())

    def has_active_selection(self) -> bool:
        return self._text_edit.textCursor().hasSelection()

    def set_transcript(self, text: str) -> None:
        if text == self._text_edit.toPlainText():
            return
        self._updating_programmatically = True
        try:
            self._text_edit.setPlainText(text)
            cursor = self._text_edit.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            self._text_edit.setTextCursor(cursor)
            self._text_edit.ensureCursorVisible()
        finally:
            self._updating_programmatically = False

    def get_transcript(self) -> str:
        return self._text_edit.toPlainText()

    def flash_copied(self) -> None:
        self._copy_btn.setText("✓ 已复制")
        self._copy_btn.setProperty("copied", "true")
        self._copy_btn.style().unpolish(self._copy_btn)
        self._copy_btn.style().polish(self._copy_btn)
        self._copy_feedback_timer.start()

    def _reset_copy_button(self) -> None:
        self._copy_btn.setText("复制")
        self._copy_btn.setProperty("copied", "false")
        self._copy_btn.style().unpolish(self._copy_btn)
        self._copy_btn.style().polish(self._copy_btn)

    def allow_close(self) -> None:
        self._allow_close = True

    def closeEvent(self, event) -> None:  # noqa: ANN001, N802
        if not self._allow_close:
            event.ignore()
            self.collapse_requested.emit()
            return
        super().closeEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.key() == Qt.Key.Key_Escape:
            self.collapse_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def _show_panel_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            """
            QMenu {
                background-color: #1A2232;
                color: #F1F5F9;
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 10px;
                padding: 5px;
                font-family: "Microsoft YaHei UI";
                font-size: 12.5px;
            }
            QMenu::item {
                padding: 6px 14px;
                border-radius: 6px;
            }
            QMenu::item:selected {
                background-color: #2563EB;
                color: #FFFFFF;
            }
            """
        )
        populate_asr_mode_menu(menu, self._asr_mode, self.asr_mode_selected.emit)

        act_hotwords = QAction("编辑常用热词 (hotwords.txt)", menu)
        act_hotwords.triggered.connect(self.edit_hotwords_requested.emit)
        menu.addAction(act_hotwords)

        menu.addSeparator()

        act_toggle = QAction("启用录音功能", menu)
        act_toggle.setCheckable(True)
        act_toggle.setChecked(self._file_recording_enabled)
        act_toggle.triggered.connect(
            lambda _checked=False, a=act_toggle: self.file_recording_enabled_toggled.emit(a.isChecked())
        )
        menu.addAction(act_toggle)

        act_dir = QAction("打开录音文件夹", menu)
        act_dir.triggered.connect(self.open_recordings_folder_requested.emit)
        menu.addAction(act_dir)

        menu.exec(global_pos)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.RightButton:
            self._show_panel_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001, N802
        if self._dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            target = clamp_window_to_desktop(
                event.globalPosition().toPoint() - self._drag_offset,
                self.size(),
            )
            self.move(target)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.panel_moved.emit(self.x(), self.y())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        m = self.SHADOW_MARGIN
        card_rect = QRectF(
            m,
            m,
            self.width() - m * 2,
            self.height() - m * 2,
        )

        # Layered soft outer drop shadow (never clips on translucent Windows frames)
        for i, alpha in enumerate((10, 18, 28, 42)):
            spread = (4 - i) * 1.8
            shadow_rect = card_rect.adjusted(-spread, -spread + 1.2, spread, spread + 2.2)
            path = QPainterPath()
            path.addRoundedRect(shadow_rect, self.CORNER_RADIUS + spread * 0.45, self.CORNER_RADIUS + spread * 0.45)
            painter.fillPath(path, QColor(0, 0, 0, alpha))

        # Main rounded card surface
        card_path = QPainterPath()
        card_path.addRoundedRect(card_rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
        bg_grad = QLinearGradient(card_rect.topLeft(), card_rect.bottomRight())
        bg_grad.setColorAt(0.0, QColor(24, 31, 45, 248))
        bg_grad.setColorAt(1.0, QColor(17, 22, 33, 250))
        painter.fillPath(card_path, QBrush(bg_grad))

        # Subtle crisp edge highlight
        border_pen = QPen(QColor(255, 255, 255, 30), 1.1)
        painter.setPen(border_pen)
        painter.drawPath(card_path)
