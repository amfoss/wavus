import sys
import threading
import os
import numpy as np
import sounddevice as sd

from PySide6.QtCore import Qt, QTimer, Signal, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QPolygonF, QAction
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QHBoxLayout, QVBoxLayout, QFileDialog, QSizePolicy,
    QMessageBox, QMenuBar, QScrollArea, QDialog, QFormLayout, QComboBox, QDialogButtonBox
)
from audio_engine import Recorder, RecorderError, get_input_devices


SAMPLE_RATE = 44100
BLOCK_SIZE = 1024
PIXELS_PER_SECOND = 100


class WaveformRecorder(Recorder):
    def __init__(self, channels=1, device=None, sample_rate=SAMPLE_RATE):
        super().__init__(
            channels=channels,
            device=device,
            sample_rate=sample_rate,
        )
        self.waveform_peaks = []
        self.waveform_lock = threading.Lock()

    def start(self):
        with self.waveform_lock:
            self.waveform_peaks.clear()
        super().start()

    def _audio_callback(self, indata, frames, time_info, status):
        peak = float(np.max(np.abs(indata))) if len(indata) else 0.0
        peak_db = 20 * np.log10(max(peak, 1e-8))
        
        with self.waveform_lock:
            self.waveform_peaks.append(peak_db)
        super()._audio_callback(indata, frames, time_info, status)

    def get_waveform_peaks(self):
        with self.waveform_lock:
            return list(self.waveform_peaks)


class WaveformWidget(QWidget):
    seekRequested = Signal(int)

    def __init__(self, track_height=72, parent=None):
        super().__init__(parent)
        self._raw_peaks = np.array([], dtype=np.float32)
        self._display_peaks = np.array([], dtype=np.float32)
        self.duration_ms = 0
        self.position_ms = 0
        self.seek_enabled = False
        self._is_scrubbing = False

        self.setMinimumWidth(400)
        self.setFixedHeight(track_height)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed
        )

    def set_waveform(self, peaks, duration_ms):
        self._raw_peaks = np.asarray(peaks, dtype=np.float32)
        self.duration_ms = max(0, int(duration_ms))
        self.position_ms = min(self.position_ms, self.duration_ms)
        content_width = max(400,int(self.duration_ms/1000 * PIXELS_PER_SECOND))
        self.setMinimumWidth(content_width)
        self.resize(content_width, self.height())
        self._recalculate_display_peaks()
        self.update()

    def set_position(self, position_ms):
        if self._is_scrubbing:
            return
        clamped = max(0, min(int(position_ms), self.duration_ms))
        if clamped != self.position_ms:
            self.position_ms = clamped
            self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._recalculate_display_peaks()

    def _recalculate_display_peaks(self):
        self._display_peaks = self._raw_peaks.copy()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        width = self.width()    
        height = self.height()
        center = height / 2.0

        painter.fillRect(self.rect(), QColor("#448f64"))
        painter.setPen(QPen(QColor("#3b7855"), 1))
        for x in range(0, width, 80):
            painter.drawLine(x, 0, x, height)

        painter.drawLine(0, height - 1, width, height - 1)

        painter.setPen(QPen(QColor("#7e8a83"), 1))
        painter.drawLine(0, int(center), width, int(center))

        count = self._display_peaks.size
        if count > 0:
            bar_width = PIXELS_PER_SECOND * (BLOCK_SIZE / SAMPLE_RATE)
            
            pen_width = max(1.0, bar_width * 0.7)
            played_color = QColor("#dbf0ef")
            unplayed_color = QColor("#797979")

            for i, peak in enumerate(self._display_peaks):
                normalized = (max(-60.0, min(0.0, float(peak))) + 60.0) / 60.0
                amplitude = normalized * height * 0.45
                x = (i + 0.5) * bar_width
                time_ms = ((i + 0.5) / count) * self.duration_ms

                color = played_color if time_ms <= self.position_ms else unplayed_color
                painter.setPen(QPen(
                    color,
                    pen_width,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap
                ))
                painter.drawLine(
                    QPointF(x, center - amplitude),
                    QPointF(x, center + amplitude)
                )

        if self.duration_ms > 0:
            cursor_x = self.position_ms / 1000 * PIXELS_PER_SECOND
            painter.setPen(QPen(QColor("#a73930"), 1.5))
            painter.drawLine(QPointF(cursor_x, 0), QPointF(cursor_x, height))

            painter.setBrush(QColor("#a73930"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(QPolygonF([
                QPointF(cursor_x - 5, 0),
                QPointF(cursor_x + 5, 0),
                QPointF(cursor_x, 7)
            ]))

    def seek(self, x):
        width = self.width()
        if not self.seek_enabled or self.duration_ms <= 0 or width <= 0:
            return

        clamped_x = max(0.0, min(float(x), float(width)))
        position = int((clamped_x / width) * self.duration_ms)

        self.position_ms = position
        self.update()
        self.seekRequested.emit(position)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.seek_enabled:
            self._is_scrubbing = True
            self.seek(event.position().x())

    def mouseMoveEvent(self, event):
        if self._is_scrubbing and (event.buttons() & Qt.MouseButton.LeftButton):
            self.seek(event.position().x())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._is_scrubbing:
            self._is_scrubbing = False
            self.seek(event.position().x())


class AudioRecorderApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Audio Recorder")
        self.resize(850, 430)
        self.setMinimumSize(650, 350)
        self.recorder = WaveformRecorder(channels=2)
        self.playback_active = False
        self.playback_position_ms = 0
        self.duration_ms = 0

        self.menu_bar_ui()
        self.create_ui()
        self.connect_signals()

        self.tracks = []
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self.update_display)

        self.update_ui_states()

    def menu_bar_ui(self):
        self.menu_bar = QMenuBar(self)
        file_menu = self.menu_bar.addMenu("File")

        self.save_action = QAction("Save...", self)
        self.save_action.setShortcut("Ctrl+S")
        self.save_action.setEnabled(True)

        self.discard_action = QAction("Discard", self)
        self.discard_action.setShortcut("Ctrl+D")
        self.discard_action.setEnabled(True)

        self.exit_action = QAction("Exit", self)
        self.exit_action.setShortcut("Ctrl+Q")

        file_menu.addAction(self.save_action)
        file_menu.addAction(self.discard_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)

    def create_ui(self):

        layout = QVBoxLayout(self)
        layout.setMenuBar(self.menu_bar)
        layout.setContentsMargins(6, 0, 6, 5)
        layout.setSpacing(14)

        header = QHBoxLayout()
        self.status = QLabel("Ready")
        self.status.setStyleSheet("color: #53B7A5;")
        header.addWidget(self.status)
        header.addStretch()
        self.save_button = QPushButton("Export")
        header.addWidget(self.save_button)
        layout.addLayout(header)

        time_row = QHBoxLayout()
        self.position_label = QLabel("00:00:000")
        self.duration_label = QLabel("00:00:000")

        time_row.addWidget(self.position_label)
        time_row.addStretch()
        time_row.addWidget(self.duration_label)
        layout.addLayout(time_row)

        self.waveform = WaveformWidget()
        self.waveform.setStyleSheet("""
            background-color: #3f3f3f;
            border: 1px solid #344054;
            border-radius: 8px;
        """)
        self.waveform_scroll = QScrollArea()
        self.waveform_scroll.setWidgetResizable(True)
        self.waveform_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.waveform_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.waveform_scroll.setWidget(self.waveform)

        self.tracks_layout = QVBoxLayout()
        layout.addLayout(self.tracks_layout, 1)

        layout.addStretch()
        record_playback_row = QHBoxLayout()
        self.add_track_button = QPushButton("New Track")
        self.playback_button = QPushButton("▶")
        self.record_button = QPushButton("●")
        self.playback_button.setObjectName("playback_css")
        self.record_button.setObjectName("record_css")
        self.record_button.setStyleSheet("color:#BE1A1A")
        record_playback_row.addWidget(self.add_track_button)
        record_playback_row.addStretch()
        
        record_playback_row.addWidget(self.playback_button)
        record_playback_row.addWidget(self.record_button)
        record_playback_row.addStretch()
        

        layout.addLayout(record_playback_row)

        self.setStyleSheet("""
            QWidget {
                background-color: #28282e;
                color: #f2f2f2;
                font-size: 13px;
            }
            QPushButton {
                background-color: #28282e;
                color: #f2f2f2;
                border:none;
                border-radius:6px;
                padding:.5px .5px;
            }
            QPushButton:hover {
                color: #5f5f5f;
            }
            QPushButton:Disabled {
                color: #5a5b5c;
            }
        """)

    def connect_signals(self):
        self.record_button.clicked.connect(self.handle_record_click)
        self.playback_button.clicked.connect(self.toggle_playback)
        self.save_button.clicked.connect(self.save_recording)
        self.add_track_button.clicked.connect(self.add_track)
        self.waveform.seekRequested.connect(self.seek_waveform)
        self.save_action.triggered.connect(self.save_recording)
        self.discard_action.triggered.connect(self.discard_recording)
        self.exit_action.triggered.connect(self.close)

    @staticmethod
    def format_time(ms):
        minutes, remainder = divmod(int(ms), 60000)
        seconds, milliseconds = divmod(remainder, 1000)
        return f"{minutes:02}:{seconds:02}:{milliseconds:03}"

    def get_duration(self):
        if self.tracks:
            durations = []
            for track in self.tracks:
                try:
                    frames, rate = track["recorder"].get_timeline_info()
                    durations.append(int(frames / rate * 1000))
                except Exception:
                    durations.append(0)
            return max(durations, default=0)
        if self.recorder.temp_path is None:
            return 0
        try:
            frames, rate = self.recorder.get_timeline_info()
            return int(frames / rate * 1000)
        except Exception:
            return 0

    def update_time_labels(self, position, duration):
        self.position_label.setText(self.format_time(position))
        self.duration_label.setText(self.format_time(duration))

    def handle_record_click(self):
        recorders = [track["recorder"] for track in self.tracks] or [self.recorder]
        if any(recorder.recording for recorder in recorders):
            self.toggle_pause()
            return

        started = []
        try:
            for recorder in recorders:
                recorder.start()
                started.append(recorder)
        except Exception as exc:
            for recorder in started:
                if recorder.recording:
                    recorder.discard()
            QMessageBox.critical(self, "Recording Failed", str(exc))
            return

        self.playback_active = False
        self.playback_position_ms = 0
        self.duration_ms = 0

        for track in self.tracks:
            track["waveform"].set_waveform([], 0)
            track["waveform"].set_position(0)
            track["waveform"].seek_enabled = False
        if not self.tracks:
            self.waveform.set_waveform([], 0)
            self.waveform.set_position(0)
            self.waveform.seek_enabled = False

        self.status.setText("Recording")
        self.status.setStyleSheet("color:#ff0000;")
        self.record_button.setText("⏸")
        self.timer.start()
        self.update_ui_states()

    def toggle_pause(self):
        recorders = [track["recorder"] for track in self.tracks] or [self.recorder]
        if not any(recorder.recording for recorder in recorders):
            return

        if all(recorder.paused for recorder in recorders if recorder.recording):
            try:
                for recorder in recorders:
                    if recorder.recording and recorder.paused:
                        recorder.resume()
            except Exception as exc:
                QMessageBox.critical(self, "Resume Failed", str(exc))
                return

            self.status.setText("Recording")
            self.status.setStyleSheet("color:#ff0000;")
            self.record_button.setText("⏸")
            for track in self.tracks:
                track["waveform"].seek_enabled = False
            if not self.tracks:
                self.waveform.seek_enabled = False
            self.timer.start()
        else:
            try:
                for recorder in recorders:
                    if recorder.recording and not recorder.paused:
                        recorder.pause()
            except Exception as exc:
                QMessageBox.critical(self, "Pause Failed", str(exc))
                return

            self.timer.stop()
            self.duration_ms = self.get_duration()
            self.load_waveform()

            self.status.setText("Paused")
            self.status.setStyleSheet("color:#FFFFFF;")
            self.record_button.setText("●")
            for track in self.tracks:
                track["waveform"].seek_enabled = True
            if not self.tracks:
                self.waveform.seek_enabled = True

        self.update_ui_states()

    def load_waveform(self):
        if self.tracks:
            for track in self.tracks:
                recorder = track["recorder"]
                peaks = recorder.get_waveform_peaks()
                duration_ms = int(
                    len(peaks) * BLOCK_SIZE / track["settings"]["sample_rate"] * 1000
                )
                track["waveform"].set_waveform(peaks, duration_ms)
        else:
            peaks = self.recorder.get_waveform_peaks()
            self.waveform.set_waveform(peaks, self.duration_ms)

    def update_display(self):
        recorders = [track["recorder"] for track in self.tracks] or [self.recorder]

        if any(recorder.recording and not recorder.paused for recorder in recorders):
            for track in self.tracks:
                recorder = track["recorder"]
                peaks = recorder.get_waveform_peaks()
                sample_rate = track["settings"]["sample_rate"]
                duration_ms = int(len(peaks) * BLOCK_SIZE / sample_rate * 1000)

                track["waveform"].set_waveform(peaks, duration_ms)
                track["waveform"].set_position(duration_ms)

            if not self.tracks:
                peaks = self.recorder.get_waveform_peaks()
                self.duration_ms = int(len(peaks) * BLOCK_SIZE / SAMPLE_RATE * 1000)
                self.waveform.set_waveform(peaks, self.duration_ms)
                self.waveform.set_position(self.duration_ms)

            if self.tracks:
                longest_duration = max(
                    (track["waveform"].duration_ms for track in self.tracks),
                    default=0,
                )
                self.duration_ms = longest_duration
            self.update_time_labels(self.duration_ms, self.duration_ms)

        elif self.playback_active:
            if self.recorder.playback_file is None:
                self.playback_active = False
                self.playback_position_ms = self.duration_ms
                self.waveform.set_position(self.duration_ms)
               
                self.status.setText("Playback finished")
                self.playback_button.setText("▶")
                self.update_ui_states()
                return

            try:
                frame = self.recorder.get_playback_frame()
                rate = self.recorder.playback_file.samplerate
                self.playback_position_ms = int(frame / rate * 1000)
                self.waveform.set_position(self.playback_position_ms)
                self.scroll_to_playhead()
                self.update_time_labels(
                    self.playback_position_ms, self.duration_ms
                )
            except Exception:
                pass

    def scroll_to_playhead(self):
        playhead_x = int(
            self.waveform.position_ms / 1000 * PIXELS_PER_SECOND
        )

        scrollbar = self.waveform_scroll.horizontalScrollBar()
        viewport_width = self.waveform_scroll.viewport().width()
        margin = 30  # pixels to keep visible after the playhead

        if playhead_x > scrollbar.value() + viewport_width - margin:
            scrollbar.setValue(playhead_x - viewport_width + margin)
        elif playhead_x < scrollbar.value():
            scrollbar.setValue(max(0, playhead_x - margin))
    
    def toggle_playback(self):
        if self.playback_active:
            self.stop_playback()
        else:
            self.play_recording()

    def play_recording(self):
        if self.recorder.temp_path is None:
            return
        if self.recorder.recording and not self.recorder.paused:
            return

        self.duration_ms = self.get_duration()
        if self.duration_ms <= 0:
            return

        # Reset position to start if playback previously reached the end
        if self.playback_position_ms >= self.duration_ms:
            self.playback_position_ms = 0

        try:
            frame = int(self.playback_position_ms / 1000 * SAMPLE_RATE)
            self.recorder.play_from(frame)
        except Exception as exc:
            QMessageBox.critical(self, "Playback Failed", str(exc))
            return

        self.playback_active = True
        self.status.setText("Playing")
        self.playback_button.setText("⏸")
        self.waveform.seek_enabled = True
        self.timer.start()
        self.update_ui_states()

    def stop_playback(self):
        try:
            if self.recorder.playback_file is not None:
                frame = self.recorder.get_playback_frame()
                rate = self.recorder.playback_file.samplerate
                self.playback_position_ms = int(frame / rate * 1000)

            self.recorder.stop_playback()
        except Exception:
            pass

        self.playback_active = False
        self.timer.stop()
        self.playback_button.setText("▶")
        self.status.setText("Paused" if self.recorder.paused else "Playback stopped")
        self.waveform.set_position(self.playback_position_ms)
        self.update_ui_states()

    def seek_waveform(self, position_ms):
        if self.recorder.recording and not self.recorder.paused:
            return

        self.playback_position_ms = position_ms

        if self.recorder.playback_file is not None:
            try:
                rate = self.recorder.playback_file.samplerate
                frame = int(position_ms / 1000 * rate)
                self.recorder.seek_playback(frame)
            except Exception:
                pass
        self.update_time_labels(position_ms, self.duration_ms)

    def save_recording(self):
        if self.recorder.temp_path is None:
            return
        if self.recorder.recording and not self.recorder.paused:
            return

        path, selected_filter = QFileDialog.getSaveFileName(
            self, "Save Recording", "recording.wav", "WAV Audio (*.wav);;Flac Audio (*.flac)"
        )
        if not path:
            return

        if path.lower().endswith(".flac") or "FLAC" in selected_filter:
            audio_format = "flac"
            if not path.lower().endswith(".flac"):
                path += ".flac"
        else:
            audio_format = "wav"
            if not path.lower().endswith(".wav"):
                path += ".wav"

        try:
            saved_paths = []
            if self.tracks:
                base, extension = os.path.splitext(path)
                for index, track in enumerate(self.tracks, start=1):
                    track_path = f"{base}_Track{index}{extension}"
                    track["recorder"].save(track_path, format=audio_format)
                    saved_paths.append(track_path)
            else:
                self.recorder.save(path, format=audio_format)
                saved_paths.append(path)
            self.status.setText("Saved Successfully")
            QMessageBox.information(
                self, "Saved", "Saved recording(s) to:\n" + "\n".join(saved_paths)
            )
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", str(exc))

    def discard_recording(self):
        recorders = [track["recorder"] for track in self.tracks] or [self.recorder]
        if not any(recorder.temp_path is not None for recorder in recorders):
            return

        answer = QMessageBox.question(
            self,
            "Discard Recording",
            "Are you sure you want to discard this recording?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            for recorder in recorders:
                recorder.discard()
        except Exception as exc:
            QMessageBox.critical(self, "Discard Failed", str(exc))
            return

        self.timer.stop()
        self.playback_active = False
        self.playback_position_ms = 0
        self.duration_ms = 0

        for track in self.tracks:
            track["waveform"].set_waveform([], 0)
            track["waveform"].set_position(0)
            track["waveform"].seek_enabled = False
        if not self.tracks:
            self.waveform.set_waveform([], 0)
            self.waveform.set_position(0)
            self.waveform.seek_enabled = False

        self.update_time_labels(0, 0)
        self.status.setText("Ready")
        self.status.setStyleSheet("color: #53B7A5;")

        self.record_button.setText("●")
        self.playback_button.setText("▶")

        self.update_ui_states()

    def add_track(self):
        dialog = AddTrackDialog(self)
        if dialog.exec():
            track_settings = dialog.settings()

            waveform = WaveformWidget()
            waveform.setStyleSheet("""
                background-color: #3f3f3f;
                border: 1px solid #344054;
                border-radius: 8px;
            """)

            waveform_scroll = QScrollArea()
            waveform_scroll.setWidgetResizable(True)
            waveform_scroll.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAsNeeded
            )
            waveform_scroll.setVerticalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            )
            waveform_scroll.setWidget(waveform)

            self.tracks_layout.addWidget(waveform_scroll)
            waveform.seekRequested.connect(self.seek_waveform)
            self.tracks.append({
                "settings": track_settings,
                "waveform": waveform,
                "scroll": waveform_scroll,
                "recorder": WaveformRecorder(channels=track_settings["channels"],device=track_settings["device_index"],sample_rate=track_settings["sample_rate"],),
            })


    def update_ui_states(self):
        recorders = [track["recorder"] for track in self.tracks] or [self.recorder]
        recording = any(recorder.recording for recorder in recorders)
        paused = all(recorder.paused for recorder in recorders if recorder.recording)
        has_audio = any(recorder.temp_path is not None for recorder in recorders)
        can_export_or_play = has_audio and (not recording or paused)
        
        self.record_button.setEnabled(True)
        self.playback_button.setEnabled(can_export_or_play)
        self.save_button.setEnabled(can_export_or_play)
        self.save_action.setEnabled(can_export_or_play)
        self.discard_action.setEnabled(has_audio)

    def closeEvent(self, event):
        self.timer.stop()
        recorders = [track["recorder"] for track in self.tracks] or [self.recorder]
        for recorder in recorders:
            try:
                recorder.discard()
            except Exception:
                pass
        event.accept()

class AddTrackDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Track")

        form = QFormLayout(self)

        self.device_combo = QComboBox()
        self.device_combo.currentIndexChanged.connect(self.update_device_options)
        
        self.channel_combo = QComboBox()
        self.channel_combo.currentIndexChanged.connect(self.update_sample_rates)
        self.sample_rate_combo = QComboBox()

        form.addRow("Input device:", self.device_combo)
        form.addRow("Channels:", self.channel_combo)
        form.addRow("Sample rate:", self.sample_rate_combo)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )

        for index, device in get_input_devices():
            self.device_combo.addItem(device["name"],index)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.update_device_options()

    def settings(self):
        return {
            "device_index": self.device_combo.currentData(),
            "channels": self.channel_combo.currentData(),
            "sample_rate": self.sample_rate_combo.currentData(),
        }
    
    def update_device_options(self):
        self.channel_combo.clear()
        self.sample_rate_combo.clear()

        device_index = self.device_combo.currentData()
        if device_index is None:
            return

        device = sd.query_devices(device_index)
        max_channels = int(device["max_input_channels"])

        for channels in range(1, max_channels + 1):
            self.channel_combo.addItem(str(channels), channels)

        # Start with a few common rates. Keep only rates this device accepts
        # for the currently selected channel count.
        
        self.update_sample_rates()
    def update_sample_rates(self):
        self.sample_rate_combo.clear()

        device_index = self.device_combo.currentData()
        channels = self.channel_combo.currentData()
        if device_index is None or channels is None:
            return

        for rate in (44100, 48000, 88200, 96000, 192000):
            try:
                sd.check_input_settings(
                    device=device_index,
                    channels=channels,
                    samplerate=rate,
                )
            except sd.PortAudioError:
                continue
            self.sample_rate_combo.addItem(str(rate), rate)
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AudioRecorderApp()
    window.show()
    sys.exit(app.exec())
