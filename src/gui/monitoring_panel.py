"""
Live monitoring panel for real-time detection and tracking.

VIDEO LAG FIX:
  Inference runs in a background QThread (FrameWorker).
  The QTimer only reads + enqueues frames; it never blocks on YOLO.
  A maxsize=2 queue ensures the worker always has the latest frame
  (old frames are dropped), keeping the display responsive.

  Thread model:
    QTimer (UI thread)   → reads frame → FrameWorker.enqueue(frame)
    FrameWorker (bg)     → YOLO + DeepSORT → emits frame_ready signal
    on_frame_ready (UI)  → updates labels + display only
"""

import cv2
import queue
import numpy as np
import time
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QSlider, QFileDialog, QGroupBox
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap

from ..utils import get_logger
from ..preprocessing import VideoProcessor, ImageProcessor
from ..pipeline import WildlifeDetectionPipeline
from .modern_theme import ModernTheme
from ..detection.advanced_counter import AnimalCounter

logger = get_logger(__name__)


class FrameWorker(QThread):
    """
    Runs YOLO + DeepSORT inference in a background thread.
    Emits frame_ready(processed_frame, detections, active_track_count).
    """
    frame_ready = pyqtSignal(np.ndarray, list, int)

    def __init__(self, pipeline):
        super().__init__()
        self.pipeline  = pipeline
        self._queue    = queue.Queue(maxsize=2)
        self._running  = True

    def enqueue(self, frame: np.ndarray) -> None:
        """Add frame; drop oldest if queue is full so display stays current."""
        if self._queue.full():
            try: self._queue.get_nowait()
            except queue.Empty: pass
        try: self._queue.put_nowait(frame.copy())
        except queue.Full: pass

    def run(self) -> None:
        while self._running:
            try:
                frame = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                results    = self.pipeline.process_image(frame, save_to_db=False)
                processed  = results["image_processed"]
                detections = results["detections"]
                active_trk = (len(self.pipeline.tracker.get_active_tracks())
                              if self.pipeline.tracker else 0)
                self.frame_ready.emit(processed, detections, active_trk)
            except Exception as e:
                logger.error(f"[FrameWorker] {e}")

    def stop(self) -> None:
        self._running = False
        self.wait(2000)


class MonitoringPanel(QWidget):
    """Live monitoring panel with threaded real-time detection."""

    detection_signal = pyqtSignal(int)

    def __init__(self):
        super().__init__()

        self.is_playing     = False
        self.is_image       = False
        self.detection_count = 0
        self.frame_times: list = []
        self.latest_detections = []

        self.cap            = None
        self.video_path     = None
        self.fps            = 0
        self.total_frames   = 0
        self.video_duration = 0
        self.current_frame  = None

        # ── Pipeline ───────────────────────────────────────────────
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"
        self.pipeline = None
        self.worker   = None

        try:
            self.pipeline = WildlifeDetectionPipeline(
                use_detection=True, use_classification=False,
                use_tracking=True, use_database=False, device=device,
            )
        except Exception as e:
            logger.error(f"Pipeline ({device}) failed: {e}. Retrying CPU.")
            try:
                self.pipeline = WildlifeDetectionPipeline(
                    use_detection=True, use_classification=False,
                    use_tracking=True, use_database=False, device="cpu",
                )
            except Exception as e2:
                logger.error(f"CPU pipeline failed: {e2}")

        if self.pipeline:
            self.worker = FrameWorker(self.pipeline)
            self.worker.frame_ready.connect(self.on_frame_ready)
            self.worker.start()
            logger.info("FrameWorker started")

        self.animal_counter = AnimalCounter()

        self.init_ui()

        # Timer: reads frames only — no inference on UI thread
        self.timer = QTimer()
        self.timer.timeout.connect(self._read_and_enqueue_frame)

    # ── UI ─────────────────────────────────────────────────────────

    def init_ui(self):
        layout = QVBoxLayout()

        # Control row
        ctrl = QHBoxLayout()

        src_grp = QGroupBox("Source"); src_lay = QHBoxLayout()
        self.source_combo = QComboBox()
        self.source_combo.addItems(["Video File","Image"])
        self.source_combo.setStyleSheet(ModernTheme.get_combobox_stylesheet())
        src_lay.addWidget(QLabel("Source:")); src_lay.addWidget(self.source_combo)
        self.browse_btn = QPushButton("Browse…")
        self.browse_btn.clicked.connect(self.open_file_dialog)
        self.browse_btn.setStyleSheet(ModernTheme.get_button_stylesheet())
        src_lay.addWidget(self.browse_btn)
        src_grp.setLayout(src_lay); ctrl.addWidget(src_grp)

        pb_grp = QGroupBox("Controls"); pb_lay = QHBoxLayout()
        btn = ModernTheme.get_button_stylesheet()
        self.play_btn     = QPushButton("▶ Play");    self.play_btn.clicked.connect(self.toggle_play);   self.play_btn.setStyleSheet(btn)
        self.pause_btn    = QPushButton("Pause");     self.pause_btn.clicked.connect(self.pause);         self.pause_btn.setEnabled(False); self.pause_btn.setStyleSheet(btn)
        self.stop_btn     = QPushButton("Stop");      self.stop_btn.clicked.connect(self.stop);           self.stop_btn.setEnabled(False);  self.stop_btn.setStyleSheet(btn)
        self.snapshot_btn = QPushButton("Snapshot");  self.snapshot_btn.clicked.connect(self.take_snapshot); self.snapshot_btn.setStyleSheet(btn)
        for b in (self.play_btn, self.pause_btn, self.stop_btn, self.snapshot_btn):
            pb_lay.addWidget(b)
        pb_grp.setLayout(pb_lay); ctrl.addWidget(pb_grp)

        det_grp = QGroupBox("Detection"); det_lay = QHBoxLayout()
        det_lay.addWidget(QLabel("Confidence:"))
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setMinimum(10); self.conf_slider.setMaximum(95); self.conf_slider.setValue(25)
        self.conf_slider.valueChanged.connect(self.update_confidence)
        self.conf_slider.setStyleSheet(ModernTheme.get_slider_stylesheet())
        det_lay.addWidget(self.conf_slider)
        self.conf_label = QLabel("0.25"); det_lay.addWidget(self.conf_label)
        det_grp.setLayout(det_lay); ctrl.addWidget(det_grp)
        layout.addLayout(ctrl)

        # Seek row
        seek = QHBoxLayout()
        self.skip_back_btn = QPushButton("-10s"); self.skip_back_btn.clicked.connect(lambda: self.skip_video(-10)); self.skip_back_btn.setEnabled(False); self.skip_back_btn.setStyleSheet(ModernTheme.get_button_stylesheet())
        seek.addWidget(self.skip_back_btn)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setMinimum(0); self.seek_slider.setMaximum(1000); self.seek_slider.setValue(0)
        self.seek_slider.sliderMoved.connect(self.on_seek_slider_moved)
        self.seek_slider.sliderReleased.connect(self.on_seek_slider_released)
        self.seek_slider.setEnabled(False)
        self.seek_slider.setStyleSheet("""
            QSlider::groove:horizontal{border:1px solid #3daee9;height:8px;background:#2a2a2a;margin:2px 0;border-radius:4px;}
            QSlider::handle:horizontal{background:#3daee9;border:1px solid #3daee9;width:16px;margin:-4px 0;border-radius:8px;}
            QSlider::handle:horizontal:hover{background:#5bc0de;}
        """)
        seek.addWidget(self.seek_slider, 1)
        self.time_label = QLabel("00:00 / 00:00"); seek.addWidget(self.time_label)
        self.skip_fwd_btn = QPushButton("+10s"); self.skip_fwd_btn.clicked.connect(lambda: self.skip_video(10)); self.skip_fwd_btn.setEnabled(False); self.skip_fwd_btn.setStyleSheet(ModernTheme.get_button_stylesheet())
        seek.addWidget(self.skip_fwd_btn)
        layout.addLayout(seek)

        # Video display
        self.video_label = QLabel()
        self.video_label.setMinimumSize(800,600)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("QLabel{background-color:#1e1e1e;border:2px solid #444;border-radius:4px;}")
        self.video_label.setText("No video loaded\n\nSelect a source and click Play")
        layout.addWidget(self.video_label)

        # Stats row
        stats = QHBoxLayout()
        self.fps_label             = QLabel("FPS: 0.0")
        self.detection_count_label = QLabel("Detections: 0")
        self.track_count_label     = QLabel("Active Tracks: 0")
        self.worker_status_label   = QLabel("Worker: idle")
        for lbl in (self.fps_label,self.detection_count_label,
                    self.track_count_label,self.worker_status_label):
            stats.addWidget(lbl)
        stats.addStretch()
        layout.addLayout(stats)
        self.setLayout(layout)

    # ── File loading ───────────────────────────────────────────────

    def open_file_dialog(self):
        src = self.source_combo.currentText()
        if src == "Video File":
            p,_ = QFileDialog.getOpenFileName(self,"Select Video","","Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*.*)")
            if p: self.load_video(p)
        else:
            p,_ = QFileDialog.getOpenFileName(self,"Select Image","","Image Files (*.jpg *.jpeg *.png *.bmp);;All Files (*.*)")
            if p: self.load_image(p)

    def load_video(self, path: str):
        try:
            if self.cap: self.cap.release(); self.cap = None
            self.video_path = path
            self.cap = cv2.VideoCapture(path)
            if not self.cap.isOpened(): raise ValueError("Cannot open video")
            self.fps            = self.cap.get(cv2.CAP_PROP_FPS) or 30
            self.total_frames   = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.video_duration = self.total_frames / self.fps
            self.seek_slider.setEnabled(True); self.seek_slider.setMaximum(self.total_frames)
            self.skip_back_btn.setEnabled(True); self.skip_fwd_btn.setEnabled(True)
            self.update_time_label(0, self.video_duration)
            self.is_image = False; self.current_frame = None
            if self.pipeline and self.pipeline.tracker:
                self.pipeline.tracker.reset()
            self.animal_counter.reset()
            self.latest_detections = []
            self.detection_count = 0
            self.video_label.setText(f"Loaded: {path}\n\nPress ▶ Play")
            logger.info(f"Video loaded: {path} fps={self.fps} frames={self.total_frames}")
        except Exception as e:
            logger.error(f"load_video: {e}"); self.video_label.setText(f"Error: {e}")

    def load_image(self, path: str):
        try:
            if self.cap: self.cap.release(); self.cap = None
            img = cv2.imread(path)
            if img is None: self.video_label.setText("Error: cannot read image"); return
            self.is_image = True; self.current_frame = img.copy()
            if self.pipeline:
                # To prevent UI freeze, we just naturally display the raw frame immediately
                self.display_frame(img)
                # Then enqueue it so the GPU worker thread handles it safely:
                if self.worker:
                    self.worker.enqueue(img)
            self.video_label.setText(f"Loaded Image: {path}\n\nProcessing...")
            self.seek_slider.setEnabled(False); self.skip_back_btn.setEnabled(False)
            self.skip_fwd_btn.setEnabled(False); self.time_label.setText("00:00 / 00:00")
        except Exception as e:
            logger.error(f"load_image: {e}"); self.video_label.setText(f"Error: {e}")

    # ── Seek ───────────────────────────────────────────────────────

    def on_seek_slider_moved(self, pos):
        if self.cap and not self.is_image:
            self.update_time_label(pos/self.fps, self.video_duration)

    def on_seek_slider_released(self):
        if self.cap and not self.is_image:
            self.seek_video(self.seek_slider.value())

    def seek_video(self, pos):
        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            self.update_time_label(pos/self.fps, self.video_duration)

    def skip_video(self, seconds):
        if self.cap and not self.is_image:
            cur = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            new = max(0, min(cur + int(seconds*self.fps), self.total_frames-1))
            self.seek_video(new); self.seek_slider.setValue(new)

    def update_time_label(self, cur, total):
        def fmt(s): return f"{int(s//60):02d}:{int(s%60):02d}"
        self.time_label.setText(f"{fmt(cur)} / {fmt(total)}")

    # ── Playback ───────────────────────────────────────────────────

    def toggle_play(self):
        self.pause() if self.is_playing else self.play()

    def play(self):
        if self.source_combo.currentText()=="Video File" and self.cap:
            self.is_playing = True
            self.play_btn.setText("⏸ Pause"); self.pause_btn.setEnabled(True); self.stop_btn.setEnabled(True)
            interval = max(int(1000/self.fps), 30) if self.fps>0 else 33
            self.timer.start(interval)
        else:
            self.video_label.setText("Please load a video file first")

    def pause(self):
        self.is_playing = False
        self.play_btn.setText("▶ Play"); self.pause_btn.setEnabled(False)
        self.timer.stop()

    def stop(self):
        self.is_playing = False
        self.play_btn.setText("▶ Play"); self.pause_btn.setEnabled(False); self.stop_btn.setEnabled(False)
        self.timer.stop()
        if self.pipeline and self.pipeline.tracker: self.pipeline.tracker.reset()
        self.video_label.setText("Stopped")
        if hasattr(self, 'animal_counter'): self.animal_counter.print_summary()

    # ── Frame reading (UI thread — fast, no inference) ─────────────

    def _read_and_enqueue_frame(self):
        if not self.cap or self.is_image: return

        t0 = time.time()
        ret, frame = self.cap.read()
        if not ret: self.stop(); logger.info("End of video"); return

        self.current_frame = frame.copy()
        pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        self.seek_slider.blockSignals(True); self.seek_slider.setValue(pos); self.seek_slider.blockSignals(False)
        self.update_time_label(pos/self.fps if self.fps else 0, self.video_duration)

        # Only push to GPU inference thread if it's idle; otherwise skip detecting this frame to maintain high video FPS
        if self.worker and not self.worker._queue.full():
            self.worker.enqueue(frame)
            self.worker_status_label.setText("Worker: running")

        # Asynchronous decoupled drawing mapping the LATEST cached detections onto this newly read realtime frame
        if self.pipeline and self.pipeline.detector:
            drawn_frame = self.pipeline.detector.draw_detections(frame, self.latest_detections, show_track_id=True)
            drawn_frame = self.animal_counter.draw_counts(drawn_frame)
            self.display_frame(drawn_frame)
        else:
            self.display_frame(frame)

        self.frame_times.append(time.time()-t0)
        if len(self.frame_times)>60: self.frame_times.pop(0)

    # ── Result display (UI thread — receives from worker) ──────────

    def on_frame_ready(self, processed: np.ndarray, detections: list, active_tracks: int):
        self.detection_count = len(detections)
        self.latest_detections = detections
        self.detection_count_label.setText(f"Detections: {self.detection_count}")
        self.track_count_label.setText(f"Active Tracks: {active_tracks}")
        self.worker_status_label.setText("Worker: idle")
        if self.frame_times:
            avg = sum(self.frame_times)/len(self.frame_times)
            self.fps_label.setText(f"FPS: {1/avg:.1f}" if avg>0 else "FPS: --")
        
        if not self.is_image:
            self.animal_counter.process_frame(detections)
        
        # In IMAGE mode, where QTimer is disabled, display immediately
        if self.is_image:
            self.display_frame(processed)

    def display_frame(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h,w,ch = rgb.shape
        qt_img = QImage(rgb.data,w,h,ch*w,QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qt_img).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(pix)

    # ── Snapshot ───────────────────────────────────────────────────

    def take_snapshot(self):
        if self.current_frame is not None:
            from pathlib import Path; import datetime
            ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            dest = Path("data/snapshots")/f"snapshot_{ts}.jpg"
            dest.parent.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(dest),self.current_frame)
            logger.info(f"Snapshot → {dest}")
            self.video_label.setText(f"Snapshot saved!\n{dest}")
            QTimer.singleShot(2000, lambda: self.display_frame(self.current_frame)
                              if self.current_frame is not None else None)

    # ── Settings ───────────────────────────────────────────────────

    def update_confidence(self, value: int):
        conf = value/100.0
        self.conf_label.setText(f"{conf:.2f}")
        if self.pipeline and self.pipeline.detector:
            self.pipeline.detector.confidence_threshold = conf

    def get_stats(self):
        return {"fps":self.fps,"detections":self.detection_count}

    def closeEvent(self, event):
        if self.worker: self.worker.stop()
        if self.cap:    self.cap.release()
        super().closeEvent(event)