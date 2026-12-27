import json
import os
import re
import signal
import socketserver
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from http import server
from pathlib import Path
from urllib.parse import unquote

# 3 threads gives near-peak NCNN speed on Pi 5 while avoiding 4-core current spikes 
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import cv2
import numpy as np
import torch
from libcamera import Transform
from picamera2 import Picamera2
from ultralytics import YOLO

torch.set_num_threads(3)
cv2.setNumThreads(1)

# --- Detection & High-Accuracy Configuration ---
MODEL_PATH = "/home/pi/best_ncnn_model" if os.path.isdir("/home/pi/best_ncnn_model") else "/home/pi/best.pt"
TARGET_CLASSES = {"rat", "rc_rat"}  # Matched case-insensitively against model.names
INFER_IMGSZ = 1920
CONF_THRESHOLD = 0.75               # Base threshold for multi-frame confirmation
INSTANT_CONF_THRESHOLD = 0.80       # Confirm immediately on frame 1 when >= 80%
CONFIRM_FRAMES = 2                  # Require 2 consecutive matching frames below 80%
MATCH_IOU_THRESH = 0.35             # Minimum IoU overlap across frames
SHAPE_ONLY_GRAY = False             # Set True ONLY if trained on 3-channel grayscale

# --- Camera Orientation & Fixed Focus ---
FLIP_180 = True                     # Hardware 180-degree rotation (hflip + vflip)
LENS_POSITION = 0.0                 # Fixed focus in diopters (0.0 = infinity, ~1m+ sharp)

# --- Hardware GPIO & Deep Sleep Configuration ---
WAKE_GPIO_PIN = 27                  # PIR sensor input (BCM GPIO 27, Physical Pin 13)
LED_GPIO_PIN = 17                   # Status LED output (BCM GPIO 17, Physical Pin 11)
BUZZER_GPIO_PIN = 22                # Buzzer output (BCM GPIO 22, Physical Pin 15)
PIR_ACTIVE_HIGH = True              # HC-SR501 outputs 3.3V HIGH on motion
DEEP_SLEEP_TIMEOUT_SEC = 10.0       # Enter deep sleep after 10s with no confirmed Rat/RC_Rat

# --- Ultra-Low-Power + High-Speed CPU Management ---
ENABLE_DYNAMIC_CPU_GOV = True       # 'powersave' in sleep, 'performance' when awake for max NCNN speed
PARK_CORES_IN_SLEEP = True          # Offline CPU cores 1-3 in deep sleep (only CPU0 waits on IRQ)
WIFI_POWER_SAVE = True              # Enable 802.11 power-save mode on wlan0
WIFI_OFF_IN_DEEP_SLEEP = False      # Keep False so the web gallery stays reachable during sleep
IDLE_SCAN_FPS = 8                   # Sensor FPS while awake before motion triggers
ACTIVE_FPS = 25                     # Sensor FPS during active Rat / RC_Rat tracking
DISABLE_HDMI_ON_START = True        # Power off unused HDMI ports

# --- Motion & Geometry Gating ---
ROI_NORM = (0.0, 0.0, 1.0, 1.0)
BG_ALPHA = 0.03                     # Background adaptation rate
PIXEL_DIFF_THRESH = 20              # Ignore sensor noise and minor lighting flicker
MIN_CHANGED_RATIO = 0.0004          # Minimum frame motion ratio before running YOLO
MIN_AREA_RATIO = 0.00015            # Reject tiny noise speckles
MAX_AREA_RATIO = 0.45               # Reject huge false boxes covering nearly half the frame
MAX_ASPECT_RATIO = 3.5              # Reject extreme vertical/horizontal streaks
MIN_FG_RATIO = 0.35                 # At least 35% of box area must be moving foreground
BOX_HOLD_SEC = 0.25

# --- Full HD Capture & Gallery Settings ---
MAIN_SIZE = (1920, 1080)            # Full HD 1080p ISP capture for YOLO & saved evidence
LORES_SIZE = (1920, 1080)             # Hardware-scaled YUV420 plane for zero-overhead motion gating
CAPTURE_DIR = Path("/home/pi/Captured_Rat_Images")
CAPTURE_JPEG_QUALITY = 92           # High-quality Full HD JPEG
CAPTURE_MIN_INTERVAL_SEC = 0.35     # Save up to ~3 annotated Full HD frames/sec during active events
EVENT_GAP_SEC = 4.0                 # Group frames within 4s into the same motion event
MAX_SAVED_IMAGES = 300              # Auto-prune oldest captures to protect SD card space
WEB_PORT = 8000

# BGR Color Definitions (OpenCV uses Blue-Green-Red)
COLOR_RAT_BGR = (255, 0, 0)         # Pure Blue for Rat
COLOR_RC_RAT_BGR = (0, 220, 0)      # Vivid Green for RC_Rat

W, H = MAIN_SIZE
LW, LH = LORES_SIZE
RX1, RY1 = max(0, min(W - 1, int(ROI_NORM[0] * W))), max(0, min(H - 1, int(ROI_NORM[1] * H)))
RX2, RY2 = max(RX1 + 1, min(W, int(ROI_NORM[2] * W))), max(RY1 + 1, min(H, int(ROI_NORM[3] * H)))
LRX1, LRY1 = int(ROI_NORM[0] * LW), int(ROI_NORM[1] * LH)
LRX2, LRY2 = max(LRX1 + 1, int(ROI_NORM[2] * LW)), max(LRY1 + 1, int(ROI_NORM[3] * LH))
HAS_CROP = ROI_NORM != (0.0, 0.0, 1.0, 1.0)


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class PowerManager:
    """Controls Pi 5 CPU frequency governor, core hotplugging, Wi-Fi power save, and HDMI."""

    @staticmethod
    def _write_sysfs(path: str, value: str):
        try:
            with open(path, "w") as f:
                f.write(value)
        except PermissionError:
            subprocess.run(
                ["sudo", "-n", "tee", path],
                input=value.encode(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except Exception:
            pass

    @classmethod
    def set_cpu_governor(cls, governor: str):
        if not ENABLE_DYNAMIC_CPU_GOV:
            return
        for cpu in range(4):
            gov_path = f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"
            if os.path.exists(gov_path):
                cls._write_sysfs(gov_path, governor)

    @classmethod
    def set_secondary_cores_online(cls, online: bool):
        if not PARK_CORES_IN_SLEEP:
            return
        val = "1" if online else "0"
        for cpu in (1, 2, 3):
            online_path = f"/sys/devices/system/cpu/cpu{cpu}/online"
            if os.path.exists(online_path):
                cls._write_sysfs(online_path, val)

    @staticmethod
    def set_wifi_power(enabled: bool):
        if WIFI_OFF_IN_DEEP_SLEEP:
            state = "up" if enabled else "down"
            subprocess.run(
                ["sudo", "-n", "ip", "link", "set", "wlan0", state],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        elif WIFI_POWER_SAVE:
            subprocess.run(
                ["sudo", "-n", "iw", "dev", "wlan0", "set", "power_save", "on"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

    @staticmethod
    def init_hardware():
        if DISABLE_HDMI_ON_START:
            subprocess.run(["vcgencmd", "display_power", "0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if WIFI_POWER_SAVE:
            subprocess.run(
                ["sudo", "-n", "iw", "dev", "wlan0", "set", "power_save", "on"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        PowerManager.set_secondary_cores_online(True)
        PowerManager.set_cpu_governor("performance")


class HardwareIO:
    """Manages PIR input (GPIO 27), LED output (GPIO 17), and Buzzer output (GPIO 22)."""

    def __init__(self, pir_pin: int, led_pin: int, buzzer_pin: int, wake_event: threading.Event, active_high: bool = True):
        self.wake_event = wake_event
        self._lock = threading.Lock()
        self._led_state = False
        self._buzzer_state = False

        try:
            from gpiozero import DigitalInputDevice, DigitalOutputDevice

            self._backend = "gpiozero"
            self._pir = DigitalInputDevice(pir_pin, pull_up=not active_high, bounce_time=0.05)
            self._led = DigitalOutputDevice(led_pin, initial_value=False)
            self._buzzer = DigitalOutputDevice(buzzer_pin, initial_value=False)
            self._pir.when_activated = self._on_pir_trigger
            print(f"[{ts()}] [GPIO] Initialized via gpiozero (PIR={pir_pin}, LED={led_pin}, Buzzer={buzzer_pin})")
        except ImportError:
            import RPi.GPIO as GPIO

            self._backend = "RPi.GPIO"
            self._gpio = GPIO
            self._pir_pin = pir_pin
            self._led_pin = led_pin
            self._buzzer_pin = buzzer_pin

            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            pud = GPIO.PUD_DOWN if active_high else GPIO.PUD_UP
            edge = GPIO.RISING if active_high else GPIO.FALLING
            GPIO.setup(pir_pin, GPIO.IN, pull_up_down=pud)
            GPIO.setup(led_pin, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(buzzer_pin, GPIO.OUT, initial=GPIO.LOW)
            GPIO.add_event_detect(pir_pin, edge, callback=lambda ch: self._on_pir_trigger(), bouncetime=100)
            print(f"[{ts()}] [GPIO] Initialized via RPi.GPIO (PIR={pir_pin}, LED={led_pin}, Buzzer={buzzer_pin})")

    def _on_pir_trigger(self):
        self.set_led(True)
        self.wake_event.set()

    def is_pir_active(self) -> bool:
        if self._backend == "gpiozero":
            return bool(self._pir.value)
        return bool(self._gpio.input(self._pir_pin))

    def set_led(self, on: bool):
        with self._lock:
            if self._led_state == on:
                return
            self._led_state = on
            if self._backend == "gpiozero":
                self._led.on() if on else self._led.off()
            else:
                self._gpio.output(self._led_pin, self._gpio.HIGH if on else self._gpio.LOW)

    def set_buzzer(self, on: bool):
        with self._lock:
            if self._buzzer_state == on:
                return
            self._buzzer_state = on
            if self._backend == "gpiozero":
                self._buzzer.on() if on else self._buzzer.off()
            else:
                self._gpio.output(self._buzzer_pin, self._gpio.HIGH if on else self._gpio.LOW)

    def close(self):
        self.set_buzzer(False)
        self.set_led(False)
        if self._backend == "gpiozero":
            self._pir.close()
            self._led.close()
            self._buzzer.close()
        else:
            self._gpio.cleanup()


def to_shape_only_gray(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def compute_iou(box_a, box_b) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter + 1e-6)


# --- Full HD Event Sequence Annotator & Storage ---
class ImageSequenceSaver:
    """Annotates Full HD frames with Blue (Rat) / Green (RC_Rat) boxes & percentages and saves sequences."""

    def __init__(self, save_dir: Path, model_names: dict):
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.model_names = model_names or {}
        self._last_save_t = 0.0
        self._last_event_t = 0.0
        self._current_event_id = ""
        self._event_frame_idx = 0
        self._lock = threading.Lock()
        self._queue = deque(maxlen=16)
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._worker = threading.Thread(target=self._writer_loop, daemon=True)
        self._worker.start()

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._worker.join(timeout=3.0)

    def enqueue_event_frame(self, frame_bgr: np.ndarray, detections: list):
        if not detections or frame_bgr is None:
            return
        now = time.monotonic()
        with self._cond:
            if (now - self._last_save_t) < CAPTURE_MIN_INTERVAL_SEC:
                return
            self._last_save_t = now

            if (now - self._last_event_t) > EVENT_GAP_SEC or not self._current_event_id:
                self._current_event_id = datetime.now().strftime("%Y%m%d_%H%M%S")
                self._event_frame_idx = 1
            else:
                self._event_frame_idx += 1
            self._last_event_t = now

            self._queue.append((frame_bgr.copy(), list(detections), self._current_event_id, self._event_frame_idx, ts()))
            self._cond.notify()

    def _draw_annotations(self, frame: np.ndarray, detections: list, stamp_str: str) -> tuple[np.ndarray, list[str], float]:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        classes_seen = set()
        peak_conf = 0.0

        for x1, y1, x2, y2, cls_id, conf in detections:
            raw_name = str(self.model_names.get(cls_id, cls_id)).strip()
            norm_name = raw_name.lower()

            if norm_name == "rc_rat":
                display_name = "RC_Rat"
                color = COLOR_RC_RAT_BGR      # Green
            else:
                display_name = "Rat"
                color = COLOR_RAT_BGR         # Blue

            classes_seen.add(display_name)
            pct = conf * 100.0
            peak_conf = max(peak_conf, pct)
            label = f"{display_name} {pct:.1f}%"

            ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
            ix2, iy2 = min(w - 1, int(round(x2))), min(h - 1, int(round(y2)))

            # Crisp bounding box
            cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), color, 3, cv2.LINE_AA)

            # High-contrast label pill above box
            (tw, th), baseline = cv2.getTextSize(label, font, 0.85, 2)
            pad_x, pad_y = 10, 8
            pill_y2 = max(th + pad_y * 2, iy1)
            pill_y1 = max(0, pill_y2 - th - pad_y * 2)
            pill_x2 = min(w - 1, ix1 + tw + pad_x * 2)

            cv2.rectangle(canvas, (ix1, pill_y1), (pill_x2, pill_y2), color, -1)
            cv2.putText(
                canvas,
                label,
                (ix1 + pad_x, pill_y2 - pad_y),
                font,
                0.85,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Subtle bottom-left timestamp & resolution watermark
        footer = f"{stamp_str} | {w}x{h} Full HD"
        (fw, fh), _ = cv2.getTextSize(footer, font, 0.65, 2)
        cv2.rectangle(canvas, (14, h - fh - 26), (14 + fw + 20, h - 12), (15, 18, 24), -1)
        cv2.putText(canvas, footer, (24, h - 20), font, 0.65, (235, 240, 245), 2, cv2.LINE_AA)

        return canvas, sorted(classes_seen), peak_conf

    def _writer_loop(self):
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, CAPTURE_JPEG_QUALITY]
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    self._cond.wait()
                if self._stop and not self._queue:
                    break
                frame, detections, event_id, seq_idx, stamp_str = self._queue.popleft()

            annotated, classes_seen, peak_conf = self._draw_annotations(frame, detections, stamp_str)
            cls_tag = "-".join(classes_seen) if classes_seen else "Rat"
            filename = f"EVT_{event_id}_F{seq_idx:03d}_{cls_tag}_{peak_conf:.0f}pct.jpg"
            out_path = self.save_dir / filename

            ok, buf = cv2.imencode(".jpg", annotated, encode_params)
            if ok:
                tmp_path = self.save_dir / f".tmp_{filename}"
                tmp_path.write_bytes(buf.tobytes())
                tmp_path.replace(out_path)
                self._prune_old_files()

    def _prune_old_files(self):
        files = sorted(self.save_dir.glob("EVT_*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in files[MAX_SAVED_IMAGES:]:
            try:
                stale.unlink()
            except OSError:
                pass


# --- Shared Pipeline State ---
class SharedState:
    def __init__(self):
        self.cond = threading.Condition()
        self.frame_hd = None
        self.lores_y = None
        self.detections = []
        self.seq = 0
        self.sleeping = False
        self.motion_active = False
        self.rat_detected = False
        self.last_status = "Initializing..."
        self.camera_paused = threading.Event()

    def push_frame(self, frame_hd, lores_y):
        with self.cond:
            self.frame_hd = frame_hd
            self.lores_y = lores_y
            self.seq += 1
            self.cond.notify_all()

    def update_state(self, detections, motion_active: bool, rat_detected: bool, status_text: str):
        with self.cond:
            self.detections = detections
            self.motion_active = motion_active
            self.rat_detected = rat_detected
            self.last_status = status_text


# --- Creative Web Gallery Server (No Video Stream) ---
GALLERY_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sentinel AI &bull; Rat &amp; RC_Rat Event Gallery</title>
<style>
  :root {
    --bg: #090d16;
    --surface: #111827;
    --surface-2: #1a2333;
    --border: #263248;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --rat-blue: #3b82f6;
    --rat-blue-glow: rgba(59, 130, 246, 0.25);
    --rc-green: #22c55e;
    --rc-green-glow: rgba(34, 197, 94, 0.25);
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: radial-gradient(circle at top right, #131f38 0%, var(--bg) 55%);
    color: var(--text);
    min-height: 100vh;
    padding-bottom: 48px;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    backdrop-filter: blur(14px);
    background: rgba(9, 13, 22, 0.84);
    border-bottom: 1px solid var(--border);
    padding: 16px 24px;
  }
  .header-inner {
    max-width: 1400px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    align-items: center;
    justify-content: space-between;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .logo-badge {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, var(--rat-blue), var(--rc-green));
    display: grid;
    place-items: center;
    font-weight: 800;
    font-size: 18px;
    color: #fff;
    box-shadow: 0 6px 20px rgba(59, 130, 246, 0.3);
  }
  .brand h1 { font-size: 1.2rem; font-weight: 700; letter-spacing: -0.02em; }
  .brand p { font-size: 0.8rem; color: var(--muted); }
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--muted);
  }
  .dot.sleep { background: #64748b; }
  .dot.active { background: var(--amber); box-shadow: 0 0 10px var(--amber); }
  .dot.alert { background: var(--red); box-shadow: 0 0 12px var(--red); animation: pulse 1s infinite; }
  @keyframes pulse { 0%,100% { transform: scale(1); } 50% { transform: scale(1.35); } }

  .container { max-width: 1400px; margin: 24px auto 0; padding: 0 24px; }

  .stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 16px;
    margin-bottom: 24px;
  }
  .stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
  }
  .stat-card::after {
    content: "";
    position: absolute;
    inset: 0 auto 0 0;
    width: 4px;
    background: var(--accent, var(--border));
  }
  .stat-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .stat-value { font-size: 1.85rem; font-weight: 800; margin-top: 6px; }
  .stat-sub { font-size: 0.78rem; color: var(--muted); margin-top: 4px; }

  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 22px;
  }
  .filters { display: flex; gap: 8px; flex-wrap: wrap; }
  .btn {
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 9px 16px;
    border-radius: 10px;
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.18s ease;
  }
  .btn:hover { border-color: #475569; background: var(--surface-2); }
  .btn.active { background: #1e293b; border-color: var(--rat-blue); box-shadow: 0 0 0 1px var(--rat-blue); }
  .btn.rat.active { border-color: var(--rat-blue); color: #93c5fd; }
  .btn.rc.active { border-color: var(--rc-green); color: #86efac; }
  .btn.danger { color: #fca5a5; border-color: rgba(239, 68, 68, 0.35); }
  .btn.danger:hover { background: rgba(239, 68, 68, 0.15); }

  .event-section { margin-bottom: 34px; }
  .event-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
  }
  .event-title { font-size: 1rem; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .event-count { font-size: 0.78rem; color: var(--muted); background: var(--surface-2); padding: 3px 10px; border-radius: 999px; }

  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
    gap: 18px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    cursor: pointer;
  }
  .card:hover {
    transform: translateY(-4px);
    border-color: #475569;
    box-shadow: 0 14px 30px rgba(0, 0, 0, 0.45);
  }
  .thumb-wrap {
    position: relative;
    aspect-ratio: 16 / 9;
    background: #05080f;
    overflow: hidden;
  }
  .thumb-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 0.3s ease;
  }
  .card:hover .thumb-wrap img { transform: scale(1.03); }
  .badges {
    position: absolute;
    top: 10px;
    left: 10px;
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .badge {
    padding: 4px 10px;
    border-radius: 8px;
    font-size: 0.75rem;
    font-weight: 700;
    backdrop-filter: blur(8px);
    color: #fff;
  }
  .badge.rat { background: rgba(37, 99, 235, 0.92); box-shadow: 0 2px 10px var(--rat-blue-glow); }
  .badge.rc { background: rgba(22, 163, 74, 0.92); box-shadow: 0 2px 10px var(--rc-green-glow); }
  .conf-badge {
    position: absolute;
    top: 10px;
    right: 10px;
    background: rgba(9, 13, 22, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.15);
    padding: 4px 9px;
    border-radius: 8px;
    font-size: 0.75rem;
    font-weight: 700;
  }
  .card-body {
    padding: 12px 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.8rem;
    color: var(--muted);
  }
  .empty {
    text-align: center;
    padding: 64px 20px;
    background: var(--surface);
    border: 1px dashed var(--border);
    border-radius: 18px;
    color: var(--muted);
  }
  .empty h3 { color: var(--text); margin-bottom: 8px; }

  /* Lightbox Modal */
  .modal {
    display: none;
    position: fixed;
    inset: 0;
    z-index: 50;
    background: rgba(4, 7, 14, 0.92);
    backdrop-filter: blur(10px);
    padding: 24px;
    align-items: center;
    justify-content: center;
  }
  .modal.open { display: flex; }
  .modal-box {
    max-width: 1280px;
    width: 100%;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
  }
  .modal-box img { width: 100%; max-height: 78vh; object-fit: contain; background: #000; display: block; }
  .modal-bar {
    padding: 14px 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    justify-content: space-between;
    align-items: center;
  }
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="brand">
      <div class="logo-badge">AI</div>
      <div>
        <h1>Wildlife Edge-AI Capture Gallery</h1>
        <p>Full HD Validated Motion Events &bull; <span style="color:#60a5fa">Blue: Rat</span> &bull; <span style="color:#4ade80">Green: RC_Rat</span></p>
      </div>
    </div>
    <div class="status-pill">
      <span id="statusDot" class="dot sleep"></span>
      <span id="statusText">Connecting to Raspberry Pi...</span>
    </div>
  </div>
</header>

<main class="container">
  <section class="stats-grid">
    <div class="stat-card" style="--accent: #94a3b8;">
      <div class="stat-label">Total Captured Frames</div>
      <div class="stat-value" id="statTotal">0</div>
      <div class="stat-sub" id="statEvents">0 motion events</div>
    </div>
    <div class="stat-card" style="--accent: var(--rat-blue);">
      <div class="stat-label">Rat Detections (Blue)</div>
      <div class="stat-value" style="color:#60a5fa" id="statRat">0</div>
      <div class="stat-sub">Confirmed Full HD frames</div>
    </div>
    <div class="stat-card" style="--accent: var(--rc-green);">
      <div class="stat-label">RC_Rat Detections (Green)</div>
      <div class="stat-value" style="color:#4ade80" id="statRc">0</div>
      <div class="stat-sub">Confirmed Full HD frames</div>
    </div>
    <div class="stat-card" style="--accent: var(--amber);">
      <div class="stat-label">Power &amp; GPIO Mode</div>
      <div class="stat-value" style="font-size:1.25rem;padding-top:6px" id="statPower">Standby</div>
      <div class="stat-sub">PIR &bull; LED &bull; Buzzer</div>
    </div>
  </section>

  <div class="toolbar">
    <div class="filters">
      <button class="btn active" onclick="setFilter('all', this)">All Captures</button>
      <button class="btn rat" onclick="setFilter('Rat', this)">Blue &bull; Rat Only</button>
      <button class="btn rc" onclick="setFilter('RC_Rat', this)">Green &bull; RC_Rat Only</button>
    </div>
    <div style="display:flex;gap:8px;">
      <button class="btn danger" onclick="clearAll()">Clear Gallery</button>
    </div>
  </div>

  <div id="galleryRoot"></div>
</main>

<div id="lightbox" class="modal" onclick="if(event.target===this) closeModal()">
  <div class="modal-box">
    <img id="modalImg" src="" alt="Captured Full HD Detection" />
    <div class="modal-bar">
      <div id="modalCaption" style="font-weight:600;font-size:0.95rem;"></div>
      <div style="display:flex;gap:10px;">
        <a id="modalDownload" class="btn" href="#" download>Download Full HD JPG</a>
        <button class="btn" onclick="closeModal()">Close</button>
      </div>
    </div>
  </div>
</div>

<script>
let allItems = [];
let currentFilter = 'all';
let lastSignature = '';

function setFilter(filter, btn) {
  currentFilter = filter;
  document.querySelectorAll('.filters .btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderGallery();
}

function openModal(item) {
  document.getElementById('modalImg').src = item.url;
  document.getElementById('modalCaption').textContent = `${item.classes.join(' + ')} (${item.confidence}%) — ${item.timestamp} — ${item.filename}`;
  document.getElementById('modalDownload').href = item.url;
  document.getElementById('modalDownload').download = item.filename;
  document.getElementById('lightbox').classList.add('open');
}

function closeModal() {
  document.getElementById('lightbox').classList.remove('open');
}

async function clearAll() {
  if (!confirm('Delete all saved images in /home/pi/Captured_Rat_Images?')) return;
  await fetch('/api/clear', { method: 'POST' });
  lastSignature = '';
  refreshGallery();
}

function renderGallery() {
  const root = document.getElementById('galleryRoot');
  const filtered = allItems.filter(item => currentFilter === 'all' || item.classes.includes(currentFilter));

  if (!filtered.length) {
    root.innerHTML = `<div class="empty"><h3>No Captured Events Yet</h3><p>When PIR wakes the Raspberry Pi and YOLO confirms a Rat or RC_Rat, Full HD annotated sequences appear here automatically.</p></div>`;
    return;
  }

  const groups = {};
  for (const item of filtered) {
    if (!groups[item.event_id]) groups[item.event_id] = [];
    groups[item.event_id].push(item);
  }

  let html = '';
  for (const [eventId, items] of Object.entries(groups)) {
    const first = items[0];
    html += `<section class="event-section">
      <div class="event-header">
        <div class="event-title">Motion Event #${eventId} <span class="event-count">${items.length} Full HD frame${items.length > 1 ? 's' : ''}</span></div>
        <div style="font-size:0.82rem;color:var(--muted)">${first.timestamp}</div>
      </div>
      <div class="grid">`;

    for (const item of items) {
      const badges = item.classes.map(c =>
        `<span class="badge ${c === 'RC_Rat' ? 'rc' : 'rat'}">${c}</span>`
      ).join('');
      const itemJson = JSON.stringify(item).replace(/"/g, '&quot;');
      html += `<article class="card" onclick="openModal(${itemJson})">
        <div class="thumb-wrap">
          <img src="${item.url}" loading="lazy" alt="${item.filename}" />
          <div class="badges">${badges}</div>
          <div class="conf-badge">${item.confidence}%</div>
        </div>
        <div class="card-body">
          <span>Frame #${item.frame_num}</span>
          <span>${item.size_kb} KB</span>
        </div>
      </article>`;
    }
    html += `</div></section>`;
  }
  root.innerHTML = html;
}

async function refreshGallery() {
  try {
    const res = await fetch('/api/images', { cache: 'no-store' });
    const data = await res.json();

    const dot = document.getElementById('statusDot');
    const stText = document.getElementById('statusText');
    const stPower = document.getElementById('statPower');

    dot.className = 'dot ' + (data.state.rat_detected ? 'alert' : (data.state.sleeping ? 'sleep' : 'active'));
    stText.textContent = data.state.status_text;
    stPower.textContent = data.state.rat_detected ? 'ALERT (LED + Buzzer)' : (data.state.sleeping ? 'Deep Sleep (1 Core)' : 'Awake Scanning (LED ON)');

    allItems = data.images;
    const ratCount = allItems.filter(i => i.classes.includes('Rat')).length;
    const rcCount = allItems.filter(i => i.classes.includes('RC_Rat')).length;
    const eventCount = new Set(allItems.map(i => i.event_id)).size;

    document.getElementById('statTotal').textContent = allItems.length;
    document.getElementById('statEvents').textContent = `${eventCount} motion event${eventCount === 1 ? '' : 's'}`;
    document.getElementById('statRat').textContent = ratCount;
    document.getElementById('statRc').textContent = rcCount;

    const sig = allItems.map(i => i.filename).join('|');
    if (sig !== lastSignature) {
      lastSignature = sig;
      renderGallery();
    }
  } catch (e) {
    document.getElementById('statusText').textContent = 'Reconnecting...';
  }
}

refreshGallery();
setInterval(refreshGallery, 2500);
</script>
</body>
</html>
"""

FILENAME_RE = re.compile(r"^EVT_(\d{8}_\d{6})_F(\d+)_([A-Za-z0-9_-]+)_(\d+)pct\.jpg$")


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class CaptureGalleryServer:
    """Serves the creative web gallery and Full HD saved images from /home/pi/Captured_Rat_Images."""

    def __init__(self, capture_dir: Path, state: SharedState, host: str = "", port: int = WEB_PORT):
        self.capture_dir = capture_dir
        self.state = state
        self.host = host
        self.port = port
        self._page_bytes = GALLERY_HTML.encode("utf-8")
        self._httpd = None
        self._thread = None

    def _list_images(self) -> list[dict]:
        items = []
        if not self.capture_dir.exists():
            return items
        files = sorted(self.capture_dir.glob("EVT_*.jpg"), key=lambda p: p.name, reverse=True)
        for p in files:
            m = FILENAME_RE.match(p.name)
            if m:
                ev_raw, frame_num, cls_raw, conf_str = m.groups()
                try:
                    dt_str = datetime.strptime(ev_raw, "%Y%m%d_%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
                except ValueError:
                    dt_str = ev_raw
                classes = [c for c in cls_raw.split("-") if c]
                conf = int(conf_str)
            else:
                dt_str = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                ev_raw = "General"
                frame_num = "1"
                classes = ["Rat"]
                conf = 0

            items.append({
                "filename": p.name,
                "url": f"/images/{p.name}",
                "event_id": ev_raw,
                "frame_num": int(frame_num),
                "classes": classes,
                "confidence": conf,
                "timestamp": dt_str,
                "size_kb": max(1, p.stat().st_size // 1024),
            })
        return items

    def _make_handler(self):
        gallery = self

        class Handler(server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send_json(self, payload: dict, code: int = 200):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(gallery._page_bytes)))
                    self.end_headers()
                    self.wfile.write(gallery._page_bytes)
                elif path == "/api/images":
                    with gallery.state.cond:
                        st_info = {
                            "sleeping": gallery.state.sleeping,
                            "motion_active": gallery.state.motion_active,
                            "rat_detected": gallery.state.rat_detected,
                            "status_text": gallery.state.last_status,
                        }
                    self._send_json({"state": st_info, "images": gallery._list_images()})
                elif path.startswith("/images/"):
                    fname = os.path.basename(unquote(path[len("/images/"):]))
                    img_path = gallery.capture_dir / fname
                    if img_path.is_file() and img_path.suffix.lower() == ".jpg":
                        data = img_path.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Cache-Control", "public, max-age=3600")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    else:
                        self.send_error(404)
                        self.end_headers()
                else:
                    self.send_error(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == "/api/clear":
                    for p in gallery.capture_dir.glob("EVT_*.jpg"):
                        try:
                            p.unlink()
                        except OSError:
                            pass
                    self._send_json({"ok": True})
                else:
                    self.send_error(404)
                    self.end_headers()

        return Handler

    def start(self):
        if self._httpd is not None:
            return
        self._httpd = _ThreadedHTTPServer((self.host, self.port), self._make_handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


# --- Deep Sleep & Camera Capture Workers ---
def enter_deep_sleep(
    state: SharedState,
    hw: HardwareIO,
    wake_event: threading.Event,
    stop_event: threading.Event,
):
    print(f"[{ts()}] [SLEEP] No confirmed Rat/RC_Rat for {DEEP_SLEEP_TIMEOUT_SEC:.0f}s. Entering deep sleep...")
    hw.set_buzzer(False)
    hw.set_led(False)
    wake_event.clear()

    with state.cond:
        state.sleeping = True
        state.motion_active = False
        state.rat_detected = False
        state.frame_hd = None
        state.lores_y = None
        state.detections = []
        state.last_status = f"Deep Sleep (Waiting for PIR on GPIO {WAKE_GPIO_PIN})"
        state.cond.notify_all()

    state.camera_paused.wait(timeout=3.0)

    # Ultra-low power: offline cores 1-3, drop CPU0 to powersave
    PowerManager.set_cpu_governor("powersave")
    PowerManager.set_secondary_cores_online(False)
    PowerManager.set_wifi_power(False)
    print(f"[{ts()}] [SLEEP] Deep sleep active (1 core @ powersave, LED OFF, camera OFF). Waiting for PIR GPIO {WAKE_GPIO_PIN}...")

    # Re-check if PIR triggered right as we entered sleep
    if hw.is_pir_active():
        wake_event.set()

    while not stop_event.is_set():
        if wake_event.wait(timeout=10.0):
            break

    if not stop_event.is_set():
        # Bring all 4 cores online at 'performance' governor for high-speed YOLO inference
        PowerManager.set_secondary_cores_online(True)
        PowerManager.set_cpu_governor("performance")
        PowerManager.set_wifi_power(True)
        hw.set_led(True)
        print(f"[{ts()}] [WAKE] PIR motion on GPIO {WAKE_GPIO_PIN}! LED ON, full CPU speed active.")
        wake_event.clear()
        with state.cond:
            state.sleeping = False
            state.last_status = "Awake (PIR Triggered - Scanning)"
            state.cond.notify_all()


def create_camera(initial_fps: int = IDLE_SCAN_FPS):
    cam = Picamera2()
    controls = {"FrameDurationLimits": (1_000_000 // initial_fps,) * 2, "AeExposureMode": 1}
    if "LensPosition" in cam.camera_controls:
        controls["LensPosition"] = float(LENS_POSITION)
    if "Sharpness" in cam.camera_controls:
        controls["Sharpness"] = 1.2

    transform = Transform(hflip=1, vflip=1) if FLIP_180 else Transform()

    # Dual stream: Full HD RGB888 main + 1920x1080 YUV420 lores plane
    cam.configure(
        cam.create_video_configuration(
            main={"size": MAIN_SIZE, "format": "RGB888"},
            lores={"size": LORES_SIZE, "format": "YUV420"},
            transform=transform,
            controls=controls,
            buffer_count=3,
        )
    )
    cam.start()
    return cam


def run_capture(state: SharedState, stop_event: threading.Event):
    cam = None
    try:
        while not stop_event.is_set():
            with state.cond:
                while state.sleeping and not stop_event.is_set():
                    state.camera_paused.set()
                    state.cond.wait()
            if stop_event.is_set():
                break

            state.camera_paused.clear()
            current_fps = IDLE_SCAN_FPS
            cam = create_camera(initial_fps=current_fps)

            while not stop_event.is_set():
                with state.cond:
                    if state.sleeping:
                        break
                    desired_fps = ACTIVE_FPS if state.motion_active else IDLE_SCAN_FPS

                if desired_fps != current_fps:
                    try:
                        cam.set_controls({"FrameDurationLimits": (1_000_000 // desired_fps,) * 2})
                        current_fps = desired_fps
                    except Exception:
                        pass

                req = cam.capture_request()
                try:
                    frame_hd = req.make_array("main")
                    yuv = req.make_array("lores")
                    lores_y = yuv[:LH, :LW].copy()
                finally:
                    req.release()

                state.push_frame(frame_hd, lores_y)

            if cam is not None:
                try:
                    cam.stop()
                    cam.close()
                except Exception:
                    pass
                cam = None
            state.camera_paused.set()
    finally:
        if cam is not None:
            try:
                cam.stop()
                cam.close()
            except Exception:
                pass


# --- High-Accuracy Rat & RC_Rat Detection Worker ---
def filter_persistent_detections(candidates: list, history: deque) -> list:
    """Confirms high-confidence detections immediately; others confirm after CONFIRM_FRAMES."""
    history.append(candidates)
    past_frames = list(history)[:-1]
    confirmed = []

    for cand in candidates:
        if cand[5] >= INSTANT_CONF_THRESHOLD:
            confirmed.append(cand)
            continue

        if len(history) < CONFIRM_FRAMES:
            continue

        if all(
            any(past[4] == cand[4] and compute_iou(cand, past) >= MATCH_IOU_THRESH for past in frame_dets)
            for frame_dets in past_frames
        ):
            confirmed.append(cand)

    return confirmed


def run_detection(
    model,
    state: SharedState,
    hw: HardwareIO,
    saver: ImageSequenceSaver,
    wake_event: threading.Event,
    stop_event: threading.Event,
):
    last_det_t = time.monotonic()
    last_log_t = 0.0
    warmup_frames = 2
    bg_f32 = None
    bg_u8 = None
    held = []
    det_history = deque(maxlen=CONFIRM_FRAMES)
    last_seq = -1

    roi_area = float((RY2 - RY1) * (RX2 - RX1))
    scale_x = LW / float(W)
    scale_y = LH / float(H)
    mh, mw = LRY2 - LRY1, LRX2 - LRX1
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    with torch.inference_mode():
        while not stop_event.is_set():
            with state.cond:
                while (state.seq == last_seq or state.sleeping) and not stop_event.is_set():
                    state.cond.wait()
                if stop_event.is_set():
                    break
                last_seq, frame_hd, lores_y = state.seq, state.frame_hd, state.lores_y

            if frame_hd is None or lores_y is None:
                continue

            if warmup_frames > 0:
                warmup_frames -= 1
                last_det_t = time.monotonic()
                continue

            # Keep LED ON whenever awake
            hw.set_led(True)

            # Fast motion gating on hardware-scaled 1920x1080 Y-plane
            lores_roi = lores_y[LRY1:LRY2, LRX1:LRX2] if HAS_CROP else lores_y
            gray = cv2.GaussianBlur(lores_roi, (5, 5), 0)

            if bg_f32 is None or bg_f32.shape != gray.shape:
                bg_f32 = gray.astype(np.float32)
                bg_u8 = gray.copy()
                continue

            raw_diff = (cv2.absdiff(bg_u8, gray) > PIXEL_DIFF_THRESH).astype(np.uint8)
            fg_mask = cv2.morphologyEx(raw_diff, cv2.MORPH_OPEN, morph_kernel)

            if np.count_nonzero(fg_mask) < MIN_CHANGED_RATIO * fg_mask.size:
                cv2.accumulateWeighted(gray, bg_f32, BG_ALPHA)
                bg_u8 = cv2.convertScaleAbs(bg_f32)
                det_history.clear()
                hw.set_buzzer(False)

                now = time.monotonic()
                idle_sec = now - last_det_t
                active_held = held if idle_sec < BOX_HOLD_SEC else []
                state.update_state(
                    active_held,
                    motion_active=False,
                    rat_detected=False,
                    status_text=f"Awake Scanning (Sleep in {max(0.0, DEEP_SLEEP_TIMEOUT_SEC - idle_sec):.1f}s)",
                )

                if now - last_log_t >= 2.0:
                    print(f"[{ts()}] [STATUS] Idle: {idle_sec:.1f}s / {DEEP_SLEEP_TIMEOUT_SEC:.0f}s | LED=ON | Buzzer=OFF")
                    last_log_t = now

                if idle_sec >= DEEP_SLEEP_TIMEOUT_SEC:
                    enter_deep_sleep(state, hw, wake_event, stop_event)
                    last_det_t = time.monotonic()
                    warmup_frames = 2
                    bg_f32 = None
                    bg_u8 = None
                    held = []
                    det_history.clear()
                continue

            roi = frame_hd[RY1:RY2, RX1:RX2] if HAS_CROP else frame_hd
            infer_input = to_shape_only_gray(roi) if SHAPE_ONLY_GRAY else roi
            res = model(
                infer_input,
                imgsz=INFER_IMGSZ,
                conf=CONF_THRESHOLD,
                iou=0.45,
                agnostic_nms=True,
                max_det=5,
                verbose=False,
            )[0]
            infer_ms = res.speed.get("inference", 0.0)
            candidates = []

            if len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                classes = res.boxes.cls.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()

                for (x1, y1, x2, y2), cls_raw, conf_raw in zip(xyxy, classes, confs):
                    bw, bh = x2 - x1, y2 - y1
                    if bw <= 0 or bh <= 0:
                        continue

                    cls_id, conf = int(cls_raw), float(conf_raw)
                    cls_name = str(model.names.get(cls_id, "")).strip().lower()
                    if cls_name not in TARGET_CLASSES:
                        continue

                    fx1, fy1, fx2, fy2 = x1 + RX1, y1 + RY1, x2 + RX1, y2 + RY1
                    box_area = bw * bh
                    aspect = max(bw / bh, bh / bw)

                    patch = fg_mask[
                        int(max(0, y1 * scale_y)):int(min(mh, y2 * scale_y)),
                        int(max(0, x1 * scale_x)):int(min(mw, x2 * scale_x)),
                    ]
                    fg_ratio = (np.count_nonzero(patch) / patch.size) if patch.size > 0 else 0.0

                    if (
                        box_area < MIN_AREA_RATIO * roi_area
                        or box_area > MAX_AREA_RATIO * roi_area
                        or aspect > MAX_ASPECT_RATIO
                        or fg_ratio < MIN_FG_RATIO
                    ):
                        continue

                    candidates.append((fx1, fy1, fx2, fy2, cls_id, conf))

            confirmed = filter_persistent_detections(candidates, det_history)
            now = time.monotonic()

            if confirmed:
                # Keep Pi awake, turn Buzzer ON, and save annotated Full HD sequence frame
                last_det_t = now
                held = confirmed
                hw.set_buzzer(True)
                saver.enqueue_event_frame(frame_hd, confirmed)
                labels_str = ", ".join(f"{model.names.get(d[4], d[4])} {d[5]*100:.0f}%" for d in confirmed)
                status_msg = f"DETECTED: {labels_str} (Buzzer ON)"
            else:
                hw.set_buzzer(False)
                cv2.accumulateWeighted(gray, bg_f32, BG_ALPHA * 0.5)
                bg_u8 = cv2.convertScaleAbs(bg_f32)
                if (now - last_det_t) < BOX_HOLD_SEC:
                    confirmed = held
                idle_sec = now - last_det_t
                status_msg = f"Motion Checking (Sleep in {max(0.0, DEEP_SLEEP_TIMEOUT_SEC - idle_sec):.1f}s)"

            idle_sec = now - last_det_t
            state.update_state(confirmed, motion_active=True, rat_detected=bool(confirmed), status_text=status_msg)

            if now - last_log_t >= 2.0:
                det_labels = [f"{model.names.get(d[4], d[4])}:{d[5]*100:.1f}%" for d in confirmed]
                print(
                    f"[{ts()}] [STATUS] Idle: {idle_sec:.1f}s / {DEEP_SLEEP_TIMEOUT_SEC:.0f}s | "
                    f"YOLO={infer_ms:.0f}ms | Buzzer={'ON' if confirmed else 'OFF'} | Det={det_labels}"
                )
                last_log_t = now

            if idle_sec >= DEEP_SLEEP_TIMEOUT_SEC:
                enter_deep_sleep(state, hw, wake_event, stop_event)
                last_det_t = time.monotonic()
                warmup_frames = 2
                bg_f32 = None
                bg_u8 = None
                held = []
                det_history.clear()


if __name__ == "__main__":
    PowerManager.init_hardware()

    print(f"[{ts()}] Loading {MODEL_PATH}...")
    model = YOLO(MODEL_PATH, task="detect")
    print(f"[{ts()}] Loaded classes: {model.names}")

    wake_event = threading.Event()
    stop_event = threading.Event()

    hw = HardwareIO(
        pir_pin=WAKE_GPIO_PIN,
        led_pin=LED_GPIO_PIN,
        buzzer_pin=BUZZER_GPIO_PIN,
        wake_event=wake_event,
        active_high=PIR_ACTIVE_HIGH,
    )
    hw.set_led(True)  # LED ON on initial wake/boot

    state = SharedState()
    saver = ImageSequenceSaver(save_dir=CAPTURE_DIR, model_names=model.names)
    gallery = CaptureGalleryServer(capture_dir=CAPTURE_DIR, state=state, port=WEB_PORT)
    gallery.start()

    threads = [
        threading.Thread(target=run_capture, args=(state, stop_event), daemon=True),
        threading.Thread(target=run_detection, args=(model, state, hw, saver, wake_event, stop_event), daemon=True),
    ]
    for t in threads:
        t.start()

    try:
        print(
            f"[{ts()}] System Active! Full HD ({W}x{H}) saving to {CAPTURE_DIR} | "
            f"Gallery Web UI: http://<your-pi-ip>:{WEB_PORT}"
        )
        signal.pause()
    except KeyboardInterrupt:
        print(f"\n[{ts()}] Stopping...")
    finally:
        stop_event.set()
        wake_event.set()
        PowerManager.set_secondary_cores_online(True)
        PowerManager.set_cpu_governor("ondemand")
        PowerManager.set_wifi_power(True)
        with state.cond:
            state.cond.notify_all()
        for t in threads:
            t.join(timeout=3)
        saver.stop()
        gallery.stop()
        hw.close()
