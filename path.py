#!/usr/bin/env python3
"""Line follower + YOLO obstacle avoidance for Raspberry Pi 5.

Combines line_follower_pi5.py (camera line tracking, IR sensors, ultrasonic) with the
YOLO object detection from pathplanning.py. The robot follows the taped line; when an
object blocks the line it swerves around it and then REJOINS the same line.

BEHAVIOUR (state machine)
  TRACK      follow the line (camera + IR blend, PD steering)
  AVOID-OUT  object in the line corridor (YOLO) or ultrasonic <= AVOID_TRIGGER_CM:
             swerve toward the side with more free space
  AVOID-PASS drive straight past the object
  AVOID-BACK turn back toward the line side
  REJOIN     drive forward until camera/IR sees the line again -> TRACK
  GIVEUP     blocked too many times: stop and wait until the way is clear
The OUT / PASS / BACK phases are timed (no wheel encoders), so tune TURN_OUT_S, PASS_S,
AVOID_TURN etc. on your real robot.

HARDWARE ON/OFF
  --camera-only  hardware OFF (no GPIO, IR, ultrasonic, motors). Camera + YOLO + planner
                 run and the HUD shows the motor commands that WOULD be sent. (alias --no-gpio)
  'h' key        switch hardware on/off while running (turning on starts PAUSED)
  HARDWARE=0     env var, same as --camera-only
  --dry-run      sensors on, motors never driven

KEYS   SPACE arm/pause | h hardware | a avoidance on/off | c calibrate line colour | q quit
  With avoidance OFF the robot simply STOPS for an object in the way (old behaviour).

Install (Raspberry Pi OS Bookworm):
  sudo apt install python3-opencv python3-picamera2 python3-gpiozero python3-lgpio
  pip install ultralytics --break-system-packages       # for YOLO (optional: --no-yolo)
  Faster on Pi 5:  yolo export model=yolo11n.pt format=ncnn
                   YOLO_MODEL=yolo11n_ncnn_model python3 line_follower_avoid.py ...

Run:
  python3 line_follower_avoid.py --camera-only             # camera + YOLO only, safe
  python3 line_follower_avoid.py --camera-only --video t.mp4
  python3 line_follower_avoid.py --dry-run                 # sensors on, motors off
  python3 line_follower_avoid.py                           # full robot (SPACE to arm)
"""

import argparse
import json
import os
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# =============================== CONFIGURATION ===============================
# ---- GPIO pins (BCM numbering) -- CHANGE TO MATCH YOUR WIRING ----
IR_PINS = (5, 6, 16)             # left, centre, right IR line sensors
IR_HIGH_ON_LINE = os.getenv("IR_HIGH_ON_LINE", "1") == "1"
US_TRIG_PIN, US_ECHO_PIN = 24, 25  # HC-SR04. ECHO is 5 V: use a voltage divider to 3.3 V!
LEFT_MOTOR = dict(forward=17, backward=27, enable=18)
RIGHT_MOTOR = dict(forward=22, backward=23, enable=13)
MOTOR_BACKEND = os.getenv("MOTOR_BACKEND", "gpio")  # "gpio" | "serial" | "none"
SERIAL_PORT = os.getenv("ESP32_PORT", "/dev/ttyUSB0")
BAUD_RATE = 115200
HARDWARE_DEFAULT = os.getenv("HARDWARE", "1") == "1"

# ---- camera ----
CAMERA_TYPE = os.getenv("CAMERA_TYPE", "auto")   # auto | picamera2 | usb
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
FRAME_W, FRAME_H = 640, 480
CAMERA_HFLIP = os.getenv("CAMERA_HFLIP", "0") == "1"
CAMERA_VFLIP = os.getenv("CAMERA_VFLIP", "0") == "1"
CALIB_FILE = Path(__file__).with_name("line_color.json")
CAL_BOX = (0.35, 0.78, 0.65, 0.95)

# ---- line detection / locking ----
ROI_TOP = 0.45
NUM_BANDS = 6
MIN_BAND_AREA = 200
MIN_BANDS = 2
MAX_LINE_WIDTH_FRAC = 0.30
FIRST_GATE_FRAC = 0.30
BAND_JUMP_FRAC = 0.15
RELOCK_AFTER_S = 0.5
DEFAULT_RANGES = [((0, 0, 0), (179, 255, 80))]   # black tape until you press 'c'

# ---- line control ----
KP, KD, KH = 1.2, 0.20, 0.8
IR_WEIGHT = 0.35
BASE_SPEED = 0.50
MIN_SPEED = 0.22
IR_ONLY_SPEED = 0.25
SEARCH_SPEED = 0.28
LOST_TIMEOUT_S = 1.0
MIN_DUTY = 0.25

# ---- ultrasonic / distance sensor ----
STOP_DISTANCE_CM = 20.0          # hard stop: speed -> 0.0
AVOID_TRIGGER_CM = 35.0          # start a swerve
SLOW_DISTANCE_CM = 45.0          # begin slowing: distance -> speed scaling starts here

# ---- YOLO vision ----
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolo11n.pt")
YOLO_IMGSZ = 320
YOLO_CONF = 0.40
VISION_STALE_S = 1.0             # ignore detections older than this
CORRIDOR_HALF_FRAC = 0.17        # half-width of the "in my way" corridor around the line
TRIGGER_BOTTOM_FRAC = 0.60       # object's bottom edge below this = close enough to matter
OBSTACLE_MIN_HEIGHT_PX = 80      # ...or tall enough in the frame

# ---- avoidance manoeuvre (timed, open loop: TUNE ON THE ROBOT) ----
AVOID_FWD = 0.18                 # forward component while swerving
AVOID_TURN = 0.45                # turn component while swerving (0..1)
TURN_OUT_S = 0.55                # swerve-out duration
PASS_S = 1.2                     # straight run past the object
PASS_SPEED = 0.35
TURN_BACK_S = 2 * TURN_OUT_S     # undo the swerve AND aim at the line (2x)
REJOIN_SPEED = 0.30
REJOIN_TIMEOUT_S = 4.0
REJOIN_CONFIRM_FRAMES = 3
AVOID_COOLDOWN_S = 1.5           # ignore vision triggers right after rejoining
MAX_REAVOID = 3

# ---- speed estimate (camera optical flow, approximate) ----
SPEED_M_PER_PX = 0.002
FLOW_ROI = (0.15, 0.55, 0.85, 0.97)
FLOW_MIN_FEATURES = 8


# =============================== DISTANCE TO SPEED ===========================
def calculate_speed_from_distance(dist_cm: float | None,
                                  base_speed: float = BASE_SPEED,
                                  min_speed: float = MIN_SPEED,
                                  stop_dist: float = STOP_DISTANCE_CM,
                                  slow_dist: float = SLOW_DISTANCE_CM) -> float:
    """Calculates output speed based on the distance reading from the sensor.

    - dist_cm is None: clear path -> base_speed
    - dist_cm <= stop_dist: obstacle too close -> 0.0 (stop)
    - dist_cm >= slow_dist: obstacle far enough -> base_speed
    - stop_dist < dist_cm < slow_dist: scales smoothly between min_speed and base_speed
    """
    if dist_cm is None:
        return float(base_speed)
    if dist_cm <= stop_dist:
        return 0.0
    if dist_cm >= slow_dist:
        return float(base_speed)

    # Linear interpolation between stop_dist and slow_dist
    ratio = (dist_cm - stop_dist) / (slow_dist - stop_dist)
    speed = min_speed + ratio * (base_speed - min_speed)
    return float(np.clip(speed, 0.0, base_speed))


# =============================== CAMERA ======================================
class Camera:
    def __init__(self, video: str | None = None):
        self.picam = None
        self.cap = None
        if video:
            self.cap = cv2.VideoCapture(video)
        else:
            if CAMERA_TYPE in ("auto", "picamera2"):
                try:
                    from libcamera import Transform
                    from picamera2 import Picamera2

                    self.picam = Picamera2()
                    cfg = self.picam.create_video_configuration(
                        main={"size": (FRAME_W, FRAME_H), "format": "RGB888"},
                        transform=Transform(hflip=CAMERA_HFLIP, vflip=CAMERA_VFLIP),
                    )
                    self.picam.configure(cfg)
                    self.picam.start()
                    time.sleep(0.5)
                    return
                except Exception as exc:
                    if CAMERA_TYPE == "picamera2":
                        raise
                    print(f"Picamera2 unavailable ({exc}); trying USB camera.")
                    self.picam = None
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open camera/video")

    def read(self):
        if self.picam is not None:
            # Picamera2's "RGB888" is already B,G,R in memory = OpenCV order. No conversion!
            return True, self.picam.capture_array("main")
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))
        if CAMERA_HFLIP:
            frame = cv2.flip(frame, 1)
        if CAMERA_VFLIP:
            frame = cv2.flip(frame, 0)
        return True, frame

    def close(self):
        if self.picam is not None:
            self.picam.stop()
            self.picam.close()
        if self.cap is not None:
            self.cap.release()


# =============================== YOLO DETECTOR ===============================
class Detector:
    """Runs YOLO in a background thread so the line follower never waits for inference."""

    def __init__(self, model_path: str):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self._lock = threading.Lock()
        self._frame = None
        self._boxes = []
        self._stamp = 0.0
        self.stopped = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, frame):
        with self._lock:
            self._frame = frame

    def latest(self):
        with self._lock:
            return list(self._boxes), self._stamp

    def _run(self):
        while not self.stopped:
            with self._lock:
                frame, self._frame = self._frame, None
            if frame is None:
                time.sleep(0.005)
                continue
            try:
                res = self.model.predict(source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF,
                                         verbose=False)[0]
                names = res.names
                boxes = []
                for b in res.boxes:
                    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                    boxes.append((x1, y1, x2, y2, str(names[int(b.cls[0])]), float(b.conf[0])))
            except Exception as exc:
                print(f"YOLO error: {exc}")
                time.sleep(0.2)
                continue
            with self._lock:
                self._boxes, self._stamp = boxes, time.monotonic()

    def close(self):
        self.stopped = True


def blocking_boxes(boxes, line: "LineResult", w, h):
    """Detections that sit in the corridor around the line, close enough to matter."""
    half = CORRIDOR_HALF_FRAC * w
    pts = sorted(line.points, key=lambda p: p[1])        # ascending y (far -> near)
    ys = [p[1] for p in pts]
    xs = [p[0] for p in pts]
    out = []
    for box in boxes:
        x1, y1, x2, y2 = box[:4]
        if not (y2 >= TRIGGER_BOTTOM_FRAC * h or (y2 - y1) >= OBSTACLE_MIN_HEIGHT_PX):
            continue
        lx = float(np.interp(y2, ys, xs)) if xs else w / 2.0
        if x2 >= lx - half and x1 <= lx + half:
            out.append(box)
    return out


def free_side(blocking, w):
    """+1 = swerve right, -1 = swerve left: toward the side with more free space."""
    x1 = min(b[0] for b in blocking)
    x2 = max(b[2] for b in blocking)
    return 1 if (w - x2) >= x1 else -1


# =============================== LINE TRACKER ================================
@dataclass
class LineResult:
    points: list
    error: float
    heading: float
    bands_found: int
    mask: np.ndarray


def build_ranges(hsv_median):
    h, s, v = [int(x) for x in hsv_median]
    if v < 90:
        return [((0, 0, 0), (179, min(255, s + 80), min(255, v + 45)))]
    if s < 50 and v > 150:
        return [((0, 0, max(0, v - 50)), (179, 60, 255))]
    s_lo, v_lo = max(40, s - 70), max(40, v - 80)
    lo_h, hi_h = h - 12, h + 12
    if lo_h < 0:
        return [((0, s_lo, v_lo), (hi_h, 255, 255)), ((180 + lo_h, s_lo, v_lo), (179, 255, 255))]
    if hi_h > 179:
        return [((lo_h, s_lo, v_lo), (179, 255, 255)), ((0, s_lo, v_lo), (hi_h - 180, 255, 255))]
    return [((lo_h, s_lo, v_lo), (hi_h, 255, 255))]


class LineTracker:
    def __init__(self):
        self.ranges = DEFAULT_RANGES
        self.calibrated = False
        if CALIB_FILE.exists():
            try:
                data = json.loads(CALIB_FILE.read_text())
                self.ranges = [(tuple(lo), tuple(hi)) for lo, hi in data["ranges"]]
                self.calibrated = True
                print(f"Loaded line colour from {CALIB_FILE.name}")
            except Exception as exc:
                print(f"Bad {CALIB_FILE.name} ({exc}); using default dark-line range.")
        else:
            print("No line colour calibrated yet: using black tape. "
                  "Put the robot on the line and press 'c' to calibrate.")
        self.lock_x: float | None = None
        self.last_seen = 0.0

    def calibrate(self, frame) -> str:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = CAL_BOX
        patch = frame[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
        ph, pw = patch.shape[:2]
        data = patch.reshape(-1, 3).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, _ = cv2.kmeans(data, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        labels = labels.reshape(ph, pw)
        centre = labels[:, int(pw * 0.45):int(pw * 0.55)]
        line_label = int(np.round(centre.mean()))
        pixels = patch[labels == line_label]
        med = np.median(cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3), axis=0)
        self.ranges = build_ranges(med)
        self.calibrated = True
        self.lock_x = None
        CALIB_FILE.write_text(json.dumps({"sample_hsv": med.tolist(), "ranges": self.ranges}))
        return f"Calibrated to HSV {med.astype(int).tolist()}, saved {CALIB_FILE.name}"

    def detect(self, frame) -> LineResult:
        h, w = frame.shape[:2]
        y0 = int(h * ROI_TOP)
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame[y0:], (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

        rh = mask.shape[0]
        band_h = rh // NUM_BANDS
        ref_x = self.lock_x if self.lock_x is not None else w / 2.0
        points = []
        for i in range(NUM_BANDS):
            b2 = rh - i * band_h
            b1 = b2 - band_h
            n, _, stats, cents = cv2.connectedComponentsWithStats(mask[b1:b2])
            limit = (BAND_JUMP_FRAC if points else FIRST_GATE_FRAC) * w
            best, best_d = None, 1e9
            for c in range(1, n):
                if stats[c, cv2.CC_STAT_AREA] < MIN_BAND_AREA:
                    continue
                if stats[c, cv2.CC_STAT_WIDTH] > MAX_LINE_WIDTH_FRAC * w:
                    continue
                d = abs(cents[c][0] - ref_x)
                if d < best_d:
                    best, best_d = c, d
            if best is not None and best_d <= limit:
                ref_x = float(cents[best][0])
                points.append((ref_x, y0 + (b1 + b2) / 2.0))

        now = time.monotonic()
        if len(points) < MIN_BANDS:
            if now - self.last_seen > RELOCK_AFTER_S:
                self.lock_x = None
            return LineResult(points, 0.0, 0.0, len(points), mask)

        self.lock_x = points[0][0]
        self.last_seen = now
        xs = np.array([p[0] for p in points])
        ys = np.array([p[1] for p in points])
        weights = np.linspace(1.0, 0.4, len(points))
        error = float(np.clip(np.average((xs - w / 2) / (w / 2), weights=weights), -1, 1))
        heading = 0.0
        if len(points) >= 3:
            heading = float(np.clip(-np.polyfit(ys, xs, 1)[0], -1, 1))
        return LineResult(points, error, heading, len(points), mask)


# =============================== SENSORS =====================================
def ir_error(ir):
    """IR (L,C,R) -> -1..1 lateral error, or None if no sensor sees the line."""
    if ir is None:
        return None
    left, centre, right = ir
    if left and centre and right:
        return 0.0
    if not (left or centre or right):
        return None
    return (right - left) / float(left + centre + right)


class Sensors:
    def __init__(self):
        self.ir = None
        self.us = None
        self._close = []
        try:
            from gpiozero import DigitalInputDevice
            self.ir = [DigitalInputDevice(p, pull_up=None, active_state=IR_HIGH_ON_LINE)
                       for p in IR_PINS]
            self._close += self.ir
            print(f"IR line sensors ready on GPIO {IR_PINS}")
        except Exception as exc:
            print(f"IR sensors unavailable: {exc}")
        try:
            from gpiozero import DistanceSensor
            from gpiozero.exc import DistanceSensorNoEcho
            warnings.filterwarnings("ignore", category=DistanceSensorNoEcho)
            self.us = DistanceSensor(echo=US_ECHO_PIN, trigger=US_TRIG_PIN,
                                     max_distance=2.0, queue_length=5)
            self._close.append(self.us)
            print(f"Ultrasonic ready (TRIG {US_TRIG_PIN}, ECHO {US_ECHO_PIN})")
        except Exception as exc:
            print(f"Ultrasonic unavailable: {exc}")

    def read(self):
        ir = tuple(int(d.value) for d in self.ir) if self.ir else None
        dist = None
        if self.us is not None:
            d = self.us.distance * 100.0
            dist = d if d < 199.0 else None
        return ir, dist

    def close(self):
        for dev in self._close:
            try:
                dev.close()
            except Exception:
                pass
        self._close = []
        self.ir = self.us = None


# =============================== MOTORS ======================================
class Drive:
    def __init__(self, backend: str):
        self.backend = backend
        self.left = self.right = self.ser = None
        self._last_serial = 0.0
        self.target_speed = 0.0
        if backend == "gpio":
            from gpiozero import Motor
            self.left = Motor(pwm=True, **LEFT_MOTOR)
            self.right = Motor(pwm=True, **RIGHT_MOTOR)
        elif backend == "serial":
            import serial
            self.ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.02, write_timeout=0.2)
            time.sleep(2.0)
        print(f"Motor backend: {backend}")

    @staticmethod
    def _duty(v):
        v = float(np.clip(v, -1, 1))
        if abs(v) < 0.02:
            return 0.0
        return np.sign(v) * (MIN_DUTY + (1 - MIN_DUTY) * abs(v))

    def read_serial_distance(self) -> float | None:
        """Read distance if reported by microcontroller over serial (e.g. 'DIST,28.5')."""
        if self.backend != "serial" or self.ser is None or not self.ser.is_open:
            return None
        try:
            while self.ser.in_waiting > 0:
                line = self.ser.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("DIST,"):
                    return float(line.split(",")[1])
        except Exception:
            pass
        return None

    def send_speed(self, speed: float):
        """Send target speed explicitly to the microcontroller via serial."""
        self.target_speed = float(speed)
        if self.backend == "serial" and self.ser is not None and self.ser.is_open:
            try:
                self.ser.write(f"SPEED,{self.target_speed:.2f}\n".encode("ascii"))
            except Exception as exc:
                print(f"Serial write error (SPEED): {exc}")

    def set(self, left, right, speed: float | None = None):
        """Set motor values and transmit commands + speed to the microcontroller."""
        l, r = self._duty(left), self._duty(right)
        if speed is not None:
            self.target_speed = float(speed)
        else:
            self.target_speed = float((abs(left) + abs(right)) / 2.0)

        if self.backend == "gpio":
            self.left.value = l
            self.right.value = r
        elif self.backend == "serial" and self.ser is not None and self.ser.is_open:
            now = time.monotonic()
            if now - self._last_serial > 0.05:
                # Transmits speed and drive commands to microcontroller
                msg = f"SPEED,{self.target_speed:.2f}\nDRIVE,{l:.2f},{r:.2f}\n"
                try:
                    self.ser.write(msg.encode("ascii"))
                    self._last_serial = now
                except Exception as exc:
                    print(f"Serial write error: {exc}")

    def stop(self):
        try:
            if self.backend == "gpio":
                self.left.stop()
                self.right.stop()
            elif self.backend == "serial" and self.ser is not None and self.ser.is_open:
                self.ser.write(b"SPEED,0.00\nSTOP\n")
        except Exception:
            pass

    def close(self):
        self.stop()
        for dev in (self.left, self.right):
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass
        if self.ser is not None and self.ser.is_open:
            self.ser.close()
        self.left = self.right = self.ser = None


class Hardware:
    """Owns sensors + motors so they can be switched fully OFF/ON at runtime."""

    def __init__(self, enabled: bool, dry_run: bool):
        self.dry_run = dry_run
        self.sensors: Sensors | None = None
        self.drive: Drive | None = None
        self.on = False
        if enabled:
            self.enable()
        else:
            print("Hardware OFF: camera-only mode (press 'h' to switch hardware on).")

    def enable(self) -> bool:
        if self.on:
            return True
        try:
            self.sensors = Sensors()
            self.drive = Drive("none" if self.dry_run else MOTOR_BACKEND)
            self.on = True
            print("Hardware ON.")
        except Exception as exc:
            print(f"Could not enable hardware ({exc}); staying in camera-only mode.")
            self.disable(quiet=True)
        return self.on

    def disable(self, quiet: bool = False):
        if self.drive is not None:
            self.drive.close()
        if self.sensors is not None:
            self.sensors.close()
        self.drive = self.sensors = None
        self.on = False
        if not quiet:
            print("Hardware OFF: motors stopped, pins released. Camera only.")

    def read(self):
        ir, dist = self.sensors.read() if self.sensors is not None else (None, None)
        # Fallback: check if distance was sent over serial from the microcontroller
        if dist is None and self.drive is not None:
            s_dist = self.drive.read_serial_distance()
            if s_dist is not None:
                dist = s_dist
        return ir, dist

    def set(self, left, right, speed=None):
        if self.drive is not None:
            self.drive.set(left, right, speed=speed)

    def send_speed(self, speed):
        if self.drive is not None:
            self.drive.send_speed(speed)


# =============================== LINE CONTROLLER =============================
class Follower:
    def __init__(self):
        self.reset()
        self.last_side = 1.0

    def reset(self):
        """Call when control returns after an avoidance manoeuvre."""
        self.prev_err = 0.0
        self.prev_t = None
        self.last_seen = time.monotonic()

    def update(self, line: LineResult, ir_err, dist_cm, obstacle_msg):
        """Returns (left, right, state, reason, steer, source)."""
        now = time.monotonic()
        dt = 0.03 if self.prev_t is None else max(1e-3, now - self.prev_t)
        self.prev_t = now

        if obstacle_msg:
            return 0.0, 0.0, "STOP", obstacle_msg, 0.0, "-"

        cam_ok = line.bands_found >= MIN_BANDS
        ir_ok = ir_err is not None

        if cam_ok and ir_ok:
            err, heading, source = (1 - IR_WEIGHT) * line.error + IR_WEIGHT * ir_err, line.heading, "camera+IR"
            speed_cap = BASE_SPEED
        elif cam_ok:
            err, heading, source, speed_cap = line.error, line.heading, "camera", BASE_SPEED
        elif ir_ok:
            err, heading, source, speed_cap = ir_err, 0.0, "IR only", IR_ONLY_SPEED
        else:
            if now - self.last_seen > LOST_TIMEOUT_S:
                return 0.0, 0.0, "STOP", "Line lost", 0.0, "-"
            s = SEARCH_SPEED * self.last_side
            return s, -s, "SEARCH", "Line lost, searching", 0.0, "-"

        self.last_seen = now
        if abs(err) > 0.05:
            self.last_side = 1.0 if err > 0 else -1.0

        d_err = (err - self.prev_err) / dt
        self.prev_err = err
        steer = float(np.clip(KP * err + KD * d_err + KH * heading, -1, 1))

        # Output speed calculation modulated by the distance sensor
        dist_speed = calculate_speed_from_distance(dist_cm, base_speed=speed_cap)
        if dist_speed <= 0.0:
            return 0.0, 0.0, "STOP", f"Obstacle at {dist_cm:.0f} cm", 0.0, "-"

        speed = max(MIN_SPEED, dist_speed * (1.0 - 0.55 * abs(steer)))

        reason = "Tracking"
        if dist_cm is not None and dist_cm < SLOW_DISTANCE_CM:
            reason = f"Slowing, obstacle {dist_cm:.0f} cm (speed={speed:.2f})"

        left = speed * (1 + steer)
        right = speed * (1 - steer)
        return float(np.clip(left, -1, 1)), float(np.clip(right, -1, 1)), "FOLLOW", reason, steer, source


# =============================== AVOIDANCE PLANNER ===========================
class Avoider:
    """Swerve around an object, then rejoin the line. Returns None while in TRACK."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "TRACK"
        self.t0 = 0.0
        self.side = 1                 # +1 swerve right, -1 swerve left
        self.attempts = 0
        self.cooldown_until = 0.0
        self.confirm = 0
        self.rejoin_started = False   # main clears tracker lock when this is set

    @property
    def active(self):
        return self.state != "TRACK"

    def _go(self, state, now):
        self.state, self.t0, self.confirm = state, now, 0
        if state == "REJOIN":
            self.rejoin_started = True

    @staticmethod
    def _mix(direction, fwd, turn):
        return (float(np.clip(fwd + turn * direction, -1, 1)),
                float(np.clip(fwd - turn * direction, -1, 1)))

    def _out(self, now):
        self._go("OUT", now)
        l, r = self._mix(self.side, AVOID_FWD, AVOID_TURN)
        return l, r, "AVOID-OUT", f"Swerving {'right' if self.side > 0 else 'left'}"

    def _retry(self, now, why):
        self.attempts += 1
        if self.attempts > MAX_REAVOID:
            self._go("GIVEUP", now)
            return 0.0, 0.0, "STOP", "Avoidance failed: waiting for clear path"
        return self._out(now)

    def step(self, now, vision_block, vision_side, us_near, us_stop, line_ok):
        s, el = self.state, now - self.t0

        if s == "TRACK":
            if not (us_near or (vision_block and now >= self.cooldown_until)):
                return None
            if vision_side is not None:
                self.side = vision_side
            self.attempts = 1
            return self._out(now)

        if s == "OUT":
            if el >= TURN_OUT_S:
                self._go("PASS", now)
            l, r = self._mix(self.side, AVOID_FWD, AVOID_TURN)
            return l, r, "AVOID-OUT", f"Swerving {'right' if self.side > 0 else 'left'}"

        if s == "PASS":
            if us_near:
                return self._retry(now, "still blocked")
            if el >= PASS_S:
                self._go("BACK", now)
            return PASS_SPEED, PASS_SPEED, "AVOID-PASS", "Passing object"

        if s == "BACK":
            if us_stop:
                return 0.0, 0.0, "STOP", "Obstacle while returning"
            if el >= TURN_BACK_S:
                self._go("REJOIN", now)
            l, r = self._mix(-self.side, AVOID_FWD, AVOID_TURN)
            return l, r, "AVOID-BACK", "Turning back toward line"

        if s == "REJOIN":
            if us_near:
                return self._retry(now, "blocked while rejoining")
            self.confirm = self.confirm + 1 if line_ok else 0
            if self.confirm >= REJOIN_CONFIRM_FRAMES:
                self.state = "TRACK"
                self.cooldown_until = now + AVOID_COOLDOWN_S
                self.attempts = 0
                return None
            if el >= REJOIN_TIMEOUT_S:
                self.state = "TRACK"                 # follower will search, then stop
                self.cooldown_until = now + AVOID_COOLDOWN_S
                self.attempts = 0
                return None
            return REJOIN_SPEED, REJOIN_SPEED, "REJOIN", "Looking for the line"

        # GIVEUP: wait until the way is clear
        if not us_near and not vision_block:
            self.state = "TRACK"
            self.cooldown_until = now + AVOID_COOLDOWN_S
            self.attempts = 0
            return None
        return 0.0, 0.0, "STOP", "Blocked: waiting for clear path"


# =============================== SPEED (CAMERA) ==============================
class SpeedEstimator:
    """Approximate forward speed from vertical optical flow of the floor texture."""

    def __init__(self):
        self.prev_gray = self.prev_pts = self.prev_t = None
        self.speed = None
        self._mask = None

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        now = time.monotonic()
        if self._mask is None or self._mask.shape != gray.shape:
            h, w = gray.shape
            x1, y1, x2, y2 = FLOW_ROI
            self._mask = np.zeros_like(gray)
            self._mask[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = 255

        if self.prev_gray is not None and self.prev_pts is not None and len(self.prev_pts) >= FLOW_MIN_FEATURES:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.prev_pts, None,
                                                  winSize=(21, 21), maxLevel=3)
            if nxt is not None and st is not None:
                good = st.reshape(-1) == 1
                if good.sum() >= FLOW_MIN_FEATURES:
                    old = self.prev_pts.reshape(-1, 2)[good]
                    new = nxt.reshape(-1, 2)[good]
                    flow = float(np.median(np.abs(new[:, 1] - old[:, 1])))
                    if flow < 0.2:
                        flow = 0.0
                    raw = flow * SPEED_M_PER_PX / max(1e-3, now - self.prev_t)
                    self.speed = raw if self.speed is None else 0.7 * self.speed + 0.3 * raw
        self.prev_gray, self.prev_t = gray, now
        self.prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01,
                                                minDistance=7, mask=self._mask, blockSize=7)
        return self.speed


# =============================== HUD =========================================
def draw_hud(img, line, ir, dist, state, reason, steer, source, speed, mode_text,
             calibrated, hw_on, left, right, boxes, blocking, vision_text, avoid_on,
             cmd_speed=0.0):
    h, w = img.shape[:2]
    y0 = int(h * ROI_TOP)
    cv2.line(img, (0, y0), (w, y0), (255, 220, 0), 1)
    cv2.line(img, (w // 2, y0), (w // 2, h), (255, 220, 0), 1)

    # corridor around the line (what counts as "in my way")
    lx = line.points[0][0] if line.points else w / 2
    half = int(CORRIDOR_HALF_FRAC * w)
    for x in (int(lx) - half, int(lx) + half):
        cv2.line(img, (x, y0), (x, h), (200, 200, 0), 1)

    # YOLO boxes
    for b in boxes:
        x1, y1, x2, y2, name, conf = b
        col = (0, 0, 255) if b in blocking else (0, 220, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"{name} {conf:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

    for i, (x, y) in enumerate(line.points):
        cv2.circle(img, (int(x), int(y)), 6, (0, 0, 255), -1)
        if i:
            cv2.line(img, (int(line.points[i - 1][0]), int(line.points[i - 1][1])),
                     (int(x), int(y)), (0, 200, 0), 2)
    cx1, cy1, cx2, cy2 = CAL_BOX
    cv2.rectangle(img, (int(w * cx1), int(h * cy1)), (int(w * cx2), int(h * cy2)), (255, 0, 255), 1)
    cv2.rectangle(img, (w // 2 - 100, 10), (w // 2 + 100, 24), (60, 60, 60), -1)
    cv2.rectangle(img, (w // 2, 10), (w // 2 + int(steer * 100), 24), (0, 200, 255), -1)
    for i, name in enumerate("LCR"):
        on = ir is not None and ir[i]
        col = (0, 255, 0) if on else (80, 80, 80)
        cv2.rectangle(img, (12 + i * 34, 12), (40 + i * 34, 36), col, -1 if on else 2)
        cv2.putText(img, name, (20 + i * 34, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if not hw_on:
        cv2.putText(img, "HW OFF", (118, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

    cv2.rectangle(img, (0, h - 82), (w, h), (20, 20, 20), -1)
    if state == "FOLLOW":
        colour = (0, 255, 0)
    elif state.startswith(("AVOID", "REJOIN", "SEARCH", "PAUSED")):
        colour = (0, 180, 255)
    else:
        colour = (0, 80, 255)
    cv2.putText(img, f"{mode_text} | {state}: {reason} [{source}]", (10, h - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
    d = "--" if dist is None else f"{dist:.0f} cm"
    cv2.putText(img, f"err={line.error:+.2f} head={line.heading:+.2f} steer={steer:+.2f} "
                     f"bands={line.bands_found}/{NUM_BANDS} dist={d}", (10, h - 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1)
    if not hw_on:
        s = "n/a (hardware off)"
    elif speed is None:
        s = "calculating"
    else:
        s = f"{speed:.2f} m/s (camera est.)"
    cv2.putText(img, f"Speed: {s} | {vision_text} | avoid {'ON' if avoid_on else 'OFF'}",
                (10, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1)
    hint = "SPACE start | h hardware | a avoid | c calibrate | q quit"
    if not calibrated:
        hint = "NOT CALIBRATED (black tape) - " + hint
    cv2.putText(img, hint, (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (0, 0, 255) if not calibrated else (200, 200, 200), 1)
    label = "Motor cmd L/R" if hw_on else "Vision output L/R (not sent)"
    cv2.putText(img, f"{label}: {left:+.2f} / {right:+.2f} | MCU Speed: {cmd_speed:.2f}", (10, 76),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)


# =============================== MAIN ========================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera-only", "--no-gpio", dest="camera_only", action="store_true",
                    help="hardware OFF: no GPIO, IR, ultrasonic or motors; camera + YOLO only")
    ap.add_argument("--dry-run", action="store_true", help="sensors on, motors never driven")
    ap.add_argument("--no-yolo", action="store_true", help="disable YOLO (ultrasonic-only avoidance)")
    ap.add_argument("--no-avoid", action="store_true", help="start with avoidance off (just stop)")
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--autostart", action="store_true", help="arm motors immediately (use with care)")
    ap.add_argument("--video", help="video file instead of the live camera")
    ap.add_argument("--debug", action="store_true", help="also show the line mask")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    hw_enabled = HARDWARE_DEFAULT and not args.camera_only
    camera = hardware = detector = None
    armed = args.autostart and hw_enabled
    avoid_on = not args.no_avoid
    if args.headless and not args.autostart and not args.dry_run and hw_enabled:
        print("Headless without --autostart: the robot will stay paused.")

    try:
        camera = Camera(args.video)
        hardware = Hardware(hw_enabled, args.dry_run)
        if not args.no_yolo:
            try:
                print(f"Loading YOLO model {YOLO_MODEL} ...")
                detector = Detector(YOLO_MODEL)
            except Exception as exc:
                print(f"YOLO unavailable ({exc}); continuing with ultrasonic-only obstacle checks.")
        tracker, follower, estimator, avoider = LineTracker(), Follower(), SpeedEstimator(), Avoider()
        near_count = stop_count = 0
        last_print, frames = 0.0, 0
        print("Running. SPACE arm | h hardware | a avoidance | c calibrate | q quit.")

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Camera frame unavailable; stopping.")
                break
            h, w = frame.shape[:2]
            now = time.monotonic()

            line = tracker.detect(frame)
            ir, dist = hardware.read()
            irerr = ir_error(ir)

            # Compute output speed directly modulated by the distance sensor
            dist_speed = calculate_speed_from_distance(dist)

            near_count = near_count + 1 if (dist is not None and dist <= AVOID_TRIGGER_CM) else 0
            stop_count = stop_count + 1 if (dist is not None and dist <= STOP_DISTANCE_CM) else 0
            us_near, us_stop = near_count >= 2, stop_count >= 2

            # ---- vision ----
            boxes, blocking, vision_text = [], [], "YOLO off"
            if detector is not None:
                detector.submit(frame)
                all_boxes, stamp = detector.latest()
                if stamp > 0 and now - stamp <= VISION_STALE_S:
                    boxes = all_boxes
                    blocking = blocking_boxes(boxes, line, w, h)
                    vision_text = f"YOLO {len(boxes)} obj, {len(blocking)} in path"
                else:
                    vision_text = "YOLO warming up/stale"
            vision_side = free_side(blocking, w) if blocking else None

            # ---- decide ----
            line_ok = line.bands_found >= MIN_BANDS or irerr is not None
            was_active = avoider.active
            res = avoider.step(now, bool(blocking), vision_side, us_near, us_stop, line_ok) if avoid_on else None
            if avoider.rejoin_started:
                tracker.lock_x = None              # allow re-acquiring the line anywhere
                avoider.rejoin_started = False

            if res is not None:
                left, right, state, reason = res
                steer = float(np.clip((left - right) / 2.0, -1, 1))
                source = "avoid"
            else:
                if was_active and not avoider.active:
                    follower.reset()               # fresh PD state after a manoeuvre
                msg = None
                if not avoid_on:
                    if us_stop:
                        msg = f"Obstacle {dist:.0f} cm"
                    elif blocking:
                        msg = f"Object ahead: {blocking[0][4]}"
                left, right, state, reason, steer, source = follower.update(line, irerr, dist, msg)

            # Determine the speed to send to the microcontroller
            if state == "STOP" or not armed:
                cmd_speed = 0.0
            else:
                # Forward speed, capped by the distance-based speed limit
                cmd_speed = min(dist_speed, float((abs(left) + abs(right)) / 2.0))

            # ---- output to hardware & microcontroller ----
            if hardware.on:
                mode_text = "DRY-RUN" if args.dry_run else "LIVE"
                if not armed:
                    avoider.reset()
                    left = right = 0.0
                    cmd_speed = 0.0
                    state, reason = "PAUSED", "press SPACE to start"
                hardware.set(left, right, speed=cmd_speed)
            else:
                mode_text = "CAMERA-ONLY (hardware OFF)"
                armed = False
                cmd_speed = 0.0

            speed = estimator.update(frame)

            annotated = frame.copy()
            draw_hud(annotated, line, ir, dist, state, reason, steer, source, speed, mode_text,
                     tracker.calibrated, hardware.on, left, right, boxes, blocking,
                     vision_text, avoid_on, cmd_speed=cmd_speed)
            if now - last_print >= 1.0:
                ds = "--" if dist is None else f"{dist:.0f}cm"
                print(f"{state:10s} | {reason} | {source} | err={line.error:+.2f} | IR={ir} | "
                      f"dist={ds} | MCU_spd={cmd_speed:.2f} | {vision_text} | L/R={left:.2f}/{right:.2f} | "
                      f"HW={'on' if hardware.on else 'off'}")
                last_print = now

            frames += 1
            if not args.headless:
                cv2.imshow("Line follower + avoidance", annotated)
                if args.debug:
                    cv2.imshow("Line mask", line.mask)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    if hardware.on:
                        armed = not armed
                        avoider.reset()
                        follower.reset()
                        print("ARMED" if armed else "PAUSED")
                    else:
                        print("Hardware is OFF: press 'h' to switch it on first.")
                if key == ord("h"):
                    armed = False
                    avoider.reset()
                    if hardware.on:
                        hardware.disable()
                    else:
                        hardware.enable()
                    near_count = stop_count = 0
                if key == ord("a"):
                    avoid_on = not avoid_on
                    avoider.reset()
                    print(f"Avoidance {'ON' if avoid_on else 'OFF (will stop for objects)'}")
                if key == ord("c"):
                    print(tracker.calibrate(frame))
            if args.max_frames and frames >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        if detector is not None:
            detector.close()
        if hardware is not None:
            hardware.disable(quiet=True)
        if camera is not None:
            camera.close()
        if not args.headless:
            cv2.destroyAllWindows()
        print("Shutdown complete, motors stopped.")


if __name__ == "__main__":
    main()