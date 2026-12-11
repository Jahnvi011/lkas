#!/usr/bin/env python3
"""Autonomous Rover Master Controller (main.py).

Unifies all 4 autonomous rover subsystems into a single modular architecture:
  [1] PATH_FOLLOW   (from path.py): Single-line tracking + YOLO swerve-and-rejoin + speed control
  [2] LANE_KEEP     (from lkas code.py): Dual-lane road tracking (Canny + Hough) with steering angle
  [3] ZONE_NAV      (from pathplanning.py): Line-free 3-zone open-field obstacle avoidance
  [4] OBJECT_DETECT (from obj detect): Standalone YOLO object recognition & inspection mode

Features:
- Single camera instance: Prevents device conflict errors (OpenCV camera lock).
- Single YOLO model: Prevents running out of RAM / VRAM by sharing one detector.
- Unified Serial Interface: Transmits SPEED, DRIVE, and STEER angles to the ESP32/microcontroller.
- On-the-fly Mode Switching: Press keys '1', '2', '3', or '4' while running.

Usage:
  python main.py                     # Starts with default Mode 1 (PATH_FOLLOW)
  python main.py --mode lkas         # Starts directly in LKAS mode
  python main.py --mode zone         # Starts in Zone Navigation mode
  python main.py --mode detect       # Starts in Object Detection mode
  python main.py --dry-run           # Sensors on, motors never driven
"""

import argparse
import os
import sys
import threading
import time
import cv2
import numpy as np

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
FRAME_W, FRAME_H = 640, 480
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL", "yolo11n.pt")
YOLO_CONF = 0.40
YOLO_IMGSZ = 320

# Microcontroller / Hardware
SERIAL_PORT = os.getenv("ESP32_PORT", "COM5")
BAUD_RATE = 115200
BASE_SPEED = 0.50
MIN_SPEED = 0.22
STOP_DIST_CM = 20.0
SLOW_DIST_CM = 45.0
AVOID_TRIGGER_CM = 35.0

# LKAS Settings
KP_DEG_PER_PIXEL = 0.5
MAX_STEERING_DEG = 30.0
LKAS_ALPHA = 0.2


# ==============================================================================
# UNIFIED HARDWARE INTERFACE (SERIAL & SENSORS)
# ==============================================================================
class UnifiedHardware:
    """Manages Serial communication to ESP32 / Arduino and GPIO sensors."""

    def __init__(self, port=SERIAL_PORT, baud=BAUD_RATE, dry_run=False):
        self.dry_run = dry_run
        self.ser = None
        self._last_serial = 0.0
        self.current_speed = 0.0
        self.us_sensor = None
        self.ir_sensors = None

        # Attempt Serial connection to ESP32 / Microcontroller
        try:
            import serial
            self.ser = serial.Serial(port, baud, timeout=0.05, write_timeout=0.2)
            time.sleep(1.5)
            print(f"[HW] Microcontroller connected on {port}")
        except Exception as exc:
            print(f"[HW] Serial not available ({exc}). Running in simulated hardware mode.")

        # Attempt GPIO initialization if running on Raspberry Pi
        try:
            from gpiozero import DistanceSensor, DigitalInputDevice
            self.us_sensor = DistanceSensor(echo=25, trigger=24, max_distance=2.0)
            self.ir_sensors = [DigitalInputDevice(p) for p in (5, 6, 16)]
            print("[HW] Raspberry Pi GPIO sensors initialized.")
        except Exception:
            pass

    def read_distance(self) -> float | None:
        """Reads distance in cm from either GPIO ultrasonic or Serial telemetry."""
        if self.us_sensor is not None:
            try:
                d = self.us_sensor.distance * 100.0
                return d if d < 200.0 else None
            except Exception:
                pass
        # Fallback: check if microcontroller reported distance over serial
        if self.ser is not None and self.ser.is_open:
            try:
                while self.ser.in_waiting > 0:
                    line = self.ser.readline().decode("ascii", errors="ignore").strip()
                    if line.startswith("DIST,"):
                        return float(line.split(",")[1])
            except Exception:
                pass
        return None

    def send_drive(self, left: float, right: float, speed: float = 0.0):
        """Sends drive commands to motors."""
        if self.dry_run or self.ser is None or not self.ser.is_open:
            return
        now = time.monotonic()
        if now - self._last_serial > 0.05:
            try:
                cmd = f"SPEED,{speed:.2f}\nDRIVE,{left:.2f},{right:.2f}\n"
                self.ser.write(cmd.encode("ascii"))
                self._last_serial = now
            except Exception:
                pass

    def send_steering_deg(self, deg: float, speed: float = 0.0):
        """Sends steering angle in degrees (for LKAS / servo)."""
        if self.dry_run or self.ser is None or not self.ser.is_open:
            return
        now = time.monotonic()
        if now - self._last_serial > 0.05:
            try:
                cmd = f"STEER,{deg:.2f}\nSPEED,{speed:.2f}\n"
                self.ser.write(cmd.encode("ascii"))
                self._last_serial = now
            except Exception:
                pass

    def stop(self):
        if self.ser is not None and self.ser.is_open:
            try:
                self.ser.write(b"SPEED,0.00\nSTOP\n")
            except Exception:
                pass

    def close(self):
        self.stop()
        if self.ser is not None and self.ser.is_open:
            self.ser.close()


# ==============================================================================
# SHARED THREADED YOLO DETECTOR
# ==============================================================================
class SharedYOLO:
    """Asynchronous YOLO detector so video processing never stutters."""

    def __init__(self, model_path=YOLO_MODEL_PATH):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self._lock = threading.Lock()
        self._frame = None
        self.boxes = []
        self.detected_names = []
        self.latest_stamp = 0.0
        self.stopped = False
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def submit(self, frame):
        with self._lock:
            self._frame = frame

    def get_results(self):
        with self._lock:
            return list(self.boxes), list(self.detected_names), self.latest_stamp

    def _worker(self):
        while not self.stopped:
            with self._lock:
                frame, self._frame = self._frame, None
            if frame is None:
                time.sleep(0.005)
                continue
            try:
                res = self.model.predict(source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
                boxes = []
                names = []
                for b in res.boxes:
                    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                    cls_name = str(res.names[int(b.cls[0])])
                    conf = float(b.conf[0])
                    boxes.append((x1, y1, x2, y2, cls_name, conf))
                    names.append(f"{cls_name} ({conf:.0%})")
                with self._lock:
                    self.boxes = boxes
                    self.detected_names = names
                    self.latest_stamp = time.monotonic()
            except Exception:
                time.sleep(0.1)

    def close(self):
        self.stopped = True


# ==============================================================================
# SUBSYSTEM MODULE 1: LINE TRACKER + SWERVE AVOIDANCE (From path.py)
# ==============================================================================
class PathFollowerModule:
    """Single-line tracking + swerve-and-rejoin state machine."""

    def __init__(self):
        self.ranges = [((0, 0, 0), (179, 255, 80))]  # Default black tape
        self.state = "TRACK"
        self.t0 = 0.0
        self.side = 1
        self.prev_err = 0.0
        self.prev_t = None

    def calculate_speed(self, dist_cm: float | None) -> float:
        if dist_cm is None:
            return BASE_SPEED
        if dist_cm <= STOP_DIST_CM:
            return 0.0
        if dist_cm >= SLOW_DIST_CM:
            return BASE_SPEED
        ratio = (dist_cm - STOP_DIST_CM) / (SLOW_DIST_CM - STOP_DIST_CM)
        return float(np.clip(MIN_SPEED + ratio * (BASE_SPEED - MIN_SPEED), 0.0, BASE_SPEED))

    def detect_line(self, frame):
        h, w = frame.shape[:2]
        y0 = int(h * 0.45)
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame[y0:], (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))

        # Bottom band centroid
        rh = mask.shape[0]
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask[rh // 2 :])
        line_x = None
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] > 200:
                line_x = float(cents[i][0])
                break

        err = 0.0 if line_x is None else float(np.clip((line_x - w / 2) / (w / 2), -1, 1))
        return err, line_x is not None

    def process(self, frame, dist_cm, boxes):
        h, w = frame.shape[:2]
        now = time.monotonic()
        err, line_found = self.detect_line(frame)
        target_speed = self.calculate_speed(dist_cm)

        # Check for obstacles in corridor
        blocking = False
        corridor_half = 0.18 * w
        for x1, y1, x2, y2, _, _ in boxes:
            if y2 >= 0.55 * h and (x2 >= w / 2 - corridor_half and x1 <= w / 2 + corridor_half):
                blocking = True
                break

        us_near = dist_cm is not None and dist_cm <= AVOID_TRIGGER_CM

        # State machine
        if self.state == "TRACK":
            if blocking or us_near:
                self.state = "AVOID_OUT"
                self.t0 = now
                self.side = -1 if (w - (x2 if blocking else w / 2)) < (x1 if blocking else 0) else 1
            else:
                steer = float(np.clip(1.2 * err, -1, 1))
                speed = max(0.0, target_speed * (1.0 - 0.5 * abs(steer)))
                l, r = speed * (1 + steer), speed * (1 - steer)
                return l, r, target_speed, f"TRACK (err={err:+.2f})"

        el = now - self.t0
        if self.state == "AVOID_OUT":
            if el >= 0.6:
                self.state = "AVOID_PASS"
                self.t0 = now
            return 0.18 + 0.45 * self.side, 0.18 - 0.45 * self.side, target_speed, "AVOID: Swerving"

        if self.state == "AVOID_PASS":
            if el >= 1.2:
                self.state = "AVOID_BACK"
                self.t0 = now
            return 0.35, 0.35, target_speed, "AVOID: Passing"

        if self.state == "AVOID_BACK":
            if el >= 1.2 or line_found:
                self.state = "TRACK"
            return 0.18 - 0.45 * self.side, 0.18 + 0.45 * self.side, target_speed, "AVOID: Returning"

        return 0.0, 0.0, 0.0, "STOP"


# ==============================================================================
# SUBSYSTEM MODULE 2: DUAL-LANE KEEPING ASSIST (From lkas code.py)
# ==============================================================================
class LaneKeepingModule:
    """Canny edge + Hough transform lane detector with degree steering output."""

    def __init__(self):
        self.smoothed_error = 0.0

    def process(self, frame):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        # Trapezoid ROI
        mask = np.zeros_like(edges)
        poly = np.array([[(0, h - 1), (w - 1, h - 1), (int(w * 0.65), int(h * 0.50)), (int(w * 0.35), int(h * 0.50))]], dtype=np.int32)
        cv2.fillPoly(mask, poly, 255)
        roi_edges = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(roi_edges, 1, np.pi / 180, 40, minLineLength=40, maxLineGap=30)
        left_pts, right_pts = [], []
        if lines is not None:
            for l in lines:
                x1, y1, x2, y2 = l.reshape(4)
                if x1 == x2:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if abs(slope) < 0.4:
                    continue
                if slope < 0:
                    left_pts.extend([(x1, y1), (x2, y2)])
                else:
                    right_pts.extend([(x1, y1), (x2, y2)])

        steering_deg = 0.0
        status = "LKAS: Searching lanes"

        if left_pts and right_pts:
            try:
                left_fit = np.polyfit([p[0] for p in left_pts], [p[1] for p in left_pts], 1)
                right_fit = np.polyfit([p[0] for p in right_pts], [p[1] for p in right_pts], 1)
                y_pos = int(h * 0.80)
                lx = int((y_pos - left_fit[1]) / left_fit[0])
                rx = int((y_pos - right_fit[1]) / right_fit[0])

                if 0 <= lx < rx < w:
                    lane_center = (lx + rx) / 2.0
                    raw_err = lane_center - (w / 2.0)
                    self.smoothed_error = LKAS_ALPHA * raw_err + (1.0 - LKAS_ALPHA) * self.smoothed_error
                    steering_deg = float(np.clip(KP_DEG_PER_PIXEL * self.smoothed_error, -MAX_STEERING_DEG, MAX_STEERING_DEG))
                    status = f"LKAS: Steer {steering_deg:+.1f} deg"
            except Exception:
                pass

        return steering_deg, status


# ==============================================================================
# SUBSYSTEM MODULE 3: 3-ZONE OPEN FIELD AVOIDANCE (From pathplanning.py)
# ==============================================================================
class ZoneNavModule:
    """Open-field 3-Zone (Left / Center / Right) obstacle evasion."""

    def process(self, frame, dist_cm, boxes):
        w = frame.shape[1]
        if dist_cm is not None and dist_cm < STOP_DIST_CM:
            return 0.0, 0.0, 0.0, f"EMERGENCY STOP: {dist_cm:.0f}cm"

        left_b = w // 3
        right_b = 2 * left_b
        c_block, l_block, r_block = False, False, False

        for x1, y1, x2, y2, _, _ in boxes:
            cx = (x1 + x2) // 2
            if cx < left_b:
                l_block = True
            elif cx > right_b:
                r_block = True
            else:
                c_block = True

        speed = BASE_SPEED
        if c_block:
            if not l_block:
                return -speed * 0.4, speed * 0.8, speed, "ZONE: Steer Left"
            elif not r_block:
                return speed * 0.8, -speed * 0.4, speed, "ZONE: Steer Right"
            return 0.0, 0.0, 0.0, "ZONE: Blocked all fronts"
        elif l_block and not r_block:
            return speed * 0.8, -speed * 0.4, speed, "ZONE: Divert Right"
        elif r_block and not l_block:
            return -speed * 0.4, speed * 0.8, speed, "ZONE: Divert Left"

        return speed, speed, speed, "ZONE: Path Clear"


# ==============================================================================
# MASTER RUNNER & UI
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Master Autonomous Rover Controller")
    parser.add_argument("--mode", choices=["follow", "lkas", "zone", "detect"], default="follow",
                        help="Initial operating mode (follow, lkas, zone, detect)")
    parser.add_argument("--dry-run", action="store_true", help="Sensors on, motors never driven")
    parser.add_argument("--headless", action="store_true", help="Run without graphical display")
    args = parser.parse_args()

    mode_map = {"follow": 1, "lkas": 2, "zone": 3, "detect": 4}
    active_mode = mode_map[args.mode]

    print("==================================================")
    print("   AUTONOMOUS ROVER MASTER CONTROLLER (main.py)   ")
    print("==================================================")
    print("MODES: [1] Path Follower  [2] Lane Keeping (LKAS)")
    print("       [3] Zone Avoidance [4] Object Inspection   ")
    print("KEYS : '1','2','3','4' switch modes | SPACE arm/pause | 'q' quit")
    print("--------------------------------------------------")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        print(f"Error: Could not open camera {CAMERA_INDEX}")
        sys.exit(1)

    hw = UnifiedHardware(dry_run=args.dry_run)
    yolo = SharedYOLO()

    # Subsystems
    mod_follow = PathFollowerModule()
    mod_lkas = LaneKeepingModule()
    mod_zone = ZoneNavModule()

    armed = False
    fps_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            h, w = frame.shape[:2]
            yolo.submit(frame)
            boxes, names, _ = yolo.get_results()
            dist_cm = hw.read_distance()

            # Execute active subsystem
            status_text = ""
            left, right, speed = 0.0, 0.0, 0.0

            if active_mode == 1:  # PATH_FOLLOW
                left, right, speed, status_text = mod_follow.process(frame, dist_cm, boxes)
                if armed:
                    hw.send_drive(left, right, speed=speed)

            elif active_mode == 2:  # LANE_KEEP
                steer_deg, status_text = mod_lkas.process(frame)
                speed = BASE_SPEED
                if armed:
                    hw.send_steering_deg(steer_deg, speed=speed)

            elif active_mode == 3:  # ZONE_NAV
                left, right, speed, status_text = mod_zone.process(frame, dist_cm, boxes)
                if armed:
                    hw.send_drive(left, right, speed=speed)

            elif active_mode == 4:  # OBJECT_DETECT
                status_text = f"DETECT: {', '.join(names[:3])}" if names else "DETECT: Scanning..."
                left, right, speed = 0.0, 0.0, 0.0

            if not armed:
                hw.stop()
                status_text = f"[PAUSED] {status_text} (Press SPACE to Arm)"

            # HUD Rendering
            if not args.headless:
                annotated = frame.copy()
                # Draw YOLO boxes
                for x1, y1, x2, y2, name, conf in boxes:
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 255), 2)
                    cv2.putText(annotated, f"{name} {conf:.2f}", (x1, max(15, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)

                # Info banner
                mode_names = {1: "1:PATH_FOLLOW", 2: "2:LANE_KEEP", 3: "3:ZONE_NAV", 4: "4:OBJECT_DETECT"}
                banner_color = (0, 180, 0) if armed else (0, 0, 180)
                cv2.rectangle(annotated, (0, h - 50), (w, h), (20, 20, 20), -1)
                cv2.putText(annotated, f"MODE: {mode_names[active_mode]} | {status_text}", (10, h - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

                dist_str = f"{dist_cm:.0f}cm" if dist_cm is not None else "--"
                cv2.putText(annotated, f"Dist: {dist_str} | Speed: {speed:.2f} | Armed: {armed}",
                            (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

                now = time.time()
                fps = 1.0 / (now - fps_time) if (now - fps_time) > 0 else 0
                fps_time = now
                cv2.putText(annotated, f"FPS: {fps:.1f}", (w - 100, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

                cv2.imshow("Rover Master Controller", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    armed = not armed
                    print(f"[STATUS] Rover {'ARMED' if armed else 'PAUSED'}")
                elif key == ord("1"):
                    active_mode = 1
                    print("[MODE] Switched to 1: PATH_FOLLOW")
                elif key == ord("2"):
                    active_mode = 2
                    print("[MODE] Switched to 2: LANE_KEEP (LKAS)")
                elif key == ord("3"):
                    active_mode = 3
                    print("[MODE] Switched to 3: ZONE_NAV")
                elif key == ord("4"):
                    active_mode = 4
                    print("[MODE] Switched to 4: OBJECT_DETECT")

    finally:
        hw.close()
        cap.release()
        yolo.close()
        cv2.destroyAllWindows()
        print("System safely shut down.")


if __name__ == "__main__":
    main()
