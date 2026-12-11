from collections import deque
import statistics
import threading
import time
import cv2
import numpy as np
from ultralytics import YOLO

# ==============================================================================
# CONFIGURATION & TUNING
# ==============================================================================
USE_REAL_HARDWARE = False  # Set to True on Raspberry Pi 5
SHOW_GUI = True           # Set to False when running headless over SSH / Wi-Fi

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
MODEL_IMG_SIZE = 320
MODEL_CONFIDENCE = 0.40

# Navigation Thresholds
EMERGENCY_STOP_DIST_CM = 20.0
OBSTACLE_MIN_HEIGHT_PX = 80  # Filter out tiny distant objects
COMMAND_HOLD_SECONDS = 0.15  # Prevents motor twitching


# ==============================================================================
# ZERO-LATENCY THREADED CAMERA
# ==============================================================================
class ThreadedCamera:
    """Continuously grabs frames in a background thread to eliminate video buffer lag."""
    def __init__(self, src=0, width=640, height=480):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ret, self.frame = self.cap.read()
        self.stopped = False;
        
        if not self.cap.isOpened():
            raise RuntimeError("Could not open camera")

        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                self.ret, self.frame = ret, frame

    def read(self):
        return self.ret, self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()


# ==============================================================================
# HARDWARE SENSORS & ACTUATORS
# ==============================================================================
if USE_REAL_HARDWARE:
    from gpiozero import DistanceSensor, LineSensor, Motor

    ultrasonic = DistanceSensor(echo=24, trigger=23, max_distance=2.0)
    ir_left = LineSensor(17)
    ir_right = LineSensor(27)
    motor_left = Motor(forward=5, backward=6)
    motor_right = Motor(forward=13, backward=19)

# Rolling buffer to reject ultrasonic sound bounce glitches
ultrasonic_history = deque(maxlen=5)


def get_filtered_distance():
    """Returns median ultrasonic distance to filter out electrical/acoustic noise."""
    if not USE_REAL_HARDWARE:
        return 100.0  # Simulated clear distance (100 cm)

    raw_dist = ultrasonic.distance * 100.0
    # Discard impossible readings
    if 2.0 <= raw_dist <= 250.0:
        ultrasonic_history.append(raw_dist)

    if ultrasonic_history:
        return statistics.median(ultrasonic_history)
    return 100.0


def execute_rover_command(command, speed=0.5):
    """Sends PWM motor commands on the Raspberry Pi 5."""
    if not USE_REAL_HARDWARE:
        return

    if command == "FORWARD":
        motor_left.forward(speed)
        motor_right.forward(speed)
    elif command == "STEER_LEFT":
        motor_left.backward(speed * 0.4)
        motor_right.forward(speed * 0.8)
    elif command == "STEER_RIGHT":
        motor_left.forward(speed * 0.8)
        motor_right.backward(speed * 0.4)
    elif command == "REVERSE":
        motor_left.backward(speed * 0.5)
        motor_right.backward(speed * 0.5)
    elif command == "STOP":
        motor_left.stop()
        motor_right.stop()


# ==============================================================================
# DECISION / PATH PLANNING
# ==============================================================================
def plan_rover_action(distance_cm, ir_l, ir_r, visual_boxes, width):
    # Priority 1: Emergency stop
    if distance_cm < EMERGENCY_STOP_DIST_CM:
        return "STOP", f"EMERGENCY: Obstacle at {distance_cm:.1f}cm"

    # Priority 2: Line tracking
    if ir_l and not ir_r:
        return "STEER_RIGHT", "IR: Correcting Right"
    if ir_r and not ir_l:
        return "STEER_LEFT", "IR: Correcting Left"
    if ir_l and ir_r:
        return "STOP", "IR: Boundary Stop"

    # Priority 3: Vision (3-Zone steering)
    left_bound = width // 3
    right_bound = 2 * left_bound

    center_blocked = False
    left_blocked = False
    right_blocked = False

    for x1, y1, x2, y2 in visual_boxes:
        h = y2 - y1
        cx = (x1 + x2) // 2

        if h > OBSTACLE_MIN_HEIGHT_PX:
            if cx < left_bound:
                left_blocked = True
            elif cx > right_bound:
                right_blocked = True
            else:
                center_blocked = True

    if center_blocked:
        if not left_blocked:
            return "STEER_LEFT", "Vision: Center blocked -> Divert Left"
        elif not right_blocked:
            return "STEER_RIGHT", "Vision: Center blocked -> Divert Right"
        return "STOP", "Vision: Surrounded by obstacles"
    elif left_blocked and not right_blocked:
        return "STEER_RIGHT", "Vision: Left side crowded"
    elif right_blocked and not left_blocked:
        return "STEER_LEFT", "Vision: Right side crowded"

    return "FORWARD", "Path Clear: Full Ahead"


# ==============================================================================
# MAIN LOOP
# ==============================================================================
def main():
    print("Initializing zero-latency threaded camera...")
    camera = ThreadedCamera(src=0, width=CAMERA_WIDTH, height=CAMERA_HEIGHT)

    print("Loading YOLO model...")
    model = YOLO("yolo11n.pt")
    print("Rover Autonomous System Ready!")

    current_action = "STOP"
    last_command_time = 0.0
    prev_fps_time = time.time()

    try:
        while True:
            ret, frame = camera.read()
            if not ret or frame is None:
                continue

            height, width, _ = frame.shape

            # 1. Read Filtered Sensors
            distance_cm = get_filtered_distance()
            ir_l = ir_left.is_active if USE_REAL_HARDWARE else False
            ir_r = ir_right.is_active if USE_REAL_HARDWARE else False

            # 2. Vision Detection
            results = model.predict(source=frame, imgsz=MODEL_IMG_SIZE, conf=MODEL_CONFIDENCE, verbose=False)
            result = results[0]

            detected_boxes = [tuple(map(int, b.xyxy[0])) for b in result.boxes]

            # 3. Decision
            raw_action, reason = plan_rover_action(distance_cm, ir_l, ir_r, detected_boxes, width)

            # 4. Debounce / Anti-Jitter Filter
            now = time.time()
            # Emergency stops happen immediately; turns/forwards wait for minimum hold time
            if raw_action == "STOP" or (now - last_command_time > COMMAND_HOLD_SECONDS):
                if raw_action != current_action:
                    current_action = raw_action
                    last_command_time = now
                    execute_rover_command(current_action)

            # 5. Visual HUD (if enabled)
            if SHOW_GUI:
                annotated = result.plot()
                left_x = width // 3
                right_x = 2 * left_x

                # Zone lines
                cv2.line(annotated, (left_x, 0), (left_x, height), (255, 255, 0), 2)
                cv2.line(annotated, (right_x, 0), (right_x, height), (255, 255, 0), 2)

                # Info banner
                cv2.rectangle(annotated, (0, height - 60), (width, height), (25, 25, 25), -1)
                color = (0, 255, 0) if current_action == "FORWARD" else (0, 0, 255) if current_action == "STOP" else (0, 165, 255)
                cv2.putText(annotated, f"ACT: {current_action}", (15, height - 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(annotated, f"{reason} | {distance_cm:.0f}cm", (15, height - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                # FPS
                fps = 1 / (now - prev_fps_time) if (now - prev_fps_time) > 0 else 0
                prev_fps_time = now
                cv2.putText(annotated, f"FPS: {fps:.1f}", (width - 120, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow("Autonomous Rover", annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

    finally:
        execute_rover_command("STOP")
        camera.stop()
        cv2.destroyAllWindows()
        print("System shutdown safely.")


if __name__ == "__main__":
    main()