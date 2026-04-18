import cv2
import mediapipe as mp
import math
from math_utils import Geometry3D
from renderer import ASCIIRenderer


class GestureTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=2
        )

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        h, w, _ = frame.shape
        state = {
            "hands_detected": 0,
            "morph": 0.0,
            "scale": 1.0,
            "rot_x": 0.0,
            "rot_y": 0.0,
        }

        if not results.multi_hand_landmarks:
            return state

        state["hands_detected"] = len(results.multi_hand_landmarks)
        centers = []
        openness_scores = []

        for hand_landmarks in results.multi_hand_landmarks:
            wrist = hand_landmarks.landmark[0]
            middle_tip = hand_landmarks.landmark[12]
            centers.append((wrist.x * w, wrist.y * h))

            dist = math.hypot((middle_tip.x - wrist.x), (middle_tip.y - wrist.y))
            openness = min(max((dist - 0.2) / 0.4, 0.0), 1.0)
            openness_scores.append(openness)

        avg_openness = sum(openness_scores) / len(openness_scores)
        state["morph"] = 1.0 - avg_openness

        if len(centers) == 2:
            dx, dy = centers[1][0] - centers[0][0], centers[1][1] - centers[0][1]
            state["scale"] = max(0.5, math.hypot(dx, dy) / 250.0)
            state["rot_y"], state["rot_x"] = dx * 0.0001, dy * 0.0001
        elif len(centers) == 1:
            state["rot_y"] = (centers[0][0] - w / 2) * 0.0002
            state["rot_x"] = (centers[0][1] - h / 2) * 0.0002

        return state


class ASCIISculptorApp:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.tracker = GestureTracker()
        self.geometry = Geometry3D(points_per_edge=10)
        self.renderer = ASCIIRenderer(self.width, self.height)

        # State
        self.current_morph, self.current_scale = 0.0, 1.0
        self.rot_x, self.rot_y = 0.0, 0.0
        self.vel_x, self.vel_y = 0.01, 0.01

    def run(self):
        print("Starting ASCII Sculptor... Press 'q' to exit.")
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            state = self.tracker.process_frame(frame)

            # Smooth state transitions
            if state["hands_detected"] > 0:
                self.current_morph += (state["morph"] - self.current_morph) * 0.1
                self.current_scale += (state["scale"] - self.current_scale) * 0.1
                self.vel_x, self.vel_y = state["rot_x"], state["rot_y"]
            else:
                self.vel_x *= 0.95
                self.vel_y *= 0.95

            self.rot_x += self.vel_x
            self.rot_y += self.vel_y

            # Pipeline
            points = self.geometry.get_morphed_points(self.current_morph)
            canvas = self.renderer.project_and_draw(
                points, self.rot_x, self.rot_y, self.current_scale
            )

            # UI Overlay
            ui_color = (0, 200, 0)
            cv2.putText(
                canvas,
                "[ OPEN PALMS ] -> Cube",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                ui_color,
                2,
            )
            cv2.putText(
                canvas,
                "[ CLOSE HANDS ] -> Sphere",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                ui_color,
                2,
            )
            cv2.putText(
                canvas,
                f"Tracking: {state['hands_detected']} hands",
                (20, self.height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (100, 100, 100),
                1,
            )

            cv2.imshow("ASCII Sculptor", canvas)
            if cv2.waitKey(1) & 0xFF in [27, ord("q")]:
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = ASCIISculptorApp()
    app.run()
