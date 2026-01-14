import cv2 as cv
import math
from core.window_detection import GameWindowDetector, runWindowDetection
from core.ball_detection import BallDetector
from core.frog_detection import FrogDetector


def draw_results(frame, balls):
    if balls is None or len(balls) == 0:
        return frame

    for ball in balls:
        # BallDetector returns [x, y, r] in a numpy array
        x = int(ball[0])
        y = int(ball[1])
        r = int(ball[2])

        # Draw circle (Green)
        cv.circle(frame, (x, y), r, (0, 255, 0), 2)
        # Draw center (Red)
        cv.circle(frame, (x, y), 3, (0, 0, 255), -1)

    return frame


if __name__ == "__main__":
    game1 = "images/game_template.png"
    header1 = "images/header_template.png"
    game2 = "images/game_template_2.png"
    header2 = "images/header_template_2.png"
    window_detector = GameWindowDetector(game_path=game2 , template_path=header2)
    ball_detector = BallDetector()
    frog_detector = FrogDetector()
    ball_detector.init_tuner()

    print("System Running: Standard Ball Detection Mode")

    @runWindowDetection(window_detector)
    def processing_pipeline(frame):
        ball_detector.update_from_tuner()
        detected_balls = ball_detector.detect(frame)
        
        # 1. Try to track angle (Fast)
        frog_angle = frog_detector.get_angle(frame)
        
        # 2. If tracking failed (or first run), find position (Slow)
        if frog_angle is None:
            frog_detector.detect_position(frame)

        # 3. Visualization
        if frog_detector.last_position:
            cx, cy = frog_detector.last_position
            # Draw circle around frog
            cv.circle(frame, (cx, cy), 20, (255, 0, 0), 2)
            
            # Visualize Angle
            if frog_detector.last_angle is not None:
                angle_rad = math.radians(frog_detector.last_angle)
                end_x = int(cx + 40 * math.cos(angle_rad))
                end_y = int(cy + 40 * math.sin(angle_rad))
                cv.line(frame, (cx, cy), (end_x, end_y), (0, 0, 255), 2)
            
        output_frame = draw_results(frame, detected_balls)

        # Display main output
        cv.imshow("Zuma Vision Bot", output_frame)

    processing_pipeline()
