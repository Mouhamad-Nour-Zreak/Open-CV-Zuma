import cv2 as cv
from core.window_detection import GameWindowDetector, runWindowDetection
from core.ball_detection import BallDetector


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
    window_detector = GameWindowDetector()
    ball_detector = BallDetector()
    # ball_detector.init_tuner()

    print("System Running: Standard Ball Detection Mode")

    @runWindowDetection(window_detector)
    def processing_pipeline(frame):
        ball_detector.update_from_tuner()
        detected_balls = ball_detector.detect(frame)
        output_frame = draw_results(frame, detected_balls)
        
        # Display main output
        cv.imshow("Zuma Vision Bot", output_frame)

    processing_pipeline()
