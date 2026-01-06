import cv2 as cv
from core.window_detection import GameWindowDetector, runWindowDetection
from core.ball_detection import BallDetector
from core.color_recognition import ColorClassifier


def draw_results(frame, labeled_balls):
    for ball in labeled_balls:
        x, y, r = ball["x"], ball["y"], ball["r"]
        color_name = ball["color_name"]
        disp_color = ball["display_color"]

        cv.circle(frame, (x, y), r, (255, 255, 255), 2)
        cv.circle(frame, (x, y), 2, disp_color, 3)
        cv.putText(
            frame,
            color_name,
            (x - 15, y - r - 5),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            disp_color,
            2,
        )
    return frame


def main_loop(detector):
    ball_detector = BallDetector()
    color_classifier = ColorClassifier()

    print("System Running: Geometric Consensus + Color Validation Mode")

    while True:
        if detector.game_area is not None:
            if not detector.track_window():
                detector.game_area = None

        if detector.game_area is None:
            if detector.find_game_container():
                print(f"Locked! Scale: {detector.game_area['scale']:.2f}")

        frame = detector.get_normalized_frame()

        if frame is not None:
            # 1. المرحلة الهندسية: التقاط + عزل الشواذ بالحجم
            size_filtered_circles = ball_detector.detect(frame)

            # 2. المرحلة اللونية: مطابقة مع المراجع + عزل الشواذ باللون
            final_balls = color_classifier.validate_and_classify(
                frame, size_filtered_circles
            )

            # 3. الرسم النهائي
            output = draw_results(frame, final_balls)
            cv.imshow("Zuma Vision Bot", output)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break

    cv.destroyAllWindows()


if __name__ == "__main__":
    detector = GameWindowDetector()
    main_loop(detector)
