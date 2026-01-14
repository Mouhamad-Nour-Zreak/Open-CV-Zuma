import cv2 as cv

from core.window_detection import GameWindowDetector, runWindowDetection


def print_hsv_at_click(event, x, y, flags, param):
    if event != cv.EVENT_LBUTTONDOWN:
        return

    frame = param.get("frame") if isinstance(param, dict) else None
    if frame is None:
        return

    height, width = frame.shape[:2]
    if x < 0 or y < 0 or x >= width or y >= height:
        return

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    h, s, v = hsv[y, x]
    print(f"HSV at ({x}, {y}): {int(h)}, {int(s)}, {int(v)}")


if __name__ == "__main__":
    window_name = "HSV Picker"
    latest_frame = {"frame": None}

    detector = GameWindowDetector()

    cv.namedWindow(window_name, cv.WINDOW_NORMAL)
    cv.setMouseCallback(window_name, print_hsv_at_click, latest_frame)

    @runWindowDetection(detector)
    def processing_pipeline(frame):
        latest_frame["frame"] = frame
        cv.imshow(window_name, frame)

    processing_pipeline()
