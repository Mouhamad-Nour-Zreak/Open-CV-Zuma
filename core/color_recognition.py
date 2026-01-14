import cv2 as cv
import numpy as np


class ColorClassifier:
    def __init__(self):
        self.colors = {
            "Red": ([0, 60, 40], [10, 255, 255]),
            "Red_Alt": ([170, 60, 40], [180, 255, 255]),
            "Blue": ([100, 40, 40], [135, 255, 255]),
            "Green": ([50, 40, 40], [85, 255, 255]),
            "Yellow": ([15, 60, 60], [45, 255, 255]),
            "Purple": ([135, 40, 40], [165, 255, 255]),
        }

        self.display_colors = {
            "Red": (0, 0, 255),
            "Blue": (255, 0, 0),
            "Green": (0, 255, 0),
            "Yellow": (0, 255, 255),
            "Purple": (255, 0, 255),
        }

    def validate_and_classify(self, frame, geometric_candidates):
        final_balls = []

        if frame is None or len(geometric_candidates) == 0:
            return final_balls

        hsv_frame = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        height, width = frame.shape[:2]

        for x, y, r in geometric_candidates:
            if x - r < 0 or y - r < 0 or x + r >= width or y + r >= height:
                continue

            roi_radius = int(r * 0.5)
            if roi_radius < 1:
                roi_radius = 1

            mask = np.zeros((height, width), dtype=np.uint8)
            cv.circle(mask, (x, y), roi_radius, 255, -1)

            mean_color = cv.mean(hsv_frame, mask=mask)[:3]
            h, s, v = mean_color

            ball_color = None

            for name, (lower, upper) in self.colors.items():
                target_name = "Red" if name == "Red_Alt" else name
                lower = np.array(lower)
                upper = np.array(upper)

                if (
                    (lower[0] <= h <= upper[0])
                    and (lower[1] <= s <= upper[1])
                    and (lower[2] <= v <= upper[2])
                ):
                    ball_color = target_name
                    break

            if ball_color is not None:
                final_balls.append(
                    {
                        "x": int(x),
                        "y": int(y),
                        "r": int(r),
                        "color_name": ball_color,
                        "display_color": self.display_colors.get(ball_color),
                    }
                )

        return final_balls
