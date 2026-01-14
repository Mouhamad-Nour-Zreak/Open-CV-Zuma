import cv2 as cv
import numpy as np

class ColorClassifier:
    def __init__(self):
        # STRATEGY: High Saturation & High Value
        # The background is dull (Low Saturation).
        # The shadows are dark (Low Value).
        # We only want the shiny, bright balls.
        
        self.colors = {
            # Red: High Saturation to avoid brown mud
            "Red":      ([0, 140, 100], [10, 255, 255]),     
            "Red_Alt":  ([170, 140, 100], [180, 255, 255]),
            
            # Blue: Very distinct, but keep Value > 80 to avoid dark shadows
            "Blue":     ([100, 120, 100], [135, 255, 255]),
            
            # Green: THE DANGER ZONE. 
            # The background is green/brown. 
            # We must use High Saturation (>110) to ignore the moss.
            "Green":    ([40, 90, 100], [90, 255, 255]),
            
            # Yellow: Usually very bright. High Value (>140) needed.
            "Yellow":   ([20, 140, 100], [35, 255, 255]),
            
            # Purple: Can be dark, so Value > 80 is safe.
            "Purple":   ([130, 50, 100], [165, 255, 255]),
        }

        self.display_colors = {
            "Red": (0, 0, 255),
            "Orange": (0, 165, 255),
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

            # Standard ROI check
            y_min, y_max = int(y - r), int(y + r)
            x_min, x_max = int(x - r), int(x + r)
            roi = hsv_frame[y_min:y_max, x_min:x_max]
            
            roi_h, roi_w = roi.shape[:2]
            mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
            cv.circle(mask, (int(roi_w//2), int(roi_h//2)), int(r * 0.8), 255, -1)

            best_color = None
            max_pixels = 0
            total_pixels = cv.countNonZero(mask)
            
            if total_pixels == 0: continue

            for name, (lower, upper) in self.colors.items():
                lower_np = np.array(lower, dtype=np.uint8)
                upper_np = np.array(upper, dtype=np.uint8)

                color_mask = cv.inRange(roi, lower_np, upper_np)
                combined = cv.bitwise_and(color_mask, color_mask, mask=mask)
                count = cv.countNonZero(combined)

                if count > max_pixels:
                    max_pixels = count
                    is_red = (name == "Red" or name == "Red_Alt")
                    best_color = "Red" if is_red else name

            # Lower confidence slightly to 25% since we made ranges stricter
            # We just need "enough" pixels to confirm color
            if best_color is not None and (max_pixels / total_pixels) > 0.25:
                final_balls.append({
                    "x": int(x),
                    "y": int(y),
                    "r": int(r),
                    "color_name": best_color,
                    "display_color": self.display_colors.get(best_color, (255, 255, 255))
                })

        return final_balls

    def classify_pixel(self, frame, x, y):
        """
        Takes a pixel coordinate (x, y), samples the local color area,
        and returns the string name and the display RGB color.
        """
        if frame is None:
            return "Unknown", (128, 128, 128)

        height, width = frame.shape[:2]
        if not (0 <= x < width and 0 <= y < height):
            return "Out of Bounds", (128, 128, 128)

        # Convert the frame to HSV for classification
        hsv_frame = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

        # Sample a small 5x5 ROI around the point to be more robust than a single pixel
        roi_size = 2
        y1, y2 = max(0, y - roi_size), min(height, y + roi_size + 1)
        x1, x2 = max(0, x - roi_size), min(width, x + roi_size + 1)

        # Calculate the mean HSV value in this small neighborhood
        roi = hsv_frame[y1:y2, x1:x2]
        mean_hsv = cv.mean(roi)[:3]
        h, s, v = mean_hsv

        ball_color = "Unknown"

        # Logic to check against your existing ranges
        for name, (lower, upper) in self.colors.items():
            target_name = "Red" if name == "Red_Alt" else name
            if (
                lower[0] <= h <= upper[0]
                and lower[1] <= s <= upper[1]
                and lower[2] <= v <= upper[2]
            ):
                ball_color = target_name
                break

        # Return the string name and the BGR tuple for display
        return ball_color, self.display_colors.get(ball_color, (128, 128, 128))
