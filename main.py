import cv2 as cv
import numpy as np
from core.window_detection import GameWindowDetector, runWindowDetection
from core.ball_detection import BallDetector
from core.color_recognition import ColorClassifier
from core.path_detection import PathDetection
from core.frog_detection import FrogDetector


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


if __name__ == "__main__":
    detector = GameWindowDetector()
    ball_detector = BallDetector()
    color_classifier = ColorClassifier()
    path_detector = PathDetection()
    frog_detector = FrogDetector("templates/frog")

    print("System Running: Geometric Consensus + Color Validation + Path Filtering Mode")
    frog_detected = False
    path_detected = False
    path_vis = None

    @runWindowDetection(detector)
    def processing_pipeline(frame):
        global path_detected, frog_detected
        global path_vis
        if not frog_detected:
            frog_detector.detect(frame)
            frog_detected = True
            current_ball = frog_detector.get_current_ball(frame)
            print(current_ball)
            next_ball = frog_detector.get_next_ball(frame)
            print(next_ball)
            if current_ball:
                current_ball_color, current_ball_bgr = ColorClassifier().classify_pixel(frame, current_ball[0], current_ball[1])
                print(f"Current ball {current_ball_color}")
            if next_ball:
                next_ball_color, next_ball_bgr = ColorClassifier().classify_pixel(frame, next_ball[0], next_ball[1])
                print(f"Next ball {next_ball_color}")

        # 0. Path Initialization (Run Once)
        # if not path_detected:
        #     print("Attempting to map the path...")
        #     dist_map = path_detector.get_path_distance_map(frame)
        #     if dist_map is not None:
        #         ball_detector.set_path_distance_map(dist_map)
        #         path_detected = True
        #         print("Path mapped successfully! Distance Filter Active.")
                
        #         # Create Visualization: Distance Map -> Color Heatmap
        #         # Normalize distance to 0-255 range for visibility
        #         norm_dist = cv.normalize(dist_map, None, 0, 255, cv.NORM_MINMAX)
        #         norm_dist = np.uint8(norm_dist)
        #         # Invert so path (low distance) is hot/bright or use specific colormap
        #         # BONE: White(low) -> Black(high). Path will be white.
        #         path_vis = cv.applyColorMap(norm_dist, cv.COLORMAP_MAGMA)
        #         cv.putText(path_vis, "Path Distance Map", (10, 30), 
        #                    cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        #     else:
        #         print("Path detection failed. Retrying next frame...")

        # 1. Geometric Stage: Detection + Size Filtering + Path Filtering
        size_filtered_circles = ball_detector.detect(frame)

        # 2. Color Stage: Matching + Color Outlier Rejection
        final_balls = color_classifier.validate_and_classify(
            frame, size_filtered_circles
        )

        # 2.5 Motion Learning: Update Path
        # if path_detected:
        #     new_map = path_detector.update_path_with_motion(final_balls)
        #     if new_map is not None:
        #         # Update logic
        #         ball_detector.set_path_distance_map(new_map)
                
        #         # Update Visualization
        #         norm_dist = cv.normalize(new_map, None, 0, 255, cv.NORM_MINMAX)
        #         norm_dist = np.uint8(norm_dist)
        #         path_vis = cv.applyColorMap(norm_dist, cv.COLORMAP_JET)
        #         cv.putText(path_vis, "Path Distance Map (Learning)", (10, 30), 
        #                    cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        #         # print("Path Updated via Motion!") # Optional: Reduce console spam

        # 3. Final Drawing
        output = draw_results(frame, final_balls)
        
        # Combine Output with Path Visualization if available
        if path_vis is not None:
            # Ensure dimensions match (should match as frame size is constant)
            combined_view = np.hstack([output, path_vis])
            cv.imshow("Zuma Vision Bot", combined_view)
        else:
            cv.imshow("Zuma Vision Bot", output)

    processing_pipeline()
