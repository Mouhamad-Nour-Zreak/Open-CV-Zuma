import cv2 as cv
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.path_detection import PathDetection
from core.ball_detection import BallDetector
from OpenCV_FW.Open_CV_FW import readImage

def test_integration():
    # 1. Load Image
    img_path = "testing/path_testing/snapshots/image.png"
    if not os.path.exists(img_path):
        print(f"Skipping test: Image {img_path} not found.")
        return

    frame = readImage(img_path)
    print(f"Loaded image: {frame.shape}")

    # 2. Initialize Modules
    path_detector = PathDetection()
    ball_detector = BallDetector()

    # 3. Generate Distance Map
    print("Generating Distance Map...")
    dist_map = path_detector.get_path_distance_map(frame)
    
    if dist_map is None:
        print("FAIL: Distance map generation failed.")
        return
    else:
        print(f"SUCCESS: Distance map generated. Shape: {dist_map.shape}")
        print(f"Min dist: {dist_map.min()}, Max dist: {dist_map.max()}")

    # 4. Set Map in BallDetector
    ball_detector.set_path_distance_map(dist_map)
    ball_detector.max_path_deviation = 20.0 # Strict tolerance for testing

    # 5. Run Detection (Mocking Hough Circles behavior by running actual detect)
    # The actual 'detect' calls HoughCircles.
    # We want to see if it filters.
    
    # First, let's run WITHOUT the map to see count
    ball_detector_raw = BallDetector()
    balls_raw = ball_detector_raw.detect(frame)
    print(f"Balls detected WITHOUT filter: {len(balls_raw)}")

    # Now WITH filter
    balls_filtered = ball_detector.detect(frame)
    print(f"Balls detected WITH filter: {len(balls_filtered)}")

    if len(balls_filtered) <= len(balls_raw):
        print("SUCCESS: Filtering is working (count reduced or same).")
    else:
        print("FAIL: Filtered count is higher? Impossible.")

    # Visual check (optional, but good for logs)
    # Let's check if the balls kept have low distance
    if len(balls_filtered) > 0:
        max_deviation_found = 0
        for b in balls_filtered:
            cx, cy, r = b
            d = dist_map[int(cy), int(cx)]
            if d > max_deviation_found:
                max_deviation_found = d
        print(f"Max distance of detected balls from path: {max_deviation_found:.2f}")
        if max_deviation_found > ball_detector.max_path_deviation:
             print("FAIL: A ball exceeded the max deviation!")
        else:
             print("SUCCESS: All balls are within tolerance.")

if __name__ == "__main__":
    test_integration()
