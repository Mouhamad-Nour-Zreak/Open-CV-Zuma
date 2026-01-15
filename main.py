import cv2 as cv
import math
import time
import pyautogui
import numpy as np
from core.window_detection import GameWindowDetector, runWindowDetection
from core.ball_detection import BallDetector
from core.frog_detection import FrogDetector

# Global State for Game Logic
current_mouth_color = None
previous_mouth_color = None
frame_counter = 0
shot_cooldown_end = 0.0

def draw_results(frame, balls):
    if balls is None or len(balls) == 0:
        return frame

    for ball in balls:
        x = ball['x']
        y = ball['y']
        r = ball['r']
        color_name = ball['color_name']
        display_color = ball['display_color']

        # Draw circle
        cv.circle(frame, (x, y), r, display_color, 2)
        # Draw center
        # cv.circle(frame, (x, y), 3, (0, 0, 255), -1)
        # Text
        # cv.putText(frame, color_name, (x - 10, y - r - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, display_color, 2)
        
    return frame


if __name__ == "__main__":
    game1 = "images/game_template.png"
    header1 = "images/header_template.png"
    game2 = "images/game_template_2.png"
    header2 = "images/header_template_2.png"
    window_detector = GameWindowDetector(game_path=game1 , template_path=header1)
    ball_detector = BallDetector()
    frog_detector = FrogDetector()
    # ball_detector.init_tuner()

    print("System Running: Standard Ball Detection Mode")

    @runWindowDetection(window_detector)
    def processing_pipeline(frame):
        global current_mouth_color, previous_mouth_color, frame_counter, shot_cooldown_end

        # ball_detector.update_from_tuner()
        detected_balls = ball_detector.detect(frame)

        classified_balls = ball_detector.color_classifier.validate_and_classify(frame, detected_balls)

        # 1. Try to track angle (Fast)
        frog_angle = frog_detector.get_angle(frame)

        # 2. If tracking failed (or first run), find position (Slow)
        if frog_angle is None:
            frog_detector.detect_position(frame)

        # 3. Visualization & Logic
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

            # --- GAMEPLAY LOGIC ---

            c_name, c_rgb = frog_detector.get_mouth_color(frame)
            current_mouth_color = c_name if c_name != "Unknown" else None

            # Frame Consistency Check
            if current_mouth_color and current_mouth_color == previous_mouth_color:
                frame_counter += 1
            else:
                frame_counter = 0
                previous_mouth_color = current_mouth_color

            # Visualize Status
            display_text = f"Mouth: {current_mouth_color} ({frame_counter})"
            cv.putText(
                frame,
                display_text,
                (cx - 30, cy - 30),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                c_rgb,
                2,
            )

            # Shooting Logic
            if frame_counter >= 15 and current_mouth_color:
                # 1. Filter balls by color
                targets = [b for b in classified_balls if b['color_name'] == current_mouth_color]

                if targets:
                    # 2. Find closest target to frog center
                    best_target = min(targets, key=lambda b: math.hypot(b['x'] - cx, b['y'] - cy))

                    # Draw Line to Target
                    cv.line(frame, (cx, cy), (best_target['x'], best_target['y']), (0, 255, 255), 2)

                    # 3. Execute Shot (if cooldown passed)
                    if time.time() > shot_cooldown_end:
                        # Map Frame Coordinates -> Screen Coordinates
                        if window_detector.game_area:
                            g_left = window_detector.game_area['left']
                            g_top = window_detector.game_area['top']
                            g_w = window_detector.game_area['width']
                            g_h = window_detector.game_area['height']

                            ref_w = window_detector.REF_GAME_W
                            ref_h = window_detector.REF_GAME_H

                            # Scale factor
                            scale_x = g_w / ref_w
                            scale_y = g_h / ref_h

                            screen_x = g_left + (best_target['x'] * scale_x)
                            screen_y = g_top + (best_target['y'] * scale_y)

                            # Perform Click
                            pyautogui.moveTo(screen_x, screen_y)
                            pyautogui.click()
                            print(f"SHOT FIRED at {current_mouth_color} ball!")

                            # Reset State
                            current_mouth_color = None
                            previous_mouth_color = None
                            frame_counter = 0
                            shot_cooldown_end = time.time() + 1.5  # 1.5s cooldown

        # output_frame = draw_results(frame, classified_balls)

        # Display main output
        cv.imshow("Zuma Vision Bot", frame)

    processing_pipeline()
