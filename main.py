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
previous_balls = [] # For velocity calculation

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

def is_line_of_fire_clear(frog_center, target, all_balls):
    """
    Checks if the path from frog to target is blocked by a ball of a DIFFERENT color.
    Returns True if clear (or blocked by same color), False if blocked by different color.
    """
    fx, fy = frog_center
    tx, ty = target['x'], target['y']
    
    # Vector from Frog to Target
    v_ft_x = tx - fx
    v_ft_y = ty - fy
    dist_ft = math.hypot(v_ft_x, v_ft_y)
    
    if dist_ft == 0: return True

    # Unit vector
    u_x = v_ft_x / dist_ft
    u_y = v_ft_y / dist_ft

    for b in all_balls:
        # Skip the target itself
        if b is target:
            continue
            
        bx, by = b['x'], b['y']
        
        # Project Ball center onto the line (Frog -> Target)
        # Vector Frog -> Ball
        v_fb_x = bx - fx
        v_fb_y = by - fy
        
        # Dot product to find projection length
        proj = (v_fb_x * u_x) + (v_fb_y * u_y)
        
        # 1. Check if ball is "between" Frog and Target
        # Allow some buffer so we don't clip balls slightly behind the target
        if proj <= 20 or proj >= dist_ft - 10:
            continue
            
        # 2. Check perpendicular distance (Collision)
        # Dist from point to line: |cross_product| / length_line
        # equivalent to |v_fb_x * u_y - v_fb_y * u_x| since u is unit vector
        perp_dist = abs(v_fb_x * u_y - v_fb_y * u_x)
        
        # Collision threshold: Radius of obstruction + Radius of bullet (approx target['r'])
        # We multiply by 0.8 to be slightly lenient on grazing shots
        collision_dist = (b['r'] + target['r']) * 0.8
        
        if perp_dist < collision_dist:
            # Collision detected!
            # If it's the same color, we don't care (we'll just hit this one instead, which is fine)
            if b['color_name'] == target['color_name']:
                continue
            else:
                # Blocked by different color!
                return False
                
    return True

def calculate_chain_velocity(current_balls, prev_balls):
    """
    Calculates the average velocity vector (dx, dy) of the ball chain.
    """
    if not prev_balls or not current_balls:
        return 0.0, 0.0
    
    total_dx = 0
    total_dy = 0
    matches = 0
    
    # Simple nearest neighbor matching
    # Optimization: Only check closest few to avoid O(N^2)
    for curr in current_balls:
        best_dist = 20.0 # Max distance to consider a match (prev frame)
        best_prev = None
        
        for prev in prev_balls:
            # Quick check same color (optional, but helps robustness)
            if curr['color_name'] != prev['color_name']: continue
            
            d = math.hypot(curr['x'] - prev['x'], curr['y'] - prev['y'])
            if d < best_dist:
                best_dist = d
                best_prev = prev
        
        if best_prev:
            total_dx += (curr['x'] - best_prev['x'])
            total_dy += (curr['y'] - best_prev['y'])
            matches += 1
            
    if matches == 0:
        return 0.0, 0.0
        
    return total_dx / matches, total_dy / matches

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
        global current_mouth_color, previous_mouth_color, frame_counter, shot_cooldown_end, previous_balls

        # ball_detector.update_from_tuner()
        detected_balls = ball_detector.detect(frame)

        classified_balls = ball_detector.color_classifier.validate_and_classify(frame, detected_balls)

        # Calculate Chain Velocity
        vel_x, vel_y = calculate_chain_velocity(classified_balls, previous_balls)
        previous_balls = classified_balls # Update for next frame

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
            if frame_counter >= 10 and current_mouth_color:
                # 1. Filter balls by color
                targets = [b for b in classified_balls if b['color_name'] == current_mouth_color]

                if targets:
                    # 2. Find Best Target (Prioritize Clusters > Proximity)
                    best_target = None
                    best_score = -float('inf')
                    best_cluster_size = 0
                    
                    for t in targets:
                        # Collision Check (Crossed Roads)
                        if not is_line_of_fire_clear((cx, cy), t, classified_balls):
                            continue

                        # A. Calculate Cluster Size (Neighbors of same color)
                        neighbor_count = 0
                        for other in classified_balls:
                            if other is t: continue
                            if other['color_name'] == current_mouth_color:
                                d = math.hypot(other['x'] - t['x'], other['y'] - t['y'])
                                if d < (t['r'] * 3.0):
                                    neighbor_count += 1
                        
                        # B. Calculate Distance to Frog
                        dist_to_frog = math.hypot(t['x'] - cx, t['y'] - cy)
                        
                        # C. Score
                        score = (neighbor_count * 500) - dist_to_frog
                        
                        if score > best_score:
                            best_score = score
                            best_target = t
                            best_cluster_size = neighbor_count + 1

                    if best_target:
                        # PREDICTIVE AIMING
                        # Estimate time to impact
                        dist_to_target = math.hypot(best_target['x'] - cx, best_target['y'] - cy)
                        shot_speed_pps = 25.0 # Pixels per frame (Estimated shot speed - TUNE THIS)
                        time_to_impact = dist_to_target / shot_speed_pps
                        
                        # Calculate Future Position
                        future_x = best_target['x'] + (vel_x * time_to_impact)
                        future_y = best_target['y'] + (vel_y * time_to_impact)
                        
                        # Visualize Prediction
                        cv.circle(frame, (int(future_x), int(future_y)), 5, (0, 255, 255), -1) # Yellow dot for prediction

                        # Calculate Click Coordinates (Safe Radius based on FUTURE position)
                        dx = future_x - cx
                        dy = future_y - cy
                        angle = math.atan2(dy, dx)
                        
                        click_radius = 120 # Pixels from frog center
                        click_x = int(cx + click_radius * math.cos(angle))
                        click_y = int(cy + click_radius * math.sin(angle))

                        # Draw Line to Target and Click Marker
                        cv.line(frame, (cx, cy), (int(future_x), int(future_y)), (0, 255, 255), 2)
                        cv.drawMarker(frame, (click_x, click_y), (0, 0, 255), cv.MARKER_CROSS, 10, 2)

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

                                screen_click_x = g_left + (click_x * scale_x)
                                screen_click_y = g_top + (click_y * scale_y)

                                # Perform Click
                                pyautogui.moveTo(screen_click_x, screen_click_y)
                                pyautogui.click()
                                print(f"SHOT FIRED at {current_mouth_color} ball! (Cluster: {best_cluster_size})")

                                # Reset State
                                current_mouth_color = None
                                previous_mouth_color = None
                                frame_counter = 0
                                shot_cooldown_end = time.time() + 0.6  # 600s cooldown

        # output_frame = draw_results(frame, classified_balls)

        # Display main output
        cv.imshow("Zuma Vision Bot", frame)

    processing_pipeline()
