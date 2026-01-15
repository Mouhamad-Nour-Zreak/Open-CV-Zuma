import cv2 as cv
import math
import time
import pyautogui
import numpy as np
from collections import deque
from core.window_detection import GameWindowDetector, runWindowDetection
from core.ball_detection import BallDetector
from core.frog_detection import FrogDetector

# Optimization for fast clicking
pyautogui.PAUSE = 0

# Global State for Game Logic
current_mouth_color = None
previous_mouth_color = None
frame_counter = 0
shot_cooldown_end = 0.0
balls_history = deque(maxlen=5) # Stores (timestamp, balls_list)
last_target_angle = None

# Tunable Physics Constants
SHOT_SPEED = 1500.0 # Pixels per second
LATENCY = 0.15      # Seconds (Processing + Input delay)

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

def assign_ball_velocities(current_balls, history, current_time):
    """
    Assigns (vx, vy) in pixels/second to each ball in current_balls based on history.
    """
    if not current_balls:
        return

    # If no history, assume 0 velocity
    if len(history) < 1:
        for b in current_balls:
            b['vx'] = 0.0
            b['vy'] = 0.0
        return

    for curr in current_balls:
        # Trace this ball back in time
        trace = [(current_time, curr)]
        last_match = curr
        
        # Look back up to 5 frames
        # history is a deque of (timestamp, balls_list)
        for i in range(1, len(history) + 1):
            t_prev, prev_balls = history[-i]
            best_dist = 20.0
            match = None
            
            for prev in prev_balls:
                if prev['color_name'] != last_match['color_name']:
                    continue
                
                d = math.hypot(prev['x'] - last_match['x'], prev['y'] - last_match['y'])
                if d < best_dist:
                    best_dist = d
                    match = prev
            
            if match:
                trace.append((t_prev, match))
                last_match = match
            else:
                break
        
        if len(trace) < 2:
            curr['vx'] = 0.0
            curr['vy'] = 0.0
            continue

        # Calculate average velocity from oldest matched point to current
        t_oldest, oldest = trace[-1]
        
        dt = current_time - t_oldest
        if dt <= 0:
            curr['vx'] = 0.0
            curr['vy'] = 0.0
            continue

        total_dx = curr['x'] - oldest['x']
        total_dy = curr['y'] - oldest['y']
        
        # Stationary Check (if moved less than 1.5 pixels total)
        if math.hypot(total_dx, total_dy) < 1.5:
            curr['vx'] = 0.0
            curr['vy'] = 0.0
        else:
            curr['vx'] = total_dx / dt
            curr['vy'] = total_dy / dt

if __name__ == "__main__":
    game1 = "images/game_template.png"
    header1 = "images/header_template.png"
    game2 = "images/game_template_2.png"
    header2 = "images/header_template_2.png"
    window_detector = GameWindowDetector(game_path=game1 , template_path=header1)
    ball_detector = BallDetector()
    frog_detector = FrogDetector()

    print("System Running: Standard Ball Detection Mode")
    print("Controls:")
    print("  [ / ] : Adjust Shot Speed")
    print("  - / = : Adjust Latency")

    @runWindowDetection(window_detector)
    def processing_pipeline(frame):
        global current_mouth_color, previous_mouth_color, frame_counter, shot_cooldown_end, balls_history, SHOT_SPEED, LATENCY, last_target_angle

        current_time = time.time()
        
        detected_balls = ball_detector.detect(frame)
        classified_balls = ball_detector.color_classifier.validate_and_classify(frame, detected_balls)

        # 1. Assign Velocities (Time-based)
        assign_ball_velocities(classified_balls, balls_history, current_time)

        # 2. Append current frame to history
        balls_history.append((current_time, classified_balls))

        # Frog Detection
        frog_angle = frog_detector.get_angle(frame)
        if frog_angle is None:
            frog_detector.detect_position(frame)

        # Logic
        if frog_detector.last_position:
            cx, cy = frog_detector.last_position
            cv.circle(frame, (cx, cy), 20, (255, 0, 0), 2)
            
            if frog_detector.last_angle is not None:
                angle_rad = math.radians(frog_detector.last_angle)
                end_x = int(cx + 40 * math.cos(angle_rad))
                end_y = int(cy + 40 * math.sin(angle_rad))
                cv.line(frame, (cx, cy), (end_x, end_y), (0, 0, 255), 2)

            c_name, c_rgb = frog_detector.get_mouth_color(frame)
            current_mouth_color = c_name if c_name != "Unknown" else None

            if current_mouth_color and current_mouth_color == previous_mouth_color:
                frame_counter += 1
            else:
                frame_counter = 0
                previous_mouth_color = current_mouth_color

            # Status & Tuning UI
            cv.putText(frame, f"Mouth: {current_mouth_color}", (cx - 30, cy - 30), cv.FONT_HERSHEY_SIMPLEX, 0.6, c_rgb, 2)
            cv.putText(frame, f"Speed: {int(SHOT_SPEED)} px/s | Latency: {LATENCY:.2f}s", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Shooting Logic
            if frame_counter >= 10 and current_mouth_color: # Increased stability buffer
                targets = [b for b in classified_balls if b['color_name'] == current_mouth_color]

                if targets:
                    best_target = None
                    best_score = -float('inf')
                    best_cluster_size = 0
                    
                    for t in targets:
                        # PREDICTIVE CALCULATION (Time-based)
                        dist_to_frog = math.hypot(t['x'] - cx, t['y'] - cy)
                        time_to_impact = (dist_to_frog / SHOT_SPEED) + LATENCY

                        # Project this target
                        t_future = t.copy()
                        t_future['x'] += t['vx'] * time_to_impact
                        t_future['y'] += t['vy'] * time_to_impact

                        # Project obstacles
                        obstacles_future = []
                        target_future_ref = None
                        
                        for b in classified_balls:
                            f_ball = b.copy()
                            f_ball['x'] += b['vx'] * time_to_impact
                            f_ball['y'] += b['vy'] * time_to_impact
                            
                            if b is t:
                                target_future_ref = f_ball
                            
                            obstacles_future.append(f_ball)

                        # Line of Fire Check
                        if not is_line_of_fire_clear((cx, cy), target_future_ref, obstacles_future):
                            continue

                        # Scoring
                        neighbor_count = 0
                        for other in classified_balls:
                            if other is t: continue
                            if other['color_name'] == current_mouth_color:
                                d = math.hypot(other['x'] - t['x'], other['y'] - t['y'])
                                if d < (t['r'] * 3.0):
                                    neighbor_count += 1
                        
                        score = (neighbor_count * 500) - dist_to_frog
                        if score > best_score:
                            best_score = score
                            best_target = t
                            best_cluster_size = neighbor_count + 1

                    if best_target:
                        # FINAL PREDICTION
                        dist_to_target = math.hypot(best_target['x'] - cx, best_target['y'] - cy)
                        time_to_impact = (dist_to_target / SHOT_SPEED) + LATENCY
                        
                        future_x = best_target['x'] + (best_target['vx'] * time_to_impact)
                        future_y = best_target['y'] + (best_target['vy'] * time_to_impact)
                        
                        # Calculate Click Coordinates & Angle
                        dx = future_x - cx
                        dy = future_y - cy
                        target_angle = math.atan2(dy, dx)
                        
                        # Visuals
                        cv.circle(frame, (int(future_x), int(future_y)), 6, (0, 0, 255), -1) 
                        cv.line(frame, (cx, cy), (int(future_x), int(future_y)), (0, 255, 255), 2)

                        click_radius = 120
                        click_x = int(cx + click_radius * math.cos(target_angle))
                        click_y = int(cy + click_radius * math.sin(target_angle))
                        cv.drawMarker(frame, (click_x, click_y), (0, 0, 255), cv.MARKER_CROSS, 10, 2)

                        # Stability Check
                        is_stable = False
                        if last_target_angle is not None:
                            # Check angle difference (handle wrap-around for atan2)
                            diff = abs(target_angle - last_target_angle)
                            if diff > math.pi: diff = 2*math.pi - diff
                            
                            if diff < 0.05: # ~3 degrees tolerance
                                is_stable = True
                        
                        last_target_angle = target_angle

                        if time.time() > shot_cooldown_end and is_stable:
                            if window_detector.game_area:
                                g_left = window_detector.game_area['left']
                                g_top = window_detector.game_area['top']
                                g_w = window_detector.game_area['width']
                                g_h = window_detector.game_area['height']
                                ref_w, ref_h = window_detector.REF_GAME_W, window_detector.REF_GAME_H
                                
                                scale_x = g_w / ref_w
                                scale_y = g_h / ref_h

                                screen_click_x = g_left + (click_x * scale_x)
                                screen_click_y = g_top + (click_y * scale_y)

                                pyautogui.moveTo(screen_click_x, screen_click_y)
                                pyautogui.click()
                                print(f"SHOT FIRED! Time: {time_to_impact:.3f}s")
                                
                                current_mouth_color = None
                                previous_mouth_color = None
                                frame_counter = 0
                                shot_cooldown_end = time.time() + 0.2 # Increased safety buffer

        output_frame = draw_results(frame, classified_balls)
        cv.imshow("Zuma Vision Bot", output_frame)
        

    processing_pipeline()