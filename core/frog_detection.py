import cv2 as cv
import numpy as np
import os
from core.color_classifier import ColorClassifier

class FrogDetector:
    def __init__(self, reference_paths=["images/frog.png", "images/frog_2.png"], min_match_count=10):
        self.min_match_count = min_match_count
        self.references = []
        self.max_ref_size = 0
        self.color_classifier = ColorClassifier()

        # Handle single path string input for backward compatibility
        if isinstance(reference_paths, str):
            reference_paths = [reference_paths]

        # 1. Initialize Feature Detector (SIFT is robust to rotation/scale)
        self.detector = cv.SIFT_create()

        # 2. Initialize Matcher (FLANN or BF)
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        self.matcher = cv.FlannBasedMatcher(index_params, search_params)

        # 3. Load References and Compute Features
        for path in reference_paths:
            if not os.path.exists(path):
                print(f"WARNING: Frog reference image not found at {path}")
                continue

            img = cv.imread(path, cv.IMREAD_GRAYSCALE)
            if img is None:
                print(f"WARNING: Could not load image at {path}")
                continue

            kp, des = self.detector.detectAndCompute(img, None)
            if des is None:
                print(f"WARNING: No descriptors found in {path}")
                continue

            h, w = img.shape
            self.max_ref_size = max(self.max_ref_size, max(h, w))

            self.references.append({
                'img': img,
                'kp': kp,
                'des': des,
                'path': path
            })

        if not self.references:
            print("ERROR: No valid frog reference images loaded.")

        self.last_position = None
        self.last_angle = 0.0
        self.last_radius = 40.0 # Default fallback radius

    def detect_position(self, frame, debug=False):
        """
        Detects the frog using SIFT feature matching on the FULL FRAME.
        Updates self.last_position.
        Returns: (center_x, center_y)
        """
        if not self.references or frame is None:
            return None

        # Work on grayscale
        gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # Detect keypoints in the current frame
        kp_frame, des_frame = self.detector.detectAndCompute(gray_frame, None)

        if des_frame is None or len(des_frame) < self.min_match_count:
            return None

        best_match_count = 0
        best_good_matches = []
        best_ref = None

        # Iterate over all references to find the best match
        for ref in self.references:
            matches = self.matcher.knnMatch(ref['des'], des_frame, k=2)

            # Store all the good matches as per Lowe's ratio test.
            good_matches = []
            for m, n in matches:
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

            if len(good_matches) > best_match_count:
                best_match_count = len(good_matches)
                best_good_matches = good_matches
                best_ref = ref

        if best_ref is not None and best_match_count >= self.min_match_count:
            # Extract location of good matches
            src_pts = np.float32([best_ref['kp'][m.queryIdx].pt for m in best_good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in best_good_matches]).reshape(-1, 1, 2)

            # Find Homography
            M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)

            if M is not None:
                # 1. Get the center of the frog
                h, w = best_ref['img'].shape
                pts = np.float32([[0, 0], [0, h-1], [w-1, h-1], [w-1, 0]]).reshape(-1, 1, 2)
                dst = cv.perspectiveTransform(pts, M)

                center = np.mean(dst, axis=0).flatten()
                center_x, center_y = int(center[0]), int(center[1])
                self.last_position = (center_x, center_y)

                # Update radius estimate (average distance from center to corners)
                # This gives us a dynamic 'radius' of the detected frog
                dists = [np.linalg.norm(pt[0] - center) for pt in dst]
                self.last_radius = float(np.mean(dists))

                # Update angle as well since we have it
                angle_rad = np.arctan2(M[1, 0], M[0, 0])
                angle_deg = np.degrees(angle_rad)
                self.last_angle = angle_deg + 270.0

                if debug:
                    self._draw_debug(frame, dst, center_x, center_y, angle_deg)

                return (center_x, center_y)

        return None

    def get_angle(self, frame, debug=False):
        """
        Efficiently detects the frog's angle using SIFT on a localized ROI.
        Requires detect_position() to have found the frog first.
        Returns: angle_degrees
        """
        if self.last_position is None or frame is None:
            return None

        cx, cy = self.last_position
        roi_half_size = int(self.max_ref_size * 0.8) # Padding factor

        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, cx - roi_half_size)
        y1 = max(0, cy - roi_half_size)
        x2 = min(w_frame, cx + roi_half_size)
        y2 = min(h_frame, cy + roi_half_size)

        # Sanity check for small ROI
        if (x2 - x1) < self.max_ref_size * 0.5 or (y2 - y1) < self.max_ref_size * 0.5:
            # ROI too small or offscreen? Fallback might be needed, or just return None
            return None

        roi = frame[y1:y2, x1:x2]
        gray_roi = cv.cvtColor(roi, cv.COLOR_BGR2HSV)

        kp_roi, des_roi = self.detector.detectAndCompute(gray_roi, None)

        if des_roi is None or len(des_roi) < self.min_match_count:
            return None

        best_match_count = 0
        best_good_matches = []
        best_ref = None

        for ref in self.references:
            matches = self.matcher.knnMatch(ref['des'], des_roi, k=2)
            good_matches = []
            for m, n in matches:
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

            if len(good_matches) > best_match_count:
                best_match_count = len(good_matches)
                best_good_matches = good_matches
                best_ref = ref

        if best_ref is not None and best_match_count >= self.min_match_count:
            src_pts = np.float32([best_ref['kp'][m.queryIdx].pt for m in best_good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_roi[m.trainIdx].pt for m in best_good_matches]).reshape(-1, 1, 2)

            M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)

            if M is not None:
                angle_rad = np.arctan2(M[1, 0], M[0, 0])
                angle_deg = np.degrees(angle_rad)
                self.last_angle = angle_deg + 270.0

                if debug:
                    cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv.putText(frame, f"Angle(ROI): {angle_deg:.1f}", (x1, y1-10), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                return self.last_angle

        return None

    def get_mouth_color(self, frame):
        """
        Determines the color of the ball in the frog's mouth using a Cone Mask Voting Strategy.
        This is more robust to angle jitter and occlusion than single-point sampling.
        """
        if self.last_position is None or self.last_angle is None or frame is None:
            return "Unknown", (128, 128, 128)

        cx, cy = self.last_position
        h_frame, w_frame = frame.shape[:2]

        # 1. Define ROI Size
        # Use a generous radius to cover the potential ball area
        # Decreased from 2.0 to 1.5 to be tighter
        radius = max(30, int(self.last_radius)) 
        x1 = max(0, cx - radius)
        y1 = max(0, cy - radius)
        x2 = min(w_frame, cx + radius)
        y2 = min(h_frame, cy + radius)

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return "Unknown", (128, 128, 128)

        # ROI-relative center
        roi_cx = cx - x1
        roi_cy = cy - y1

        # 2. Create the Cone Mask
        # We want a sector in front of the frog: angle +/- 15 degrees (Narrowed)
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)

        # Draw the "Pizza Slice" (Outer Sector)
        # Outer limit: 0.80x frog radius (Relaxed slightly from 0.8 to catch more of the ball area while still avoiding the ground)
        cone_radius = int(self.last_radius * 0.8)

        cv.ellipse(mask, (roi_cx, roi_cy), (cone_radius, cone_radius), self.last_angle, -15, 15, 255, -1)

        # 3. Mask out the Inner Circle (Frog Body)
        # Inner limit: 0.45x frog radius (Relaxed slightly from 0.5 to catch more of the ball area while still avoiding the ground)
        inner_radius = int(self.last_radius * 0.5)
        cv.circle(mask, (roi_cx, roi_cy), inner_radius, 0, -1)

        # Visualize Mask for Debugging
        # cv.imshow("Mouth Cone Mask", mask)

        # 4. Color Voting
        hsv_roi = cv.cvtColor(roi, cv.COLOR_BGR2HSV)
        best_color = "Unknown"
        max_pixels = 0
        total_pixels = cv.countNonZero(mask)

        if total_pixels == 0:
            return "Unknown", (128, 128, 128)

        vote_results = {}

        for name, (lower, upper) in self.color_classifier.colors.items():
            lower_np = np.array(lower, dtype=np.uint8)
            upper_np = np.array(upper, dtype=np.uint8)

            # Find pixels matching this color in the ROI
            color_mask = cv.inRange(hsv_roi, lower_np, upper_np)

            # Combine with our spatial Cone Mask
            combined_mask = cv.bitwise_and(color_mask, color_mask, mask=mask)

            count = cv.countNonZero(combined_mask)

            # Heuristic: Penalize Yellow aggressively to eliminate ground glare
            if name == "Yellow":
                count = int(count * 0.08)

            vote_results[name] = count

            if count > max_pixels:
                max_pixels = count
                # Handle aliases (Red/Red_Alt) if any in your map, or just take name
                is_red = (name == "Red" or name == "Red_Alt")
                best_color = "Red" if is_red else name

        # 5. Thresholding
        # We need a significant number of pixels to confirm a ball.
        # Increased to 15 to filter weak noise
        if max_pixels < 10: 
            return "Unknown", (128, 128, 128)

        # Return the winning color
        display_color = self.color_classifier.display_colors.get(best_color, (128, 128, 128))
        return best_color, display_color

    def _draw_debug(self, frame, dst, cx, cy, angle):
        cv.polylines(frame, [np.int32(dst)], True, (0, 255, 0), 3, cv.LINE_AA)
        cv.circle(frame, (cx, cy), 10, (0, 0, 255), -1)
        cv.putText(frame, f"Angle: {angle:.2f}", (cx + 20, cy), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv.imshow("Frog Debug (SIFT)", frame)
