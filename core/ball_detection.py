import cv2 as cv
import numpy as np

from core.color_classifier import ColorClassifier


class BallDetector:
    def __init__(self):
        
        self.rel_min_dist = 0.025  
        self.rel_min_rad = 0.015  
        self.rel_max_rad = 0.022 

        self.param1 = 50
        self.param2 = 20
        self.radius_tolerance_ratio = 0.15  

        # Path Filtering
        self.path_distance_map = None
        self.max_path_deviation = 20.0  # Pixels allowed from center
        self._tuner_window = None

        # Color-first segmentation
        self.use_color_mask = True
        self.color_mask_kernel = (5, 5)
        self.color_classifier = ColorClassifier()

        # Temporal tracking
        self.enable_tracking = True
        self.track_max_missed = 2
        self.track_max_dist_ratio = 1.2
        self.track_smoothing = 0.5
        self._tracks = []

    def set_path_distance_map(self, distance_map):
        self.path_distance_map = distance_map

    def init_tuner(self, window_name="Ball Tuner"):
        if self._tuner_window == window_name:
            return

        self._tuner_window = window_name
        cv.namedWindow(window_name, cv.WINDOW_NORMAL)

        cv.createTrackbar(
            "min_dist x1000", window_name, int(self.rel_min_dist * 1000), 200, lambda v: None
        )
        cv.createTrackbar(
            "min_rad x1000", window_name, int(self.rel_min_rad * 1000), 200, lambda v: None
        )
        cv.createTrackbar(
            "max_rad x1000", window_name, int(self.rel_max_rad * 1000), 200, lambda v: None
        )
        cv.createTrackbar(
            "param1", window_name, int(self.param1), 300, lambda v: None
        )
        cv.createTrackbar(
            "param2", window_name, int(self.param2), 200, lambda v: None
        )
        cv.createTrackbar(
            "rad_tol x1000",
            window_name,
            int(self.radius_tolerance_ratio * 1000),
            500,
            lambda v: None,
        )
        cv.createTrackbar(
            "max_path_dev", window_name, int(self.max_path_deviation), 100, lambda v: None
        )
        cv.createTrackbar(
            "use_color_mask", window_name, 1 if self.use_color_mask else 0, 1, lambda v: None
        )
        cv.createTrackbar(
            "tracking", window_name, 1 if self.enable_tracking else 0, 1, lambda v: None
        )
        cv.createTrackbar(
            "track_hold", window_name, int(self.track_max_missed), 5, lambda v: None
        )
        cv.createTrackbar(
            "track_dist x10",
            window_name,
            int(self.track_max_dist_ratio * 10),
            50,
            lambda v: None,
        )
        cv.createTrackbar(
            "track_smooth x100",
            window_name,
            int(self.track_smoothing * 100),
            100,
            lambda v: None,
        )

    def update_from_tuner(self):
        if self._tuner_window is None:
            return

        window_name = self._tuner_window

        min_dist = max(1, cv.getTrackbarPos("min_dist x1000", window_name)) / 1000.0
        min_rad = max(1, cv.getTrackbarPos("min_rad x1000", window_name)) / 1000.0
        max_rad = max(1, cv.getTrackbarPos("max_rad x1000", window_name)) / 1000.0

        if max_rad < min_rad:
            max_rad = min_rad
            cv.setTrackbarPos("max_rad x1000", window_name, int(max_rad * 1000))

        self.rel_min_dist = min_dist
        self.rel_min_rad = min_rad
        self.rel_max_rad = max_rad

        self.param1 = max(1, cv.getTrackbarPos("param1", window_name))
        self.param2 = max(1, cv.getTrackbarPos("param2", window_name))
        self.radius_tolerance_ratio = (
            max(0, cv.getTrackbarPos("rad_tol x1000", window_name)) / 1000.0
        )
        self.max_path_deviation = max(
            0, cv.getTrackbarPos("max_path_dev", window_name)
        )
        self.use_color_mask = cv.getTrackbarPos("use_color_mask", window_name) == 1
        self.enable_tracking = cv.getTrackbarPos("tracking", window_name) == 1
        self.track_max_missed = max(0, cv.getTrackbarPos("track_hold", window_name))
        self.track_max_dist_ratio = max(
            1, cv.getTrackbarPos("track_dist x10", window_name)
        ) / 10.0
        self.track_smoothing = min(
            1.0, max(0.0, cv.getTrackbarPos("track_smooth x100", window_name) / 100.0)
        )

    def _build_color_mask(self, frame):
        if not self.use_color_mask:
            return None

        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        mask = None

        for low, high in self.color_classifier.colors.values():
            lower = np.array(low, dtype=np.uint8)
            upper = np.array(high, dtype=np.uint8)
            current = cv.inRange(hsv, lower, upper)
            mask = current if mask is None else cv.bitwise_or(mask, current)

        if mask is None:
            return None

        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, self.color_mask_kernel)
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel, iterations=1)
        mask = cv.dilate(mask, kernel, iterations=1)
        return mask

    def _update_tracks(self, circles):
        if not self.enable_tracking:
            return circles

        detections = []
        if circles is not None and len(circles) > 0:
            for c in circles:
                detections.append([float(c[0]), float(c[1]), float(c[2])])

        matched = set()
        for track in self._tracks:
            best_idx = None
            best_dist = None
            max_dist = max(8.0, track["r"] * self.track_max_dist_ratio)

            for idx, det in enumerate(detections):
                if idx in matched:
                    continue
                dx = det[0] - track["x"]
                dy = det[1] - track["y"]
                dist = (dx * dx + dy * dy) ** 0.5
                if dist <= max_dist and (best_dist is None or dist < best_dist):
                    best_dist = dist
                    best_idx = idx

            if best_idx is not None:
                det = detections[best_idx]
                alpha = self.track_smoothing
                track["x"] = alpha * det[0] + (1 - alpha) * track["x"]
                track["y"] = alpha * det[1] + (1 - alpha) * track["y"]
                track["r"] = alpha * det[2] + (1 - alpha) * track["r"]
                track["missed"] = 0
                matched.add(best_idx)
            else:
                track["missed"] += 1

        self._tracks = [
            t for t in self._tracks if t["missed"] <= self.track_max_missed
        ]

        for idx, det in enumerate(detections):
            if idx in matched:
                continue
            self._tracks.append(
                {"x": det[0], "y": det[1], "r": det[2], "missed": 0}
            )

        output = []
        for t in self._tracks:
            output.append([int(round(t["x"])), int(round(t["y"])), int(round(t["r"]))])

        return output

    def non_max_suppression(self, circles, overlap_thresh=0.4):

        if len(circles) == 0:
            return []
        picked = []
        for i, circle in enumerate(circles):
            x, y, r = circle
            kept = True
            for existing in picked:
                ex, ey, er = existing
                
                # Cast to float to avoid uint16 overflow during subtraction
                dist = np.sqrt((float(x) - float(ex))**2 + (float(y) - float(ey))**2)
                
                min_dist_allowed = (r + er) * (1 - overlap_thresh)
                
                if dist < min_dist_allowed:
                    kept = False
                    break
            
            if kept:
                picked.append(circle)
                
        return np.array(picked)

    def detect(self, frame):
        if frame is None:
            return []

        height, width = frame.shape[:2]

        # min_dist = int(width * self.rel_min_dist)

        min_dist = int(width * self.rel_min_dist * 0.6)
        min_radius = int(width * self.rel_min_rad)
        max_radius = int(width * self.rel_max_rad)

        if min_dist < 1:
            min_dist = 1

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        clahe = cv.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(gray)

        blurred = cv.bilateralFilter(enhanced_gray, 9, 75, 75)
        mask = self._build_color_mask(frame)
        if mask is not None:
            blurred = cv.bitwise_and(blurred, blurred, mask=mask)

        # cv.imshow("DEBUG: Color Mask", mask)
        # cv.imshow("DEBUG: Color Blurred", blurred)
        
        circles = cv.HoughCircles(
            blurred,
            cv.HOUGH_GRADIENT,
            dp=1.15,
            minDist=min_dist,
            param1=self.param1,
            param2=self.param2,
            minRadius=min_radius,
            maxRadius=max_radius,
        )

        if circles is not None:
            circles = np.uint16(np.around(circles))[0, :]

            if len(circles) == 0:
                return []
            
            # --- Path Filtering Strategy (Distance Map) ---
            if self.path_distance_map is not None:
                path_filtered = []
                h, w = self.path_distance_map.shape
                for circle in circles:
                    cx, cy, r = circle
                    # Check bounds
                    if 0 <= cy < h and 0 <= cx < w:
                        dist = self.path_distance_map[cy, cx]
                        # Allow deviation relative to ball size or fixed
                        # Using fixed deviation is safer for now, or max(fixed, r*0.5)
                        if dist <= self.max_path_deviation:
                            path_filtered.append(circle)
                circles = np.array(path_filtered)
            
            if len(circles) == 0:
                return []

            radii = circles[:, 2]
            counts = np.bincount(radii)
            common_radius = np.argmax(counts)
            
            tol = max(2, int(common_radius * self.radius_tolerance_ratio))

            radius_filtered = []
            for x, y, r in circles:
                if abs(int(r) - common_radius) < tol:
                    radius_filtered.append([x, y, r])
            
            if not radius_filtered:
                return []

            final_circles = self.non_max_suppression(radius_filtered)

            return self._update_tracks(final_circles)

        return self._update_tracks([])
