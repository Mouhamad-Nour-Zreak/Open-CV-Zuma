import cv2 as cv
import numpy as np
import os
from core.color_recognition import ColorClassifier
import matplotlib.pyplot as plt

class FrogDetector:
    def __init__(self, template_folder):
        """
        Loads all images from a folder to use as multiple frog templates.
        """
        self.orb = cv.ORB_create(nfeatures=1000)
        # Use FLANN for faster matching in real-time scenarios
        FLANN_INDEX_LSH = 6
        index_params = dict(algorithm=FLANN_INDEX_LSH, 
                            table_number=6, key_size=12, multi_probe_level=1)
        search_params = dict(checks=50)
        self.flann = cv.FlannBasedMatcher(index_params, search_params)

        self.frog_center = None
        
        self.templates_data = []
        print("Loading and Processing Frog Templates...")
        self.load_templates(template_folder)

    def load_templates(self, folder):
        if not os.path.exists(folder):
            print(f"Error: Folder {folder} not found.")
            return

        for filename in os.listdir(folder):
            if filename.endswith(('.png', '.jpg', '.jpeg')):
                path = os.path.join(folder, filename)
                img = cv.imread(path, cv.IMREAD_GRAYSCALE)
                if img is not None:
                    kp, des = self.orb.detectAndCompute(img, None)
                    if des is not None:
                        self.templates_data.append({
                            "kp": kp, "des": des, "shape": img.shape[:2], "name": filename
                        })
        print(f"Loaded {len(self.templates_data)} frog templates.")

    def detect(self, frame):
        """
        Detects the frog by comparing the frame against all loaded templates.
        Returns (x, y) center of the best match.
        """
        gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        kp_frame, des_frame = self.orb.detectAndCompute(gray_frame, None)
        
        if des_frame is None or len(des_frame) < 10:
            return None

        best_center = None
        max_good_matches = 0

        for temp in self.templates_data:
            # KNN Match for Lowe's Ratio Test
            matches = self.flann.knnMatch(temp["des"], des_frame, k=2)
            
            # Apply Lowe's ratio test (filter out ambiguous matches)
            good_matches = []
            for m_n in matches:
                if len(m_n) == 2:
                    m, n = m_n
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)

            # If this template has the most 'good' matches, use it for Homography
            if len(good_matches) > max_good_matches and len(good_matches) >= 10:
                max_good_matches = len(good_matches)
                
                src_pts = np.float32([temp["kp"][m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

                M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
                
                if M is not None:
                    h, w = temp["shape"]
                    pts = np.float32([[0, 0], [0, h-1], [w-1, h-1], [w-1, 0]]).reshape(-1, 1, 2)
                    dst = cv.perspectiveTransform(pts, M)
                    
                    center = np.mean(dst, axis=0)[0]
                    best_center = (int(center[0]), int(center[1]))
        # MARK: get frog ball color
        self.frog_center = best_center
        return best_center 


    def get_next_ball(self, frame):
        """
        Crops the area around the frog and detects the ball it is holding.
        """
        if self.frog_center is None:
            return None

        x, y = self.frog_center
        # Define a crop size slightly larger than the frog's mouth area
        roi_size = 40 
        roi = frame[y-roi_size : y+roi_size, x-roi_size : x+roi_size]
        
        if roi.size == 0:
            return None

        # Pre-process for Hough Circles
        gray_roi = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
        blurred = cv.medianBlur(gray_roi, 5)

        # detect circular balls
        circles = cv.HoughCircles(
            blurred, cv.HOUGH_GRADIENT, dp=1.2, minDist=20,
            param1=50, param2=10, minRadius=10, maxRadius=25
        )

        if circles is not None:
            circles = np.uint16(np.around(circles))
            # Take the circle closest to the center of the ROI
            best_circle = circles[0][0]
            cx, cy, r = best_circle
            
            # Sample the color from the center of the detected circle
            # We use the original BGR ROI for color sampling
            # ball_color_bgr = roi[cy, cx]
            return (x - roi_size + cx, y - roi_size + cy)

        return None

    def get_current_ball(self, frame):
        """
        Detects the partially visible ball in the frog's mouth using 
        Edge Coverage analysis.
        """
        if self.frog_center is None:
            return None

        fx, fy = self.frog_center
        # 1. Define ROI (Region of Interest) around the frog's mouth area
        roi_size = 100
        h, w = frame.shape[:2]
        y1, y2 = max(0, fy - roi_size), min(h, fy + roi_size)
        x1, x2 = max(0, fx - roi_size), min(w, fx + roi_size)
        roi = frame[y1:y2, x1:x2]

        if roi.size == 0:
            return None

        # 2. Preprocess: Grayscale -> Blur -> Canny Edges
        gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
        blur = cv.GaussianBlur(gray, (5, 5), 0)
        edges = cv.Canny(blur, 80, 160)
        # 3. Detect circle candidates (Hough)
        # minDist and param2 are tuned for small ROIs
        plt.imshow(edges)
        circles = cv.HoughCircles(
            blur, cv.HOUGH_GRADIENT, dp=1.2, minDist=30,
            param1=160, param2=15, minRadius=15, maxRadius=30
        )

        if circles is not None:
            circles = np.uint16(np.around(circles))
            
            best_ball = None
            max_coverage = 0

            for c in circles[0]:
                cx, cy, r = c
                
                # 4. Measure circle edge coverage
                coverage = self._calculate_edge_coverage(edges, cx, cy, r)

                # Classify: 0.30 - 0.70 is typical for the 'half' ball in the mouth
                if 0.30 < coverage < 0.60:
                    if coverage > max_coverage:
                        max_coverage = coverage
                        # Map ROI coordinates back to global frame coordinates
                        best_ball = (int(cx + x1),int(cy+y1),int(r), float(coverage))

            return best_ball
        return None

    def _calculate_edge_coverage(self, edges, cx, cy, r):
        samples = max(120, int(2 * np.pi * r))
        angles = np.linspace(0, 2*np.pi, samples)

        px = (cx + r * np.cos(angles)).astype(int)
        py = (cy + r * np.sin(angles)).astype(int)

        valid = (
            (px >= 0) & (px < edges.shape[1]) &
            (py >= 0) & (py < edges.shape[0])
        )
        px, py = px[valid], py[valid]

        if len(px) == 0:
            return 0.0

        hits = np.count_nonzero(edges[py, px])
        return hits / len(px)
