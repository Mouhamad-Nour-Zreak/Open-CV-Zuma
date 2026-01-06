import cv2 as cv
import numpy as np


class BallDetector:
    def __init__(self):
        
        self.rel_min_dist = 0.025  
        self.rel_min_rad = 0.015  
        self.rel_max_rad = 0.040  

        self.param1 = 50  
        self.param2 = 25 
        self.radius_tolerance_ratio = 0.15  

    def non_max_suppression(self, circles, overlap_thresh=0.4):

        if len(circles) == 0:
            return []

        picked = []
        for i, circle in enumerate(circles):
            x, y, r = circle
            kept = True
            for existing in picked:
                ex, ey, er = existing
                
                dist = np.sqrt((x - ex)**2 + (y - ey)**2)
                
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

        min_dist = int(width * self.rel_min_dist)
        min_radius = int(width * self.rel_min_rad)
        max_radius = int(width * self.rel_max_rad)

        if min_dist < 10:
            min_dist = 10

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        clahe = cv.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(gray)

        blurred = cv.bilateralFilter(enhanced_gray, 9, 75, 75)

        circles = cv.HoughCircles(
            blurred,
            cv.HOUGH_GRADIENT,
            dp=1.2,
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
            
            radii = circles[:, 2]
            counts = np.bincount(radii)
            common_radius = np.argmax(counts)
            
            tol = max(2, int(common_radius * self.radius_tolerance_ratio))

            radius_filtered = []
            for x, y, r in circles:
                if abs(int(r) - common_radius) <= tol:
                    radius_filtered.append([x, y, r])
            
            if not radius_filtered:
                return []

            final_circles = self.non_max_suppression(radius_filtered)

            return final_circles

        return []
