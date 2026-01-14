import cv2 as cv
import numpy as np

class PathDetection:
    def __init__(self):
        # Parameters for preprocessing (matching BallDetector)
        self.clahe_clip = 4.0
        self.clahe_grid = (8, 8)
        self.bilateral_d = 9
        self.bilateral_sigma = 75
        
        # Thresholding
        # Adjust this value based on how "dark" the path is.
        # Since user said "obvious in black color", a low threshold is expected.
        self.binary_threshold = 65 

    def preprocess(self, frame):
        """
        Applies the same preprocessing steps as BallDetector 
        to highlight the path.
        """
        if frame is None:
            return None
            
        # 1. Grayscale
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # 2. CLAHE
        clahe = cv.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=self.clahe_grid)
        enhanced_gray = clahe.apply(gray)

        # 3. Bilateral Filter
        blurred = cv.bilateralFilter(enhanced_gray, self.bilateral_d, self.bilateral_sigma, self.bilateral_sigma)
        
        return blurred

    def get_path_mask(self, frame=None, preprocessed=None):
        """
        Returns a binary mask where the path is Black (0) and background is White (255).
        Accepts 'preprocessed' image to skip preprocessing step if already done.
        """
        if preprocessed is None:
            if frame is None:
                return None
            preprocessed = self.preprocess(frame)
            
        if preprocessed is None:
            return None

        # 1. Thresholding
        _, binary = cv.threshold(preprocessed, self.binary_threshold, 255, cv.THRESH_BINARY)

        # 2. Advanced Morphology
        # Path is black (0), Background is white (255)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        
        # Close small white holes inside the black path
        mask = cv.morphologyEx(binary, cv.MORPH_OPEN, kernel, iterations=2)
        
        # Remove small black noise AND bridge small gaps (Increased iterations)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=3)

        # 3. Connectivity Filtering (Keep only the largest dark regions)
        inverted = cv.bitwise_not(mask)
        num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(inverted, connectivity=8)
        
        if num_labels > 1:
            # Stats columns: [left, top, width, height, area]
            areas = stats[1:, cv.CC_STAT_AREA]
            large_mask = np.zeros_like(inverted)
            for i, area in enumerate(areas):
                if area > 1000: # Threshold for track size
                    large_mask[labels == i + 1] = 255
            
            mask = cv.bitwise_not(large_mask)

        return mask

    def get_path_distance_map(self, frame=None, mask=None):
        """
        Generates a distance map. Accepts optional 'mask' to skip computation.
        """
        if mask is None:
            if frame is None:
                return None
            mask = self.get_path_mask(frame)
            
        if mask is None:
            return None

        # Calculate Distance Transform
        dist_map = cv.distanceTransform(mask, cv.DIST_L2, 5)

        return dist_map

    def display(self, frame, window_name="Path Detection Debug"):
        """
        Displays the results of path detection steps for debugging.
        Optimized to avoid redundant computations.
        """
        # 1. Pipeline with Data Reuse
        preprocessed = self.preprocess(frame)
        mask = self.get_path_mask(preprocessed=preprocessed)

        # 3. Stack images
        mask_bgr = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)

        cv.imshow(window_name, mask_bgr)
