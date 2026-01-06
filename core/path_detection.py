import cv2 as cv
import numpy as np


class PathDetection:
    def __init__(self):
        # CLAHE params to boost local track contrast
        self.clahe = cv.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def step1_enhance(self, frame):
        """Boosts local contrast to make the path trench stand out."""
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        # CLAHE is essential for finding dark paths in varying light [cite: 20]
        blurred = cv.medianBlur(gray, 11)
        enhanced = self.clahe.apply(blurred)
        return enhanced

    def step2_segmentation(self, enhanced_img):
        """Isolates pixels that are darker than their local neighborhood."""
        # Adaptive thresholding finds the 'trench' regardless of screen shadows
        binary = cv.adaptiveThreshold(
            enhanced_img, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY_INV, 71, 15
        )
        return binary

    def step3_clean(self, binary_img):
        # Find all white blobs
        cnts, _ = cv.findContours(
            binary_img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        mask = np.zeros(binary_img.shape, dtype=np.uint8)

        for c in cnts:
            area = cv.contourArea(c)
            # Only keep very large shapes (the path)
            if area > 500:
                cv.drawContours(mask, [c], -1, 255, -1)

        # Now apply a bit of dilation to fill gaps in the track
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
        mask = cv.dilate(mask, kernel, iterations=1)
        return mask

    def step4_skeletonize(self, cleaned_img):
        """Reduces the path to a 1-pixel wide centerline."""
        # Thinning is required to get a single coordinate for each path segment
        skeleton = cv.ximgproc.thinning(
            cleaned_img, thinningType=cv.ximgproc.THINNING_ZHANGSUEN)
        return skeleton

    def step5_order_path(self, skeleton_img):
        """Converts skeleton pixels into an ordered 1D list of (x, y)."""
        coords = np.column_stack(np.where(skeleton_img > 0))
        if len(coords) == 0:
            return []

        # Convert to list of tuples (x, y)
        pixels = [tuple(c[::-1]) for c in coords]

        # 1. Find an endpoint (pixel with only 1 neighbor) to start the path
        start_node = pixels[0]
        for p in pixels:
            neighbors = 0
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    if (p[0]+dx, p[1]+dy) in pixels:
                        neighbors += 1
            if neighbors == 1:
                start_node = p
                break

        # 2. Trace path by always moving to the nearest unvisited neighbor
        ordered_path = [start_node]
        remaining = set(pixels)
        remaining.remove(start_node)

        while remaining:
            curr = ordered_path[-1]
            # Search 8-connectivity neighborhood
            next_node = None
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    neighbor = (curr[0]+dx, curr[1]+dy)
                    if neighbor in remaining:
                        next_node = neighbor
                        break
                if next_node:
                    break

            if next_node:
                ordered_path.append(next_node)
                remaining.remove(next_node)
            else:
                # If path breaks (gap), find the closest pixel to jump to
                break

        return ordered_path

    def get_full_path(self, frame):
        """Convenience method to run the whole pipeline."""
        e = self.step1_enhance(frame)
        s = self.step2_segmentation(e)
        c = self.step3_clean(s)
        sk = self.step4_skeletonize(c)
        return self.step5_order_path(sk)
