import cv2 as cv
import numpy as np

class BallDetector:
    def __init__(self):
        self.min_dist = 20
        self.param1 = 50
        self.param2 = 25  # تقليل هذا الرقم قليلاً لزيادة حساسية الاكتشاف للكرات الغامضة
        self.min_radius = 10
        self.max_radius = 30
        self.radius_tolerance = 3  # زيادة السماحية قليلاً

    def detect(self, frame):
        if frame is None:
            return []

        # 1. تحويل للصورة الرمادية
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # 2. تحسين التباين لإظهار الكرات الداكنة (CLAHE)
        # هذا هو الحل السحري لمشكلة الكرات الزرقاء والخضراء
        clahe = cv.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(gray)

        # 3. تقليل الضجيج مع الحفاظ على الحواف
        blurred = cv.GaussianBlur(enhanced_gray, (9, 9), 2)

        circles = cv.HoughCircles(
            blurred,
            cv.HOUGH_GRADIENT,
            dp=1.2,
            minDist=self.min_dist,
            param1=self.param1,
            param2=self.param2,
            minRadius=self.min_radius,
            maxRadius=self.max_radius,
        )

        if circles is not None:
            circles = np.uint16(np.around(circles))[0, :]

            if len(circles) == 0:
                return []

            # فلترة الكرات بناءً على الحجم الأكثر تكراراً
            radii = circles[:, 2]
            counts = np.bincount(radii)
            common_radius = np.argmax(counts)

            filtered_circles = []
            for x, y, r in circles:
                if abs(int(r) - common_radius) <= self.radius_tolerance:
                    filtered_circles.append([x, y, r])

            return np.array(filtered_circles)

        return []
