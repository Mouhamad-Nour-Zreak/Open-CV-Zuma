import cv2 as cv
import numpy as np


class BallDetector:
    def __init__(self):
        # النسب المئوية لحجم الكرة مقارنة بعرض الشاشة
        # هذا يجعل الكود يعمل مع أي دقة شاشة
        self.rel_min_dist = 0.025  # المسافة بين الكرات كنسبة
        self.rel_min_rad = 0.015  # أقل نصف قطر كنسبة
        self.rel_max_rad = 0.040  # أكبر نصف قطر كنسبة

        self.param1 = 50  # تم الرفع لأن CLAHE يزيد حدة الحواف
        self.param2 = 28  # حساسية عالية لالتقاط كل الكرات
        self.radius_tolerance = 1

    def detect(self, frame):
        if frame is None:
            return []

        height, width = frame.shape[:2]

        # 1. حساب القيم الديناميكية بناء على حجم النافذة الحالي
        min_dist = int(width * self.rel_min_dist)
        min_radius = int(width * self.rel_min_rad)
        max_radius = int(width * self.rel_max_rad)

        if min_dist < 10:
            min_dist = 10

        # 2. التحويل للرمادي
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # 3. التحسين الجوهري: CLAHE
        # هذا السطر هو الذي سيجعل الكرات الزرقاء والخضراء تظهر بوضوح
        clahe = cv.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(gray)

        # 4. غباش خفيف لإزالة ضجيج التحسين
        blurred = cv.GaussianBlur(enhanced_gray, (7, 7), 1.5)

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

            # ---------------------------------------------------------
            # منطق الفلترة (Most Common Radius) الذي أثبت نجاحه
            # ---------------------------------------------------------
            radii = circles[:, 2]
            counts = np.bincount(radii)
            common_radius = np.argmax(counts)

            filtered_circles = []
            for x, y, r in circles:
                if abs(int(r) - common_radius) <= self.radius_tolerance:
                    filtered_circles.append([x, y, r])

            return np.array(filtered_circles)

        return []
