import cv2 as cv
import numpy as np
import mss
import mss.tools
import OpenCV_FW as fw
import time


class GameWindowDetector:
    def __init__(
        self,
        template_path="images/header_template.png",
        game_path="images/game_template.png",
    ):
        try:
            self.template = fw.readImage(path=template_path)
            self.game = fw.readImage(path=game_path)
            if self.template is None or self.game is None:
                raise FileNotFoundError("Image Not Found!")
            self.tmpl_h, self.tmpl_w = self.template.shape[:2]
            self.game_h, self.game_w = self.game.shape[:2]
        except Exception as e:
            print(f"Error loading template: {e}")
            exit()

        self.sct = mss.mss()
        self.game_area = None
        self.last_header_pos = None

        self.REF_GAME_W = self.game_w
        self.REF_GAME_H = self.game_h

        self.ANCHOR_OFFSET_X = self.game_w - self.tmpl_w - 10  # -10 is Buffer for borders
        self.ANCHOR_OFFSET_Y = 5  # Buffer for borders # -(self.game_h - self.tmpl_h)

    def find_game_container(self):
        print(self.sct.monitors)
        monitor = self.sct.monitors[1]

        try:
            screen_img = np.array(self.sct.grab(monitor))
            screen_bgr = cv.cvtColor(screen_img, cv.COLOR_BGRA2BGR)
        except Exception as e:
            print(f"Full screen grab failed: {e}")
            return False

        max_scale = (monitor["height"] / self.REF_GAME_H) + 0.5
        scales = np.arange(0.5, max_scale, 0.1).tolist()
        if 1.0 not in scales:
            scales.append(1.0)
        scales.sort()

        best_loc, best_scale, score, _ = fw.multi_scale_template_matching(
            image=screen_bgr,
            template=self.template,
            scales=scales,
            method=cv.TM_CCOEFF_NORMED,
            threshold=0.8,
        )

        if score >= 0.8:
            header_global_x = monitor["left"] + best_loc[0]
            header_global_y = monitor["top"] + best_loc[1]

            self.last_header_pos = (int(header_global_x), int(header_global_y))
            self._update_game_area(header_global_x, header_global_y, best_scale)
            return True

        return False

    def track_window(self):
        if self.game_area is None or self.last_header_pos is None:
            return False

        monitor = self.sct.monitors[1]
        margin = 100
        lx, ly = self.last_header_pos

        roi_x1 = int(lx - margin)
        roi_y1 = int(ly - margin)
        roi_w = int(self.tmpl_w + (margin * 2))
        roi_h = int(self.tmpl_h + (margin * 2))
        roi_x2 = roi_x1 + roi_w
        roi_y2 = roi_y1 + roi_h

        safe_x1 = max(monitor["left"], roi_x1)
        safe_y1 = max(monitor["top"], roi_y1)
        safe_x2 = min(monitor["left"] + monitor["width"], roi_x2)
        safe_y2 = min(monitor["top"] + monitor["height"], roi_y2)

        if (safe_x2 - safe_x1) <= 0 or (safe_y2 - safe_y1) <= 0:
            return False

        bbox = (safe_x1, safe_y1, safe_x2, safe_y2)

        try:
            grab_data = self.sct.grab(bbox)
            roi_img = np.array(grab_data)
            roi_bgr = cv.cvtColor(roi_img, cv.COLOR_BGRA2BGR)
        except Exception:
            return False

        current_scale = self.game_area["scale"]
        wanted_w = int(self.tmpl_w * current_scale)
        wanted_h = int(self.tmpl_h * current_scale)

        if wanted_w <= 0 or wanted_h <= 0:
            return False

        if wanted_w > roi_bgr.shape[1] or wanted_h > roi_bgr.shape[0]:
            return False

        resized_template = cv.resize(self.template, (wanted_w, wanted_h))

        res = cv.matchTemplate(roi_bgr, resized_template, cv.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv.minMaxLoc(res)

        if max_val >= 0.6:
            new_header_global_x = safe_x1 + max_loc[0]
            new_header_global_y = safe_y1 + max_loc[1]

            self.last_header_pos = (int(new_header_global_x), int(new_header_global_y))
            self._update_game_area(
                new_header_global_x, new_header_global_y, current_scale
            )
            return True
        else:
            return False

    def _update_game_area(self, header_x, header_y, scale):
        game_x = int(header_x - (self.ANCHOR_OFFSET_X * scale))
        game_y = int(header_y - (self.ANCHOR_OFFSET_Y * scale))

        game_w = int(self.REF_GAME_W * scale)
        game_h = int(self.REF_GAME_H * scale)

        self.game_area = {
            "top": game_y,
            "left": game_x,
            "width": game_w,
            "height": game_h,
            "scale": scale,
        }

    def get_normalized_frame(self):
        if self.game_area is None:
            return None

        tx, ty = int(self.game_area["left"]), int(self.game_area["top"])
        tw, th = int(self.game_area["width"]), int(self.game_area["height"])

        monitor = self.sct.monitors[1]
        mx, my = int(monitor["left"]), int(monitor["top"])
        mw, mh = int(monitor["width"]), int(monitor["height"])

        # 1. حساب التقاطع النظري
        ix = max(tx, mx)
        iy = max(ty, my)
        iex = min(tx + tw, mx + mw)
        iey = min(ty + th, my + mh)

        # 2. التقييد الصارم جداً (Strict Clamping)
        # نضمن أن منطقة الالتقاط تقع 100% داخل حدود الشاشة
        safe_ix = max(mx, min(ix, mx + mw))
        safe_iy = max(my, min(iy, my + mh))
        safe_iex = max(mx, min(iex, mx + mw))
        safe_iey = max(my, min(iey, my + mh))

        vis_w = safe_iex - safe_ix
        vis_h = safe_iey - safe_iy

        if vis_w <= 0 or vis_h <= 0:
            return None
        
        bbox = (safe_ix, safe_iy, safe_iex, safe_iey)

        try:
            sct_img = self.sct.grab(bbox)
            img_crop = np.array(sct_img)

            if img_crop.size == 0:
                return None

            img_crop = cv.cvtColor(img_crop, cv.COLOR_BGRA2BGR)

        except Exception as e:
            print(f"CRASH AVOIDED: {e}")
            return None

        canvas = np.zeros((th, tw, 3), dtype=np.uint8)

        paste_x = max(0, safe_ix - tx)
        paste_y = max(0, safe_iy - ty)

        p_end_x = min(paste_x + vis_w, tw)
        p_end_y = min(paste_y + vis_h, th)

        req_h = p_end_y - paste_y
        req_w = p_end_x - paste_x

        final_crop = img_crop[:req_h, :req_w]

        try:
            canvas[paste_y:p_end_y, paste_x:p_end_x] = final_crop
        except ValueError:
            pass

        return cv.resize(canvas, (self.REF_GAME_W, self.REF_GAME_H))


def runWindowDetection(detector: GameWindowDetector):
    def decorator(pipeline_func):
        def wrapper():
            print("Initializing...")

            while True:
                if detector.game_area is not None:
                    if not detector.track_window():
                        print("Lost tracking! Switching to Full Scan...")
                        detector.game_area = None

                if detector.game_area is None:
                    if detector.find_game_container():
                        print(f"Window Locked! Scale: {detector.game_area['scale']:.2f}")

                frame = detector.get_normalized_frame()
                if frame is not None:
                    pipeline_func(frame)

                if cv.waitKey(1) & 0xFF == ord("q"):
                    break

            cv.destroyAllWindows()

        return wrapper

    return decorator
