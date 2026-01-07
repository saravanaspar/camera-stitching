import cv2
import numpy as np
import time
import os
from threading import Thread, Lock
from collections import deque

# ======================================================
# 4-CAM STITCHER: AFFINE MODE (With Manual Cropping)
# ======================================================
LINK_RPI3 = "rtsp://rpi3.local:8554/cam"   # BASE
LINK_RPI5 = "rtsp://rpi5.local:8554/cam"   # overlaps with RPi3 and RPi2
LINK_RPI2 = "rtsp://rpi2.local:8554/cam"   # overlaps with RPi5 and RPi6
LINK_RPI6 = "rtsp://rpi6.local:8554/cam"   # overlaps with RPi2

# Processing
FRAME_W, FRAME_H = 640, 480
BLEND_W = 50           # Reduced blend width for sharper seams
RANSAC_THRESH = 4.0

# Robustness Settings
MIN_MATCHES = 12
MIN_INLIERS = 10
CALIB_SAMPLES = 8
MAX_TRIES_PER_SAMPLE = 40

# Stream behavior
QUEUE_LEN = 2
OPEN_TIMEOUT_SEC = 30
READ_STALL_REOPEN_SEC = 2.0
FORCE_UDP_ONLY = True

# FFMPEG threading
os.environ["OPENCV_FFMPEG_THREADS"] = "1"


# ======================================================
# RTSP Reader
# ======================================================
class CameraStream:
    def __init__(self, src, name="Cam", prefer=("udp",), queue_len=QUEUE_LEN):
        self.src = src
        self.name = name
        self.prefer = prefer
        self.queue = deque(maxlen=queue_len)
        self.lock = Lock()
        self.cap = None
        self.ok = False
        self.stopped = False
        self.last_good_time = 0.0

    def _ffmpeg_opts(self, transport: str) -> str:
        return (
            f"rtsp_transport;{transport}|"
            "fflags;+genpts+igndts|"
            "max_delay;500000|"
            "reorder_queue_size;0|"
            "probesize;2000000|"
            "analyzeduration;2000000|"
            "hwaccel;none"
        )

    def _open(self) -> bool:
        for t in self.prefer:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = self._ffmpeg_opts(t)
            cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
            if cap.isOpened():
                self.cap = cap
                self.ok = True
                return True
            try: cap.release()
            except: pass
        return False

    def start(self):
        if self._open(): print(f"[{self.name}] ✅ opened")
        else: print(f"[{self.name}] ❌ failed")
        Thread(target=self.update, daemon=True).start()
        return self

    def _reopen(self):
        try:
            if self.cap: self.cap.release()
        except: pass
        self.cap = None
        self.ok = False
        self._open()

    def update(self):
        self.last_good_time = time.time()
        while not self.stopped:
            if self.cap is None or not self.ok:
                time.sleep(0.1); self._reopen(); continue
            ok, f = self.cap.read()
            now = time.time()
            if ok:
                self.last_good_time = now
                with self.lock: self.queue.append(f)
            else:
                if (now - self.last_good_time) > READ_STALL_REOPEN_SEC:
                    self._reopen()
                    self.last_good_time = now
                time.sleep(0.005)
 
    def read(self):
        with self.lock: return self.queue[-1] if len(self.queue) else None

    def stop(self):
        self.stopped = True
        try:
            if self.cap: self.cap.release()
        except: pass


# ======================================================
# Robust Stitcher
# ======================================================
class Stitch4Chain_Fixed:
    def __init__(self):
        print("\nStarting cameras...")
        
        prefer = ("udp",) if FORCE_UDP_ONLY else ("tcp", "udp")

        self.cam3 = CameraStream(LINK_RPI3, "RPi3(BASE)", prefer=prefer).start()
        self.cam5 = CameraStream(LINK_RPI5, "RPi5",       prefer=prefer).start()
        self.cam2 = CameraStream(LINK_RPI2, "RPi2",       prefer=prefer).start()
        self.cam6 = CameraStream(LINK_RPI6, "RPi6",       prefer=prefer).start()

        # --- CROP CONFIGURATION ---
        # Format: (x, y, width, height). Default is None (no crop)
        # You can manually set these here, e.g., "RPi3(BASE)": (50, 50, 500, 400)
        self.crop_rects = {
            "RPi3(BASE)": None,
            "RPi5": None,
            "RPi2": None,
            "RPi6": None
        }

        print("Initializing SIFT...")
        self.det = cv2.SIFT_create(nfeatures=1500)
        index_params = dict(algorithm=1, trees=5) 
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)

        self.grad_cache = {}

        self.T5 = None
        self.T2 = None
        self.T6 = None

        self._wait_for_frames()

    def _wait_for_frames(self):
        print("Waiting for frames...")
        t0 = time.time()
        while True:
            ready = [c.read() is not None for c in (self.cam3, self.cam5, self.cam2, self.cam6)]
            if all(ready): print("✅ All streams ready.\n"); return
            if time.time() - t0 > OPEN_TIMEOUT_SEC: print("❌ Timeout."); return
            time.sleep(0.5)

    # --- UPDATED SAFE_RESIZE WITH CROP OPTION ---
    def safe_resize(self, f, cam_name=None):
        if f is None: return None
        
        # Apply manual crop if defined for this camera
        if cam_name and self.crop_rects[cam_name] is not None:
            x, y, w, h = self.crop_rects[cam_name]
            # Ensure crop is within original frame boundaries
            img_h, img_w = f.shape[:2]
            x, y = max(0, x), max(0, y)
            w, h = min(w, img_w - x), min(h, img_h - y)
            f = f[y:y+h, x:x+w]

        return cv2.resize(f, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)

    def match_color(self, src, ref):
        try:
            s = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
            r = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
        except: return src
            
        sl, sa, sb = cv2.split(s); rl, ra, rb = cv2.split(r)
        
        def stats(x): return x.mean(), x.std()
        
        rm, rs = stats(rl); sm, ss = stats(sl); sl = (sl - sm) * (rs / (ss + 1e-5)) + rm                                
        rm, rs = stats(ra); sm, ss = stats(sa); sa = (sa - sm) * (rs / (ss + 1e-5)) + rm
        rm, rs = stats(rb); sm, ss = stats(sb); sb = (sb - sm) * (rs / (ss + 1e-5)) + rm

        out = cv2.merge([sl, sa, sb])
        out = np.clip(out, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)

    def compute_H(self, ref_img, src_img, name="H"):
        ref_g = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
        src_g = cv2.cvtColor(src_img, cv2.COLOR_BGR2GRAY)

        h, w = ref_g.shape
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[int(h*0.40):, :] = 255  

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        ref_g = clahe.apply(ref_g)
        src_g = clahe.apply(src_g)

        kp1, des1 = self.det.detectAndCompute(ref_g, mask)
        kp2, des2 = self.det.detectAndCompute(src_g, mask)

        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return None, 0, 0

        try: matches = self.flann.knnMatch(des2, des1, k=2)
        except: return None, 0, 0

        good = []
        for m_n in matches:
            if len(m_n) != 2: continue
            m, n = m_n
            if m.distance < 0.75 * n.distance: good.append(m)

        if len(good) < MIN_MATCHES:
            print(f"[{name}] Low matches: {len(good)}")
            return None, len(good), 0

        src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        ref_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, inliers_mask = cv2.estimateAffinePartial2D(src_pts, ref_pts, 
                                                      method=cv2.RANSAC, 
                                                      ransacReprojThreshold=RANSAC_THRESH)
        
        if M is None: return None, len(good), 0

        H = np.eye(3, dtype=np.float64)
        H[:2, :] = M

        inliers = int(inliers_mask.sum())
        if inliers < MIN_INLIERS: return None, len(good), inliers

        return H, len(good), inliers

    def compute_canvas(self, transforms):
        corners = np.float32([[0, 0], [FRAME_W, 0], [FRAME_W, FRAME_H], [0, FRAME_H]]).reshape(-1, 1, 2)
        pts_all = []
        for T in transforms:
            pts_all.append(cv2.perspectiveTransform(corners, T))
        pts_all = np.concatenate(pts_all, axis=0)

        xs = pts_all[:, 0, 0]; ys = pts_all[:, 0, 1]
        min_x, max_x = xs.min(), xs.max()
        min_y, max_y = ys.min(), ys.max()

        pad_x, pad_y = 100, 100
        out_w = int(max_x - min_x + pad_x*2)
        out_h = int(max_y - min_y + pad_y*2)

        S = np.array([[1, 0, -min_x + pad_x],
                      [0, 1, -min_y + pad_y],
                      [0, 0, 1]], dtype=np.float64)
        return out_w, out_h, S

    def _get_feather_mask(self, img, feather_dist=BLEND_W):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        cv2.normalize(dist, dist, 0, 1.0, cv2.NORM_MINMAX)
        dist = np.clip(dist * (100.0 / feather_dist), 0, 1.0)
        return cv2.merge([dist, dist, dist])

    def blend(self, canvas, warped):
        if not np.any(canvas):
            return warped.copy()
        mask_warped = self._get_feather_mask(warped)
        mask_canvas = self._get_feather_mask(canvas)
        sum_mask = mask_warped + mask_canvas + 1e-5
        blended = (canvas.astype(np.float32) * (mask_canvas / sum_mask) + 
                   warped.astype(np.float32) * (mask_warped / sum_mask))
        return blended.astype(np.uint8)

    def calibrate(self):
        print("\n--- CALIBRATING ---")
        best = {"H53": None, "H25": None, "H62": None, "score": -1}

        for s in range(CALIB_SAMPLES):
            f3, f5 = self._get_clean_pair(self.cam3, self.cam5)
            f5b, f2 = self._get_clean_pair(self.cam5, self.cam2)
            f2b, f6 = self._get_clean_pair(self.cam2, self.cam6)

            if any(x is None for x in [f3, f5, f2, f6]): continue

            f5m = self.match_color(f5, f3)
            f2m = self.match_color(f2, f5m)
            f6m = self.match_color(f6, f2m)

            H53, m53, in53 = self.compute_H(f3,  f5m, "5->3")
            if H53 is None: continue

            H25, m25, in25 = self.compute_H(f5m, f2m, "2->5")
            if H25 is None: continue

            H62, m62, in62 = self.compute_H(f2m, f6m, "6->2")
            if H62 is None: continue

            score = in53 + in25 + in62
            print(f"Sample {s+1}: ✅ OK (Score={score})")

            if score > best["score"]:
                best = {"H53": H53, "H25": H25, "H62": H62, "score": score}

        if best["score"] < 0:
            print("❌ Calibration Failed.")
            return

        self.T5 = best["H53"] 
        self.T2 = best["H53"] @ best["H25"]
        self.T6 = best["H53"] @ best["H25"] @ best["H62"]
        print("✅ Calibration LOCKED.")

    def _get_clean_pair(self, a, b):
        for _ in range(MAX_TRIES_PER_SAMPLE):
            fa = self.safe_resize(a.read(), a.name)
            fb = self.safe_resize(b.read(), b.name)
            if fa is not None and fb is not None: return fa, fb
            time.sleep(0.02)
        return None, None

    # --- MANUAL CROP UTILITY ---
    def manual_crop_tool(self, cam_stream):
        """ Helper tool to define crop for a specific camera. """
        frame = cam_stream.read()
        if frame is None: return
        
        roi = cv2.selectROI(f"Select Crop for {cam_stream.name}", frame, fromCenter=False)
        if roi[2] > 0 and roi[3] > 0:
            self.crop_rects[cam_stream.name] = roi
            print(f"[{cam_stream.name}] Crop set to: {roi}")
        cv2.destroyWindow(f"Select Crop for {cam_stream.name}")

    def run(self):
        print("=== 4-CAM STITCHER (SMOOTH BLEND + CROP) ===")
        print("Press 'C' to Calibrate")
        print("Press 'K' to set Crops for all cams")
        print("Press 'Q' to Quit")

        while True:
            f3 = self.safe_resize(self.cam3.read(), self.cam3.name)
            f5 = self.safe_resize(self.cam5.read(), self.cam5.name)
            f2 = self.safe_resize(self.cam2.read(), self.cam2.name)
            f6 = self.safe_resize(self.cam6.read(), self.cam6.name)

            if any(x is None for x in [f3, f5, f2, f6]):
                if cv2.waitKey(1) == ord('q'): break
                continue

            if self.T6 is None:
                top = np.hstack((f3, f5))
                bot = np.hstack((f2, f6))
                prev = np.vstack((top, bot))
                prev = cv2.resize(prev, (800, 600))
                cv2.putText(prev, "C: Calib | K: Crop | Q: Quit", (20, 40), 1, 2, (0,255,0), 2)
                cv2.imshow("Stitcher", prev)
            else:
                f5m = self.match_color(f5, f3)
                f2m = self.match_color(f2, f5m)
                f6m = self.match_color(f6, f2m)

                Ts = [np.eye(3), self.T5, self.T2, self.T6]
                w, h, S = self.compute_canvas(Ts)

                w3 = cv2.warpPerspective(f3,  S @ Ts[0], (w, h))
                w5 = cv2.warpPerspective(f5m, S @ Ts[1], (w, h))
                w2 = cv2.warpPerspective(f2m, S @ Ts[2], (w, h))
                w6 = cv2.warpPerspective(f6m, S @ Ts[3], (w, h))

                canvas = np.zeros((h, w, 3), dtype=np.uint8)
                canvas = self.blend(canvas, w3)
                canvas = self.blend(canvas, w5)
                canvas = self.blend(canvas, w2)
                canvas = self.blend(canvas, w6)

                view = cv2.resize(canvas, (1000, int(1000 * h / w)))
                cv2.imshow("Stitcher", view)

            key = cv2.waitKey(1)
            if key == ord('q'): break
            if key == ord('c'): self.calibrate()
            if key == ord('k'):
                # Launch crop tool for each cam sequentially
                self.manual_crop_tool(self.cam3)
                self.manual_crop_tool(self.cam5)
                self.manual_crop_tool(self.cam2)
                self.manual_crop_tool(self.cam6)

        self.cam3.stop(); self.cam5.stop(); self.cam2.stop(); self.cam6.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = Stitch4Chain_Fixed()
    app.run()