import csv
import math
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import pycuda.autoinit  # noqa: F401
import pycuda.driver as cuda
import tensorrt as trt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg
from hardware_io import PanTiltHardware, compute_pan_tilt

PW, PH = cfg.PROC_W, cfg.PROC_H


def gst_pipe(sensor_id):
    # Sensor tetap 1280x720 (FOV sama dengan kalibrasi), di-scale ke 640x360 oleh hardware nvvidconv
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM),width={cfg.CAM_W},height={cfg.CAM_H},"
        f"framerate={cfg.CAM_FPS}/1,format=NV12 ! "
        f"nvvidconv flip-method={cfg.FLIP_METHOD} ! "
        f"video/x-raw,width={PW},height={PH},format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    )


class CameraThread:
    """Baca kamera di thread terpisah agar loop utama tidak menunggu frame."""

    def __init__(self, sensor_id):
        self.cap = cv2.VideoCapture(gst_pipe(sensor_id), cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            raise RuntimeError(f"Gagal membuka kamera sensor-id={sensor_id}")
        self.lock = threading.Lock()
        self.frame = None
        self.fid = 0
        self.running = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = f
                    self.fid += 1

    def read(self):
        with self.lock:
            return self.fid, self.frame

    def release(self):
        self.running = False
        self.t.join(timeout=1.0)
        self.cap.release()


def nms_boxes(boxes, scores, iou_thresh):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= iou_thresh)[0] + 1]
    return keep


class YoloTRT:
    def __init__(self, engine_path, frame_w, frame_h):
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.in_shape = tuple(self.engine.get_binding_shape(0))
        self.out_shape = tuple(self.engine.get_binding_shape(1))
        self.h_output = np.empty(trt.volume(self.out_shape), dtype=np.float32)
        self.d_input = cuda.mem_alloc(trt.volume(self.in_shape) * 4)
        self.d_output = cuda.mem_alloc(self.h_output.nbytes)
        self.bindings = [int(self.d_input), int(self.d_output)]

        # Letterbox tetap: hitung sekali, kanvas abu-abu dibuat sekali
        self.r = min(cfg.INPUT_W / frame_w, cfg.INPUT_H / frame_h)
        self.nw, self.nh = int(round(frame_w * self.r)), int(round(frame_h * self.r))
        self.dw = (cfg.INPUT_W - self.nw) // 2
        self.dh = (cfg.INPUT_H - self.nh) // 2
        self.canvas = np.full((cfg.INPUT_H, cfg.INPUT_W, 3), 114, dtype=np.uint8)
        self.target_ids = list(cfg.TARGET_CLASSES.keys())

    def detect(self, frame):
        img = frame if (frame.shape[1] == self.nw and frame.shape[0] == self.nh) \
            else cv2.resize(frame, (self.nw, self.nh))
        self.canvas[self.dh:self.dh + self.nh, self.dw:self.dw + self.nw] = img
        blob = cv2.dnn.blobFromImage(self.canvas, 1.0 / 255.0, swapRB=True)

        cuda.memcpy_htod(self.d_input, blob)
        self.context.execute_v2(bindings=self.bindings)
        cuda.memcpy_dtoh(self.h_output, self.d_output)

        preds = self.h_output.reshape(self.out_shape[1], self.out_shape[2])
        preds = preds[preds[:, 4] >= cfg.CONF_THRESHOLD]
        if preds.shape[0] == 0:
            return []

        cls_scores = preds[:, 5:][:, self.target_ids]
        best_idx = np.argmax(cls_scores, axis=1)
        scores = preds[:, 4] * cls_scores[np.arange(len(preds)), best_idx]
        keep = scores >= cfg.CONF_THRESHOLD
        preds, scores, best_idx = preds[keep], scores[keep], best_idx[keep]
        if len(preds) == 0:
            return []

        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        boxes = np.stack([
            (cx - w / 2.0 - self.dw) / self.r,
            (cy - h / 2.0 - self.dh) / self.r,
            (cx + w / 2.0 - self.dw) / self.r,
            (cy + h / 2.0 - self.dh) / self.r,
        ], axis=1)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, frame.shape[1] - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, frame.shape[0] - 1)

        results = []
        for ti, cid in enumerate(self.target_ids):
            cmask = best_idx == ti
            if not np.any(cmask):
                continue
            c_boxes, c_scores = boxes[cmask], scores[cmask]
            for k in nms_boxes(c_boxes, c_scores, cfg.NMS_THRESHOLD):
                bx1, by1, bx2, by2 = c_boxes[k].astype(int)
                results.append({
                    "class_id": cid,
                    "name": cfg.TARGET_CLASSES[cid],
                    "conf": float(c_scores[k]),
                    "bbox": (int(bx1), int(by1), int(bx2), int(by2)),
                })
        results.sort(key=lambda d: d["conf"], reverse=True)
        return results


def estimate_3d_stereo_roi(bbox, gL, gR, sgbm, fx, fy, cx, cy, baseline_m):
    """StereoSGBM hanya di potongan kecil sekitar target (lebar = inti bbox + NUM_DISP)."""
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = int(x1 + 0.25 * bw), int(y1 + 0.25 * bh)
    cx2, cy2 = max(cx1 + 2, int(x2 - 0.25 * bw)), max(cy1 + 2, int(y2 - 0.25 * bh))

    pad = 6
    ry1 = max(0, cy1 - pad)
    ry2 = min(PH, cy2 + pad)
    if ry2 - ry1 < 16:
        ry2 = min(PH, ry1 + 16)
    col0 = max(0, cx1 - cfg.NUM_DISP - pad)
    col1 = min(PW, max(cx2 + pad, col0 + cfg.NUM_DISP + 16))
    if (col1 - col0) <= cfg.NUM_DISP + 8 or (ry2 - ry1) < 16:
        return None

    subL = np.ascontiguousarray(gL[ry1:ry2, col0:col1])
    subR = np.ascontiguousarray(gR[ry1:ry2, col0:col1])
    disp = sgbm.compute(subL, subR).astype(np.float32) / 16.0

    roi = disp[cy1 - ry1:cy2 - ry1, cx1 - col0:cx2 - col0]
    valid = roi > 1.0
    if int(np.count_nonzero(valid)) < cfg.MIN_VALID_PIXELS:
        return None

    d = float(np.median(roi[valid]))
    z = fx * baseline_m / d
    if not (cfg.MIN_VALID_Z <= z <= cfg.MAX_VALID_Z):
        return None
    u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    return ((u - cx) * z / fx, (v - cy) * z / fy, z)


def estimate_3d_monocular(bbox, fx, fy, cx, cy):
    x1, y1, x2, y2 = bbox
    z = cfg.MONO_ASSUMED_Z
    u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    return ((u - cx) * z / fx, (v - cy) * z / fy, z)


def init_csv_logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow([
                "timestamp", "mode", "target", "conf",
                "X_m", "Y_m", "Z_m", "dist_m",
                "pan_deg", "tilt_deg", "response_ms", "status"
            ])


def append_csv(path, row):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


def main():
    # --- Scale kalibrasi 1280x720 -> 640x360 ---
    C = np.load(cfg.CALIB_PATH)
    s = PW / float(cfg.CAM_W)
    K1s, K2s = C["K1"].copy(), C["K2"].copy()
    P1s, P2s = C["P1"].copy(), C["P2"].copy()
    K1s[:2] *= s
    K2s[:2] *= s
    P1s[:2] *= s
    P2s[:2] *= s
    mapL1, mapL2 = cv2.initUndistortRectifyMap(K1s, C["D1"], C["R1"], P1s, (PW, PH), cv2.CV_16SC2)
    mapR1, mapR2 = cv2.initUndistortRectifyMap(K2s, C["D2"], C["R2"], P2s, (PW, PH), cv2.CV_16SC2)
    fx, fy, cxp, cyp = float(P1s[0, 0]), float(P1s[1, 1]), float(P1s[0, 2]), float(P1s[1, 2])
    baseline_m = float(np.linalg.norm(C["T"]))
    print(f"[CALIB] proc {PW}x{PH} | fx={fx:.1f} px | baseline={baseline_m*100:.2f} cm")

    detector = YoloTRT(cfg.ENGINE_PATH, PW, PH)
    hw = PanTiltHardware(cfg.HARDWARE_MODE)

    block = 5
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=cfg.NUM_DISP,
        blockSize=block, P1=8 * block * block, P2=32 * block * block,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    camL = CameraThread(cfg.LEFT_SENSOR_ID)
    camR = CameraThread(cfg.RIGHT_SENSOR_ID)

    log_path = "tests/uas_test_log.csv"
    init_csv_logger(log_path)

    mode = "STEREO"
    show_disp = False
    shot_idx = 0
    fps_smooth = 0.0
    last_valid_time = 0.0
    HOLD_SEC = 0.5
    last_fids = (-1, -1)
    t_prev = time.time()
    acc = {"wait": 0.0, "rect": 0.0, "det": 0.0, "depth": 0.0, "draw": 0.0}
    n_acc = 0

    print("=== PROYEK UAS STEREO 3D TARGET POINTING (FAST 640x360) ===")
    print("  m = STEREO <-> MONOCULAR | d = Disparity Map (menurunkan FPS)")
    print("  l = Log CSV | s = Screenshot | q = Keluar")

    try:
        while True:
            t0 = time.time()
            while True:
                fidL, rawL = camL.read()
                fidR, rawR = camR.read()
                if rawL is not None and rawR is not None \
                        and fidL != last_fids[0] and fidR != last_fids[1]:
                    break
                time.sleep(0.001)
            last_fids = (fidL, fidR)
            t1 = time.time()

            rectL = cv2.remap(rawL, mapL1, mapL2, cv2.INTER_LINEAR)
            rectR = cv2.remap(rawR, mapR1, mapR2, cv2.INTER_LINEAR)
            t2 = time.time()

            dets = detector.detect(rectL)
            t3 = time.time()

            gL = gR = None
            if mode == "STEREO" and (dets or show_disp):
                gL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
                gR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

            status = "SAFE_STATE (NO TARGET)"
            active_target, xyz, dist_m = None, None, None
            if dets:
                active_target = dets[0]
                if mode == "STEREO":
                    xyz = estimate_3d_stereo_roi(active_target["bbox"], gL, gR, sgbm,
                                                 fx, fy, cxp, cyp, baseline_m)
                else:
                    xyz = estimate_3d_monocular(active_target["bbox"], fx, fy, cxp, cyp)

                if xyz is not None:
                    last_valid_time = time.time()
                    xc, yc, zc = xyz
                    dist_m = math.sqrt(xc * xc + yc * yc + zc * zc)
                    pan_cmd, tilt_cmd, _ = compute_pan_tilt(xc, yc, zc)
                    hw.move_and_point(pan_cmd, tilt_cmd)
                    status = "TRACKING"
                elif (time.time() - last_valid_time) < HOLD_SEC:
                    hw.move_and_point(hw.pan, hw.tilt)
                    status = "TRACKING (HOLD)"
                else:
                    hw.safe_stop()
                    status = "SAFE_STATE (INVALID DEPTH)"
            elif (time.time() - last_valid_time) < HOLD_SEC:
                hw.move_and_point(hw.pan, hw.tilt)
                status = "TRACKING (HOLD)"
            else:
                hw.safe_stop()
            t4 = time.time()
            resp_ms = (t4 - t1) * 1000.0

            now = time.time()
            fps = 1.0 / max(1e-3, now - t_prev)
            t_prev = now
            fps_smooth = fps if fps_smooth == 0 else (0.9 * fps_smooth + 0.1 * fps)

            # --- Tampilan Left | Right (1280x360) ---
            visL, visR = rectL.copy(), rectR.copy()
            for i, d in enumerate(dets):
                x1, y1, x2, y2 = d["bbox"]
                color = (0, 255, 0) if (i == 0 and status == "TRACKING") else (0, 165, 255)
                cv2.rectangle(visL, (x1, y1), (x2, y2), color, 2)
                cv2.putText(visL, f"{d['name']} {d['conf']:.2f}", (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                if i == 0:
                    cv2.drawMarker(visL, ((x1 + x2) // 2, (y1 + y2) // 2), color, cv2.MARKER_CROSS, 14, 2)
            cv2.putText(visL, "LEFT (Detection + 3D)", (10, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.putText(visR, "RIGHT (Rectified)", (10, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.rectangle(visR, (8, 8), (470, 182), (0, 0, 0), -1)
            st_col = (0, 255, 0) if status == "TRACKING" else (0, 0, 255)
            t_name = active_target["name"] if active_target else "-"
            cv2.putText(visR, f"MODE: {mode} | HW: {cfg.HARDWARE_MODE} | FPS: {fps_smooth:.1f}", (16, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 2)
            cv2.putText(visR, f"STATUS: {status}", (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, st_col, 2)
            cv2.putText(visR, f"TARGET: {t_name} | POINTER: {'ON' if hw.pointer_on else 'OFF'}", (16, 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
            if xyz is not None:
                cv2.putText(visR, f"3D(m): X={xyz[0]:+.3f} Y={xyz[1]:+.3f} Z={xyz[2]:.3f}", (16, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
                cv2.putText(visR, f"DIST: {dist_m*100:.1f} cm | RESP: {resp_ms:.0f} ms", (16, 136),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
            else:
                cv2.putText(visR, "3D(m): X=--- Y=--- Z=---", (16, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 180, 180), 2)
                cv2.putText(visR, f"DIST: --- | RESP: {resp_ms:.0f} ms", (16, 136),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 180, 180), 2)
            cv2.putText(visR, f"PAN: {hw.pan:5.1f} deg | TILT: {hw.tilt:5.1f} deg", (16, 164),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)

            both = np.hstack([visL, visR])
            cv2.imshow("UAS Stereo 3D Target Pointing (Left | Right)", both)

            if show_disp and gL is not None:
                disp_full = sgbm.compute(gL, gR).astype(np.float32) / 16.0
                d_vis = np.clip(np.maximum(disp_full, 0) / cfg.NUM_DISP * 255, 0, 255).astype(np.uint8)
                cv2.imshow("Disparity Map", cv2.applyColorMap(d_vis, cv2.COLORMAP_JET))

            key = cv2.waitKey(1) & 0xFF
            t5 = time.time()

            # --- Profiling ---
            acc["wait"] += (t1 - t0) * 1000
            acc["rect"] += (t2 - t1) * 1000
            acc["det"] += (t3 - t2) * 1000
            acc["depth"] += (t4 - t3) * 1000
            acc["draw"] += (t5 - t4) * 1000
            n_acc += 1
            if cfg.PRINT_TIMING and n_acc >= 30:
                print("[TIMING ms] " + " ".join(f"{k}={v / n_acc:.1f}" for k, v in acc.items())
                      + f" | FPS={fps_smooth:.1f} | target={t_name}")
                acc = {k: 0.0 for k in acc}
                n_acc = 0

            if key == ord("q"):
                break
            elif key == ord("["):
                cfg.PAN_CENTER -= 1.0
                print(f"[TRIM] PAN_CENTER = {cfg.PAN_CENTER:.1f}")
            elif key == ord("]"):
                cfg.PAN_CENTER += 1.0
                print(f"[TRIM] PAN_CENTER = {cfg.PAN_CENTER:.1f}")
            elif key == ord("-"):
                cfg.TILT_CENTER -= 1.0
                print(f"[TRIM] TILT_CENTER = {cfg.TILT_CENTER:.1f}")
            elif key == ord("="):
                cfg.TILT_CENTER += 1.0
                print(f"[TRIM] TILT_CENTER = {cfg.TILT_CENTER:.1f}")
            elif key == ord("c"):
                print(f"=== SALIN KE src/config.py ===\nPAN_CENTER = {cfg.PAN_CENTER:.1f}\nTILT_CENTER = {cfg.TILT_CENTER:.1f}")
            elif key == ord("m"):
                mode = "MONOCULAR" if mode == "STEREO" else "STEREO"
                print(f"[MODE] Beralih ke {mode}")
            elif key == ord("d"):
                show_disp = not show_disp
                if not show_disp:
                    cv2.destroyWindow("Disparity Map")
            elif key == ord("l"):
                row = [
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"), mode, t_name,
                    round(active_target["conf"], 3) if active_target else 0.0,
                    round(xyz[0], 4) if xyz else "", round(xyz[1], 4) if xyz else "",
                    round(xyz[2], 4) if xyz else "", round(dist_m, 4) if dist_m else "",
                    round(hw.pan, 2), round(hw.tilt, 2), round(resp_ms, 1), status,
                ]
                append_csv(log_path, row)
                print(f"[LOG] {row}")
            elif key == ord("s"):
                shot_idx += 1
                fn = f"docs/screenshot_{mode.lower()}_{t_name}_{shot_idx:02d}.png"
                cv2.imwrite(fn, both)
                print(f"[SHOT] {fn}")
    finally:
        hw.cleanup()
        camL.release()
        camR.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
