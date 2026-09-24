# pip install opencv-python onnxruntime scrfd pillow numpy
# Get 2d106det.onnx from the InsightFace "buffalo_l" pack
import os, time
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2, numpy as np, onnxruntime as ort
from collections import deque
from PIL import Image
from scrfd import SCRFD, Threshold

WINDOW_SEC = 3.0
STD_ON = 0.05                        # std needed to switch to SPEAKING
STD_OFF = 0.035                      # std must drop below this to go quiet (hysteresis)
MAR_ALPHA = 0.4                      # EMA smoothing of MAR, lower = smoother
MIN_SAMPLES = 15                     # frames of history required before deciding
MOUTH_IDX = list(range(52, 72))      # verify with 'd' debug view

# ---------- Models ----------
detector = SCRFD.from_path("./src/camera/models/det_500m.onnx")
threshold = Threshold(probability=0.4)
lmk = ort.InferenceSession("./src/camera/models/2d106det.onnx")
lmk_in = lmk.get_inputs()[0].name
SIZE = 192

def landmarks_106(frame, box):
    """Crop around the face box, run 2d106det, map points back to the frame."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = SIZE / (max(x2 - x1, y2 - y1) * 1.5)
    M = np.array([[s, 0, SIZE / 2 - cx * s],
                  [0, s, SIZE / 2 - cy * s]], dtype=np.float32)
    crop = cv2.warpAffine(frame, M, (SIZE, SIZE))
    blob = cv2.dnn.blobFromImage(crop, 1.0, (SIZE, SIZE), (0, 0, 0), swapRB=True)
    pred = lmk.run(None, {lmk_in: blob})[0][0].reshape(-1, 2)
    pred = (pred + 1) * (SIZE / 2)                   # [-1,1] -> crop pixels
    IM = cv2.invertAffineTransform(M)
    return pred @ IM[:, :2].T + IM[:, 2]             # crop -> frame pixels

def mar(pts):
    m = pts[MOUTH_IDX]
    w = m[:, 0].max() - m[:, 0].min()
    h = m[:, 1].max() - m[:, 1].min()
    return h / (w + 1e-6)

# ---------- Simple tracking ----------
tracks, next_id = {}, 0
def match_track(pos):
    global next_id
    best, dist = None, 80
    for tid, tr in tracks.items():
        d = np.hypot(pos[0] - tr["pos"][0], pos[1] - tr["pos"][1])
        if d < dist:
            best, dist = tid, d
    if best is None:
        best, next_id = next_id, next_id + 1
        tracks[best] = {"hist": deque(), "ema": None, "speaking": False}
    tracks[best]["pos"] = pos
    return best

# ---------- Camera ----------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
debug = False

while True:
    ok, frame = cap.read()
    if not ok:
        break
    now = time.time()

    faces = detector.detect(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                            threshold=threshold)
    for f in faces:
        b = f.bbox
        box = tuple(map(int, [b.upper_left.x, b.upper_left.y,
                              b.lower_right.x, b.lower_right.y]))
        pts = landmarks_106(frame, box)

        tid = match_track(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
        tr = tracks[tid]
        hist = tr["hist"]
        m = mar(pts)
        tr["ema"] = m if tr["ema"] is None else MAR_ALPHA * m + (1 - MAR_ALPHA) * tr["ema"]
        hist.append((now, tr["ema"]))
        while hist and now - hist[0][0] > WINDOW_SEC:
            hist.popleft()

        std = np.std([m for _, m in hist])
        if len(hist) < MIN_SAMPLES:
            tr["speaking"] = False
        elif tr["speaking"]:
            tr["speaking"] = std > STD_OFF
        else:
            tr["speaking"] = std > STD_ON
        speaking = tr["speaking"]
        color = (0, 255, 0) if speaking else (0, 0, 255)

        cv2.rectangle(frame, box[:2], box[2:], color, 2)
        cv2.putText(frame, f"ID{tid} {'SPEAKING' if speaking else 'quiet'} std={std:.3f}",
                    (box[0], box[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if debug:   # show all 106 point numbers
            for i, (x, y) in enumerate(pts.astype(int)):
                cv2.circle(frame, (x, y), 1, (255, 255, 0), -1)
                cv2.putText(frame, str(i), (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.3, (255, 255, 0), 1)
        else:       # show mouth points only
            for x, y in pts[MOUTH_IDX].astype(int):
                cv2.circle(frame, (x, y), 2, color, -1)

    cv2.imshow("SCRFD + 2d106det MAR", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("d"):
        debug = not debug

cap.release()
cv2.destroyAllWindows()