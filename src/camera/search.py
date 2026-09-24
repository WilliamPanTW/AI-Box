# pip install opencv-python onnxruntime scrfd pillow numpy lancedb pyarrow
# Press R to start/stop the camera, Q to quit.
# When a face starts speaking, w600k_mbf vectors from several frames are averaged and
# looked up in LanceDB. A match shows the name; otherwise a new person_XXX folder is created in
# ./src/camera/database and the face is appended to the table (no rebuild).
import os, re, time
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2, numpy as np, onnxruntime as ort, lancedb
from collections import deque
from PIL import Image
from enroll import detector, threshold, make_row, SCHEMA, DB_DIR, LANCE_DIR, TABLE

MATCH_THRESHOLD = 0.40               # cosine similarity needed to accept a match
MIN_DET_SCORE = 0.6                  # only identify from confident detections
MIN_FACE_PX = 80                     # ...and faces big enough to embed reliably
SPEAK_CONFIRM = 5                    # consecutive SPEAKING frames before collecting
AVG_FRAMES = 5                       # face vectors averaged into one before the lookup
TRACK_TIMEOUT = 1.0                  # drop tracks not seen for this many seconds

# Speaking detection, same settings as lip_det.py
WINDOW_SEC = 3.0
STD_ON, STD_OFF = 0.05, 0.035
MAR_ALPHA = 0.4
MIN_SAMPLES = 15
MOUTH_IDX = list(range(52, 72))

# ---------- Landmarks / MAR (from lip_det.py) ----------
lmk = ort.InferenceSession("./src/camera/models/2d106det.onnx")
lmk_in = lmk.get_inputs()[0].name
SIZE = 192

def landmarks_106(frame, box):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = SIZE / (max(x2 - x1, y2 - y1) * 1.5)
    M = np.array([[s, 0, SIZE / 2 - cx * s],
                  [0, s, SIZE / 2 - cy * s]], dtype=np.float32)
    crop = cv2.warpAffine(frame, M, (SIZE, SIZE))
    blob = cv2.dnn.blobFromImage(crop, 1.0, (SIZE, SIZE), (0, 0, 0), swapRB=True)
    pred = lmk.run(None, {lmk_in: blob})[0][0].reshape(-1, 2)
    pred = (pred + 1) * (SIZE / 2)
    IM = cv2.invertAffineTransform(M)
    return pred @ IM[:, :2].T + IM[:, 2]

def mar(pts):
    m = pts[MOUTH_IDX]
    w = m[:, 0].max() - m[:, 0].min()
    h = m[:, 1].max() - m[:, 1].min()
    return h / (w + 1e-6)

# ---------- LanceDB ----------
db = lancedb.connect(LANCE_DIR)
try:
    table = db.open_table(TABLE)
except Exception:
    table = db.create_table(TABLE, schema=SCHEMA)   # empty; run enroll.py to seed it

def next_person_name():
    ids = [int(m.group(1)) for d in os.listdir(DB_DIR)
           if (m := re.fullmatch(r"person_(\d+)", d))]
    return f"person_{max(ids, default=0) + 1:03d}"

def face_crop(frame, face):
    b, (H, W) = face.bbox, frame.shape[:2]
    x1, y1 = max(0, int(b.upper_left.x)), max(0, int(b.upper_left.y))
    x2, y2 = min(W, int(b.lower_right.x)), min(H, int(b.lower_right.y))
    return frame[y1:y2, x1:x2].copy()

def identify(samples):
    """Average the samples' vectors, then return (name, similarity, is_new).
    An unknown face is enrolled into a new folder + LanceDB using the best sample."""
    vec = np.mean([r["vector"] for r, _ in samples], axis=0)
    vec /= np.linalg.norm(vec)                        # re-normalize after averaging
    row, crop = max(samples, key=lambda s: s[0]["det_score"])
    row = dict(row, vector=vec.astype(np.float32).tolist())
    if table.count_rows() > 0:
        hit = (table.search(row["vector"]).metric("cosine").limit(1)
               .select(["name", "_distance"]).to_list()[0])
        sim = 1 - hit["_distance"]
        if sim >= MATCH_THRESHOLD:
            return hit["name"], sim, False
    else:
        sim = 0.0

    name = next_person_name()
    folder = os.path.join(DB_DIR, name)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{time.strftime('%Y%m%d_%H%M%S')}.jpg")
    cv2.imwrite(path, crop)                           # save only the det_500m face box
    with open(path, "rb") as fh:
        row.update(name=name, image_path=path.replace("\\", "/"), image=fh.read())
    table.add([row])                                  # append, no rebuild
    return name, sim, True

# ---------- Simple tracking ----------
tracks, next_id = {}, 0
def match_track(pos, now):
    global next_id
    best, dist = None, 80
    for tid, tr in tracks.items():
        d = np.hypot(pos[0] - tr["pos"][0], pos[1] - tr["pos"][1])
        if d < dist:
            best, dist = tid, d
    if best is None:
        best, next_id = next_id, next_id + 1
        tracks[best] = {"hist": deque(), "ema": None, "speaking": False,
                        "speak_run": 0, "name": None, "sim": 0.0, "samples": []}
    tracks[best]["pos"] = pos
    tracks[best]["seen"] = now
    return best

def process(frame):
    now = time.time()
    clean = frame.copy()                              # boxes/labels get drawn on frame
    rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    faces = detector.detect(Image.fromarray(rgb), threshold=threshold)
    for f in faces:
        b = f.bbox
        box = tuple(map(int, [b.upper_left.x, b.upper_left.y,
                              b.lower_right.x, b.lower_right.y]))
        pts = landmarks_106(clean, box)

        tid = match_track(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), now)
        tr = tracks[tid]
        m = mar(pts)
        tr["ema"] = m if tr["ema"] is None else MAR_ALPHA * m + (1 - MAR_ALPHA) * tr["ema"]
        hist = tr["hist"]
        hist.append((now, tr["ema"]))
        while hist and now - hist[0][0] > WINDOW_SEC:
            hist.popleft()

        std = np.std([v for _, v in hist])
        if len(hist) < MIN_SAMPLES:
            tr["speaking"] = False
        elif tr["speaking"]:
            tr["speaking"] = std > STD_OFF
        else:
            tr["speaking"] = std > STD_ON
        tr["speak_run"] = tr["speak_run"] + 1 if tr["speaking"] else 0

        big_enough = min(box[2] - box[0], box[3] - box[1]) >= MIN_FACE_PX
        if (tr["name"] is None and tr["speak_run"] >= SPEAK_CONFIRM
                and f.probability >= MIN_DET_SCORE and big_enough):
            tr["samples"].append((make_row("", rgb, f, "", b""), face_crop(clean, f)))
            if len(tr["samples"]) >= AVG_FRAMES:
                tr["name"], tr["sim"], is_new = identify(tr["samples"])
                tr["samples"] = []
                tag = "NEW -> enrolled" if is_new else "matched"
                print(f"[ID{tid}] {tr['name']} ({tag}, sim={tr['sim']:.3f}, "
                      f"avg of {AVG_FRAMES} frames)")

        color = (0, 255, 0) if tr["speaking"] else (0, 0, 255)
        label = tr["name"] or f"ID{tid}"
        cv2.rectangle(frame, box[:2], box[2:], color, 2)
        cv2.putText(frame, f"{label} {'SPEAKING' if tr['speaking'] else 'quiet'}",
                    (box[0], box[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    for tid in [t for t, tr in tracks.items() if now - tr["seen"] > TRACK_TIMEOUT]:
        del tracks[tid]

# ---------- Main loop ----------
WIN = "Speaker search"
idle = np.zeros((720, 1280, 3), np.uint8)
cv2.putText(idle, "Press R to start camera, Q to quit", (340, 360),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
cap = None
print(f"Loaded {table.count_rows()} faces from {LANCE_DIR}/{TABLE}. Press R to start.")

while True:
    if cap is None:
        cv2.imshow(WIN, idle)
    else:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed, stopping camera.")
            cap.release(); cap = None
            continue
        process(frame)
        cv2.imshow(WIN, frame)

    key = cv2.waitKey(30 if cap is None else 1) & 0xFF
    if key == ord("q"):
        break
    elif key in (ord("r"), ord("R")):
        if cap is None:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            print("Camera ON")
        else:
            cap.release(); cap = None
            tracks.clear()
            print("Camera OFF")

if cap is not None:
    cap.release()
cv2.destroyAllWindows()
