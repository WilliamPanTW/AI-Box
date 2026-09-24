# pip install opencv-python onnxruntime scrfd pillow numpy lancedb pyarrow
# Enroll every face image in ./src/camera/database/<person_name>/* into LanceDB.
# Each row stores the person's name, the original image bytes, the aligned 112x112
# face crop, and the 512-d w600k_mbf embedding (L2-normalized, so cosine == dot).
import os, glob
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2, numpy as np, onnxruntime as ort, lancedb, pyarrow as pa
from PIL import Image
from scrfd import SCRFD, Threshold

DB_DIR = "./src/camera/database"
LANCE_DIR = "./local_lancedb"
TABLE = "faces"
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# ---------- Models ----------
detector = SCRFD.from_path("./src/camera/models/det_500m.onnx")
threshold = Threshold(probability=0.4)
rec = ort.InferenceSession("./src/camera/models/w600k_mbf.onnx")
rec_in = rec.get_inputs()[0].name

# ArcFace 112x112 reference points: left eye, right eye, nose, left mouth, right mouth
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

def align(rgb, kps):
    """Similarity-warp the face so its 5 keypoints land on the ArcFace template."""
    M, _ = cv2.estimateAffinePartial2D(kps, ARCFACE_DST, method=cv2.LMEDS)
    return cv2.warpAffine(rgb, M, (112, 112), borderValue=0)

def embed(face_rgb):
    blob = (face_rgb.astype(np.float32) - 127.5) / 127.5
    blob = blob.transpose(2, 0, 1)[None]                 # HWC -> NCHW
    v = rec.run(None, {rec_in: blob})[0][0]
    return v / np.linalg.norm(v)

def largest_face(pil_img):
    faces = detector.detect(pil_img, threshold=threshold)
    if not faces:
        return None
    area = lambda f: ((f.bbox.lower_right.x - f.bbox.upper_left.x) *
                      (f.bbox.lower_right.y - f.bbox.upper_left.y))
    return max(faces, key=area)

KPS_ORDER = ("left_eye", "right_eye", "nose", "left_mouth", "right_mouth")

def make_row(name, rgb, face, image_path, image_bytes):
    """Align + embed one detected face and build a LanceDB row."""
    kps = np.array([[getattr(face.keypoints, a).x, getattr(face.keypoints, a).y]
                    for a in KPS_ORDER], dtype=np.float32)
    crop = align(rgb, kps)
    _, face_jpg = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    return {
        "name": name,
        "image_path": image_path.replace("\\", "/"),
        "image": image_bytes,
        "face": face_jpg.tobytes(),
        "det_score": float(face.probability),
        "vector": embed(crop).astype(np.float32).tolist(),
    }

SCHEMA = pa.schema([
    pa.field("name", pa.string()),
    pa.field("image_path", pa.string()),
    pa.field("image", pa.binary()),
    pa.field("face", pa.binary()),
    pa.field("det_score", pa.float32()),
    pa.field("vector", pa.list_(pa.float32(), 512)),
])

# ---------- Enroll ----------
def main():
    rows = []
    for person_dir in sorted(glob.glob(os.path.join(DB_DIR, "*"))):
        if not os.path.isdir(person_dir):
            continue
        name = os.path.basename(person_dir)
        for path in sorted(glob.glob(os.path.join(person_dir, "*"))):
            if not path.lower().endswith(EXTS):
                continue
            pil = Image.open(path).convert("RGB")
            f = largest_face(pil)
            if f is None:
                # Tight face crops (e.g. saved by search.py) fill the whole image and
                # SCRFD misses them; a black border gives the detector context again.
                w, h = pil.size
                pil = Image.fromarray(cv2.copyMakeBorder(np.asarray(pil), h // 2, h // 2,
                                                         w // 2, w // 2, cv2.BORDER_CONSTANT))
                f = largest_face(pil)
            if f is None:
                print(f"[skip] no face: {path}")
                continue
            with open(path, "rb") as fh:
                rows.append(make_row(name, np.asarray(pil), f, path, fh.read()))
            print(f"[ok] {name}: {path} (score={f.probability:.2f})")

    db = lancedb.connect(LANCE_DIR)
    table = db.create_table(TABLE, data=rows, schema=SCHEMA, mode="overwrite")
    print(f"\nEnrolled {table.count_rows()} faces into {LANCE_DIR}/{TABLE}")

    # ---------- Sanity check: each enrolled face should match itself first ----------
    for r in rows:
        hit = (table.search(r["vector"]).metric("cosine").limit(1)
               .select(["name", "image_path", "_distance"]).to_list()[0])
        print(f"{r['name']:>10} -> {hit['name']} (cos sim={1 - hit['_distance']:.3f})")

if __name__ == "__main__":
    main()
