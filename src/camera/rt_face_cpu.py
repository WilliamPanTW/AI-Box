# pip install opencv-python scrfd pillow
import cv2, time
from PIL import Image
from scrfd import SCRFD, Threshold

detector = SCRFD.from_path("./src/camera/models/det_500m.onnx")
threshold = Threshold(probability=0.4)

#use Windows DirectShow instead of the default backend
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) 
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
prev = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # OpenCV gives BGR; SCRFD expects an RGB PIL image
    rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    faces = detector.detect(rgb, threshold=threshold)

    for f in faces:
        b, k = f.bbox, f.keypoints
        x1, y1 = int(b.upper_left.x), int(b.upper_left.y)
        x2, y2 = int(b.lower_right.x), int(b.lower_right.y)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{f.probability:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        for p in [k.left_eye, k.right_eye, k.nose, k.left_mouth, k.right_mouth]:
            cv2.circle(frame, (int(p.x), int(p.y)), 3, (0, 0, 255), -1)

    # FPS counter
    now = time.time()
    cv2.putText(frame, f"FPS: {1 / (now - prev):.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    prev = now

    cv2.imshow("SCRFD", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):  # press q to quit
        break

cap.release()
cv2.destroyAllWindows()