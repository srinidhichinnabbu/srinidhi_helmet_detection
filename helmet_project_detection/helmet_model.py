import cv2
import time
from ultralytics import YOLO
import cvzone
import pyttsx3

# ---------------- LOAD MODEL ----------------
model = YOLO(r"e:\helmet_detection\helmet_project_detection\best.pt")
classNames = model.names
print("Model Classes:", classNames)

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)


# ---------------- VOICE ENGINE ----------------
engine = pyttsx3.init(driverName='sapi5')  # Windows SAPI (important)
engine.setProperty('rate', 160)
engine.setProperty('volume', 1.0)

# ---------------- STATE CONTROL ----------------
previous_state = None   # None / "SAFE" / "UNSAFE"

# ---------------- MAIN LOOP ----------------
while True:
    success, img = cap.read()
    if not success:
        break

    results = model(img, stream=True)

    current_state = None

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            currentClass = classNames[cls].lower()

            if conf < 0.5:
                continue

            #  NO HELMET
            if "no" in currentClass or "without" in currentClass:
                cvzone.cornerRect(img, (x1, y1, x2-x1, y2-y1), colorR=(0,0,255))
                cvzone.putTextRect(img, "NO HELMET", (x1, max(35, y1)), colorR=(0,0,255))
                current_state = "UNSAFE"

            #  HELMET
            else:
                cvzone.cornerRect(img, (x1, y1, x2-x1, y2-y1), colorR=(0,255,0))
                cvzone.putTextRect(img, "HELMET", (x1, max(35, y1)), colorR=(0,255,0))
                current_state = "SAFE"

    # ---------------- VOICE BASED ON STATE CHANGE ----------------
    if current_state != previous_state:

        if current_state == "UNSAFE":
            engine.say("Please wear helmet for your safety")
            engine.runAndWait()

        elif current_state == "SAFE":
            engine.say("Thank you for wearing helmet")
            engine.runAndWait()

        previous_state = current_state

    cv2.imshow("Helmet Detection System", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
