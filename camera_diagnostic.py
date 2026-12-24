import cv2

for index in range(5):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print(f"\nCamera {index}: unavailable")
        cap.release()
        continue

    print(f"\nCamera {index}:")
    print("Default resolution:",
          cap.get(cv2.CAP_PROP_FRAME_WIDTH),
          "x",
          cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("Reported FPS:", cap.get(cv2.CAP_PROP_FPS))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    ret, frame = cap.read()

    if ret:
        h, w = frame.shape[:2]
        print(f"Actual resolution after request: {w}x{h}")
    else:
        print("Frame capture failed")

    cap.release()
