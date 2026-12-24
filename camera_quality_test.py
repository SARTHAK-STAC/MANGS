import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera 0 could not be opened")
else:
    print("Default width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print("Default height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("Reported FPS:", cap.get(cv2.CAP_PROP_FPS))

    for width, height in [(1280, 720), (1920, 1080)]:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        ret, frame = cap.read()

        if ret:
            h, w = frame.shape[:2]
            print(f"Requested {width}x{height} -> Actual {w}x{h}")
        else:
            print(f"Failed to capture at {width}x{height}")

cap.release()
