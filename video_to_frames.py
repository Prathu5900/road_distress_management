import cv2

# Load video
cap = cv2.VideoCapture("video.mp4")

frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Show frame
    cv2.imshow("Frame", frame)

    # Save frame (optional)
    cv2.imwrite(f"frame_{frame_count}.jpg", frame)

    frame_count += 1

    # Press 'q' to stop early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

fps = cap.get(cv2.CAP_PROP_FPS)
print("FPS:", fps)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Resolution:", width, "x", height)

cap.release()
cv2.destroyAllWindows()