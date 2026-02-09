
import cv2
import os

VIDEO_PATH = 'data/demovideo.mp4'
OUTPUT_DIR = 'data/frames'

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"Error opening video file {VIDEO_PATH}")
    exit(1)

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = total_frames / fps

print(f"Video Duration: {duration:.2f}s, FPS: {fps}")

seconds = 0
while True:
    # Set frame position needed
    frame_id = int(seconds * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    
    ret, frame = cap.read()
    if not ret:
        break
        
    # Resize for smaller file size (speed up analysis)
    frame = cv2.resize(frame, (640, 360))
    
    # Save frame
    filename = os.path.join(OUTPUT_DIR, f"frame_{seconds:02d}.jpg")
    cv2.imwrite(filename, frame)
    print(f"Saved {filename}")
    
    seconds += 1
    if seconds > duration:
        break

cap.release()
print("Done.")
