import cv2
import os
import numpy as np

video_path = "/home/aouyouce/Bureau/Postdoc_folders/Test_Hang/transfer_11806739_files_41b02d67/curvature.wmv"
output_dir = "/home/aouyouce/Bureau/Postdoc_folders/Test_Hang/transfer_11806739_files_41b02d67/Curves"
os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)

frame_step = 1
frame_idx = 0
saved_idx = 1

times = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % frame_step == 0:
        filename = f"frame{saved_idx:05d}.jpg"
        cv2.imwrite(os.path.join(output_dir, filename), frame)

        t = frame_idx / fps
        times.append(t)

        saved_idx += 1

    frame_idx += 1

cap.release()

np.savetxt(os.path.join(output_dir, "times.txt"), times)
print("Done.")

