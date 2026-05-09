import cv2
import mediapipe as mp
import numpy as np
from pynput.mouse import Controller
import tkinter as tk

mouse = Controller()
cam = cv2.VideoCapture(0)
face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)

root = tk.Tk()
screen_w = root.winfo_screenwidth()
screen_h = root.winfo_screenheight()

SPEED_BOOST = 1.8
SMOOTHING = 15

calib_points = []
calib_done = False
prev_x, prev_y = 0, 0
x_min, x_max, y_min, y_max = 0, 0, 0, 0

print("СМОТРИ В УГЛЫ И НАЖИМАЙ C")
print("1. ЛЕВЫЙ ВЕРХ | 2. ПРАВЫЙ ВЕРХ | 3. ЛЕВЫЙ НИЗ | 4. ПРАВЫЙ НИЗ")

while True:
    _, frame = cam.read()
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = face_mesh.process(rgb_frame)
    landmark_points = output.multi_face_landmarks
    frame_h, frame_w, _ = frame.shape
    
    if landmark_points:
        landmarks = landmark_points.landmark
        iris = landmarks[468]
        
        if not calib_done:
            msg = f"Point {len(calib_points)+1}/4. Look and press C"
            cv2.putText(frame, msg, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            if cv2.waitKey(1) & 0xFF == ord('c'):
                calib_points.append([iris.x, iris.y])
                print(f"Point {len(calib_points)} fixed")
                
                if len(calib_points) == 4:
                    calib_done = True
                    pts = np.array(calib_points)
                    x_min_raw, y_min_raw = pts.min(axis=0)
                    x_max_raw, y_max_raw = pts.max(axis=0)
                    
                    x_center = (x_min_raw + x_max_raw) / 2
                    y_center = (y_min_raw + y_max_raw) / 2
                    
                    x_min = x_center - (x_center - x_min_raw) / SPEED_BOOST
                    x_max = x_center + (x_max_raw - x_center) / SPEED_BOOST
                    y_min = y_center - (y_center - y_min_raw) / SPEED_BOOST
                    y_max = y_center + (y_max_raw - y_center) / SPEED_BOOST
                    print("Calibration done")
        
        else:
            target_x = np.interp(iris.x, (x_min, x_max), (0, screen_w))
            target_y = np.interp(iris.y, (y_min, y_max), (0, screen_h))
            
            curr_x = prev_x + (target_x - prev_x) / SMOOTHING
            curr_y = prev_y + (target_y - prev_y) / SMOOTHING
            
            mouse.position = (int(curr_x), int(curr_y))
            prev_x, prev_y = curr_x, curr_y
        
        cv2.circle(frame, (int(iris.x * frame_w), int(iris.y * frame_h)), 3, (0, 255, 0), -1)
    
    cv2.imshow('Eye Control', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
