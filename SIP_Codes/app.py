import tkinter as tk
from tkinter import filedialog, ttk
import cv2
import os
import numpy as np
import subprocess
import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model('suspicious25_activity_model.keras')

# Function to classify frame as suspicious or normal
def classify_frame(frame):
    # Preprocess frame
    frame = cv2.resize(frame, (224, 224))
    frame = np.expand_dims(frame, axis=0)
    
    # Predict class (0: normal, 1: suspicious)
    prediction = model.predict(frame)
    
    return "Suspicious" if prediction[0][0] > 0.5 else "Normal"

def upload_video():
    filename = filedialog.askopenfilename()
    if filename:
        return filename
    else:
        return None

def generate_frames(video_path):
    # Extract frames from the uploaded video
    cap = cv2.VideoCapture(video_path)
    frame_folder = 'frames'
    os.makedirs(frame_folder, exist_ok=True)
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = os.path.join(frame_folder, f'frame{count}.jpg')
        cv2.imwrite(frame_path, frame)
        count += 1
    cap.release()
    return frame_folder

def detect_suspicious_activity(frame_folder):
    # Detect suspicious activity in the frames
    suspicious_frames = []
    for filename in os.listdir(frame_folder):
        frame_path = os.path.join(frame_folder, filename)
        frame = cv2.imread(frame_path)
        result = classify_frame(frame)
        if result == "Suspicious":
            suspicious_frames.append(filename)
    return suspicious_frames

def display_frames(frame_folder):
    # Open the folder containing the generated frames
    subprocess.Popen(['explorer', frame_folder])

def cleanup_frames(frame_folder):
    # Remove all files in the frame folder
    for filename in os.listdir(frame_folder):
        file_path = os.path.join(frame_folder, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)

def main():
    root = tk.Tk()
    root.title("Suspicious Activity Detection In Cow Farm")

    # Style configuration
    style = ttk.Style(root)
    style.configure('TButton', padding=10, font=('Helvetica', 12))
    style.configure('TLabel', font=('Helvetica', 14))
    style.configure('Title.TLabel', font=('Helvetica', 20, 'bold'))

    # Main frame
    main_frame = ttk.Frame(root, padding=(20, 10))
    main_frame.grid(row=0, column=0, sticky="nsew")

    # Title
    title_label = ttk.Label(main_frame, text="Cow Farm Surveillance", style='Title.TLabel')
    title_label.grid(row=0, column=0, columnspan=2, pady=10, sticky="nsew")

    # Buttons
    video_path = None

    def browse_video():
        nonlocal video_path
        video_path = upload_video()
        if video_path:
            result_label.config(text="Video uploaded successfully!")

    def generate_frames_and_display():
        if video_path:
            frame_folder = generate_frames(video_path)
            display_frames(frame_folder)
            suspicious_frames = detect_suspicious_activity(frame_folder)
            total_frames = len(os.listdir(frame_folder))
            suspicious_count = len(suspicious_frames)
            
            # Determine the overall status
            if suspicious_count > total_frames / 2:
                overall_status_label.config(text="Overall Status: The Activity in the cow farm is Suspicious.")
            else:
                overall_status_label.config(text="Overall Status: Everything is fine and Normal.")
            
            # Cleanup frames after processing
            cleanup_frames(frame_folder)
        else:
            result_label.config(text="Please upload a video first!")

    browse_button = ttk.Button(main_frame, text="Browse & Upload Video", command=browse_video)
    browse_button.grid(row=1, column=0, padx=10, pady=10)

    generate_button = ttk.Button(main_frame, text="Generate Frames", command=generate_frames_and_display)
    generate_button.grid(row=1, column=1, padx=10, pady=10)

    # Result labels
    result_label = ttk.Label(main_frame, text="", style='TLabel')
    result_label.grid(row=2, column=0, columnspan=2, pady=10)

    overall_status_label = ttk.Label(main_frame, text="", style='TLabel')
    overall_status_label.grid(row=3, column=0, columnspan=2, pady=10)

    root.mainloop()

if __name__ == "__main__":
    main()
