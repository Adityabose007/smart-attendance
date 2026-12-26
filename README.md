# Smart Attendance System

An automated attendance tracking system built with Python and computer vision that detects and recognizes faces from a live webcam feed and logs attendance with timestamps.

## Features

- **Real-Time Face Recognition:** Identifies registered individuals live via webcam.
- **Automated Logging:** Records names, dates, and timestamps directly to a CSV file or database without manual entry.
- **Duplicate Prevention:** Ensures each person is marked present once per session or day.

## Tech Stack

- **Language:** Python 3
- **Computer Vision:** OpenCV (`opencv-python`)
- **Face Recognition:** `face_recognition` / MediaPipe / Deep Learning
- **Data Handling:** NumPy, Pandas / CSV / SQLite

## Project Structure

```text
smart-attendance/
├── main.py              # Main attendance recognition script
├── images/              # Reference images of registered individuals
├── attendance.csv       # Generated attendance log
├── .gitignore
└── README.md
