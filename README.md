# eye_gaze-for-multiple-choice-question-answer
# Eye Gaze & Head Pose Based Hands-Free Exam Controller

\<p align="center">   \<strong>A Computer Vision-Based Assistive System for Hands-Free Multiple Choice Interaction\</strong> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.x-blue?logo=python](https://img.shields.io/badge/Python-3.x-blue?logo=python)" />   \<img src="[https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)" />   \<img src="[https://img.shields.io/badge/MediaPipe-Face%20Landmarker-orange](https://img.shields.io/badge/MediaPipe-Face%20Landmarker-orange)" />   \<img src="[https://img.shields.io/badge/Project-Computer%20Vision-purple](https://img.shields.io/badge/Project-Computer%20Vision-purple)" /> \</p>

## Overview

This project implements a real-time hands-free interaction system that allows users to answer online multiple-choice questions (A–E) using eye movements and head gestures.

Developed as part of a Computer Vision course at the Faculty of Computer Science, Universitas Brawijaya, this project aims to provide an alternative interaction method for individuals with motor disabilities who may experience difficulties using conventional input devices such as a mouse and keyboard.

The system utilizes **MediaPipe Face Landmarker Tasks API** to detect facial landmarks and iris positions through a webcam. The extracted facial information is processed to control cursor movement, answer selection, scrolling, and question navigation.

Unlike conventional machine learning approaches that require custom dataset training, this implementation uses a pretrained MediaPipe model combined with geometric calculations.

## Key Features

- **Real-Time Facial Landmark Detection:** Detects facial landmarks using MediaPipe Face Landmarker.
- **Eye Gaze Tracking:** Estimates horizontal eye movement using iris displacement.
- **Multiple Choice Selection:** Maps eye gaze into five answer zones (A–E).
- **Blink Detection:** Uses Eye Aspect Ratio (EAR) to recognize intentional blinking.
- **Head Pose Tracking:** Detects head orientation using yaw, pitch, and roll parameters.
- **Gesture-Based Navigation:** Enables scrolling and question navigation through head movements.
- **Hands-Free Interaction:** Controls quiz interfaces without conventional mouse and keyboard input.

## Technologies & Libraries

| Technology          | Description                             |
| ------------------- | --------------------------------------- |
| Python              | Main programming language               |
| OpenCV              | Webcam acquisition and image processing |
| MediaPipe Tasks API | Facial landmark and iris detection      |
| NumPy               | Mathematical and geometric calculations |
| PyAutoGUI           | Mouse and keyboard automation           |
| Keyboard            | Keyboard shortcut detection             |
| Tampermonkey        | Browser interface integration           |

## System Architecture

The system consists of two main components:

### 1. Computer Vision Backend

The Python backend captures webcam frames and processes them using MediaPipe Face Landmarker.

The pretrained `face_landmarker.task` model extracts 478 three-dimensional facial landmarks, including iris landmarks.

Selected landmarks are used to calculate:

- Horizontal iris displacement.
- Eye Aspect Ratio (EAR).
- Head orientation parameters (yaw, pitch, and roll).

The calculated values are translated into system actions through PyAutoGUI.

### 2. Browser Interface Integration

The browser integration uses a Tampermonkey userscript to modify quiz layouts.

The original vertical answer options are transformed into a fixed horizontal floating bar, allowing the eye-tracking system to map gaze positions into five consistent answer zones.

**Note:** The Tampermonkey userscript is part of the project implementation but is not currently included in this repository.

## Interaction Mechanism

| User Input                     | System Action                          |
| ------------------------------ | -------------------------------------- |
| Look horizontally              | Move cursor to answer A–E              |
| Blink for 1.0–2.5 seconds      | Confirm answer selection               |
| Long blink for 3.2–5.0 seconds | Trigger staged submission confirmation |
| Tilt head downward             | Scroll down                            |
| Tilt head upward               | Scroll up                              |
| Tilt head left                 | Previous question (F8)                 |
| Tilt head right                | Next question (F9)                     |

### Eye Gaze Tracking

The system calculates horizontal iris displacement using the iris center and eye corner landmarks.

The following landmark indices are used:

- Right iris center: 468
- Left iris center: 473
- Right eye corners: 133 and 33
- Left eye corners: 362 and 263

The average horizontal iris displacement is normalized using three reference points (A, C, and E) through piecewise normalization.

The normalized output is divided into five answer zones:

| Answer | Normalized Range |
| ------ | ---------------- |
| A      | 0.00–0.20        |
| B      | 0.20–0.42        |
| C      | 0.42–0.56        |
| D      | 0.56–0.78        |
| E      | 0.78–1.00        |

### Blink Detection

Blink detection uses the Eye Aspect Ratio (EAR) method to determine whether the user's eyes are closed.

The implementation uses an EAR threshold of 0.18.

A Lock-on-Blink-Start mechanism locks the currently selected answer before processing the blink confirmation, reducing unintended answer selection.

### Head Pose Tracking

Head movements are interpreted using facial landmark geometry:

- **Pitch:** Controls vertical scrolling.
- **Roll:** Controls previous and next question navigation.
- **Yaw:** Helps determine whether the head is facing an acceptable direction for gaze selection.

## Repository Structure

```text
eye_gaze-for-multiple-choice-question-answer/
│
├── README.md
├── face_landmarker.task
├── main_tugas2.py
├── geometriapproach.py
└── testing.py
```

| File                   | Description                                                              |
| ---------------------- | ------------------------------------------------------------------------ |
| `main_tugas2.py`       | Main implementation of eye gaze and head gesture control.                |
| `geometriapproach.py`  | Experimental geometry-based eye-tracking implementations and approaches. |
| `testing.py`           | Automated gaze classification testing and confusion matrix generation.   |
| `face_landmarker.task` | Pretrained MediaPipe Face Landmarker model.                              |

## Installation & Usage

### Requirements

- Python 3.x
- Webcam
- Windows operating system (recommended for the current keyboard-control configuration)
- Supported web browser
- Tampermonkey extension for browser integration

### 1. Clone the Repository

```bash
git clone https://github.com/PakMadi/eye_gaze-for-multiple-choice-question-answer.git

cd eye_gaze-for-multiple-choice-question-answer
```

### 2. Install Dependencies

```bash
pip install opencv-python numpy pyautogui mediapipe keyboard
```

### 3. Run the Main Application

```bash
python main_tugas2.py
```

The application automatically checks whether `face_landmarker.task` exists locally. If the model is unavailable, it attempts to download the official MediaPipe model.

### 4. Run the Testing Program

```bash
python testing.py
```

The testing program provides an automated gaze classification evaluation mode with randomized answer targets.

The resulting test data can be exported into CSV format and used to generate a confusion matrix.

### 5. Exit the Application

Press:

```text
Ctrl + Shift + Q
```

to terminate the main application.

## Experimental Results

The system was evaluated on three online quiz platforms:

- Quizizz / Wayground
- Google Forms
- Moodle

Each platform underwent 250 experimental answer-selection trials, as documented in the project report.

### Gaze Classification Performance

| Platform     | Accuracy | Precision |  Recall | F1-Score |
| ------------ | -------: | --------: | ------: | -------: |
| Quizizz      |  100.00% |   100.00% | 100.00% |  100.00% |
| Google Forms |   95.60% |    95.68% |  95.60% |   95.61% |
| Moodle       |  100.00% |   100.00% | 100.00% |  100.00% |

### Evaluation Summary

- Quizizz achieved 100% classification accuracy.
- Moodle achieved 100% classification accuracy.
- Google Forms achieved 95.60% classification accuracy.

The classification errors observed on Google Forms were primarily associated with overlapping iris offset boundaries between adjacent answer zones and eye fatigue during prolonged testing.

Head gesture controls were also evaluated for scrolling and question navigation, depending on the platform's supported interaction mechanisms.

*The reported results represent the experimental conditions documented in the academic project report.*

## Limitations

Although the system demonstrates promising results, several limitations remain:

- Sensitivity to low-light environments.
- Accuracy degradation when the distance between the webcam and user's face changes significantly.
- Reduced gaze stability when the user's head moves away from the initial calibration position.
- Potential classification errors near adjacent answer-zone boundaries.
- Eye fatigue during prolonged interaction sessions.

## Future Improvements

Potential improvements include:

- Dynamic eye calibration to adapt to changes in user position.
- Visual noise filtering to improve iris tracking stability.
- Improved gaze normalization for more consistent answer selection.
- Further optimization of head gesture recognition.
- Expanded compatibility with different online examination platforms.

## Contributors

**Made Nugraha Pradnyana**

- System integration.
- Computer Vision implementation.
- System testing and evaluation.

**M. Raihan A. A.**

- System development.
- Implementation and testing.
- Project documentation.

## Acknowledgements

- Google MediaPipe for the pretrained Face Landmarker model.
- OpenCV for real-time image processing.
- The Python open-source ecosystem.

---

\<p align="center">
&#x20; \<strong>Computer Vision Project | Universitas Brawijaya\</strong>
\</p>

\<p align="center">
&#x20; Human-Computer Interaction & Assistive Technology
\</p>

