"""Landmark index sets.

All indices refer to MediaPipe Holistic Landmarker outputs:
  pose: 33 points, face: 478 points (468 mesh + 10 iris), each hand: 21 points.

Face index sets were read from
mediapipe.tasks.python.vision.face_landmarker.FaceLandmarksConnections
(mediapipe 1.2.0) so this file does not need MediaPipe at runtime.
"""

# pose (BlazePose topology)
POSE_L_SHOULDER, POSE_R_SHOULDER = 11, 12
POSE_ARM = [11, 12, 13, 14, 15, 16]  # shoulders, elbows, wrists

# face mesh
LEFT_EYEBROW = [276, 282, 283, 285, 293, 295, 296, 300, 334, 336]
RIGHT_EYEBROW = [46, 52, 53, 55, 63, 65, 66, 70, 105, 107]
LEFT_EYE = [249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466]
RIGHT_EYE = [7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LIPS = [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181,
        185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402,
        405, 409, 415]

UPPER_FACE = LEFT_EYEBROW + RIGHT_EYEBROW + LEFT_EYE + RIGHT_EYE + LEFT_IRIS + RIGHT_IRIS  # 60
MOUTH = LIPS  # 40

N_FACE = 478
N_POSE = 33
N_HAND = 21

# mask columns in raw and cached files
MASK_COLS = ["left_hand", "right_hand", "face", "pose"]

# streams produced by partition.py: name -> (number of points or None for flat, feature description)
STREAMS = {
    "M": "42 hand + 6 arm points, shoulder-normalised",
    "U": "60 upper-face points in head frame, minus mean face",
    "O": "40 lip points in head frame, minus mean face",
    "H": "yaw, pitch, roll (radians) + translation (3), head pose",
    "F": "the same 100 face points (U+O) WITHOUT head-pose removal (control for C9)",
}

assert len(UPPER_FACE) == 60 and len(MOUTH) == 40
