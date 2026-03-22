import cv2
import dlib
from scipy.spatial import distance
from imutils import face_utils
import imutils
from pygame import mixer
import time

# Initialize alarm
mixer.init()
mixer.music.load("alarm.wav")

def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[13], mouth[19])
    B = distance.euclidean(mouth[14], mouth[18])
    C = distance.euclidean(mouth[15], mouth[17])
    D = distance.euclidean(mouth[12], mouth[16])
    return (A + B + C) / (2.0 * D)

# Thresholds
EYE_THRESH = 0.25
MOUTH_THRESH = 0.6
FRAME_CHECK = 15
DISTRACTION_FRAMES = 15

# Load models
detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["mouth"]

# Video capture
cap = cv2.VideoCapture(0)

# Counters
eye_counter = 0
yawn_counter = 0
no_face_counter = 0

# Blink detection
blink_count = 0
blink_flag = False

# Recording variables
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = None
recording = False

# Timer for blink reset
start_time = time.time()

while True:
    ret, frame = cap.read()
    frame = imutils.resize(frame, width=500)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    subjects = detect(gray, 0)
    alarm_on = False

    # Distraction detection
    if len(subjects) == 0:
        no_face_counter += 1
    else:
        no_face_counter = 0

    for subject in subjects:
        shape = predict(gray, subject)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        mouth = shape[mStart:mEnd]

        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
        mar = mouth_aspect_ratio(mouth)

        # Draw contours
        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(mouth)], -1, (0, 255, 0), 1)

        # Blink detection
        if ear < EYE_THRESH:
            eye_counter += 1
            if not blink_flag:
                blink_flag = True
        else:
            if blink_flag:
                blink_count += 1
                blink_flag = False
            eye_counter = 0

        # Yawning detection
        if mar > MOUTH_THRESH:
            yawn_counter += 1
        else:
            yawn_counter = 0

        # Alert condition
        if (eye_counter >= FRAME_CHECK or
            yawn_counter >= FRAME_CHECK or
            no_face_counter >= DISTRACTION_FRAMES):

            alarm_on = True

    # ALERT MODE
    if alarm_on:
        cv2.putText(frame, "ALERT!", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if no_face_counter >= DISTRACTION_FRAMES:
            cv2.putText(frame, "DISTRACTED!", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Start recording
        if not recording:
            filename = f"drowsy_video_{int(time.time())}.avi"
            out = cv2.VideoWriter(filename, fourcc, 20.0,
                                  (frame.shape[1], frame.shape[0]))
            recording = True
            print("Recording started:", filename)

        out.write(frame)

        if not mixer.music.get_busy():
            mixer.music.play(-1)

    # NORMAL MODE
    else:
        mixer.music.stop()

        cv2.putText(frame, "STATUS: AWAKE", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Stop recording
        if recording:
            out.release()
            recording = False
            print("Recording stopped")

    # Display info
    cv2.putText(frame, f"Blinks: {blink_count}", (300, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Reset blink count every 60 sec
    if time.time() - start_time > 60:
        blink_count = 0
        start_time = time.time()

    cv2.imshow("Driver Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
if recording and out is not None:
    out.release()

cap.release()
cv2.destroyAllWindows()