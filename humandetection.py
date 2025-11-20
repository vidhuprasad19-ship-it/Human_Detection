import mediapipe as mp
import cv2
import smtplib
import imghdr
from email.message import EmailMessage
import time

# Email credentials
EMAIL_SENDER = 'your email'
EMAIL_PASSWORD = 'your app password '
EMAIL_RECEIVER = 'your email'

def send_email(image_path):
    msg = EmailMessage()
    msg['Subject'] = 'Human Detected - Image Captured'
    msg['From'] = EMAIL_SENDER
    msg['To'] = EMAIL_RECEIVER
    msg.set_content('A human was detected. See attached image.')

    # Read image and attach
    with open(image_path, 'rb') as f:
        file_data = f.read()
        file_type = imghdr.what(f.name)
        file_name = f.name

    msg.add_attachment(file_data, maintype='image', subtype=file_type, filename=file_name)

    # Send email
    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
        smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
        smtp.send_message(msg)
    print(" Email sent successfully!")

# Mediapipe and camera setup
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

captured = False  # To avoid sending multiple emails while continuously detecting

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks:
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        if not captured:  # Take picture only once per detection
            img_name = f"detected_{int(time.time())}.jpg"
            cv2.imwrite(img_name, frame)
            print(f"📸 Image saved: {img_name}")
            send_email(img_name)
            captured = True

    cv2.imshow('Pose Estimation', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
