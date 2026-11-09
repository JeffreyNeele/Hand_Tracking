# Inspired by: https://www.youtube.com/watch?v=1lN4L74BwWo
# More info about mediapipe: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker


import sys
import numpy as np
import cv2
import mediapipe as mp
import time

# Setup camera. - Resolution index: 3 = Width, 4 = Height
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# init hand object for handtracking
hands = mp_hands.Hands(
    max_num_hands = 2, 
    min_detection_confidence = 0.7, 
    min_tracking_confidence = 0.7
    )

def handtracking(image, small):

    height, width, _ = image.shape

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) #cv2 is in BGR, mediapipe is in RGB

    results = hands.process(rgb)
    areaOfInterest = []
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            finger_tips = {
                "Thumb": hand_landmarks.landmark[4],
                "Index": hand_landmarks.landmark[8],
                "Middle": hand_landmarks.landmark[12],
                "Ring": hand_landmarks.landmark[16],
                "Pinky": hand_landmarks.landmark[20]
            }
            

            for name, landmark in finger_tips.items():
                # Get pixel value
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                cv2.putText(image, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.circle(image, (x,y), 5, (0, 255, 0), -1)

            # Draw a rectangle around the hand
            x_min = sys.maxsize
            y_min = sys.maxsize

            x_max = 0
            y_max = 0

            for landmark in hand_landmarks.landmark:

                x_min = min(x_min, landmark.x)
                y_min = min(y_min, landmark.y)

                x_max = max(x_max, landmark.x)
                y_max = max(y_max, landmark.y)

            if small:
                x_min = int(x_min * width)
                y_min = int(y_min * height)
                
                x_max = int(x_max * width)
                y_max = int(y_max * height)
            else:
                x_min = max(0, int(x_min * width) - 20)
                y_min = max(0, int(y_min * height) - 20)

                x_max = min(width, int(x_max * width) + 20)
                y_max = min(height, int(y_max * height) + 20)

            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (255, 255, 255), 1)
            areaOfInterest.append([x_min, y_min, x_max, y_max])

    return image, areaOfInterest

def main():

    # Booleans
    pause = False
    flip = True
    track_hands = True
    small = False

    while True:
        button = cv2.waitKey(1) & 0xFF

        if button == ord('q') or button == 27: # stop program (either with q or esc press)
            break
        if button == ord('f'):
            flip = not flip
        if button == ord('t'):
            track_hands = not track_hands
        if button == ord('s'):
            small = not small
        if button == ord('p'): # pause the camera
            pause = not pause

        if pause:
            continue

        success, img = cap.read() # Read from camera

        attempt = 0

        # Check if camera works
        while not success and attempt < 5:
            time.sleep(2)
            success, img = cap.read()
            attempt += 1

        if not success:
            print("Failed to read from camera, closing application")
            break

        if flip:
            img = cv2.flip(img, 1)

        img_init = img.copy()
        if track_hands:
            img, bbox = handtracking(img, small)

        cv2.imshow("Image", img)

        #(720, 1280, 3) y=720, x=1280, 3=bgr
        img_hands = np.zeros_like(img)
        
        if bbox != []:
            for i in range(0, len(bbox)):
                
                x_min = bbox[i][0]
                x_max = bbox[i][2]
                y_min = bbox[i][1]
                y_max = bbox[i][3]

                img_hands[y_min:y_max, x_min:x_max] = img_init[y_min:y_max, x_min:x_max]

                #test2 = np.zeros((y_max-y_min, x_max-x_min))
                #test2 = img_init[y_min:y_max, x_min:x_max]
                #cv2.imshow(f"hand {i}", test2)

        cv2.imshow("hand(s)", img_hands)
        
    cap.release()
    cv2.destroyAllWindows()


main()