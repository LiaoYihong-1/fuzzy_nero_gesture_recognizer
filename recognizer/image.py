import time

from mediapipe.framework.formats import landmark_pb2
from mediapipe import solutions
import cv2
from const import hands


def draw_image(image, results):
    for hand_landmark in results.multi_hand_landmarks:
        hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        hand_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in
            hand_landmark.landmark
        ])
        solutions.drawing_utils.draw_landmarks(
            image,
            hand_landmarks_proto,
            solutions.hands.HAND_CONNECTIONS,
            solutions.drawing_styles.get_default_hand_landmarks_style(),
            solutions.drawing_styles.get_default_hand_connections_style())
    return image


def preprocess_image(image):
    # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (720,480))
    # image = cv2.flip(image, 1)
    return image


def process_image(image):
    image = preprocess_image(image)
    results = hands.process(image)
    return image, results
