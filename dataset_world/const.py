from enum import Enum, unique
import mediapipe as mp

DATA = 'data'
SOURCE = 'source'
POINTS = ["thumb_tip", "index_figure_tip", "middle_figure_tip", "ring_figure_tip", "pinky_figure_tip"]


@unique
class Points(Enum):
    WRIST = 0
    THUMB_CMC = 1
    THUMB_TIP = 2
    INDEX_FIGURE_TIP = 3
    middle_FIGURE_TIP = 4
    RING_FIGURE_TIP = 5
    PINKY_FIGURE_TIP = 6


hands = mp.solutions.hands.Hands(
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    max_num_hands=1)
