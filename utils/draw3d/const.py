mport mediapipe as mp

LEFT = "L"
DOWN = "D"
RIGHT = "R"
UP = "U"
MID = "M"
FRONT = "F"
BACK = "B"
UNDEFINED = "UN"
left = "Left"
right = "Right"

size = 7
WRIST = 0
THUMB_CMC = 1
THUMB_TIP = 2
INDEX_FIGURE_TIP = 3
MIDDEL_FIGURE_TIP = 4
RING_FIGURE_TIP = 5
PINKY_FIGURE_TIP = 6

SLEEP_TIME = 0.005

hands = mp.solutions.hands.Hands(
     model_complexity=1,
     min_detection_confidence=0.5,
     min_tracking_confidence=0.5,
     max_num_hands=1)
