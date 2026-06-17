from enum import Enum, unique

DATA = 'data'
RESULT = 'result'
DB_NAME = 'data.db'
POINTS = ["thumb_tip", "index_figure_tip", "middle_figure_tip", "ring_figure_tip", "pinky_figure_tip"]
DIRECTIONS = ["x","y"]

@unique
class Points(Enum):
    WRIST = 0
    THUMB_CMC = 1
    THUMB_TIP = 2
    INDEX_FIGURE_TIP = 3
    MIDDLE_FIGURE_TIP = 4
    RING_FIGURE_TIP = 5
    PINKY_FIGURE_TIP = 6