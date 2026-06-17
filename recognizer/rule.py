import platform
from enum import Enum, unique

from tensorflow.python.ops.metrics_impl import false_negatives

from utils import find_key
import const
from typing import Tuple
from exceptions import KeyNotEnoughException


@unique
class Error_Type(Enum):
    error_account_points = "Only input %d elements to set moving directions" % len(const.POINTS)
    error_invalid_direction = "Invalid direction definition"

def all_figure():
    return [const.THUMB_TIP, const.INDEX_FIGURE_TIP, const.MIDDLE_FIGURE_TIP,
            const.RING_FIGURE_TIP, const.PINKY_FIGURE_TIP]


class Gesture:
    def __init__(self, hand=None, name=None):
        self.__name = name
        self.__hand = hand
        self.__x = [const.UNDEFINED for _ in range(len(const.POINTS))]
        self.__y = [const.UNDEFINED for _ in range(len(const.POINTS))]

    def set_name(self, name):
        self.__name = name

    def get_name(self):
        return self.__name

    def get_x(self) -> list:
        return self.__x

    def get_y(self) -> list:
        return self.__y


    def set_x(self, x) -> None:
        assert len(x) == len(const.POINTS), Error_Type.error_account_points.value
        for i in range(len(const.POINTS)):
            assert x[i] == const.MID or x[i] == const.RIGHT or x[i] == const.LEFT or x[
                i] == const.UNDEFINED, Error_Type.error_invalid_direction.value
        self.__x = x[:]

    def set_y(self, y) -> None:
        assert len(y) == len(const.POINTS), Error_Type.error_account_points.value
        for i in range(len(const.POINTS)):
            assert y[i] == const.MID or y[i] == const.UP or y[i] == const.DOWN or y[
                i] == const.UNDEFINED, Error_Type.error_invalid_direction.value
        self.__y = y[:]


    def get_hand(self):
        return self.__hand

    def set_hand(self, hand):
        self.__hand = hand

    def copy(self):
        g = Gesture(self.__hand)
        g.set_y(self.get_y())
        g.set_x(self.get_x())
        return g

# def compare(x: list, y: list, hand: str, name: str) -> bool:
#     name = name.upper()
#     for i in range(len(rules[Gesture_Type(name)])):
#         g = rules[Gesture_Type(name)][i]
#         if hand == g.get_hand():
#             gx = g.get_x()
#             gy = g.get_y()
#             if gx == x and gy == y:
#                 return True
#     return False

def compare_gesture(g1, g2):
    if g1.get_x() != g2.get_x():
        return False
    if g1.get_y() != g2.get_y():
        return False
    return True

@unique
class Gesture_Type(Enum):
    CLICK = "CLICK"
    CLICK_LEFT = "CLICK_LEFT"
    CLICK_RIGHT = "CLICK_RIGHT"
    DOWN = "DOWN"
    GOOD = "GOOD"
    LEFT_WAVE = "LEFT_WAVE"
    RIGHT_WAVE = "RIGHT_WAVE"
    SLIP_DOWN = "SLIP_DOWN"
    STILL = "STILL"
    UP = "UP"


rules = {g.name: [] for g in Gesture_Type}


def init_click():
    g = Gesture(const.left, Gesture_Type.CLICK.name)
    g.set_x([const.MID, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.DOWN, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.CLICK.name].append(g)
    g = Gesture(const.left, Gesture_Type.CLICK.name)
    g.set_x([const.RIGHT, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.DOWN, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.CLICK.name].append(g)
    g = Gesture(const.left, Gesture_Type.CLICK.name)
    g.set_x([const.LEFT, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.DOWN, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.CLICK.name].append(g)


def init_click_left():
    g = Gesture(const.left, Gesture_Type.CLICK_LEFT.name)
    g.set_x([const.LEFT, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.MID, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.CLICK_LEFT.name].append(g)

def init_click_right():
    g = Gesture(const.left, Gesture_Type.CLICK_RIGHT.name)
    g.set_x([const.RIGHT, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.MID, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.CLICK_RIGHT.name].append(g)
    g = Gesture(const.left, Gesture_Type.CLICK_RIGHT.name)
    g.set_x([const.RIGHT, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.UP, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.CLICK_RIGHT.name].append(g)


def init_down():
    g = Gesture(const.left, Gesture_Type.DOWN.name)
    g.set_x([const.MID, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.MID, const.DOWN, const.DOWN, const.DOWN, const.DOWN])
    rules[Gesture_Type.DOWN.name].append(g)

def init_good():
    g = Gesture(const.left, Gesture_Type.GOOD.name)
    g.set_x([const.MID, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.UP, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.GOOD.name].append(g)
    g = Gesture(const.left, Gesture_Type.GOOD.name)
    g.set_x([const.LEFT, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.UP, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.GOOD.name].append(g)
    g = Gesture(const.left, Gesture_Type.GOOD.name)
    g.set_x([const.RIGHT, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.UP, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.GOOD.name].append(g)


def init_left_wave():
    g = Gesture(const.left, Gesture_Type.LEFT_WAVE.name)
    g.set_x([const.MID, const.LEFT, const.LEFT, const.LEFT, const.LEFT])
    g.set_y([const.MID, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.LEFT_WAVE.name].append(g)


def init_right_wave():
    g = Gesture(const.left, Gesture_Type.RIGHT_WAVE.name)
    g.set_x([const.MID, const.RIGHT, const.RIGHT, const.RIGHT, const.RIGHT])
    g.set_y([const.MID, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.RIGHT_WAVE.name].append(g)

def init_slip_down():
    g = Gesture(const.left, Gesture_Type.SLIP_DOWN.name)
    g.set_x([const.MID, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.MID, const.DOWN, const.DOWN, const.MID, const.MID])
    rules[Gesture_Type.SLIP_DOWN.name].append(g)


def init_still():
    g = Gesture(const.left, Gesture_Type.SLIP_DOWN.name)
    g.set_x([const.MID, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.MID, const.MID, const.MID, const.MID, const.MID])
    rules[Gesture_Type.STILL.name].append(g)

def init_up():
    g = Gesture(const.left, Gesture_Type.SLIP_DOWN.name)
    g.set_x([const.MID, const.MID, const.MID, const.MID, const.MID])
    g.set_y([const.MID, const.UP, const.UP, const.UP, const.UP])
    rules[Gesture_Type.UP.name].append(g)

def init_rules():
    print("inited rules")
    init_down()
    init_click()
    init_good()
    init_click_left()
    init_click_right()
    init_left_wave()
    init_right_wave()
    init_slip_down()
    init_still()
    init_up()
    print("all rules inited by system")