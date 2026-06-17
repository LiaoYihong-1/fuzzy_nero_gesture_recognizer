from typing import Tuple, Union
import math

import numpy as np

import const
from exceptions import HandNotCompleteException
import statistics
import karman

important_points = [0, 1, 4, 8, 12, 16, 20]
# coordinates contains coordinates of all important points through xyz
coordinates = [[] for _ in range(len(important_points))]


def normalized_to_pixel_coordinates(
        normalized_x: float, normalized_y: float, normalized_z: float, image_width: int,
        image_height: int) -> Union[None, Tuple[float, float, float]]:
    def is_valid_normalized_value(value: float) -> bool:
        return (value > 0 or math.isclose(0, value)) and (value < 1 or
                                                          math.isclose(1, value))

    if not is_valid_normalized_value(normalized_x) or not is_valid_normalized_value(normalized_y):
        raise HandNotCompleteException("Hand not in photo")
    z_px = min(math.floor(normalized_z * image_width), image_width - 1)
    x_px = min(math.floor(normalized_x * image_width), image_width - 1)
    y_px = min(math.floor(normalized_y * image_height), image_height - 1)
    return x_px, y_px, z_px


def read_coordinates(image, results, timestamp) -> None:
    global coordinates
    global important_points
    for hand_landmark in results.multi_hand_landmarks:
        image_rows, image_cols, _ = image.shape
        # covert to coordinate in image.
        for idx in range(len(important_points)):
            landmark = hand_landmark.landmark[important_points[idx]]
            x, y, z = normalized_to_pixel_coordinates(landmark.x, landmark.y, landmark.z, image_cols, image_rows)
            coordinates[idx].append([x, y, z, timestamp])
    return



def separate_coordinates():
    global coordinates
    x_labels = []
    y_labels = []
    z_labels = []
    for i in coordinates:
        figure_x = []
        figure_y = []
        figure_z = []
        for j in i:
            figure_x.append(j[0])
            figure_y.append(j[1])
            figure_z.append(j[2])
        x_labels.append(figure_x)
        y_labels.append(figure_y)
        z_labels.append(figure_z)
    return x_labels, y_labels, z_labels


def get_coordinates():
    global coordinates
    return coordinates


def calculate_displacement(x1, x2) -> float:
    return x2 - x1


def read_unit():
    global coordinates
    result = []
    wrist = coordinates[0]
    cmc = coordinates[1]
    for c in range(len(wrist)):
        result.append(math.sqrt((wrist[c][0] - cmc[c][0]) ** 2 + (wrist[c][1] - cmc[c][1]) ** 2))
    return statistics.mean(result)


'''
:returns a set of list contains gaps by three axes. Every list contains gaps of 7 points by time.
Structure is like a[point][gap_index]
'''


def calculate_gaps():
    global coordinates
    figures_gaps_x = []
    figures_gaps_y = []
    figures_gaps_z = []
    # point[0][1]中，第一个索引指向这个点的第n个坐标，第二个索引指向坐标所属的轴
    # 0 - x, 1 - y, 2 - z
    unit = read_unit()
    for point in coordinates:
        figure_gap_x = []
        figure_gap_y = []
        figure_gap_z = []
        for j in range(len(point) - 1):
            g_x = calculate_displacement(point[j][0], point[j + 1][0]) * 10000 / (unit*(point[j+1][3] - point[j][3]))
            g_y = calculate_displacement(point[j][1], point[j + 1][1]) * 10000 / (unit*(point[j+1][3] - point[j][3]))
            g_z = calculate_displacement(point[j][2], point[j + 1][2]) * 10000 / (unit*(point[j+1][3] - point[j][3]))
            figure_gap_x.append(g_x)
            figure_gap_y.append(g_y)
            figure_gap_z.append(g_z)
        figures_gaps_x.append(figure_gap_x)
        figures_gaps_y.append(figure_gap_y)
        figures_gaps_z.append(figure_gap_z)
    return figures_gaps_x, figures_gaps_y, figures_gaps_z


def calculate_length() -> list:
    global coordinates
    x_labels, y_labels, _ = separate_coordinates()
    wrist_x = x_labels[const.Points.WRIST.value]
    wrist_y = y_labels[const.Points.WRIST.value]
    thumb_cmc_x = x_labels[const.Points.THUMB_CMC.value]
    thumb_cmc_y = y_labels[const.Points.THUMB_CMC.value]
    length = []
    for i in range(len(thumb_cmc_x)):
        l = math.sqrt((wrist_x[i] - thumb_cmc_x[i]) ** 2 + (wrist_y[i] - thumb_cmc_y[i]) ** 2)
        length.append(l)
    return length

def filter_coordinate(dt):
    global coordinates
    coordinates_np = np.array(coordinates)  # 转换为NumPy数组
    filtered_coordinates = karman.apply_kalman_filter(coordinates_np,dt)
    coordinates = filtered_coordinates


def clear():
    global coordinates
    coordinates = [[] for _ in range(len(important_points))]
