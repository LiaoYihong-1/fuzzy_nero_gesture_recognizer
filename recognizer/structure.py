import os.path
import shutil
from const import POINTS

def create_gesture_directory(root):
    axes_point = ['click_left','click_right','click','down','good','hold_left','left_wave','right_wave','slip_down','still','up']
    if not os.path.exists(root):
        os.mkdir(root)
    for a in axes_point:
        if not os.path.exists(root + "/" + a):
            os.mkdir(root + "/" + a)
    return

def create_video_directory(root):
    if not os.path.exists(root):
        os.mkdir(root)
    create_gesture_directory(root)
    return


def clean(root):
    if os.path.exists(root):
        folder_path = root
        shutil.rmtree(folder_path)

def init():
    create_video_directory("video")


if __name__ == "__main__":
    init()