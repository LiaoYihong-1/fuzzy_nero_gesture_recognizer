import os.path
import shutil
from const import DIRECTIONS, POINTS, RESULT

def backTrack(axes, depth, name):
    if depth == len(axes):
        if not os.path.exists(name):
            os.mkdir(name)
        return
    for a in axes[depth]:
        name = name + a
        backTrack(axes, depth+1, name)
        name = name[:len(name) - 1]

def create_directory(root):
    point = POINTS.copy()
    directions = DIRECTIONS.copy()
    if not os.path.exists(root):
        os.mkdir(root)
    for p in point:
        path_to_figure = root + "/" + p
        if not os.path.exists(path_to_figure):
            os.mkdir(path_to_figure)
        for d in directions:
            if not os.path.exists(path_to_figure + "/" + d):
                os.mkdir(path_to_figure + "/" + d)

    if not os.path.exists(root+"/hand"):
        os.mkdir(root+"/hand")
    return


def clean(root):
    if os.path.exists(root):
        folder_path = root
        shutil.rmtree(folder_path)

def init():
    create_directory(RESULT)

if __name__ == "__main__":
    init()