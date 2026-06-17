import os.path
import shutil
from const import DATA,SOURCE,POINTS

def backTrack(axes, depth, name):
    if depth == len(axes):
        if not os.path.exists(name):
            os.mkdir(name)
        return
    for a in axes[depth]:
        name = name + a
        backTrack(axes, depth+1, name)
        name = name[:len(name) - 1]

def create_source_directory(root):
    point = POINTS.copy()
    axes_point = [['L','M','R'],['U','M','D']]
    if not os.path.exists(root):
        os.mkdir(root)
    for p in point:
        path_to_figure = root + "/" + p
        if not os.path.exists(path_to_figure):
            os.mkdir(path_to_figure)
        backTrack(axes_point,0, path_to_figure + "/")
    if not os.path.exists(root+"/hand"):
        os.mkdir(root+"/hand")
    if not os.path.exists(root+"/hand/F"):
        os.mkdir(root+"/hand/F")
    if not os.path.exists(root+"/hand/M"):
        os.mkdir(root+"/hand/M")
    if not os.path.exists(root+"/hand/B"):
        os.mkdir(root+"/hand/B")
    return

def create_data_directory(root):
    point = POINTS.copy()
    if not os.path.exists(root):
        os.mkdir(root)
    for p in point:
        path_to_figure = root + "/" + p
        if not os.path.exists(path_to_figure):
            os.mkdir(path_to_figure)
    if not os.path.exists(root+"/hand"):
        os.mkdir(root+"/hand")
    return


def clean(root):
    if os.path.exists(root):
        folder_path = root
        shutil.rmtree(folder_path)

def init():
    create_data_directory(DATA)
    create_source_directory(SOURCE)

def rename():
    create_data_directory(SOURCE)

if __name__ == "__main__":
    # init()
    create_data_directory(DATA)
