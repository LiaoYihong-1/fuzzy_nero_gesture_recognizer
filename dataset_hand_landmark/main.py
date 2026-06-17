import time
from pathlib import Path

import cv2
import numpy as np

import image
import coordinate
import const
import pandas as pd


def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    # 检查视频是否成功打开
    if not cap.isOpened():
        print("Error: Could not open video.")
        exit()
    # 逐帧读取并记录结果
    while True:
        # 读取一帧
        ret, frame = cap.read()
        # 如果读取失败（例如视频结束），退出循环
        if not ret:
            break
        frame, result = image.process_image(frame)
        timestamp_seconds = time.time()
        timestamp = int(timestamp_seconds * 1000)
        if result.multi_hand_world_landmarks:
            coordinate.read_coordinates(frame, result, timestamp)
            image.draw_image(frame, result)
        # 显示当前帧
        # cv2.imshow("Video", frame)

        # 按 'q' 键退出播放
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    # 释放视频对象并关闭窗口
    cap.release()
    cv2.destroyAllWindows()


def read_point_data_from_video(point, direction: str, video, data_list: list):
    video_path = "./source/" + point + "/" + direction + "/" + video
    print("reading from" + video_path)
    read_video(video_path)
    cap = cv2.VideoCapture(video_path)
    coordinate.filter_coordinate(0.04)
    x_gaps, y_gaps, z_gaps = coordinate.calculate_gaps()
    for p in const.Points:
        if p.value < 2 or p.name.lower() != point:
            continue
        x_gap = x_gaps[p.value]
        y_gap = y_gaps[p.value]
        z_gap = z_gaps[p.value]
        for i in range(len(x_gap)):
            data = {
                'x': x_gap[i],
                'y': y_gap[i],
                'z': z_gap[i],
                'point': p.name,
                'x_direction': direction[0],
                'y_direction': direction[1],
                'video': video  # 保留视频来源信息
            }
            data_list.append(data)
    coordinate.clear()


def start():
    directory = Path(const.SOURCE)
    # 遍历当前目录下的所有目录
    for p in directory.iterdir():
        if p.is_dir():  # 判断是否为目录
            if p.name != "hand":
                data_list = []
                for d in Path(p).iterdir():
                    if d.is_dir():
                        for v in Path(d).iterdir():
                            if v.is_file():
                                try:
                                    read_point_data_from_video(p.name, d.name, v.name,data_list)
                                except Exception as e:
                                    print("failed read:" + p.name)
                df = pd.DataFrame(data_list)
                row_count = len(df)
                excel_path = "./" + const.DATA + "/" + p.name + "/" + p.name + ".csv"
                print("writing to" + excel_path)
                df.to_csv(excel_path, index=False)
                print(f"written to {excel_path}, got {row_count} rows")


def read_figure(figure):
    p = Path("source/"+figure)
    if p.is_dir():  # 判断是否为目录
        if p.name != "hand":
            data_list = []
            for d in Path(p).iterdir():
                if d.is_dir():
                    for v in Path(d).iterdir():
                        if v.is_file():
                            try:
                                read_point_data_from_video(p.name, d.name, v.name, data_list)
                            except Exception as e:
                                print("failed read:" + v.name)
            df = pd.DataFrame(data_list)
            print(len(data_list))

            row_count = len(df)
            excel_path = "./" + const.DATA + "/" + p.name + "/" + p.name + ".csv"
            print("writing to" + excel_path)
            df.to_csv(excel_path, index=False)
            print(f"written to {excel_path}, got {row_count} rows")



if __name__ == '__main__':
    # start()
    read_figure("pinky_figure_tip")
    # read_figure("index_figure_tip")
    # read_figure("middle_figure_tip")
    # read_figure("thumb_tip")
    # read_figure("ring_figure_tip")