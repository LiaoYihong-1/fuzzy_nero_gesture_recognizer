import os
import sys
import time

import cv2
from tensorflow.python.ops.gen_experimental_dataset_ops import experimental_directed_interleave_dataset_eager_fallback

import image
import coordinate
import const
import loader
from recognizer.rule import init_rules, Gesture, rules, compare_gesture, Gesture_Type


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
        # coordinates = coordinate.get_coordinates()
        # 按 'q' 键退出播放
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    # 释放视频对象并关闭窗口
    cap.release()
    cv2.destroyAllWindows()

def read_point_data_from_video(video_path, data_dict: dict):
    print("reading from " + video_path)
    read_video(video_path)
    coordinate.get_coordinates()
    coordinate.filter_coordinate()
    x_gaps, y_gaps = coordinate.calculate_gaps()
    for p in const.Points:
        point_data = []
        x_gap = x_gaps[p.value]
        y_gap = y_gaps[p.value]
        for i in range(len(x_gap)):
            data = {
                'x': x_gap[i],
                'y': y_gap[i],
                'video': video_path  # 保留视频来源信息
            }
            point_data.append(data)
        data_dict[p.name] = point_data
    coordinate.clear()
    return data_dict

def decode_x(x):
    if x[0] > x[1] and x[0] > x[2]:
        return const.LEFT
    elif x[2] > x[1] and x[2] > x[0]:
        return const.RIGHT
    return const.MID

def decode_y(y):
    if y[0] > y[1] and y[0] > y[2]:
        return const.UP
    elif y[2] > y[1] and y[2] > y[0]:
        return const.DOWN
    return const.MID

def decode_result_v2(result):
    x_directions = []
    y_directions = []
    for index in range(len(result[const.ImportantPoints.THUMB_TIP.name])):
        points_data_x = [const.MID for _ in range(len(const.ImportantPoints))]
        points_data_y = [const.MID for _ in range(len(const.ImportantPoints))]
        for point in const.ImportantPoints:
            points_data = result[point.name]
            x_gap = points_data[index][0][0]
            y_gap = points_data[index][1][0]
            x_direction = decode_x(x_gap)
            y_direction = decode_y(y_gap)
            points_data_x[const.IMPORTANT_POINTS_ORDER[point.name]] = x_direction
            points_data_y[const.IMPORTANT_POINTS_ORDER[point.name]] = y_direction
        x_directions.append(points_data_x)
        y_directions.append(points_data_y)
    return x_directions, y_directions
#
# def decode_result(result):
#     g = Gesture()
#     x_directions = [const.MID for _ in range(len(const.ImportantPoints))]
#     y_directions = [const.MID for _ in range(len(const.ImportantPoints))]
#     ## x_directions = []
#     ## y_directions = []
#     for point in const.ImportantPoints:
#         point_data = result[point.name]
#         x_left_count = 0
#         x_right_count = 0
#         x_mid_count = 0
#         y_up_count = 0
#         y_down_count = 0
#         y_mid_count = 0
#         for data in point_data:
#             x_gaps = data[0]
#             y_gaps = data[1]
#             for i in range(len(x_gaps)):
#                 x = x_gaps[i]
#                 x_direction = decode_x(x)
#                 y = y_gaps[i]
#                 y_direction = decode_y(y)
#                 if x_direction == const.LEFT:
#                     x_left_count += 1
#                 elif x_direction == const.RIGHT:
#                     x_right_count += 1
#                 else:
#                     x_mid_count += 1
#                 if y_direction == const.UP:
#                     y_up_count += 1
#                 elif y_direction == const.DOWN:
#                     y_down_count += 1
#                 else:
#                     y_mid_count += 1
#         if x_left_count > x_right_count and x_left_count > x_mid_count:
#             x_directions[const.IMPORTANT_POINTS_ORDER[point.name]] = const.LEFT
#         elif x_right_count > x_left_count and x_right_count > x_mid_count:
#             x_directions[const.IMPORTANT_POINTS_ORDER[point.name]] = const.RIGHT
#         else:
#             x_directions[const.IMPORTANT_POINTS_ORDER[point.name]] = const.MID
#         if y_up_count > y_down_count and y_up_count > y_mid_count:
#             y_directions[const.IMPORTANT_POINTS_ORDER[point.name]] = const.UP
#         elif y_down_count > y_up_count and y_down_count > y_mid_count:
#             y_directions[const.IMPORTANT_POINTS_ORDER[point.name]] = const.DOWN
#         else:
#             y_directions[const.IMPORTANT_POINTS_ORDER[point.name]] = const.MID
#     g.set_x(x_directions)
#     g.set_y(y_directions)
#     print(x_directions)
#     print(y_directions)
#     return g

# def accuracy(dir):
#     amount = 0
#     proper = 0
#     """
#     遍历指定文件夹及其所有子目录，打印目录名和文件名
#     :param folder_path: 目标文件夹路径（如 "D:/my_project"）
#     """
#     # 遍历所有目录和文件
#     models = loader.load_all_models("result")
#     init_rules()
#     for root, dirs,_ in os.walk(dir):
#         # 打印当前目录路径
#         print(f"📂 当前目录: {root}")
#
#         # 打印当前目录下的所有子目录名
#         if dirs:
#             for dir_name in dirs:
#                 print("  子目录:")
#                 print(f"    - {dir_name}")
#                 dir_name = dir_name.upper()
#                 for gesture_dir,_, files in os.walk(root+"\\"+dir_name):
#                     # 打印当前目录下的所有文件名
#                     if files:
#                         for file_name in files:
#                             try:
#                                 print(f"    - {file_name}")
#                                 result = {}
#                                 video_path = os.path.join(gesture_dir, file_name)
#                                 data_dict = {}
#                                 data_dict = read_point_data_from_video(video_path, data_dict)
#                                 print("文件名："+file_name)
#                                 for point in const.ImportantPoints:
#                                     point_list = []
#                                     model_x = models[point.name.lower() + '_x']
#                                     model_y = models[point.name.lower() + '_y']
#                                     for segment in data_dict[point.name]:
#                                         x_gap = segment['x']
#                                         y_gap = segment['y']
#                                         x_result = model_x.predict([x_gap], verbose=0)
#                                         y_result = model_y.predict([y_gap], verbose=0)
#                                         point_list.append([x_result, y_result])
#                                     result[point.name] = point_list
#                                 # print(result)
#                                 g = decode_result(result)
#                                 # print(g.get_x())
#                                 # print(g.get_y())
#                                 amount+=1
#                                 for r in rules[dir_name.upper()]:
#                                     if compare_gesture(r, g):
#                                         proper+=1
#                                 print("正确的：" + str(proper))
#                             except ValueError:
#                                 print("失败读取："+file_name)
#                                 continue
#     return proper,amount, proper/amount



def accuracy_v2(dir):
    amount = 0
    proper = 0
    fail_file = []
    global spent_time
    """
    遍历指定文件夹及其所有子目录，打印目录名和文件名
    :param folder_path: 目标文件夹路径（如 "D:/my_project"）
    """
    # 遍历所有目录和文件
    models = loader.load_all_models("result")
    init_rules()
    for root, dirs,_ in os.walk(dir):
        # 打印当前目录路径
        print(f"📂 当前目录: {root}")

        # 打印当前目录下的所有子目录名
        if dirs:
            print(dirs)
            for dir_name in dirs:
                print("  子目录:")
                print(f"    - {dir_name}")
                dir_name = dir_name.upper()
                for gesture_dir,_, files in os.walk(root+"\\"+dir_name):
                    # 打印当前目录下的所有文件名
                    if files:
                        for file_name in files:
                            try:
                                print(f"    - {file_name}")
                                result = {}
                                video_path = os.path.join(gesture_dir, file_name)
                                data_dict = {}
                                data_dict = read_point_data_from_video(video_path, data_dict)
                                print("文件名："+file_name)
                                for point in const.ImportantPoints:
                                    point_list = []
                                    model_x = models[point.name.lower() + '_x']
                                    model_y = models[point.name.lower() + '_y']
                                    for segment in data_dict[point.name]:
                                        x_gap = segment['x']
                                        y_gap = segment['y']
                                        x_result = model_x.predict([x_gap], verbose=0)
                                        y_result = model_y.predict([y_gap], verbose=0)
                                        point_list.append([x_result, y_result])
                                    result[point.name] = point_list
                                x_decoded_result, y_decoded_result = decode_result_v2(result)
                                x_decoded_result_with_window = decode_x_result_with_window(x_decoded_result,
                                                                                           window_size=7)
                                y_decoded_result_with_window = decode_y_result_with_window(y_decoded_result,
                                                                                           window_size=7)
                                found = False
                                for i in range(len(x_decoded_result_with_window)):
                                    start_time = time.time()
                                    x_result = x_decoded_result_with_window[i]
                                    y_result = y_decoded_result_with_window[i]
                                    g = Gesture()
                                    g.set_y(y_result)
                                    g.set_x(x_result)
                                    for r in rules[dir_name.upper()]:
                                        if compare_gesture(r, g):
                                            proper += 1
                                            found = True
                                            break
                                    if found:
                                        break
                                    end_time = time.time()
                                    spent_time += end_time - start_time
                                    break
                                if not found:
                                    fail_file.append(file_name)
                                print("花费时间：" + str(spent_time))
                                amount+=1
                                print("正确的：" + str(proper))
                                print("总共：" + str(amount))
                                print("faile files:" ,fail_file)
                            except ValueError:
                                print("失败读取："+file_name)
                                continue
    return proper,amount, proper/amount, fail_file

def decode_x_result_with_window(result, window_size):
    if len(result) < window_size:
        return result
    decoded_result = []
    for i in range(len(result) - window_size + 1):
        range_result = result[i:i + window_size]
        range_decoded_result = [const.MID for _ in range(len(range_result[0]))]
        for j in range(len(range_result[0])):
            m_count = 0
            l_count = 0
            r_count = 0
            direction = const.MID
            for k in range(len(range_result)):
                if range_result[k][j] == const.MID:
                    m_count += 1
                elif range_result[k][j] == const.LEFT:
                    l_count += 1
                elif range_result[k][j] == const.RIGHT:
                    r_count += 1
            if m_count > l_count and m_count > r_count:
                direction = const.MID
            elif r_count > l_count and r_count > m_count:
                direction = const.RIGHT
            elif l_count > m_count and l_count > r_count:
                direction = const.LEFT
            range_decoded_result[j] = direction
        decoded_result.append(range_decoded_result)
    return decoded_result


def decode_y_result_with_window(result, window_size):
    if len(result) < window_size:
        return result
    decoded_result = []
    for i in range(len(result) - window_size + 1):
        range_result = result[i:i + window_size]
        range_decoded_result = [const.MID for _ in range(len(range_result[0]))]
        for j in range(len(range_result[0])):
            m_count = 0
            u_count = 0
            d_count = 0
            direction = const.MID
            for k in range(len(range_result)):
                if range_result[k][j] == const.MID:
                    m_count += 1
                elif range_result[k][j] == const.UP:
                    u_count += 1
                elif range_result[k][j] == const.DOWN:
                    d_count += 1
            if m_count > u_count and m_count > d_count:
                direction = const.MID
            elif u_count > d_count and u_count > m_count:
                direction = const.UP
            elif d_count > m_count and d_count > u_count:
                direction = const.DOWN
            range_decoded_result[j] = direction
        decoded_result.append(range_decoded_result)
    return decoded_result

## 对手势进行一次判定所需时间
import time
import concurrent.futures


# 请确保顶部导入了 concurrent.futures

import time
import concurrent.futures
import tensorflow as tf

# ================= 全局资源初始化 =================
# 1. 提前创建全局线程池常驻内存，避免重复创建销毁的开销
# 注意：这行代码放在函数外部（模块级别）
GLOBAL_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=5)


# =================================================

def spent_time_counter(video):
    models = loader.load_all_models("result")

    try:
        print(f"    - {video}")
        result = {}
        data_dict = {}
        data_dict = read_point_data_from_video(video, data_dict)
        print("文件名：" + video)

        # 将推理函数定义在这里，可以直接访问 models 和 data_dict
        def predict_single_point(point):
            model_x = models[point.name.lower() + '_x']
            model_y = models[point.name.lower() + '_y']
            segment = data_dict[point.name][0]

            # 使用 Tensor 底层调用，彻底绕过 model.predict() 的庞大开销
            x_tensor = tf.convert_to_tensor([segment['x']], dtype=tf.float32)
            y_tensor = tf.convert_to_tensor([segment['y']], dtype=tf.float32)

            x_result = model_x(x_tensor, training=False).numpy()
            y_result = model_y(y_tensor, training=False).numpy()

            return point.name, [[x_result, y_result]]

        # >>>>>>>>>>>>>>>>> 严格计时开始 >>>>>>>>>>>>>>>>>
        start_time = time.time()

        # 2. 直接使用全局线程池提交任务，零启动延迟
        future_to_point = {
            GLOBAL_EXECUTOR.submit(predict_single_point, point): point
            for point in const.ImportantPoints
        }

        # 并发收集结果
        for future in concurrent.futures.as_completed(future_to_point):
            point_name, point_result = future.result()
            result[point_name] = point_result

        # 解码与匹配逻辑
        x_decoded_result, y_decoded_result = decode_result_v2(result)
        x_decoded_result_with_window = decode_x_result_with_window(x_decoded_result, window_size=7)
        y_decoded_result_with_window = decode_y_result_with_window(y_decoded_result, window_size=7)

        found = False
        for i in range(len(x_decoded_result_with_window)):
            x_result_val = x_decoded_result_with_window[i]
            y_result_val = y_decoded_result_with_window[i]
            g = Gesture()
            g.set_y(y_result_val)
            g.set_x(x_result_val)
            for r in rules["CLICK_LEFT"]:
                if compare_gesture(r, g):
                    found = True
                    break
            if found:
                break
        print("result:"+ str(found))
        # <<<<<<<<<<<<<<<<< 严格计时结束 <<<<<<<<<<<<<<<<<
        end_time = time.time()

        print("实际推理与匹配花费时间：" + str(end_time - start_time))

    except ValueError:
        print("失败读取：" + video)
    except Exception as e:
        print(f"处理出错：{video}, 错误信息：{str(e)}")


# (可选) 当你所有的视频都处理完毕，程序准备退出时，可以优雅地关闭全局线程池：
# GLOBAL_EXECUTOR.shutdown(wait=True)

if __name__ == "__main__":
    # proper,amount, accuracy, fail_file = accuracy_v2("video")
    # print("准确率：",accuracy)
    # print("失败:",fail_file)
    # print("总数", amount)
    for i in range(10):
        spent_time_counter("left_wave_huang.mp4")
    print("finished")
