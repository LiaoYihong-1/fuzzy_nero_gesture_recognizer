import cv2

import const


def read(point, direction, name):
    # 设置视频保存路径
    output_path = "./source/" + point + "/" + direction + "/" + name +".mp4"  # 修改为您的保存路径

    # 打开摄像头
    cap = cv2.VideoCapture(0)  # 0 表示默认摄像头，如果有多个摄像头可以尝试 1, 2, ...

    # 检查摄像头是否成功打开
    if not cap.isOpened():
        print("无法打开摄像头")
        exit()

    # 获取摄像头的帧宽度和高度
    frame_width = 640
    frame_height = 480

    # 设置视频编码器和输出文件
    fourcc = cv2.VideoWriter_fource(*'mp4v')  # 编码格式为MP4
    out = cv2.VideoWriter(output_path, fourcc, 20.0, (frame_width, frame_height))  # 20.0 是帧率

    print("开始录制视频，按 'q' 键退出并保存...")
    while True:
        # 读取一帧
        ret, frame = cap.read()
        if not ret:
            print("无法读取帧")
            break

        # 显示帧
        cv2.imshow('Recording', frame)

        # 将帧写入视频文件
        out.write(frame)

        if cv2.getWindowProperty('Recording', cv2.WND_PROP_VISIBLE) < 1:
            print("检测到窗口关闭，视频录制结束，保存中...")
            break

        # 按 'q' 键退出
        if (cv2.waitKey(1) & 0xFF == ord('q')) or (cv2.waitKey(1) & 0xFF == ord('p[')):
            print("视频录制结束，保存中...")
            break

    # 释放资源
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"视频已保存到: {output_path}")

if __name__ == "__main__":
    read(const.Points.RING_FIGURE_TIP.name.lower(), "MD", "3")