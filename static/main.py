import cv2
import image
if __name__ == '__main__':
    video_path = "./left_wave.mp4"  # 替换为你的视频文件路径
    cap = cv2.VideoCapture(video_path)
    # 检查视频是否成功打开
    if not cap.isOpened():
        print("Error: Could not open video.")
        exit()
    # 逐帧读取并播放视频
    while True:
        # 读取一帧
        ret, frame = cap.read()
        # 如果读取失败（例如视频结束），退出循环
        if not ret:
            print("Video playback finished.")
            break
        frame, result = image.process_image(frame)
        if result.multi_hand_world_landmarks:
            image.draw_image(frame, result)
        # 显示当前帧
        cv2.imshow("Video", frame)

        # 按 'q' 键退出播放
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    # 释放视频对象并关闭窗口
    cap.release()
    cv2.destroyAllWindows()
