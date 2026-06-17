import numpy as np

class KalmanFilter:
    def __init__(self, dt=0.04, process_noise=1e-4, measurement_noise=3e-1):
        """
        :param dt: 帧间隔时间（默认30fps，即0.033秒）
        :param process_noise: 过程噪声协方差（Q），控制平滑程度（越大越不平滑）
        :param measurement_noise: 测量噪声协方差（R），控制对新观测的信任度（越小越信任）
        """
        # 状态向量：[位置, 速度]
        self.x = np.array([[0.0], [0.0]])
        # 状态转移矩阵（匀速运动模型）
        self.F = np.array([[1, dt], [0, 1]])
        # 观测矩阵（仅观测位置）
        self.H = np.array([[1, 0]])
        # 过程噪声协方差
        self.Q = np.array([[process_noise, 0], [0, process_noise]])
        # 测量噪声协方差
        self.R = np.array([[measurement_noise]])
        # 状态协方差矩阵
        self.P = np.eye(2)

    def predict(self):
        """预测下一步状态"""
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.x[0, 0]  # 返回预测的位置

    def update(self, z):
        """用新观测值更新状态"""
        # 计算卡尔曼增益
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        # 更新状态
        self.x += np.dot(K, (z - np.dot(self.H, self.x)))
        # 更新协方差
        self.P = np.dot((np.eye(2) - np.dot(K, self.H)), self.P)
        return self.x[0, 0]  # 返回滤波后的位置


def apply_kalman_filter(coordinates, dt=0.04):
    """
    对所有关键点的x/y/z轴坐标应用卡尔曼滤波
    :param coordinates: 原始坐标数组，形状为[n_points, n_frames, 4]
    :param dt: 帧间隔时间（从timestamp计算更准确，这里简化为固定值）
    :return: 滤波后的坐标数组，形状与输入一致
    """
    n_points, n_frames, _ = coordinates.shape
    filtered_coords = np.copy(coordinates)

    # 为每个关键点的x/y/z轴分别初始化滤波器
    kf_dict = {}
    for point_idx in range(n_points):
        kf_dict[point_idx] = {
            'x': KalmanFilter(dt=dt),
            'y': KalmanFilter(dt=dt),
        }
        # ✅ 新增：用第一帧真实坐标初始化滤波器位置，解决整体偏移
        first_x, first_y, _, _ = coordinates[point_idx][0]
        kf_dict[point_idx]['x'].x[0, 0] = first_x
        kf_dict[point_idx]['y'].x[0, 0] = first_y
    # 逐帧处理每个关键点
    for frame_idx in range(n_frames):
        for point_idx in range(n_points):
            x_raw, y_raw, z_raw, conf = coordinates[point_idx][frame_idx]

            # 先预测，再用观测更新
            kf_x = kf_dict[point_idx]['x']
            kf_x.predict()
            filtered_x = kf_x.update(x_raw)

            kf_y = kf_dict[point_idx]['y']
            kf_y.predict()
            filtered_y = kf_y.update(y_raw)

            # 更新滤波后的坐标
            filtered_coords[point_idx][frame_idx] = [filtered_x, filtered_y, z_raw, conf]


    return filtered_coords
