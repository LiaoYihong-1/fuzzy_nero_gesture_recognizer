import os
import random
import time

import tensorflow as tf
import pandas as pd
from matplotlib import pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
import numpy as np
from anfis import create_anfis_model


def remove_outliers_grouped(df, coordinate_col, direction_col):
    """按方向分组去除极端值，每个类别内单独计算Z-score"""
    cleaned_groups = []
    # 遍历当前方向的所有类别分组，分别处理
    for _, group in df.groupby(direction_col):
        # 对当前分组内的坐标计算Z-score，过滤 outliers
        z_scores = stats.zscore(group[coordinate_col])
        filtered_group = group[abs(z_scores) < 2.5]
        cleaned_groups.append(filtered_group)
    # 合并所有过滤后的分组
    return pd.concat(cleaned_groups, ignore_index=True)


def load_data(file_path, direction="x"):
    """
    加载并预处理手势方向数据:
    - 按方向分组去除异常值
    - 对标签进行整数编码
    """
    data = pd.read_csv(file_path)
    # 核心优化：根据当前处理方向，对三类方向分组分别去除异常值
    target_coord = direction  # x方向处理x坐标，y方向处理y坐标
    target_label_col = f"{direction}_direction"
    data = remove_outliers_grouped(data, target_coord, target_label_col)

    X = data[[direction]].values
    y = data[target_label_col].values

    # 定义方向编码映射
    mapping = {}
    if direction == "x":
        mapping = {'L': 0, 'M': 1, 'R': 2}  # x方向：左→0，中→1，右→2
    elif direction == "y":
        mapping = {'U': 0, 'M': 1, 'D': 2}  # y方向：上→0，中→1，下→2

    class DirectionEncoder:
        def __init__(self, mapping):
            self.mapping = mapping
            self.inverse_mapping = {v: k for k, v in mapping.items()}

        def fit_transform(self, y):
            return np.array([self.mapping[label] for label in y])

        def inverse_transform(self, y_encoded):
            return np.array([self.inverse_mapping[val] for val in y_encoded])

    # 执行标签编码
    encoder = DirectionEncoder(mapping)
    y = encoder.fit_transform(y)

    return X, y, encoder


def plot_anfis_membership(anfis_layer, feature_names=None, direction_labels=None, figsize=None, dpi=100, save_path=None):
    """
    Plot trained membership functions from an ANFIS layer after training

    Parameters:
        anfis_layer: Trained ANFIS layer instance
        feature_names: List of names for each input feature (optional)
        direction_labels: List of actual direction labels for each membership function, e.g. ['Left', 'Middle', 'Right']
        figsize: Figure size tuple (width, height), default (12, 4 * n_inputs)
        dpi: Image resolution
        save_path: Path to save the figure (optional, if None will just display)

    Usage:
        # After training your model:
        plot_anfis_membership(model.get_layer('anfis'), feature_names=['X Direction'], direction_labels=['Left', 'Middle', 'Right'])
    """
    n_inputs = anfis_layer.n_inputs
    n_mfs = anfis_layer.n_mfs
    mf_type = anfis_layer.mf_type

    # Auto-set figure size
    if figsize is None:
        figsize = (12, 4 * n_inputs)

    # Create subplots for each input feature
    fig, axes = plt.subplots(n_inputs, 1, figsize=figsize, dpi=dpi)
    if n_inputs == 1:
        axes = [axes]

    # Get input range from trained means to set proper x-axis
    if mf_type == 'gaussian':
        all_means = anfis_layer.antecedent_means.numpy().flatten()
        x_min = all_means.min() - 10 * anfis_layer.antecedent_sigmas.numpy().max()
        x_max = all_means.max() + 10 * anfis_layer.antecedent_sigmas.numpy().max()
    elif mf_type in ['bell', 'triangular']:
        if mf_type == 'bell':
            all_centers = anfis_layer.antecedent_c.numpy().flatten()
            all_a = anfis_layer.antecedent_a.numpy().flatten()
        else:  # triangular
            all_centers = anfis_layer.antecedent_b.numpy().flatten()
            all_a = anfis_layer.antecedent_a.numpy().flatten()
            all_c = anfis_layer.antecedent_c.numpy().flatten()
        x_min = all_centers.min() - (np.max(all_a) if mf_type == 'bell' else np.max(all_a)) * 2
        x_max = all_centers.max() + (np.max(all_a) if mf_type == 'bell' else np.max(all_c)) * 2

    x_vals = np.linspace(x_min, x_max, 300)

    # Plot each feature
    for i in range(n_inputs):
        ax = axes[i]
        # Plot each membership function for current feature
        for j in range(n_mfs):
            # Calculate membership values
            y_vals = []
            for x in x_vals:
                if mf_type == 'gaussian':
                    mean = anfis_layer.antecedent_means[i, j].numpy()
                    sigma = np.exp(anfis_layer.antecedent_sigmas[i, j].numpy())
                    y = np.exp(-0.5 * ((x - mean) / sigma) ** 2)
                elif mf_type == 'bell':
                    # 注意：a 和 b 必须用 np.exp 还原！
                    a = anfis_layer.antecedent_a[i, j].numpy()
                    b = anfis_layer.antecedent_b[i, j].numpy()
                    c = anfis_layer.antecedent_c[i, j].numpy()  # c 不需要还原，直接取

                    y = 1 / (1 + (((x - c) / a) ** 2) ** b)
                elif mf_type == 'triangular':
                    a = min(anfis_layer.antecedent_a[i, j].numpy(),
                            anfis_layer.antecedent_b[i, j].numpy(),
                            anfis_layer.antecedent_c[i, j].numpy())
                    c = max(anfis_layer.antecedent_a[i, j].numpy(),
                            anfis_layer.antecedent_b[i, j].numpy(),
                            anfis_layer.antecedent_c[i, j].numpy())
                    b = (anfis_layer.antecedent_a[i, j].numpy() +
                         anfis_layer.antecedent_b[i, j].numpy() +
                         anfis_layer.antecedent_c[i, j].numpy()) - a - c
                    y = max(0, min((x - a) / (b - a + 1e-8), (c - x) / (c - b + 1e-8)))
                y_vals.append(y)

            # ✅ 使用方向标签替换默认命名
            if direction_labels is not None and j < len(direction_labels):
                mf_label = direction_labels[j]
            else:
                mf_label = f'MF {j + 1}'

            ax.plot(x_vals, y_vals, linewidth=2.5, label=mf_label)
            # Mark peak
            if mf_type == 'gaussian':
                peak_x = anfis_layer.antecedent_means[i, j].numpy()
            elif mf_type == 'bell':
                peak_x = anfis_layer.antecedent_c[i, j].numpy()
            else:  # triangular
                peak_x = b if mf_type == 'triangular' else anfis_layer.antecedent_b[i, j].numpy()
            ax.scatter([peak_x], [1], zorder=5, s=60)

        # Format subplot
        title = f'Input Feature {i + 1}: {feature_names[i]}' if feature_names is not None else f'Input Feature {i + 1}'
        ax.set_title(f'{title} ({mf_type} membership functions after training)', fontsize=13)
        ax.set_xlabel('Input Value', fontsize=11)
        ax.set_ylabel('Membership Degree (0-1)', fontsize=11)
        ax.set_ylim(-0.05, 1.1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=10)

    plt.tight_layout()

    # Save or show
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    else:
        plt.show()


def draw_loss(best_history,best_epoch, point, direction):
    if best_history is None:
        return
    train_loss_list = best_history['loss']
    val_loss_list = best_history['val_loss']

    # x 轴就是轮数，从 1 到 best_epoch
    epochs_range = range(1, best_epoch + 1)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, train_loss_list, label='Training Loss')
    plt.plot(epochs_range, val_loss_list, label='Validation Loss')
    plt.title(f'Loss Curve for Best Model ({point} {direction})')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    save_dir = f'./result/{point.lower()}/{direction.lower()}/'
    png_path = os.path.join(save_dir, f'loss_curve_{direction}.png')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close()

def train_best_model(point, direction="x"):
    print(f"Training {point.lower()} {direction}")
    file_path = f'./data/{point.lower()}/{point.lower()}.csv'
    X, y, _ = load_data(file_path, direction)

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # 步骤2: 创建并训练ANFIS模型
    # 参数说明:
    # n_inputs: 输入特征数 (x_speed, y_speed)
    # n_mfs: 每个输入特征的模糊集数量 (3: 慢/中/快)
    # n_outputs: 输出类别数 (9个方向)
    # mf_type: 隶属函数类型 ('gaussian'/'gbellmf')
    # epoch: 训练轮数
    # optimizer: 优化器 ('sgd'/'adam'/'lbfgs')
    # epochs = [100, 150, 200, 500]
    # batch_sizes = [8, 16, 32, 64, 128]
    # learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]  # 调整为6个值
    # optimizers = ["adam"]
    # mf_types = ["gaussian","bell"]
    epochs = [500]
    batch_sizes = [8]
    learning_rates = [0.001]
    optimizers = ["adam"]
    mf_types = ["bell"]

    best_optimizer = ""
    best_mf_type = ""
    best_epoch = 0
    best_batch = 0
    best_learning_rate = 0
    best_model = None
    best_accuracy = 0
    best_history = None
    for epoch in epochs:
        for batch_size in batch_sizes:
            for learning_rate in learning_rates:
                for mf_type in mf_types:
                    for optimizer in optimizers:
                        model = create_anfis_model(
                            n_inputs=1,
                            n_mfs=3,
                            n_outputs=3,
                            mf_type=mf_type,
                            learning_rate=learning_rate,
                            optimizer=optimizer)
                        # 训练模型

                        history = model.fit(X_train, y_train, epochs=epoch, batch_size=batch_size, validation_data=(X_test, y_test),verbose=0)
                        # 评估模型在测试集上的性能
                        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
                        print(f"epoch:{epoch} learning_rate:{learning_rate} batch_size:{batch_size} mf_type{mf_type} optimizer:{optimizer} accuracy:{test_accuracy}")
                        if test_accuracy > best_accuracy:
                            best_accuracy = test_accuracy
                            best_model = model
                            best_batch = batch_size
                            best_learning_rate = learning_rate
                            best_epoch = epoch
                            best_optimizer = optimizer
                            best_mf_type = mf_type
                            best_history = history.history
    draw_loss(best_history, best_epoch, point, direction)
    print("world")
    print(f"best accuracy for point {point} {direction}: {best_accuracy}")
    print(f"best learning rate for point {point} {direction}: {best_learning_rate}")
    print(f"best epoch for point {point} {direction}: {best_epoch}")
    print(f"best batch for point {point} {direction}: {best_batch}")
    print(f"best optimizer for point {point} {direction}: {best_optimizer}")
    print(f"best mf type for point {point} {direction}: {best_mf_type}")

    return best_model


def save_model(model, save_path):
    """
    保存模型到指定路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"模型已保存到: {save_path}")

def get_model_accuracy(point, model, direction="x"):
    print(f"Reading {point.lower()}")
    file_path = f'./data/{point.lower()}/{point.lower()}.csv'
    X, y, encoder = load_data(file_path, direction)

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"best accuracy for point {point}: {test_accuracy}")


def main():
    # POINTS = ["thumb_tip", "index_figure_tip", "middle_figure_tip", "ring_figure_tip", "pinky_figure_tip"]
    # point = "ring_figure_tip"
    # for point in POINTS:
    time_start = time.time()
    point = "middle_figure_tip"
    direction = "y"
    print("start training at:" + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    # 训练x方向模型
    best_model = train_best_model(point, direction)

    # 创建保存路径
    save_path = os.path.join("result", point, direction, "model.keras")
    time_end = time.time()
    print(f"training time:{time_end - time_start}")
    anfis_layer = next((layer for layer in best_model.layers if layer.name.startswith('anfis')), None)
    if direction == "x":
        feature_name = 'X_Direction - ' + point.lower()
        direction_labels = ["L", "M", "R"]
    else:
        feature_name = 'Y_Direction - ' + point.lower()
        direction_labels = ["U","M","D"]
    plot_anfis_membership(
        anfis_layer,
        feature_names=[feature_name],  # add your feature names here
        direction_labels= direction_labels,
        save_path= os.path.join("result", point, direction ,'trained_membership_plot.png')  # optional, omit to just display
    )
    # # 保存方向模型
    # if not os.path.exists(save_path):
    #     save_model(best_model, save_path)
    # elif get_model_accuracy(point, best_model, direction) > get_model_accuracy(point, loader.load_model_from_path(save_path), direction) :
    #     save_model(best_model, save_path)
    print("end training at:" + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))


def set_global_determinism(seed=42):
    """
    锁定所有的随机种子，确保神经网络训练结果 100% 可复现
    """
    # 1. 设置 Python hash 种子
    os.environ['PYTHONHASHSEED'] = str(seed)
    # 2. 设置 Python 内置随机库种子
    random.seed(seed)
    # 3. 设置 Numpy 随机种子
    np.random.seed(seed)
    # 4. 设置 TensorFlow 随机种子
    tf.random.set_seed(seed)
    # 5. (可选) 强制 TensorFlow 使用单线程（牺牲速度换取绝对一致性，通常不需要）
    # tf.config.threading.set_inter_op_parallelism_threads(1)
    # tf.config.threading.set_intra_op_parallelism_threads(1)

    print(f"Global random seed set to {seed} for reproducibility.")


# 在一切开始之前调用它
if __name__ == "__main__":
    set_global_determinism(45)
    main()
