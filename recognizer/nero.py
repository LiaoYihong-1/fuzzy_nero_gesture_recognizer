import pandas as pd
import tensorflow as tf
import os

from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import loader


def remove_outliers(df, columns, threshold=2.5):
    """基于Z-score去除极端值"""
    cleaned_df = df.copy()
    for col in columns:
        z_scores = stats.zscore(cleaned_df[col])
        cleaned_df = cleaned_df[(abs(z_scores) < threshold)]
    return cleaned_df

def load_data(file_path, direction="x"):

    data = pd.read_csv(file_path)
    data = remove_outliers(data,["x","y","z"],2.5)
    X = data[[direction]].values
    y = data[direction+'_direction'].values
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)
    mapping = {}
    if direction == "x":
        mapping = {'L': 0, 'M': 1, 'R': 2}  # x方向：左→0，中→1，右→2
    elif direction == "y":
        mapping = {'U': 0, 'M': 1, 'D': 2}  # y方向：上→0，中→1，下→2

    class DirectionEncoder:
        def __init__(self, mapping):
            self.mapping = mapping
            self.inverse_mapping = {v: k for k, v in mapping.items()}  # 逆映射用于还原标签

        def fit_transform(self, y):
            """将原始标签转换为整数编码"""
            return [self.mapping[label] for label in y]

        def inverse_transform(self, y_encoded):
            """将整数编码还原为原始标签"""
            return [self.inverse_mapping[val] for val in y_encoded]

    # 4. 执行编码
    encoder = DirectionEncoder(mapping)
    y = encoder.fit_transform(y)
    return X, y, encoder

def get_model_accuracy(point, models, direction="x"):
    model = models[point+"_"+direction]
    print(f"Reading {point.lower()}")
    file_path = f'./data/{point.lower()}/{point.lower()}.csv'
    X, y, encoder = load_data(file_path, direction)

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"best accuracy for point {point}: {test_accuracy}")

def main():
    models = loader.load_all_models()
    points = ["thumb_tip", "index_figure_tip", "middle_figure_tip", "ring_figure_tip", "pinky_figure_tip"]
    directions = ["x", "y"]
    for point in points:
        for direction in directions:
            get_model_accuracy(point, models,direction)
    models_back = loader.load_backup_models()
    print("y")
    for point in points:
        for direction in directions:
            get_model_accuracy(point, models_back, direction)

if __name__ == "__main__":
    main()
