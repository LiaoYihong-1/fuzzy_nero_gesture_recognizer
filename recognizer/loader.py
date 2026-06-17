import os
import tensorflow as tf
from tensorflow.keras.layers import Layer
import matplotlib.pyplot as plt
import numpy as np

class ANFIS(Layer):
    """
    ANFIS (自适应神经模糊推理系统) 实现
    包含五个主要层：输入层、模糊化层、规则层、归一化层和输出层

    参数:
        n_inputs: 输入特征数量
        n_mfs: 每个特征的模糊集数量
        n_outputs: 输出维度
        mf_type: 隶属函数类型 ('gaussian' 或 'bell')
    """

    def __init__(self, n_inputs=2, n_mfs=3, n_outputs=1, mf_type='gaussian', **kwargs):
        super(ANFIS, self).__init__(**kwargs)
        self.n_inputs = n_inputs
        self.n_mfs = n_mfs
        self.n_outputs = n_outputs
        self.mf_type = mf_type
        self.n_rules = n_mfs ** n_inputs  # 规则总数

    def build(self, input_shape):
        """
        构建层参数
        初始化所有可训练权重
        """
        # ===================== 模糊化层参数 =====================
        # 初始化前件参数（隶属函数参数）
        if self.mf_type == 'gaussian':
            # 高斯函数参数: [mean, sigma]
            self.antecedent_means = self.add_weight(
                name='antecedent_means',
                shape=(self.n_inputs, self.n_mfs),
                initializer='random_uniform',
                trainable=True
            )
            self.antecedent_sigmas = self.add_weight(
                name='antecedent_sigmas',
                shape=(self.n_inputs, self.n_mfs),
                initializer='ones',
                trainable=True
            )
        elif self.mf_type == 'bell':
            # 钟形函数参数: [a, b, c]
            self.antecedent_a = self.add_weight(
                name='antecedent_a',
                shape=(self.n_inputs, self.n_mfs),
                initializer='ones',
                trainable=True
            )
            self.antecedent_b = self.add_weight(
                name='antecedent_b',
                shape=(self.n_inputs, self.n_mfs),
                initializer='ones',
                trainable=True
            )
            self.antecedent_c = self.add_weight(
                name='antecedent_c',
                shape=(self.n_inputs, self.n_mfs),
                initializer='random_uniform',
                trainable=True
            )
        elif self.mf_type == 'triangular':
            # 三角形函数参数: [a, b, c]
            # a: 左顶点, b: 顶点, c: 右顶点
            self.antecedent_a = self.add_weight(
                name='antecedent_a',
                shape=(self.n_inputs, self.n_mfs),
                initializer='random_uniform',
                trainable=True
            )
            self.antecedent_b = self.add_weight(
                name='antecedent_b',
                shape=(self.n_inputs, self.n_mfs),
                initializer='random_uniform',
                trainable=True
            )
            self.antecedent_c = self.add_weight(
                name='antecedent_c',
                shape=(self.n_inputs, self.n_mfs),
                initializer='random_uniform',
                trainable=True
            )
        else:
            raise ValueError("Unsupported MF type. Use 'gaussian' or 'bell'")

        # ===================== 规则层参数 =====================
        # 初始化规则权重
        self.rule_weights = self.add_weight(
            name='rule_weights',
            shape=(self.n_rules,),
            initializer='ones',
            trainable=True
        )

        # ===================== 输出层参数 =====================
        # 初始化后件参数 (Takagi-Sugeno)
        self.consequent_params = self.add_weight(
            name='consequent_params',
            shape=(self.n_rules, self.n_outputs, self.n_inputs + 1),
            initializer='zeros',
            trainable=True
        )

        super(ANFIS, self).build(input_shape)

    def call(self, inputs, **kwargs):
        """
        ANFIS前向传播过程
        输入: (batch_size, n_inputs)
        输出: (batch_size, n_outputs)
        """
        batch_size = tf.shape(inputs)[0]

        # ===================== 输入层 =====================
        # 输入数据直接传递到模糊化层

        # ===================== 模糊化层 =====================
        # 计算每个输入的隶属度（向量化实现）
        if self.mf_type == 'gaussian':
            # 使用指数确保sigma为正
            sigma = tf.exp(self.antecedent_sigmas)
            # 扩展输入维度以匹配参数维度
            inputs_expanded = tf.expand_dims(inputs, axis=-1)  # (batch, n_inputs, 1)
            means = tf.expand_dims(self.antecedent_means, axis=0)  # (1, n_inputs, n_mfs)
            sigma_exp = tf.expand_dims(sigma, axis=0)  # (1, n_inputs, n_mfs)

            # 计算高斯隶属函数
            diff = inputs_expanded - means
            mf = tf.exp(-0.5 * tf.square(diff / sigma_exp))  # (batch, n_inputs, n_mfs)
        elif self.mf_type == 'bell':  # bell
            a = tf.exp(tf.expand_dims(self.antecedent_a, axis=0))
            b = tf.expand_dims(self.antecedent_b, axis=0)
            c = tf.expand_dims(self.antecedent_c, axis=0)
            inputs_expanded = tf.expand_dims(inputs, axis=-1)  # (batch, n_inputs, 1)

            term = tf.abs((inputs_expanded - c) / a)
            mf = 1 / (1 + tf.pow(term, 2 * b))  # (batch, n_inputs, n_mfs)
        else: ## 'triangular'
            # 确保参数顺序：a <= b <= c
            a = tf.minimum(tf.minimum(self.antecedent_a, self.antecedent_b), self.antecedent_c)
            c = tf.maximum(tf.maximum(self.antecedent_a, self.antecedent_b), self.antecedent_c)
            b = tf.where(
                (self.antecedent_a == self.antecedent_b) & (self.antecedent_b == self.antecedent_c),
                (a + c) / 2,
                self.antecedent_a + self.antecedent_b + self.antecedent_c - a - c
            )

            # 扩展输入维度
            inputs_expanded = tf.expand_dims(inputs, axis=-1)  # (batch, n_inputs, 1)

            # 计算三角形隶属度
            mf = tf.maximum(
                0.0,
                tf.minimum(
                    (inputs_expanded - a) / (b - a + 1e-8),
                    (c - inputs_expanded) / (c - b + 1e-8)
                )
            )
        # ===================== 规则层 =====================
        # 生成所有可能的规则组合（向量化实现）
        # 创建规则网格索引
        mesh = tf.meshgrid(*[tf.range(self.n_mfs) for _ in range(self.n_inputs)], indexing='ij')
        rule_indices = tf.stack([tf.reshape(m, [-1]) for m in mesh], axis=1)  # (n_rules, n_inputs)

        # 使用gather选择每个规则对应的隶属度
        mf_transposed = tf.transpose(mf, [0, 2, 1])  # (batch, n_mfs, n_inputs)

        # 为每个规则收集每个输入特征的隶属度
        rule_activations = tf.ones((batch_size, self.n_rules))
        for i in range(self.n_inputs):
            # 获取当前特征的所有规则索引
            feature_indices = rule_indices[:, i]  # (n_rules,)
            # 收集当前特征的隶属度
            feature_mf = tf.gather(mf_transposed[:, :, i], feature_indices, axis=1)  # (batch, n_rules)
            # 累积乘积（使用AND操作，这里用乘积）
            rule_activations *= feature_mf

        # 应用规则权重
        weighted_activations = rule_activations * self.rule_weights  # (batch, n_rules)

        # ===================== 归一化层 =====================
        # 计算归一化规则强度（即归一化激活值）
        sum_activations = tf.reduce_sum(weighted_activations, axis=1, keepdims=True)  # (batch, 1)
        normalized_activations = weighted_activations / (sum_activations + 1e-8)  # (batch, n_rules)

        # ===================== 输出层 =====================
        # 计算每条规则的输出（向量化实现）
        # 准备扩展输入 [1, x1, x2, ..., xn] (为线性函数添加常数项)
        ones = tf.ones((batch_size, 1))
        extended_inputs = tf.concat([ones, inputs], axis=1)  # (batch, n_inputs+1)

        # 使用einsum高效计算所有规则输出
        # consequent_params: (n_rules, n_outputs, n_inputs+1)
        # extended_inputs: (batch, n_inputs+1)
        # 输出: (batch, n_rules, n_outputs)
        rule_outputs = tf.einsum('bd,rod->bro', extended_inputs, self.consequent_params)

        # 加权平均得到最终输出
        activations_expanded = tf.expand_dims(normalized_activations, axis=-1)  # (batch, n_rules, 1)

        # 加权求和
        output = tf.reduce_sum(activations_expanded * rule_outputs, axis=1)  # (batch, n_outputs)

        return output


def load_model_from_path(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"no such file: {model_path}")

    # 加载模型
    return tf.keras.models.load_model(model_path,custom_objects={"ANFIS": ANFIS})

def load_all_models(path):
    models = {}
    points = ["thumb_tip", "index_figure_tip", "middle_figure_tip", "ring_figure_tip", "pinky_figure_tip"]

    for point in points:
        # 加载x方向模型
        x_path = os.path.join(path, point, "x", "model.keras")
        models[f"{point}_x"] = load_model_from_path(x_path)
        # 加载y方向模型
        y_path = os.path.join(path, point, "y", "model.keras")
        models[f"{point}_y"] = load_model_from_path(y_path)


    return models

def load_backup_models():
    models = {}
    points = ["thumb_tip", "index_figure_tip", "middle_figure_tip", "ring_figure_tip", "pinky_figure_tip"]

    for point in points:
        # 加载x方向模型
        x_path = os.path.join("result_backup", point, "x", "model.keras")
        models[f"{point}_x"] = load_model_from_path(x_path)
        # 加载y方向模型
        y_path = os.path.join("result_backup", point, "y", "model.keras")
        models[f"{point}_y"] = load_model_from_path(y_path)

    return models