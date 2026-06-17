import numpy as np
import tensorflow as tf

from tensorflow.keras.layers import Layer
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import os
import json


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
            initial_means = np.linspace(-40, 40, self.n_mfs).reshape(self.n_inputs, self.n_mfs)

            self.antecedent_means = self.add_weight(
                name='antecedent_means',
                shape=(self.n_inputs, self.n_mfs),
                initializer=tf.keras.initializers.Constant(initial_means),  # 使用常量初始化
                trainable=True
            )
            # sigma 初始化小一点，比如 5.0，不要让它一开始就覆盖全域
            self.antecedent_sigmas = self.add_weight(
                name='antecedent_sigmas',
                shape=(self.n_inputs, self.n_mfs),
                initializer=tf.keras.initializers.Constant(np.log(4.0)),  # 因为代码里用了 exp(sigma)
                trainable=True
            )
        elif self.mf_type == 'bell':
            # # 初始化中心 c：分别放在 左、中、右
            # initial_c = np.array([[-15.0, 0.0, 15.0]], dtype='float32')
            # # 初始化宽度 a：设为 10.0，确保初始状态下能覆盖到整个运动区间
            # initial_a = np.array([[10.0, 10.0, 10.0]], dtype='float32')
            # # 初始化斜率 b：设为 2.0（标准钟形）
            # initial_b = np.array([[2.0, 2.0, 2.0]], dtype='float32')
            #
            # self.antecedent_a = self.add_weight(
            #     name='antecedent_a', shape=(self.n_inputs, self.n_mfs),
            #     initializer=tf.keras.initializers.Constant(np.log(initial_a)),  # 代码里用了exp(a)
            #     trainable=True)
            # self.antecedent_b = self.add_weight(
            #     name='antecedent_b', shape=(self.n_inputs, self.n_mfs),
            #     initializer=tf.keras.initializers.Constant(initial_b),
            #     trainable=True)
            # self.antecedent_c = self.add_weight(
            #     name='antecedent_c', shape=(self.n_inputs, self.n_mfs),
            #     initializer=tf.keras.initializers.Constant(initial_c),
            #     trainable=True)
            # 根据真实数据分布，设置左(-15)、中(0)、右(15)
            initial_c = np.array([[-15.0, 0.0, 15.0]], dtype='float32')

            # 真实宽度设为 10.0，因为要用 exp 还原，所以初始化存 np.log(10.0)
            initial_a = np.array([[np.log(10.0), np.log(10.0), np.log(10.0)]], dtype='float32')

            # 真实斜率 b 设为 2.0，初始化存 np.log(2.0)
            initial_b = np.array([[np.log(2.0), np.log(2.0), np.log(2.0)]], dtype='float32')

            self.antecedent_a = self.add_weight(
                name='antecedent_a', shape=(self.n_inputs, self.n_mfs),
                initializer=tf.keras.initializers.Constant(initial_a), trainable=True)
            self.antecedent_b = self.add_weight(
                name='antecedent_b', shape=(self.n_inputs, self.n_mfs),
                initializer=tf.keras.initializers.Constant(initial_b), trainable=True)
            self.antecedent_c = self.add_weight(
                name='antecedent_c', shape=(self.n_inputs, self.n_mfs),
                initializer=tf.keras.initializers.Constant(initial_c), trainable=True)
        elif self.mf_type == 'triangular':
            # 三角形函数参数: [a, b, c]
            # a: 左顶点, b: 顶点, c: 右顶点
            # 构造三个三角形的 [a, b, c]
            # L (左): 顶点在 -15，范围 [-30, -15, 0]
            # M (中): 顶点在 0，范围 [-15, 0, 15]
            # R (右): 顶点在 15，范围 [0, 15, 30]
            init_a = np.array([[-30.0, -15.0, 0.0]], dtype='float32')
            init_b = np.array([[-15.0, 0.0, 15.0]], dtype='float32')
            init_c = np.array([[0.0, 15.0, 30.0]], dtype='float32')

            self.antecedent_a = self.add_weight(name='antecedent_a', shape=(self.n_inputs, self.n_mfs),
                                                initializer=tf.keras.initializers.Constant(init_a), trainable=True)
            self.antecedent_b = self.add_weight(name='antecedent_b', shape=(self.n_inputs, self.n_mfs),
                                                initializer=tf.keras.initializers.Constant(init_b), trainable=True)
            self.antecedent_c = self.add_weight(name='antecedent_c', shape=(self.n_inputs, self.n_mfs),
                                                initializer=tf.keras.initializers.Constant(init_c), trainable=True)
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
        global mf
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
            # a = tf.exp(tf.expand_dims(self.antecedent_a, axis=0))
            # b = tf.expand_dims(self.antecedent_b, axis=0)
            # c = tf.expand_dims(self.antecedent_c, axis=0)
            # inputs_expanded = tf.expand_dims(inputs, axis=-1)  # (batch, n_inputs, 1)
            #
            # term = tf.abs((inputs_expanded - c) / a)
            # mf = 1 / (1 + tf.pow(term, 2 * b))  # (batch, n_inputs, n_mfs)
            # a 在你原代码里已经用 tf.exp 约束了，这是对的！
            a = tf.exp(tf.expand_dims(self.antecedent_a, axis=0))

            # 🔥 必须对 b 也施加正数约束（使用 tf.exp 或 tf.abs）
            # 这样无论神经网络怎么瞎调，b 永远是正数
            b = tf.exp(tf.expand_dims(self.antecedent_b, axis=0))

            c = tf.expand_dims(self.antecedent_c, axis=0)
            inputs_expanded = tf.expand_dims(inputs, axis=-1)

            term = tf.abs((inputs_expanded - c) / a)
            mf = 1 / (1 + tf.pow(term, 2 * b))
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


def create_anfis_model(n_inputs=2, n_mfs=3, n_outputs=1, mf_type='gaussian',
                       learning_rate=0.01, optimizer='adam'):
    input_layer = tf.keras.Input(shape=(n_inputs,))
    anfis_output = ANFIS(
        n_inputs=n_inputs,
        n_mfs=n_mfs,
        n_outputs=n_outputs,
        mf_type=mf_type
    )(input_layer)

    model = Model(inputs=input_layer, outputs=anfis_output)

    if optimizer == 'adam':
        opt = Adam(learning_rate=learning_rate)
    else:
        opt = optimizer

    if n_outputs == 1:
        loss = 'mse'
        metrics = ['mae']
    else:
        # 添加softmax层用于分类任务
        softmax_output = tf.keras.layers.Softmax()(anfis_output)
        model = Model(inputs=input_layer, outputs=softmax_output)
        loss = 'sparse_categorical_crossentropy'
        metrics = ['accuracy']

    model.compile(optimizer=opt, loss=loss, metrics=metrics)
    return model

def save_model(self, model_dir):
    """
    保存整个模型到指定目录

    参数:
        model_dir: 模型保存目录
    """
    # 确保目录存在
    os.makedirs(model_dir, exist_ok=True)

    # 保存模型结构+权重
    self.model.save(os.path.join(model_dir, 'anfis_model.keras'))

    # 保存模型配置信息
    config = {
        'n_mfs': self.n_mfs,
        'mf_type': self.mf_type,
        'learning_rate': self.learning_rate,
        'epochs': self.epochs,
        'batch_size': self.batch_size,
        'direction_encoding': DIRECTION_ENCODING
    }

    with open(os.path.join(model_dir, 'model_config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    print(f"模型已保存到: {model_dir}")

def load_model(cls, model_dir):
    """
    从指定目录加载模型

    参数:
        model_dir: 模型保存目录

    返回:
        加载的MotionDirectionClassifier实例
    """
    # 加载模型配置
    with open(os.path.join(model_dir, 'model_config.json'), 'r') as f:
        config = json.load(f)

    # 创建新的分类器实例
    classifier = cls(
        n_mfs=config['n_mfs'],
        mf_type=config['mf_type'],
        learning_rate=config['learning_rate'],
        epochs=config['epochs'],
        batch_size=config['batch_size']
    )

    # 加载模型权重
    classifier.model = tf.keras.models.load_model(
        os.path.join(model_dir, 'anfis_model.keras'),
        custom_objects={'ANFIS': ANFIS}
    )

    # 恢复方向编码
    global DIRECTION_ENCODING
    DIRECTION_ENCODING = config['direction_encoding']

    print(f"模型已从 {model_dir} 加载")
    return classifier