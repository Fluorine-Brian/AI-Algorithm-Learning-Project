import numpy as np

class LinearRegression:
    """
    使用最小二乘法（正规方程）手撕的多元线性回归模型
    """
    def __init__(self):
        self.theta = None

    def fit(self, X, y):
        """
        模型训练方法：计算最优的 theta
        :param X: 训练特征矩阵，形状为 (m, n), m为样本数, n为特征数
        :param y: 训练目标标签，形状为 (m, 1) 或 (m,)
        """
        # 获取样本数量 m
        m = X.shape[0]

        # 第一步：构造设计矩阵（吸收集技巧）
        # 在特征矩阵 X 左侧拼接一列全为 1 的列向量。
        # 这一列 1 将与 theta[0] (也就是偏置 b) 相乘，巧妙地把 b 整合进矩阵运算中
        ones = np.ones((m, 1))
        # np.hstack 在水平方向上平铺拼接数组
        X_new = np.hstack((ones, X))

        # 确保标签 y 是二维列向量 (m, 1) 以防止矩阵乘法维度报错
        if y.ndim == 1:
            y = y.reshape(-1, 1)


        # 第二步：实现最小二乘法解析解公式 theta = (X^T * X)^(-1) * X^T * Y
        
        # 1. 计算 X 的转置矩阵 (X^T)
        X_T = X_new.T

        # 2. 计算矩阵乘法 (X^T * X)
        X_T_X = X_T.dot(X_new)

        # 3. 计算 (X^T * X) 的逆矩阵
        # 【实战提醒】：严格数学推导用 np.linalg.inv。
        # 但在实际工程中，如果特征之间存在高度共线性，矩阵可能不可逆。
        # 此时用伪逆 np.linalg.pinv 更加稳健。这里我们忠于理论公式用 inv。
        X_T_X_inv = np.linalg.inv(X_T_X)

        # 4. 计算 X^T * Y
        X_T_y = X_T.dot(y)

        # 5. 最终组合，求得参数 theta
        self.theta = X_T_X_inv.dot(X_T_y)

    def predict(self, X):
        """
        模型预测方法：利用求解出的 theta 进行预测
        :param X: 测试特征矩阵
        :return: 预测的 y 值
        """
        if self.theta is None:
            raise ValueError("在预测之前，请先调用 fit() 训练模型。")
        
        m = X.shape[0]
        # 同样，预测时也需要给测试数据加上全 1 的偏置列
        ones = np.ones((m, 1))
        X_new = np.hstack((ones, X))

        # 根据公式 \hat{Y} = X * theta 进行预测
        return X_new.dot(self.theta)
    

    def get_params(self):
        """
        提取出具体的偏置和权重，方便查看
        """
        if self.theta is None:
            return None, None
            
        # theta 的第 0 个元素是我们强行塞进去的偏置 b
        b = self.theta[0]
        # 后面的元素对应各个特征的权重 w
        w = self.theta[1:]
        return w, b
    

# 1. 制造一些模拟数据 (y = 3 * x1 + 5 * x2 + 7 + 噪声)
np.random.seed(42)
X_train = 2 * np.random.rand(100, 2)  # 100个样本，2个特征
# 真实的参数是 w1=3, w2=5, b=7，我们加一点正态分布的噪声
y_train = 3 * X_train[:, 0:1] + 5 * X_train[:, 1:2] + 7 + np.random.randn(100, 1)

# 2. 实例化并训练我们自己的模型
model = LinearRegression()
model.fit(X_train, y_train)

# 3. 打印学习到的参数
w, b = model.get_params()
print(f"模型学到的权重 (w): \n{w}")
print(f"模型学到的偏置 (b): {b}")

# 我们学到的权重应该非常接近 [3, 5]，偏置接近 7！
