import numpy as np


class SVD:
    def __init__(self):
        self.U = None
        self.S = None
        self.VT = None

    def fit(self, A):
        """
        对矩阵 A 做奇异值分解，得到:
        A = U @ Sigma @ V^T

        手写思路:
        1. 计算 A^T A，这是一个对称半正定矩阵
        2. 对 A^T A 做特征值分解
        3. 特征值开平方后得到奇异值
        4. 特征向量组成右奇异向量矩阵 V
        5. 根据公式 u_i = A v_i / sigma_i 求左奇异向量
        """
        A = np.array(A, dtype=float)
        m, n = A.shape

        # Step 1: 计算 A^T A
        ata = A.T @ A

        # Step 2: 对 A^T A 进行特征值分解
        eigenvalues, eigenvectors = np.linalg.eigh(ata)

        # Step 3: 将特征值按从大到小排序
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        # 数值计算中可能出现极小负数，这里裁剪到 0
        eigenvalues = np.clip(eigenvalues, 0.0, None)

        # Step 4: 奇异值 = 特征值开平方
        singular_values = np.sqrt(eigenvalues)

        # Step 5: 右奇异向量矩阵 V
        V = eigenvectors

        # Step 6: 计算左奇异向量矩阵 U
        rank = min(m, n)
        U = np.zeros((m, rank))
        valid_singular_values = []
        valid_v_columns = []

        for i in range(rank):
            sigma = singular_values[i]
            if sigma > 1e-12:
                ui = A @ V[:, i] / sigma
                ui = ui / np.linalg.norm(ui)
                U[:, len(valid_singular_values)] = ui
                valid_singular_values.append(sigma)
                valid_v_columns.append(V[:, i])

        valid_rank = len(valid_singular_values)
        self.U = U[:, :valid_rank]
        self.S = np.array(valid_singular_values)
        self.VT = np.array(valid_v_columns).T.T

        return self.U, self.S, self.VT

    def reconstruct(self):
        if self.U is None or self.S is None or self.VT is None:
            raise ValueError("Please call fit(A) before reconstruct().")

        sigma_matrix = np.diag(self.S)
        return self.U @ sigma_matrix @ self.VT


if __name__ == "__main__":
    # 测试矩阵: 3 行 2 列
    A = np.array([
        [3, 1],
        [2, 2],
        [1, 3]
    ], dtype=float)

    print("Original matrix A:")
    print(A)

    svd = SVD()
    U, S, VT = svd.fit(A)

    print("\nU matrix:")
    print(U)

    print("\nSingular values:")
    print(S)

    print("\nV^T matrix:")
    print(VT)

    A_reconstructed = svd.reconstruct()
    print("\nReconstructed matrix:")
    print(A_reconstructed)

    error = np.linalg.norm(A - A_reconstructed)
    print("\nReconstruction error:")
    print(error)
