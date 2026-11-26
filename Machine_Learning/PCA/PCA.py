import numpy as np


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components  # Number of principal components to retain
        self.components = None  # Principal components (eigenvectors)
        self.mean = None  # Original data mean value

    def fit(self, X):
        # X: (n_samples, n_features)
        n_samples = X.shape[0]

        # Step 1: Center the data
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        # Step 2: Compute the covariance matrix
        cov_matrix =np.dot(X_centered.T, X_centered) / (n_samples - 1)

        # Step 3: Eigen decomposition of the covariance matrix
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # Step 4: Sort eigenvalues and eigenvectors
        sorted_indices = np.argsort(eigenvalues)[::-1]
        sorted_eigenvectors = eigenvectors[:, sorted_indices]

        # Step 5: Select the top n_components eigenvectors
        self.components = sorted_eigenvectors[:, :self.n_components]

    def transform(self, X):
        # X: (n_samples, n_features)
        X_centered = X - self.mean
        # (n_samples, n_components) = (n_samples, n_features) @ (n_features, n_components)
        return np.dot(X_centered, self.components)
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
    

if __name__ == "__main__":
    np.random.seed(42)
    X_dummy = np.random.rand(100, 5)  # 100 samples, 5 features
    print("Original shape:", X_dummy.shape)
    pca = PCA(n_components=2)
    X_reduced = pca.fit_transform(X_dummy)
    print("Reduced shape:", X_reduced.shape)