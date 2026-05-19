import numpy as np
from models.decision_tree import DecisionTree

class RandomForest:
    """
    Thuật toán Random Forest cho bài toán phân lớp.
    Triển khai phương pháp Ensemble Learning dựa trên cơ chế Bagging.
    """
    def __init__(self, n_estimators=100, max_depth=10, min_samples_split=2, n_samples=None):
        """
        Khởi tạo siêu tham số cho Random Forest.
        
        - n_estimators: Số lượng cây quyết định độc lập.
        - max_depth: Chiều sâu tối đa để kiểm soát Overfitting trên từng cây.
        - min_samples_split: Điều kiện dừng phân tách nút.
        - n_samples: Kích thước tập mẫu Bootstrap (Mặc định bằng tổng số quan trắc của tập Train).
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_samples = n_samples
        self.trees = []

    def _bootstrap_sampling(self, X, y):
        """
        Kỹ thuật Bootstrap Sampling: Rút mẫu ngẫu nhiên có hoàn lại.
        Ý nghĩa toán học: Tạo ra các không gian huấn luyện độc lập tương đối. 
        Mỗi tập mẫu sẽ chứa khoảng 63.2% dữ liệu gốc, phần còn lại là lặp lại, 
        buộc các cây phải học những đặc trưng và góc nhìn khác nhau của dữ liệu.
        """
        num_samples = X.shape[0]
        sample_size = self.n_samples if self.n_samples is not None else num_samples
        
        indices = np.random.choice(num_samples, size=sample_size, replace=True)
        return X[indices], y[indices]

    def fit(self, X, y):
        """
        Huấn luyện mô hình tập hợp.
        Xây dựng tuần tự n_estimators cây quyết định trên các tập Bootstrap khác nhau.
        """
        self.trees = []
        for _ in range(self.n_estimators):
            X_sample, y_sample = self._bootstrap_sampling(X, y)
            
            tree = DecisionTree(
                max_depth=self.max_depth, 
                min_samples_split=self.min_samples_split
            )
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def _majority_vote(self, y):
        """Hàm phụ trợ: Bầu chọn số đông."""
        labels, counts = np.unique(y, return_counts=True)
        return labels[np.argmax(counts)]

    def predict(self, X):
        """
        Dự đoán nhãn dựa trên kết quả tổng hợp từ toàn bộ khu rừng.
        Ý nghĩa thống kê: Bầu chọn đa số giúp triệt tiêu phương sai (Variance) 
        do nhiễu từ các cây đơn lẻ gây ra.
        """
        # Thu thập dự đoán từ tất cả các cây (kích thước: n_estimators x num_samples)
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        
        # Chuyển vị ma trận (kích thước: num_samples x n_estimators)
        tree_preds = np.swapaxes(tree_preds, 0, 1)
        
        # Bầu chọn đa số trên từng mẫu dữ liệu
        final_predictions = [self._majority_vote(sample_preds) for sample_preds in tree_preds]
        
        return np.array(final_predictions, dtype=np.int32)