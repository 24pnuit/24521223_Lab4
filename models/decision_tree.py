import numpy as np

class Node:
    """
    Cấu trúc một nút (node) trong Cây quyết định theo chuẩn CART.
    """
    def __init__(self, gini=None, feature=None, threshold=None, left=None, right=None, value=None):
        self.gini = gini              # Chỉ số Gini tại nút hiện tại
        self.feature = feature        # Chỉ số của đặc trưng dùng để chia
        self.threshold = threshold    # Ngưỡng chia tách tối ưu (trung điểm)
        self.left = left              # Nút con bên trái (<= threshold)
        self.right = right            # Nút con bên phải (> threshold)
        self.value = value            # Giá trị nhãn nếu là nút lá (None nếu là nút trung gian)


class DecisionTree:
    """
    Thuật toán decision tree phân lớp cài đặt tối ưu bằng NumPy.
    """
    def __init__(self, max_depth=10, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X, y):
        """Huấn luyện decision tree."""
        self.root = self._build_tree(X, y, depth=0)

    def _major_vote(self, y):
        """Bầu chọn số đông để xác định nhãn nút lá."""
        labels, counts = np.unique(y, return_counts=True)
        return labels[np.argmax(counts)]

    def _build_tree(self, X, y, depth):
        """Hàm đệ quy xây dựng cấu trúc cây."""
        num_samples, num_features = X.shape
        num_classes = len(np.unique(y))

        # Điều kiện dừng để tạo nút lá
        if (depth >= self.max_depth) or (num_classes == 1) or (num_samples < self.min_samples_split):
            return Node(value=self._major_vote(y))

        # Tìm kiếm phép phân chia tối ưu nhất
        gini, feature, threshold = self._best_split(X, y)
        
        # Nếu không tìm thấy đặc trưng phù hợp để chia, tạo nút lá
        if feature is None:
            return Node(value=self._major_vote(y))

        # Tạo mặt nạ boolean để phân tách dữ liệu
        left_mask = X[:, feature] <= threshold
        right_mask = X[:, feature] > threshold

        X_left, X_right = X[left_mask], X[right_mask]
        y_left, y_right = y[left_mask], y[right_mask]

        # Phòng ngừa trường hợp nhánh rỗng
        if len(y_left) == 0 or len(y_right) == 0:
            return Node(value=self._major_vote(y))

        # Đệ quy xây dựng các nhánh con
        left_child = self._build_tree(X_left, y_left, depth + 1)
        right_child = self._build_tree(X_right, y_right, depth + 1)

        return Node(gini=gini, feature=feature, threshold=threshold, 
                    left=left_child, right=right_child, value=None)

    def _calculate_gini_impurity(self, X_column, y, threshold):
        """Tính toán chỉ số Gini Impurity sau khi phân tách tại một ngưỡng."""
        left_mask = X_column <= threshold
        right_mask = X_column > threshold

        y_left = y[left_mask]
        y_right = y[right_mask]

        num_left = len(y_left)
        num_right = len(y_right)

        if num_left == 0 or num_right == 0:
            return 1.0

        # Tính toán tỷ lệ phân bố các lớp ở hai nhánh
        _, counts_left = np.unique(y_left, return_counts=True)
        _, counts_right = np.unique(y_right, return_counts=True)

        p_left = counts_left / num_left
        p_right = counts_right / num_right

        gini_left = 1.0 - np.sum(p_left ** 2)
        gini_right = 1.0 - np.sum(p_right ** 2)

        # Gini tổng hợp có trọng số của phép chia
        total_samples = num_left + num_right
        gini_split = (num_left / total_samples) * gini_left + (num_right / total_samples) * gini_right
        return gini_split

    def _best_split(self, X, y):
        """Tìm chỉ số đặc trưng và ngưỡng chia cắt tối ưu nhất (Cực tiểu hóa Gini)."""
        num_samples, num_features = X.shape
        if num_samples < 2:
            return None, None, None

        best_gini = np.inf
        best_feature = None
        best_threshold = None

        for feature in range(num_features):
            # Tối ưu hóa: Sắp xếp đặc trưng để giảm chi phí tính toán xuống O(N log N)
            sort_indices = np.argsort(X[:, feature])
            X_sorted = X[sort_indices, feature]
            y_sorted = y[sort_indices]

            for i in range(num_samples - 1):
                # Bỏ qua nếu hai giá trị liên tiếp trùng nhau
                if X_sorted[i] == X_sorted[i + 1]:
                    continue

                # Kỹ thuật mấu chốt: Lấy trung điểm làm ngưỡng quyết định
                threshold = (X_sorted[i] + X_sorted[i + 1]) / 2.0
                current_gini = self._calculate_gini_impurity(X_sorted, y_sorted, threshold)

                if current_gini < best_gini:
                    best_gini = current_gini
                    best_feature = feature
                    best_threshold = threshold

        return best_gini, best_feature, best_threshold

    def predict(self, X):
        """Dự đoán nhãn cho ma trận đặc trưng mới."""
        return np.array([self._predict_one(x, self.root) for x in X])

    def _predict_one(self, x, node):
        """Duyệt cây theo chiều sâu (DFS) để đưa ra dự đoán cho một mẫu."""
        if node.value is not None:
            return node.value

        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)