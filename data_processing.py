import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

class StandardScalerScratch:
    """
    Lớp chuẩn hóa dữ liệu tự cài đặt theo phân phối chuẩn (Z-score).
    Đảm bảo triệt tiêu hiện tượng Rò rỉ dữ liệu (Data Leakage).
    """
    def __init__(self):
        self.mean = None
        self.std = None

    def fit_transform(self, X):
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)
        self.std[self.std == 0] = 1.0 
        return (X - self.mean) / self.std

    def transform(self, X):
        return (X - self.mean) / self.std

def load_wine_quality_data(data_directory="data", test_size=0.2, random_state=42):
    # 1. Đọc dữ liệu
    red_path = os.path.join(data_directory, "winequality-red.csv")
    white_path = os.path.join(data_directory, "winequality-white.csv")

    df_red = pd.read_csv(red_path, sep=";")
    df_white = pd.read_csv(white_path, sep=";")

    # 2. Tích hợp dữ liệu thuần túy ( bỏ cột Color theo hướng dẫn)
    df = pd.concat([df_red, df_white], ignore_index=True)

    # 3. Label Mapping về 3 lớp: Thấp (0), Trung bình (1), Cao (2)
    y_raw = df['quality']
    y = y_raw.map({
        3: 0, 4: 0, 5: 0,
        6: 1,
        7: 2, 8: 2, 9: 2
    }).to_numpy(dtype=np.int32)

    # Lấy 11 thuộc tính hóa lý, loại bỏ nhãn
    X = df.drop(columns=['quality']).to_numpy(dtype=np.float32)

    # 4. Phân chia tập dữ liệu CÓ PHÂN TẦNG (Stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y 
    )

    # 5. Chuẩn hóa dữ liệu toàn bộ ma trận
    scaler = StandardScalerScratch()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test