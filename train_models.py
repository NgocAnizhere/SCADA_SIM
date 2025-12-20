import os
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
# Thêm thư viện để chia tách và chấm điểm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

if not os.path.exists('models'):
    os.makedirs('models')


def feature_engineering_analog(df):
    """Tạo đặc trưng cho Analog"""
    df['rolling_mean'] = df['voltage_value'].rolling(window=10).mean().fillna(0)
    df['rolling_std'] = df['voltage_value'].rolling(window=10).std().fillna(0)
    return df


def feature_engineering_digital(df):
    """Tạo đặc trưng cho Digital (Dùng switching_value)"""
    df['change'] = df['switching_value'].diff().abs().fillna(0)
    df['switch_count_rolling'] = df['change'].rolling(window=10).sum().fillna(0)
    return df


def train_analog():
    print("--- [1] Training Analog Model (Isolation Forest) ---")
    try:
        df = pd.read_csv('data/train/AL_train.csv')
    except FileNotFoundError:
        print("LỖI: Không tìm thấy data train Analog.")
        return

    df = feature_engineering_analog(df)
    features = ['voltage_value', 'rolling_mean', 'rolling_std']

    # Lưu ý: Isolation Forest là Unsupervised (không có nhãn đúng sai để split theo kiểu truyền thống)
    # Nhưng ta vẫn train trên toàn bộ dữ liệu sạch để định nghĩa "Bình thường" tốt nhất.
    model = IsolationForest(contamination=0.01, random_state=42)
    model.fit(df[features])

    joblib.dump(model, 'models/analog_brain.pkl')
    print(f"-> Đã lưu model Analog.")


def train_digital():
    print("\n--- [2] Training Digital Model (Random Forest) ---")
    try:
        df = pd.read_csv('data/train/DL_train.csv')
    except FileNotFoundError:
        print("LỖI: Không tìm thấy data train Digital.")
        return

    # 1. Feature Engineering
    df = feature_engineering_digital(df)

    # 2. Chuẩn bị dữ liệu
    features = ['switching_value', 'switch_count_rolling', 'flow']
    X = df[features]
    y = df['label']

    # === [QUAN TRỌNG] CHIA TRAIN / TEST (80% học, 20% thi) ===
    print(f"-> Tổng mẫu: {len(df)}. Chia tách: Train=80%, Test=20%...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Huấn luyện trên tập TRAIN
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 4. Đánh giá trên tập TEST (Model chưa từng nhìn thấy dữ liệu này)
    print("\n... Đang chấm điểm Model trên tập Test ...")
    y_pred = model.predict(X_test)

    # In báo cáo kết quả
    acc = accuracy_score(y_test, y_pred)
    print(f"-> ĐỘ CHÍNH XÁC (Accuracy): {acc * 100:.2f}%")

    print("\n-> BẢNG CHI TIẾT (Classification Report):")
    print(classification_report(y_test, y_pred, target_names=['Normal (0)', 'Logic Error (1)']))

    # Kiểm tra Overfitting:
    # Nếu Accuracy trên tập Test cao (>95%) nghĩa là Model học tốt, không bị overfitting.
    # Nếu thấp, nghĩa là Model học vẹt.

    # 5. Lưu Model
    joblib.dump(model, 'models/digital_brain.pkl')
    print(f"-> Đã lưu model Digital: models/digital_brain.pkl")


if __name__ == "__main__":
    print("BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN MODEL...")
    train_analog()
    train_digital()
    print("\n[HOÀN TẤT] Hệ thống đã sẵn sàng!")