import pandas as pd
import joblib
import os


def feature_engineering(df):
    # CẬP NHẬT TÊN CỘT: switching_value
    df['change'] = df['switching_value'].diff().abs().fillna(0)
    df['switch_count_rolling'] = df['change'].rolling(window=10).sum().fillna(0)
    return df


def run_digital_analysis():
    # 1. Load Data
    try:
        df = pd.read_csv('data/live/digital_live.csv')
    except FileNotFoundError:
        return 0, pd.DataFrame()

    total_samples = len(df)

    # 2. Feature Engineering
    df = feature_engineering(df)

    # 3. Load Model & Predict
    # Dùng đúng tên cột như lúc train
    features = ['switching_value', 'switch_count_rolling', 'flow']

    model_path = 'models/digital_brain.pkl'
    if not os.path.exists(model_path):
        return 0, pd.DataFrame()

    model = joblib.load(model_path)
    df['prediction'] = model.predict(df[features])

    # 4. Filter Errors
    errors = df[df['prediction'] != 0].copy()

    def get_error_name(code):
        if code == 1: return "Correlation Error (Logic)"
        return "Unknown"

    errors['error_type'] = errors['prediction'].apply(get_error_name)

    # Trả về kết quả với các tên cột mới
    return total_samples, errors[['time_stamp', 'device_id', 'switching_value', 'flow', 'error_type']]