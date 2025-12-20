import pandas as pd
import joblib
import os


def run_analog_analysis(visualize=False):
    # 1. Load Data
    try:
        df = pd.read_csv('data/live/analog_live.csv')
    except FileNotFoundError:
        return 0, pd.DataFrame()

    total_samples = len(df)

    # 2. Feature Engineering
    df['rolling_mean'] = df['voltage_value'].rolling(window=10).mean().fillna(0)
    df['rolling_std'] = df['voltage_value'].rolling(window=10).std().fillna(0)
    features = ['voltage_value', 'rolling_mean', 'rolling_std']

    # 3. Load Model
    model_path = 'models/analog_brain.pkl'
    if not os.path.exists(model_path):
        print("ERROR: Model not found. Run train_models.py first!")
        return 0, pd.DataFrame()

    model = joblib.load(model_path)

    # 4. Predict
    df['anomaly_score'] = model.predict(df[features])

    # 5. Filter Errors
    anomalies = df[df['anomaly_score'] == -1].copy()
    anomalies['error_type'] = anomalies['voltage_value'].apply(
        lambda x: 'Signal Loss (Zero Drop)' if abs(x) < 1 else 'Voltage Spike/Noise'
    )

    return total_samples, anomalies[['time', 'voltage_value', 'error_type']]