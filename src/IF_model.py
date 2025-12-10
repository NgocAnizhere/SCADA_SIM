import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest


def run_analog_analysis(visualize=False):
    try:
        df = pd.read_csv('../data/AL_data.csv')
    except FileNotFoundError:
        return 0, pd.DataFrame()  # Return 0 samples if file not found

    total_samples = len(df)

    # Feature Engineering (Rolling Statistics)
    df['rolling_mean'] = df['voltage_value'].rolling(window=10).mean().fillna(0)
    df['rolling_std'] = df['voltage_value'].rolling(window=10).std().fillna(0)

    # Select features for the model
    features = ['voltage_value', 'rolling_mean', 'rolling_std']

    # Train Isolation Forest (Unsupervised)
    # contamination=0.05: Estimate that ~5% of data is anomalous
    model = IsolationForest(contamination=0.05, random_state=42)
    df['anomaly_score'] = model.fit_predict(df[features])

    # Filter anomalies (-1 indicates anomaly)
    anomalies = df[df['anomaly_score'] == -1].copy()

    # Assign readable error types
    anomalies['error_type'] = anomalies['voltage_value'].apply(
        lambda x: 'Signal Loss (Zero Drop)' if abs(x) < 1 else 'Voltage Spike/Noise'
    )

    if visualize:
        plt.figure(figsize=(10, 4))
        plt.plot(df['time'], df['voltage_value'], label='Signal')
        plt.scatter(anomalies['time'], anomalies['voltage_value'], color='red', label='Anomaly')
        plt.title("Analog Signal Anomaly Detection")
        plt.xlabel("Time (s)")
        plt.ylabel("Voltage (V)")
        plt.legend()
        plt.show()

    return total_samples, anomalies[['time', 'voltage_value', 'error_type']]