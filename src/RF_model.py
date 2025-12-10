import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def run_digital_analysis():
    try:
        df = pd.read_csv('../data/DL_data.csv')
    except FileNotFoundError:
        return 0, pd.DataFrame()

    total_samples = len(df)

    features = ['valve_state', 'switch_count', 'flow_sensor']
    X = df[features]
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    df['prediction'] = rf_model.predict(X)

    errors = df[df['prediction'] != 0].copy()

    def get_error_name(code):
        if code == 1: return "Correlation Break"
        if code == 2: return "Chattering"
        return "Unknown"

    errors['error_type'] = errors['prediction'].apply(get_error_name)
    errors['time_step'] = errors.index

    # Trả về các cột quan trọng
    return total_samples, errors[['time_step', 'valve_state', 'switch_count', 'flow_sensor', 'error_type']]