import numpy as np
import pandas as pd
import os


def ensure_dir(file_path):
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)


def generate_analog_data(n_samples=1000, save_path=None, is_training=False):
    # (Giữ nguyên phần Analog như cũ)
    t = np.linspace(0, 50, n_samples)
    noise_level = 5
    signal = 220 * np.sin(t)
    noise = np.random.normal(0, noise_level, n_samples)
    data = signal + noise

    if not is_training:
        num_spikes = np.random.randint(3, 8)
        for _ in range(num_spikes):
            start = np.random.randint(10, n_samples - 20)
            data[start: start + 4] += np.random.randint(100, 300)

    df = pd.DataFrame({'time': t, 'voltage_value': data})
    if save_path:
        ensure_dir(save_path)
        df.to_csv(save_path, index=False)
    return df


def generate_digital_data(n_samples=1000, save_path=None):
    t = np.linspace(0, 100, n_samples)
    device_ids = ["Van"] * n_samples

    switching_values = np.zeros(n_samples, dtype=int)
    flows = np.zeros(n_samples)
    labels = np.zeros(n_samples, dtype=int)  # 0: Normal

    # --- 1. TẠO DỮ LIỆU BÌNH THƯỜNG ---
    current_state = 0
    for i in range(n_samples):
        if i % 100 == 0:
            current_state = 1 - current_state
        switching_values[i] = current_state

        # Logic chuẩn: 1 -> Flow cao, 0 -> Flow thấp
        if current_state == 1:
            flows[i] = np.random.normal(100, 5)
        else:
            flows[i] = np.random.normal(0, 2)

    # --- 2. CHÈN LỖI LOGIC (CORRELATION - Label 1) ---

    # Trường hợp A: Van ĐÓNG (0) nhưng Có Dòng Chảy
    for _ in range(3):
        start = np.random.randint(20, n_samples - 50)
        duration = 20
        for j in range(start, start + duration):
            switching_values[j] = 0  # Báo ĐÓNG
            flows[j] = np.random.normal(100, 5)  # Nhưng nước vẫn CHẢY
            labels[j] = 1  # -> LỖI

    # Trường hợp B: Van MỞ (1) nhưng Không Có Dòng Chảy
    for _ in range(3):
        start = np.random.randint(20, n_samples - 50)
        duration = 20
        for j in range(start, start + duration):
            switching_values[j] = 1  # Báo MỞ
            flows[j] = np.random.normal(0, 2)  # Nhưng nước KHÔNG CHẢY
            labels[j] = 1  # -> LỖI

    df = pd.DataFrame({
        'time_stamp': t,
        'device_id': device_ids,
        'switching_value': switching_values,
        'flow': flows,
        'label': labels
    })

    if save_path:
        ensure_dir(save_path)
        df.to_csv(save_path, index=False)
        print(f" -> Generated Digital Data (Logic Only): {save_path}")
    return df