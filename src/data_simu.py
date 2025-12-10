import numpy as np
import pandas as pd
import os

# Create data directory if it doesn't exist
if not os.path.exists('../data'):
    os.makedirs('../data')


def generate_analog_data():
    n_samples = 1000
    t = np.linspace(0, 50, n_samples)
    signal = 220 * np.sin(t)
    noise = np.random.normal(0, 5, n_samples)
    data = signal + noise

    num_spikes = np.random.randint(3, 6)
    for _ in range(num_spikes):
        start_idx = np.random.randint(10, n_samples - 20)
        data[start_idx: start_idx + 4] += 200  # Spike

    num_drops = np.random.randint(2, 5)
    for _ in range(num_drops):
        start_idx = np.random.randint(10, n_samples - 50)
        data[start_idx: start_idx + 20] = 0  # Drop

    df = pd.DataFrame({'time': t, 'voltage_value': data})
    df.to_csv('../data/AL_data.csv', index=False)

def generate_digital_data():
    n_samples = 2000

    data_list = []

    for _ in range(n_samples):
        prob = np.random.random()

        if prob < 0.8:
            state = np.random.randint(0, 2)
            switch_count = np.random.randint(0, 3)

            if state == 1:
                flow = np.random.normal(100, 10)
            else:
                flow = np.random.normal(0, 2)

            label = 0  # Normal


        elif prob < 0.9:
            state = 0
            switch_count = np.random.randint(0, 3)

            flow = np.random.normal(100, 10)

            label = 1  # Correlation Break

        else:
            state = np.random.randint(0, 2)
            switch_count = np.random.randint(10, 50)
            flow = np.random.normal(50, 20)
            label = 2
        data_list.append([state, switch_count, flow, label])

    df = pd.DataFrame(data_list, columns=['valve_state', 'switch_count', 'flow_sensor', 'label'])
    df.to_csv('../data/DL_data.csv', index=False)


if __name__ == "__main__":
    generate_analog_data()
    generate_digital_data()