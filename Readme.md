## 1. Overview
This project is a software prototype that simulates the data processing workflow of an industrial SCADA system. It is designed to automatically generate simulated data, analyze signals in real-time, and detect anomalies across two primary signal types:

* **Analog Signals:** Voltage, Current (Continuous data).
* **Digital Signals:** Valve status, Breaker status (Discrete data).

The system employs a hybrid Machine Learning approach, utilizing **Isolation Forest (Unsupervised)** for physical signal anomalies and **Random Forest (Supervised)** for logical and behavioral faults.

---

## 2. Project Structure

```text
SimuSYS/
├── data/                       # Contains generated simulation data (Input)
│   ├── AL_data.csv         # Voltage data (Unlabeled)
│   └── DL_data.csv        # Valve & Flow data (Labeled)
│
├── reports/                    # Contains analysis results (Output)
│   ├── Report_Analog_Errors.csv           # Detailed log of voltage errors
│   └── Report_Digital_Errors.csv          # Detailed log of logic/device errors
│
├── src/                        # Source code modules
│   ├── data_simu .py             # Virtual RTU/Sensor Simulator
│   ├── AL_model.py         # Isolation Forest Model for Analog signals
│   └── DL_model.py        # Random Forest Model for Digital signals
│
├── main.py                     # Main Execution Script (Master Station)
└── README.md                   # Project Documentation

```

---

## 3. Prerequisites & Installation
pip install numpy pandas matplotlib scikit-learn 
- numpy: For mathematical operations and signal simulation.
- pandas: For CSV file handling and data manipulation.
- scikit-learn: For Machine Learning models (Isolation Forest, Random Forest).
- matplotlib: For data visualization (optional/internal use).

---

## 4. Usage
- To run the full simulation and inspection cycle, execute the main.py script:
  - python main.py
- The execution workflow follows these 4 steps:
  - Data Generation: The system calls data_simu.py to generate fresh simulated data into the data/ directory.
  - Analysis: Machine Learning models in src/ load the data and perform anomaly detection.
  - Real-time Reporting: A summary report (Total samples, Error count, Error types) is printed to the Terminal.
  - Logging: Detailed error logs are exported to CSV files in the reports/ directory.

---

## 5. System Logic & Algorithms
### A. Analog Signals (Voltage)

- **Characteristics:** Continuous variable, unlabeled data.
- **Method:** Isolation Forest (Unsupervised Learning).
- **Preprocessing:** Rolling Statistics (Rolling Mean & Rolling Std) are calculated to provide context to the model.
- **Detection Logic:** The model isolates data points that deviate significantly from the distribution.
  - If value ≈ 0 → **Signal Loss (Zero Drop)**.
  - If value spikes unexpectedly → **Voltage Spike/Noise**.

### B. Digital Signals (Valve Control & Flow Sensor)

- **Characteristics:** Discrete states (0/1), distinct logical rules.
- **Method:** Random Forest Classifier (Supervised Learning).
- **Detection Logic:** The model learns relationships between *Valve State*, *Switching Frequency*, and *Flow Sensor readings*.

#### 1. Normal (Label 0)
Logical consistency (Valve Open = Flow; Valve Closed = No Flow) and stable switching.

#### 2. Correlation Break (Label 1)
Physical logic violation.
- **Example:** Valve status is **CLOSED (0)**, but Flow Sensor indicates **HIGH flow (>0)**.  
  This suggests sensor failure or spoofing.

#### 3. Chattering/Bouncing (Label 2)
Mechanical fault.
- **Example:** High switching frequency (**>10 times/min**) regardless of valve state.

