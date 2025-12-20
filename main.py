import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_simu import generate_analog_data, generate_digital_data
from src.IF_model import run_analog_analysis
from src.RF_model import run_digital_analysis


def print_header(title):
    print("\n" + "=" * 90)
    print(f" {title.upper()}")
    print("=" * 90)


def save_report(df, filename):
    if df.empty: return
    if not os.path.exists('reports'): os.makedirs('reports')
    path = os.path.join('reports', filename)
    df.to_csv(path, index=False)
    print(f" [LOG] Saved report to: {path}")


def main():
    print_header("SCADA AI MONITORING SYSTEM")

    print("\n[1] ACQUIRING LIVE DATA...")
    generate_analog_data(n_samples=1000, save_path='data/live/analog_live.csv', is_training=False)
    generate_digital_data(n_samples=2000, save_path='data/live/digital_live.csv')
    print(" -> Data received.")

    print("\n[2] ANALYZING SIGNALS...")
    total_a, err_a = run_analog_analysis()
    total_d, err_d = run_digital_analysis()

    # --- DIGITAL REPORT (TINH GỌN) ---
    print_header("REAL-TIME ALERTS")

    rate_d = len(err_d) / total_d * 100 if total_d else 0
    print(f"\n>>> DIGITAL DEVICES: {len(err_d)} logic faults ({rate_d:.2f}%)")

    if not err_d.empty:
        print("-" * 80)
        # Chỉ hiển thị State và Flow để thấy rõ sự vô lý
        print(f"{'TIME':<8} | {'DEVICE':<10} | {'VAL (State)':<12} | {'FLOW':<8} | {'ERROR TYPE'}")
        print("-" * 80)
        for _, row in err_d.head(10).iterrows():
            print(
                f"{row['time_stamp']:<8.1f} | {row['device_id']:<10} | {row['switching_value']:<12} | {row['flow']:<8.1f} | {row['error_type']}")

    # --- ANALOG REPORT ---
    rate_a = len(err_a) / total_a * 100 if total_a else 0
    print(f"\n>>> ANALOG (VOLTAGE): {len(err_a)} anomalies ({rate_a:.2f}%)")
    if not err_a.empty:
        print("-" * 65)
        print(f"{'TIME':<10} | {'VALUE':<10} | {'ERROR TYPE'}")
        print("-" * 65)
        for _, row in err_a.head(5).iterrows():
            print(f"{row['time']:<10.2f} | {row['voltage_value']:<10.2f} | {row['error_type']}")

    if not err_d.empty: save_report(err_d, 'Report_Digital.csv')
    if not err_a.empty: save_report(err_a, 'Report_Analog.csv')
    print("\nSESSION COMPLETE.")


if __name__ == "__main__":
    main()