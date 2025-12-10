import sys
import os
import pandas as pd

# Add 'src' to python path to import modules correctly
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_simu import generate_analog_data, generate_digital_data
from src.IF_model import run_analog_analysis
from src.RF_model import run_digital_analysis


def print_header(title):
    print(f" {title.upper()}")
    print("=" * 80)


def save_report_to_csv(df, filename):
    if df.empty:
        return

    # Create reports directory if not exists
    if not os.path.exists('reports'):
        os.makedirs('reports')

    file_path = os.path.join('reports', filename)
    df.to_csv(file_path, index=False)
    print(f" Report saved to: {file_path}")


def main():
    print_header("SCADA MONITORING & ANOMALY DETECTION SYSTEM")

    generate_analog_data()
    generate_digital_data()

    total_analog, analog_errors = run_analog_analysis(visualize=False)

    total_digital, digital_errors = run_digital_analysis()

    print_header("REPORT ")

    # Calculate error rate
    err_rate_a = (len(analog_errors) / total_analog * 100) if total_analog > 0 else 0

    print(f"\n>>> ANALOG SIGNAL SUMMARY:")
    print(f"    - Total samples collected: {total_analog} samples")
    print(f"    - Anomalies detected: {len(analog_errors)} ({err_rate_a:.2f}%)")

    if not analog_errors.empty:
        print("-" * 70)
        print(f"{'TIME (s)':<15} | {'VALUE (V)':<15} | {'ERROR TYPE'}")
        print("-" * 70)
        limit = 20
        for index, row in analog_errors.head(limit).iterrows():
            print(f"{row['time']:<15.2f} | {row['voltage_value']:<15.2f} | {row['error_type']}")

        if len(analog_errors) > limit:
            print(f"... and {len(analog_errors) - limit} more errors (See log file).")
    else:
        print(" System Normal. No anomalies detected.")

    err_rate_d = (len(digital_errors) / total_digital * 100) if total_digital > 0 else 0

    print(f"\n>>> DIGITAL SIGNAL SUMMARY:")
    print(f"    - Total samples collected: {total_digital} samples")
    print(f"    - Faults detected: {len(digital_errors)} ({err_rate_d:.2f}%)")

    if not digital_errors.empty:
        print("-" * 75)
        print(f"{'SAMPLE IDX':<15} | {'SWITCH COUNT':<20} | {'ERROR TYPE'}")
        print("-" * 75)
        limit = 20
        for index, row in digital_errors.head(limit).iterrows():
            print(f"{row['time_step']:<15} | {row['switch_count']:<20} | {row['error_type']}")

        if len(digital_errors) > limit:
            print(f"... and {len(digital_errors) - limit} more errors (See log file).")
    else:
        print(" Breakers operating normally.")

    print_header("DATA LOGGING")

    if not analog_errors.empty:
        save_report_to_csv(analog_errors, 'Report_Analog_Errors.csv')
    else:
        print(" Analog: No errors to log.")

    if not digital_errors.empty:
        save_report_to_csv(digital_errors, 'Report_Digital_Errors.csv')
    else:
        print(" Digital: No errors to log.")

    print("\n" + "=" * 80)
    print(" COMPLETE")


if __name__ == "__main__":
    main()