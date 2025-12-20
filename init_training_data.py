from src.data_simu import generate_analog_data, generate_digital_data


def main():
    print("--- KHỞI TẠO BỘ DỮ LIỆU HUẤN LUYỆN CỐ ĐỊNH ---")
    generate_analog_data(n_samples=5000,
                         save_path='data/train/AL_train.csv',
                         is_training=True)

    generate_digital_data(n_samples=5000,
                          save_path='data/train/DL_train.csv')

    print("\n[OK] Đã tạo xong dataset cố định trong thư mục 'data/train/'.")
    print("Bây giờ bạn có thể mở các file csv đó lên để kiểm tra.")


if __name__ == "__main__":
    main()