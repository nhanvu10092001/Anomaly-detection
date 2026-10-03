import os
import urllib.request
import zipfile
import numpy as np

def download_ur_fall_dataset(output_dir: str = "backend/data/fall_dataset"):
    """
    Tải tập dữ liệu té ngã thực nghiệm công khai UR Fall Detection Dataset (URFD):
    Bao gồm 30 video té ngã và 40 video hoạt động sinh hoạt bình thường.
    """
    os.makedirs(output_dir, exist_ok=True)
    print("==========================================================================")
    print("       TỰ ĐỘNG TẢI TẬP DỮ LIỆU TÉ NGÃ CÔNG KHAI: UR FALL DETECTION        ")
    print("==========================================================================\n")

    base_url = "http://fenix.univ.rzeszow.pl/~mkepski/ds"
    print(f"-> Đang chuẩn bị tải các mẫu video té ngã và sinh hoạt bình thường từ {base_url}...")

    # Danh sách các mẫu video và file tọa độ csv chuẩn của UR Fall
    sample_files = [
        # Fall events
        "fall-01-cam0.mp4",
        "fall-02-cam0.mp4",
        "fall-03-cam0.mp4",
        "fall-01-cam0-acc.csv",
        "fall-02-cam0-acc.csv",
        # Normal ADL (Activities of Daily Living)
        "adl-01-cam0.mp4",
        "adl-02-cam0.mp4",
        "adl-03-cam0.mp4",
        "adl-01-cam0-acc.csv"
    ]

    downloaded = 0
    for fname in sample_files:
        dest_file = os.path.join(output_dir, fname)
        if os.path.exists(dest_file) and os.path.getsize(dest_file) > 1000:
            print(f"   ✓ Đã có sẵn: {fname}")
            downloaded += 1
            continue

        file_url = f"{base_url}/{fname}"
        print(f"-> Đang tải {fname}...")
        try:
            req = urllib.request.Request(file_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
                with open(dest_file, "wb") as f:
                    f.write(data)
            print(f"   ✓ Tải thành công: {fname} ({len(data)/1024:.1f} KB)")
            downloaded += 1
        except Exception as e:
            print(f"   -> [Cảnh báo khi tải {fname}]: {e}")

    print(f"\n✓ Hoàn tất tải {downloaded}/{len(sample_files)} tệp dữ liệu té ngã thực nghiệm vào: {output_dir}")

if __name__ == "__main__":
    download_ur_fall_dataset()
