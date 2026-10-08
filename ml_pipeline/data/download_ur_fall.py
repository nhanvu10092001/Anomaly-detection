import os
import sys
import argparse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UR_BASE_URL = "https://fenix.ur.edu.pl/mkepski/ds/data"

def download_file(item: tuple[str, str]) -> tuple[str, bool, str]:
    url, dest_path = item
    fname = os.path.basename(dest_path)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
        return fname, True, "Đã có sẵn"
    try:
        urllib.request.urlretrieve(url, dest_path)
        size_kb = os.path.getsize(dest_path) / 1024
        return fname, True, f"{size_kb:.1f} KB"
    except Exception as e:
        return fname, False, str(e)

def main():
    parser = argparse.ArgumentParser(description="Tải đa luồng toàn bộ dataset UR Fall Detection")
    parser.add_argument("--num_falls", type=int, default=30, help="Số lượng kịch bản té ngã (tối đa 30, mỗi số có 2 camera = 60 video)")
    parser.add_argument("--num_adls", type=int, default=40, help="Số lượng video hoạt động bình thường (tối đa 40)")
    parser.add_argument("--workers", type=int, default=8, help="Số luồng tải song song")
    parser.add_argument("--dest", type=str, default="backend/data/ur_fall_dataset", help="Thư mục lưu trữ")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)

    n_falls = min(args.num_falls, 30)
    n_adls = min(args.num_adls, 40)

    # Lập danh sách tất cả các files cần tải
    tasks = []
    for i in range(1, n_falls + 1):
        # Video Cam 0
        v0 = f"fall-{i:02d}-cam0.mp4"
        tasks.append((f"{UR_BASE_URL}/{v0}", os.path.join(args.dest, v0)))
        # Video Cam 1
        v1 = f"fall-{i:02d}-cam1.mp4"
        tasks.append((f"{UR_BASE_URL}/{v1}", os.path.join(args.dest, v1)))
        # CSV label
        c = f"fall-{i:02d}-data.csv"
        tasks.append((f"{UR_BASE_URL}/{c}", os.path.join(args.dest, c)))

    for i in range(1, n_adls + 1):
        v = f"adl-{i:02d}-cam0.mp4"
        tasks.append((f"{UR_BASE_URL}/{v}", os.path.join(args.dest, v)))

    # Ground truth nhãn từng frame (-1 normal / 0 falling / 1 lying) cho extract_urfall_keypoints.py
    gt = "urfall-cam0-falls.csv"
    tasks.append((f"{UR_BASE_URL}/{gt}", os.path.join(args.dest, gt)))

    print("==========================================================================")
    print(f"    TẢI ĐA LUỒNG TRỌN BỘ DATASET UR FALL DETECTION (URFD)")
    print(f"    Thư mục lưu: {args.dest}")
    print(f"    Tổng số file cần tải: {len(tasks)} ({n_falls*2} fall videos + {n_adls} adl videos + {n_falls} csv)")
    print(f"    Số luồng song song: {args.workers}")
    print("==========================================================================")

    completed = 0
    success = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_file = {executor.submit(download_file, task): task[1] for task in tasks}
        for future in as_completed(future_to_file):
            fname, ok, msg = future.result()
            completed += 1
            if ok:
                success += 1
                if "Đã có sẵn" not in msg:
                    print(f"[{completed}/{len(tasks)}] ✓ {fname} ({msg})")
            else:
                print(f"[{completed}/{len(tasks)}] ✗ {fname} LỖI: {msg}")

    print("\n==========================================================================")
    print(f"✓ HOÀN TẤT! Đã đồng bộ thành công {success}/{len(tasks)} files vào {args.dest}")
    print("==========================================================================")

if __name__ == "__main__":
    main()
