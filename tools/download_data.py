"""Tải dữ liệu thô vào data/raw/<dataset>/.

    python tools/download_data.py --datasets vsfc viocd
"""
from __future__ import annotations  # trì hoãn đánh giá type hint để nhất quán với các file khác trong repo

import argparse  # phân tích tham số dòng lệnh (--datasets, --raw_dir)
from pathlib import Path  # thao tác đường dẫn thư mục tải về độc lập hệ điều hành

from huggingface_hub import snapshot_download  # tải nguyên bộ file của repo dataset từ HuggingFace Hub về thư mục cục bộ

# Cả hai dùng bản parquet do HuggingFace tự chuyển đổi
HF_REPOS = {  # ánh xạ tên ngắn của dataset sang repo_id chính thức trên HuggingFace (vsmec/vihsd tải thủ công riêng)
    "vsfc": "uitnlp/vietnamese_students_feedback",  # kho dữ liệu UIT-VSFC (cảm xúc phản hồi sinh viên)
    "viocd": "tarudesu/ViOCD",  # kho dữ liệu ViOCD (phát hiện khiếu nại)
}


def download(name: str, target: Path) -> None:  # tải các file parquet của 1 dataset về thư mục đích target
    snapshot_download(HF_REPOS[name], repo_type="dataset", revision="refs/convert/parquet",  # lấy nhánh parquet tự chuyển đổi của HF (tránh cần script loading cũ)
                      allow_patterns="*.parquet", local_dir=str(target))  # chỉ tải file .parquet để gọn nhẹ, đúng định dạng _read_split_files() trong src/preprocess.py đọc


def main() -> None:  # điểm vào CLI điều phối tải một hoặc nhiều bộ dữ liệu thô
    parser = argparse.ArgumentParser()  # khởi tạo bộ đọc tham số dòng lệnh
    parser.add_argument("--datasets", nargs="+", default=list(HF_REPOS),  # nhận danh sách >= 1 tên dataset (mặc định tải cả vsfc và viocd)
                        choices=sorted(HF_REPOS))  # giới hạn chỉ cho chọn các dataset có đăng ký trong HF_REPOS
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"))  # thư mục gốc lưu dữ liệu thô (khớp mặc định --raw_dir của src/preprocess.py)
    args = parser.parse_args()  # phân tích tham số truyền từ dòng lệnh
    for name in args.datasets:  # duyệt lần lượt từng bộ dữ liệu cần tải
        target = args.raw_dir / name  # thư mục riêng data/raw/<dataset> cho từng bộ dữ liệu
        target.mkdir(parents=True, exist_ok=True)  # tạo sẵn thư mục đích (kể cả thư mục cha) nếu chưa tồn tại
        download(name, target)  # gọi snapshot_download tải toàn bộ shard .parquet về target
        print(f"[xong] {name} -> {target}")  # thông báo hoàn tất kèm đường dẫn lưu trữ


if __name__ == "__main__":  # chỉ thực thi khi chạy trực tiếp file tools/download_data.py
    main()  # khởi chạy quá trình tải dữ liệu