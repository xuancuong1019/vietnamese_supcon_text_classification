"""Chọn alpha, tau cho ce_scl theo DEV. Chỉ chạy tay; pipeline chính không gọi file này.

    python tools/tune.py --datasets vsfc
    python tools/tune.py --datasets vsfc viocd --alphas 0.1 0.5 --taus 0.1 0.3
    python tools/tune.py --datasets viocd --batch_size 16      (tham số lạ chuyển cho train.py)

Kết quả: <output_dir>/summary.csv (từng run) và tuning.csv (bảng xếp hạng).
Không bao giờ đánh giá test.
"""
from __future__ import annotations  # trì hoãn đánh giá type hint đồng bộ với toàn bộ repo

import argparse  # phân tích tham số dòng lệnh và tách cờ chuyển tiếp cho src/train.py
import itertools  # tạo tích Đề-các (grid search) giữa datasets × alphas × taus
import os  # gọi os.fsync() ép hệ điều hành ghi dữ liệu xuống đĩa trước khi đổi tên file tạm
import subprocess  # chạy từng cấu hình lưới bằng tiến trình con độc lập để giải phóng sạch VRAM
import sys  # lấy sys.executable đảm bảo chạy đúng môi trường Python hiện tại
from pathlib import Path  # xử lý đường dẫn tuyệt đối/tương đối cho thư mục kết quả và file tạm

import pandas as pd  # đọc summary.csv, lọc đúng tập lưới vừa chạy và tổng hợp bảng xếp hạng tuning.csv

ROOT = Path(__file__).resolve().parents[1]  # thư mục gốc repo (từ tools/tune.py lùi lên 2 cấp) dùng làm cwd cho subprocess
FIXED = ("--eval_test", "--exp", "--alpha", "--tau", "--dataset", "--output_dir")  # các cờ do tune.py kiểm soát cứng, cấm ghi đè qua train_args để tránh làm lệch lưới hoặc chạm tập test


def main() -> None:  # điều phối dò lưới (alpha, tau) trên tập dev rồi tổng hợp bảng xếp hạng theo dev_macro_f1
    parser = argparse.ArgumentParser(allow_abbrev=False)  # tắt viết tắt cờ để tránh khớp nhầm các cờ chuyển tiếp dành cho src/train.py
    parser.add_argument("--datasets", nargs="+", required=True)  # bắt buộc chỉ định >= 1 bộ dữ liệu cần dò siêu tham số
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.3, 0.5])  # lưới trọng số alpha cân bằng giữa SCL và CE
    parser.add_argument("--taus", nargs="+", type=float, default=[0.1, 0.3, 0.5])  # lưới nhiệt độ tau trong supcon_loss
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])  # danh sách seed (có thể truyền nhiều seed để lấy mean/std ổn định hơn)
    parser.add_argument("--output_dir", default="results_tune")  # tách riêng khỏi results/ chính để không trộn các run dò lưới vào báo cáo chính thức
    parser.add_argument("--dry_run", action="store_true", help="Chỉ in lệnh")  # xem trước toàn bộ lệnh sẽ chạy mà không huấn luyện thật
    args, train_args = parser.parse_known_args()  # tách cờ của tune.py; mọi cờ khác (vd --batch_size, --backbone, --epochs) dồn vào train_args
    if any(a.split("=")[0] in FIXED for a in train_args):  # chặn cả hai dạng "--flag val" và "--flag=val" nếu trùng tập cờ cấm ghi đè FIXED
        parser.error(f"Không được truyền {FIXED} cho train.py từ tune.py")  # dừng sớm và báo lỗi CLI rõ ràng

    grid = list(itertools.product(args.datasets, args.alphas, args.taus))  # sinh đầy đủ các bộ 3 (dataset, alpha, tau) cần thử nghiệm
    print(f"[tune] {len(grid) * len(args.seeds)} run")  # in tổng số run dự kiến (số điểm lưới × số seed)
    for dataset, alpha, tau in grid:  # duyệt lần lượt từng tổ hợp siêu tham số trong lưới
        command = [sys.executable, "src/train.py", "--dataset", dataset, "--exp", "ce_scl",  # cố định dò lưới trên preset ce_scl chuẩn
                   "--alpha", str(alpha), "--tau", str(tau), "--eval_test", "false",  # ép --eval_test false: tuyệt đối không chạm tập test khi chọn siêu tham số
                   "--save_embeddings", "false", "--output_dir", args.output_dir,  # tắt lưu embeddings_*.npz để tiết kiệm đĩa và tăng tốc lúc tuning
                   "--seeds", *map(str, args.seeds), *train_args]  # chạy tuần tự các seed trong 1 lệnh train.py kèm các cờ chuyển tiếp
        print(" ".join(command[1:]))  # in lệnh rút gọn (bỏ đường dẫn interpreter Python) để dễ theo dõi
        if not args.dry_run:  # chỉ thực thi khi không bật --dry_run
            subprocess.run(command, check=True, cwd=ROOT)  # chạy train.py tại thư mục gốc repo; check=True dừng ngay nếu có lỗi
    if args.dry_run:  # nếu chỉ chạy thử xem lệnh thì kết thúc ngay, không đọc summary.csv
        return  # thoát sớm hàm main()

    out_dir = Path(args.output_dir)  # chuẩn hóa đường dẫn thư mục chứa kết quả tuning
    if not out_dir.is_absolute():  # nếu người dùng truyền đường dẫn tương đối (vd "results_tune")
        out_dir = ROOT / out_dir  # neo vào thư mục gốc ROOT để khớp đúng nơi subprocess vừa ghi summary.csv

    df = pd.read_csv(out_dir / "summary.csv")  # nạp toàn bộ các run đã ghi trong summary.csv của thư mục tuning
    df = df[  # lọc đúng các dòng thuộc lưới hiện tại (tránh gộp nhầm các đợt tune cũ nằm chung thư mục)
        (df["method"] == "ce_scl")  # chỉ lấy preset ce_scl
        & (df["dataset"].isin(args.datasets))  # đúng các dataset vừa yêu cầu
        & (df["alpha"].astype(float).round(6).isin([round(a, 6) for a in args.alphas]))  # làm tròn 6 chữ số thập phân tránh sai lệch so sánh float (vd 0.30000000000000004)
        & (df["tau"].astype(float).round(6).isin([round(t, 6) for t in args.taus]))  # khớp giá trị tau an toàn theo dấu phẩy động
        & (df["seed"].isin(args.seeds))  # đúng tập seed vừa chạy
        & (df["eval_test"].astype(str).str.lower() == "false")  # xác nhận chỉ lấy các run đánh giá trên dev (ép str vì CSV có thể đọc bool hoặc chuỗi)
    ]
    # Gộp các seed; chỉ so các run có cùng cài đặt huấn luyện
    keys = [  # danh sách 16 cột khóa nhóm: đảm bảo chỉ tính trung bình qua các seed có cấu hình mô hình/loss/huấn luyện y hệt nhau
        "dataset", "backbone", "pooling", "feature_mode", "scl_form",  # đặc tả dữ liệu, backbone và dạng SupCon
        "class_weight", "scl_class_weight", "use_prototypes", "scl_balanced",  # các cờ cân bằng lớp và mở rộng BPB-SCL
        "bg_aware", "batch_size", "max_length", "epochs", "lr", "alpha", "tau",  # cờ lớp nền, siêu tham số tối ưu và cặp (alpha, tau) đang dò
    ]
    table = (df.groupby(keys, dropna=False)["dev_macro_f1"].agg(["mean", "std", "count"]).reset_index()  # gom theo cấu hình (dropna=False giữ cả dòng có cột trống), tính mean/std/số seed trên dev_macro_f1
             .sort_values(["dataset", "mean"], ascending=[True, False]))  # xếp theo từng dataset, cấu hình có dev_macro_f1 trung bình cao nhất lên đầu

    out_path = out_dir / "tuning.csv"  # đường dẫn file bảng xếp hạng siêu tham số đầu ra
    tmp_path = out_path.with_suffix(".csv.tmp")  # file tạm cùng thư mục để ghi nguyên tử (atomic write) tránh hỏng file nếu bị ngắt
    with tmp_path.open("w", encoding="utf-8", newline="") as f:  # mở file tạm ở chế độ ghi UTF-8 (newline="" chuẩn cho CSV trên Windows/Linux)
        table.to_csv(f, index=False)  # ghi bảng xếp hạng vào file tạm không kèm chỉ số DataFrame
        f.flush()  # đẩy bộ đệm Python xuống bộ đệm hệ điều hành
        os.fsync(f.fileno())  # ép hệ điều hành ghi hẳn dữ liệu xuống đĩa vật lý trước khi replace
    tmp_path.replace(out_path)  # đổi tên file tạm đè lên tuning.csv một cách nguyên tử

    print(table.to_string(index=False))  # in toàn bộ bảng xếp hạng ra terminal để người dùng chọn cặp (alpha, tau) tốt nhất
    print(f"[đã lưu] {out_path}  (nhóm tự chọn alpha, tau)")  # thông báo đường dẫn file kết quả đã lưu


if __name__ == "__main__":  # chỉ thực thi khi chạy trực tiếp file tools/tune.py
    main()  # khởi chạy quá trình dò lưới siêu tham số