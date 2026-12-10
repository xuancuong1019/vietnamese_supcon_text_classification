"""Pipeline thực nghiệm chính.

    python tools/run_experiments.py --groups main
    python tools/run_experiments.py --groups batch
    python tools/run_experiments.py --groups ablation --datasets vsfc

main    : TF-IDF + SVM, và ce / ce_multiview / ce_scl / ce_scl_w / ce_scl_full x 3 seed (test)
batch   : batch size 16 và 64 cho ce, ce_scl và ce_scl_w, chỉ trên dev (B=32 lấy từ main)
ablation: kiểm chứng từng đóng góp: scl_logits -> ce_scl -> ce_scl_proto -> ce_scl_bal -> ce_scl_bg -> ce_scl_full
"""
from __future__ import annotations  # trì hoãn đánh giá type hint để đồng bộ cú pháp toàn repo

import argparse  # phân tích tham số dòng lệnh cho script điều phối thực nghiệm hàng loạt
import subprocess  # gọi từng tiến trình con độc lập cho baseline_ml.py và train.py (giải phóng sạch VRAM giữa các run)
import sys  # lấy sys.executable đảm bảo subprocess chạy cùng môi trường Python/virtualenv hiện tại
from pathlib import Path  # xác định đường dẫn tuyệt đối của thư mục gốc repo

ROOT = Path(__file__).resolve().parents[1]  # thư mục gốc repo (từ tools/run_experiments.py lùi lên 2 cấp) để đặt làm cwd cho subprocess
SCL_EXPS = (  # danh sách các preset có dùng SupCon (alpha > 0) trong src/config.py
    "ce_scl", "ce_scl_w", "scl_logits", "scl_pooled", "scl_negonly",  # các biến thể SupCon cơ bản và ablation kiến trúc/loss
    "ce_scl_proto", "ce_scl_bal", "ce_scl_bg", "ce_scl_full",  # các biến thể thuộc 3 nhánh mở rộng BPB-SCL
)


def build_commands(args, train_args: list[str]) -> list[list[str]]:  # lắp ghép danh sách lệnh CLI cần chạy theo nhóm thực nghiệm, dataset và seed
    scl = []  # gom cờ --alpha và --tau (CHỈ gắn cho các exp thuộc SCL_EXPS, tránh ghi đè làm hỏng preset thuần CE)
    if args.alpha is not None:  # nếu người dùng truyền alpha tùy chỉnh (vd kết quả tốt nhất sau khi chạy tools/tune.py)
        scl += ["--alpha", str(args.alpha)]  # thêm cặp cờ --alpha cho các run có SupCon
    if args.tau is not None:  # nếu người dùng truyền nhiệt độ tau tùy chỉnh
        scl += ["--tau", str(args.tau)]  # thêm cặp cờ --tau cho các run có SupCon
    out = ["--output_dir", args.output_dir, "--data_dir", args.data_dir]  # cặp cờ đường dẫn dùng chung cho cả baseline_ml.py và train.py

    commands = []  # danh sách toàn bộ lệnh con (mỗi phần tử là list[str] đối số truyền vào Python)
    for dataset in args.datasets:  # lặp qua từng bộ dữ liệu mục tiêu (mặc định vsfc và viocd)
        base = ["src/train.py", "--dataset", dataset, *out, *train_args]  # phần đầu lệnh chung cho mọi run DL (kèm các cờ phụ chuyển tiếp trong train_args)
        if "main" in args.groups:  # nhóm thực nghiệm chính đánh giá đầy đủ trên tập test
            commands.append(["src/baseline_ml.py", "--dataset", dataset, *out])  # thêm 1 lệnh chạy baseline TF-IDF + LinearSVC (cố định seed0)
            for exp in ("ce", "ce_multiview", "ce_scl", "ce_scl_w", "ce_scl_full"):  # duyệt 5 cấu hình so sánh chính từ baseline CE đến BPB-SCL đầy đủ
                commands.append([*base, "--exp", exp, *(scl if exp in SCL_EXPS else []),  # chỉ chèn --alpha/--tau nếu exp là nhánh SupCon
                                 "--seeds", *map(str, args.seeds)])  # truyền cả danh sách seed để train.py chạy tuần tự từng seed
        if "ablation" in args.groups:  # nhóm nghiên cứu cắt bỏ/bổ sung từng thành phần BPB-SCL
            for exp in ("scl_logits", "ce_scl", "ce_scl_proto", "ce_scl_bal", "ce_scl_bg", "ce_scl_full"):  # đi từ logits -> proj_head -> từng nhánh mở rộng -> kết hợp đủ 3 nhánh
                commands.append([*base, "--exp", exp, *(scl if exp in SCL_EXPS else []),  # áp dụng cùng siêu tham số alpha/tau (nếu có) để so sánh công bằng
                                 "--seeds", *map(str, args.seeds)])  # chạy lặp qua nhiều seed (run nào đã có trong summary.csv sẽ tự được train.py bỏ qua)
        if "batch" in args.groups:  # nhóm khảo sát độ nhạy của SupCon với kích thước batch B (16 và 64; B=32 lấy từ nhóm main)
            for size in (16, 64):  # thử batch nhỏ (ít negative/positive hơn) và batch lớn hơn mặc định 32
                for exp in ("ce", "ce_scl", "ce_scl_w"):  # so sánh CE thuần với SupCon chuẩn và SupCon có trọng số lớp
                    commands.append([*base, "--exp", exp, *(scl if exp in SCL_EXPS else []),  # gắn cờ SCL nếu thuộc SCL_EXPS
                                     "--batch_size", str(size), "--eval_test", "false",  # ghi đè batch_size (tự sinh tag trong run_id) và tắt eval_test để chỉ khảo sát trên dev
                                     "--seeds", *map(str, args.seeds)])  # chạy đủ các seed để đo độ ổn định
    return commands  # trả toàn bộ danh sách lệnh đã lắp ghép để main() in hoặc thực thi


def main() -> None:  # đọc tham số dòng lệnh và thực thi lần lượt từng lệnh thực nghiệm qua subprocess
    parser = argparse.ArgumentParser(allow_abbrev=False)  # tắt viết tắt tên cờ để các cờ chuyển tiếp cho train.py không bị argparse khớp nhầm vào cờ của file này
    parser.add_argument("--groups", nargs="+", default=["main"],  # chọn một hoặc nhiều nhóm thực nghiệm cần chạy
                        choices=("main", "batch", "ablation"))  # giới hạn trong 3 nhóm thực nghiệm đã định nghĩa
    parser.add_argument("--datasets", nargs="+", default=["vsfc", "viocd"])  # danh sách dataset cần chạy (có thể truyền thêm vsmec, vihsd)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])  # chạy 3 seed mặc định để báo cáo trung bình ± độ lệch chuẩn
    parser.add_argument("--alpha", type=float)  # tùy chọn ghi đè trọng số alpha cho tất cả các exp thuộc SCL_EXPS
    parser.add_argument("--tau", type=float)  # tùy chọn ghi đè nhiệt độ tau cho tất cả các exp thuộc SCL_EXPS
    parser.add_argument("--output_dir", default="results")  # thư mục gốc lưu summary.csv, history.csv và runs/
    parser.add_argument("--data_dir", default="data/processed")  # thư mục chứa dữ liệu đã tiền xử lý
    parser.add_argument("--dry_run", action="store_true", help="Chỉ in lệnh")  # chế độ xem trước toàn bộ lệnh sẽ chạy mà không thực thi thực tế
    args, train_args = parser.parse_known_args()  # tách riêng cờ của file này; mọi cờ lạ (vd --epochs 20, --backbone ...) gom vào train_args để chuyển thẳng cho src/train.py

    for command in build_commands(args, train_args):  # duyệt tuần tự từng lệnh thực nghiệm đã sinh
        print(" ".join(command), flush=True)  # in nguyên lệnh đang chạy và xả bộ đệm ngay (hữu ích khi log trên Kaggle/nohup)
        if not args.dry_run:  # chỉ thực thi thật khi không bật cờ --dry_run
            subprocess.run([sys.executable, *command], check=True, cwd=ROOT)  # gọi tiến trình Python tại thư mục gốc repo; check=True dừng ngay nếu có lệnh lỗi


if __name__ == "__main__":  # chỉ chạy main() khi gọi trực tiếp file tools/run_experiments.py
    main()  # khởi chạy bộ điều phối thực nghiệm