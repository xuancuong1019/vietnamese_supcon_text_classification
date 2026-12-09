# SupCon cho phân loại văn bản tiếng Việt (UIT-VSFC 3 lớp, ViOCD 2 lớp)

Cấu trúc và schema kết quả: xem ARCHITECTURE.md.

## Chạy trên Kaggle (GPU T4, bật Internet)
```bash
pip install -r requirements.txt
python tools/smoke_test.py                       # kiểm tra code (dữ liệu giả)
python tools/download_data.py --datasets vsfc viocd
python src/preprocess.py --dataset vsfc  --segment
python src/preprocess.py --dataset viocd --segment
```
Kiểm tra meta.json (số mẫu, phân bố nhãn). VSFC phải là 11426 / 1583 / 3166.

Chạy thử 1 epoch, chưa đụng test:
```bash
python src/train.py --dataset vsfc  --exp ce_scl --epochs 1 --eval_test false --output_dir results_try
python src/train.py --dataset viocd --exp ce_scl --epochs 1 --eval_test false --output_dir results_try
```
Xem `token_stats` trong results_try/summary.csv để chọn `max_length` (tối đa 256).

## Tune (chạy tay, không thuộc pipeline chính)
```bash
python tools/tune.py --datasets vsfc --dry_run   # xem trước
python tools/tune.py --datasets vsfc             # hoặc: --datasets vsfc viocd
```

## Pipeline chính
```bash
python tools/run_experiments.py --groups main  --alpha <a> --tau <t>
python tools/run_experiments.py --groups batch --datasets vsfc --alpha <a> --tau <t>
```
- Tune riêng từng bộ: chạy lệnh riêng với `--datasets <bộ>` và alpha, tau của bộ đó.
- Tham số khác được chuyển cho train.py, ví dụ `--max_length 192 --epochs 20`.
  Dùng cùng giá trị khi tune, main và batch.
- Run đã có trong summary.csv bị bỏ qua. Đổi code hoặc dữ liệu thì dùng `--output_dir` mới.
- Notebook báo cáo đọc `results/`. Nhóm cần tải thư mục này về sau mỗi phiên.

## ViOCD
Bài nhị phân: 0 non_complaint, 1 complaint; khoảng 4.39k / 548 / 549 câu.
Số liệu không so trực tiếp giữa hai bộ vì số lớp khác nhau.
Tập dev và test nhỏ nên cần báo cáo mean±std nhiều seed.
