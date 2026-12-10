"""Chạy thông pipeline trên dữ liệu GIẢ + model tí hon, không cần mạng.

    python tools/smoke_test.py            (thêm --segment nếu đã cài underthesea)
Số F1 in ra KHÔNG có ý nghĩa.
"""
import random  # sinh câu giả ngẫu nhiên có cố định seed để tái lập dữ liệu kiểm thử
import shutil  # xóa sạch thư mục tạm smoke_tmp trước mỗi lần chạy lại kiểm thử
import subprocess  # gọi từng script con (losses, preprocess, run_experiments, tune) y như chạy thật
import sys  # lấy sys.executable cho subprocess và đọc cờ --segment từ sys.argv
from pathlib import Path  # thao tác đường dẫn thư mục tạm và kiểm tra file artifact đầu ra

import pandas as pd  # tạo dữ liệu giả dạng Parquet và đọc kiểm tra summary.csv, tuning.csv
from transformers import BertTokenizerFast, RobertaConfig, RobertaModel  # tạo tokenizer + backbone RoBERTa tí hon hoàn toàn offline

ROOT = Path(__file__).resolve().parents[1]  # thư mục gốc repo (từ tools/smoke_test.py lùi lên 2 cấp) làm cwd cho mọi lệnh con
WORK = ROOT / "smoke_tmp"  # thư mục cô lập toàn bộ dữ liệu giả, model nhỏ và kết quả kiểm thử (tránh lẫn vào data/ và results/ thật)
WORDS = "tệ bình tốt quá lắm em máy pin cô học".split()  # tập từ vựng tiếng Việt tí hon (10 từ) dùng sinh câu giả và tạo vocab.txt


def run(*args):  # hàm bọc chạy 1 script Python trong repo với cùng interpreter và dừng ngay nếu có lỗi
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)  # ép mọi Path thành str, check=True đảm bảo smoke test fail ngay khi có ngoại lệ


def make_raw_data():  # sinh dữ liệu thô giả cho vsfc và viocd khớp đúng cấu trúc thư mục và tên cột của HuggingFace Parquet
    """Giả đúng định dạng thật: parquet trong thư mục default/<split>/."""
    rng = random.Random(0)  # bộ sinh số ngẫu nhiên riêng cố định seed=0
    for split, n in (("train", 60), ("validation", 18), ("test", 18)):  # kích thước vừa đủ để chạy batch_size 16/32/64 và đủ mọi lớp ở cả 3 split
        texts = [f"{WORDS[i % 3]} " + " ".join(rng.choices(WORDS, k=5)) for i in range(n)]  # mỗi câu dài 6 từ, từ đầu bám theo i%3 để có tín hiệu giả nhẹ
        tables = {  # đóng gói đúng tên cột và kiểu nhãn mà load_vsfc() và load_viocd() trong src/preprocess.py yêu cầu
            "vsfc": pd.DataFrame({"sentence": texts, "sentiment": [i % 3 for i in range(n)]}),  # 3 lớp 0/1/2 cân bằng đều
            "viocd": pd.DataFrame({"review": texts, "label": [float(i % 2) for i in range(n)]}),  # 2 lớp dạng float 0.0/1.0 giống file gốc ViOCD
        }
        for name, table in tables.items():  # ghi từng dataset vào đúng bố cục default/<split>/0000.parquet
            folder = WORK / "raw" / name / "default" / split  # thư mục cha đặt tên theo split để _read_split_files() tự nhận diện
            folder.mkdir(parents=True)  # tạo nhánh thư mục raw/<dataset>/default/<split>
            table.to_parquet(folder / "0000.parquet")  # xuất file Parquet giả giống bản HuggingFace refs/convert/parquet


def make_tiny_model() -> Path:  # tạo cục bộ một cặp tokenizer + mô hình RoBERTa siêu nhỏ (~vài nghìn tham số) để chạy DL nhanh trên CPU/GPU không cần tải mạng
    model_dir = WORK / "tiny-model"  # thư mục chứa trọng số và cấu hình model giả (truyền vào --backbone)
    model_dir.mkdir(parents=True, exist_ok=True)  # tạo thư mục lưu model
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]  # 5 token đặc biệt chuẩn (id 0..4) + 10 từ giả -> tổng vocab_size = 15
    vocab_file = model_dir / "vocab.txt"  # file từ điển văn bản cho WordPiece tokenizer
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")  # ghi mỗi token một dòng theo chuẩn UTF-8
    BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=False,  # dùng BertTokenizerFast vì tạo dễ từ vocab.txt và AutoTokenizer nạp lại được ngay
                      strip_accents=False).save_pretrained(model_dir)  # giữ nguyên dấu thanh tiếng Việt và lưu file tokenizer vào tiny-model/
    RobertaModel(RobertaConfig(  # khởi tạo ngẫu nhiên backbone RoBERTa tí hon tương thích với SCLClassifier (src/model.py)
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,  # kích thước ẩn d=32, 1 tầng Transformer, 2 head để forward/backward siêu nhanh
        intermediate_size=64, max_position_embeddings=66, pad_token_id=0),  # đủ chứa max_length=32 và khớp pad_token_id=0 của "[PAD]"
        add_pooling_layer=False).save_pretrained(model_dir)  # tắt pooler giống src/model.py rồi lưu config.json + trọng số ra đĩa
    return model_dir  # trả đường dẫn thư mục tiny-model để truyền vào cờ --backbone


def main():  # chạy kiểm thử tích hợp end-to-end toàn bộ pipeline từ losses -> preprocess -> run_experiments -> tune và xác minh artifact
    shutil.rmtree(WORK, ignore_errors=True)  # dọn sạch kết quả smoke test cũ để đảm bảo kiểm thử chạy trên trạng thái hoàn toàn mới
    make_raw_data()  # bước 1: tạo dữ liệu thô giả trong smoke_tmp/raw/
    model_dir = make_tiny_model()  # bước 2: tạo model RoBERTa tí hon trong smoke_tmp/tiny-model/
    out, res, tune = WORK / "processed", WORK / "results", WORK / "tune"  # 3 thư mục đích tách biệt cho preprocess, experiments và tuning
    segment = ["--segment"] if "--segment" in sys.argv else []  # chỉ bật tách từ (cột text_seg) khi người dùng truyền thêm cờ --segment
    run("src/losses.py")  # bước 3: chạy trước 8 bài kiểm thử đơn vị của supcon_loss (gồm cả BPB-SCL)
    for dataset in ("vsfc", "viocd"):  # bước 4: chạy tiền xử lý chuẩn hóa raw -> CSV + meta.json cho cả 2 bộ dữ liệu giả
        run("src/preprocess.py", "--dataset", dataset, "--raw_dir", WORK / "raw",  # đọc từ smoke_tmp/raw/
            "--out_dir", out, *segment)  # xuất ra smoke_tmp/processed/<dataset>/

    small = ["--backbone", model_dir, "--data_dir", out, "--epochs", "2",  # bộ cờ rút gọn dùng chung cho cả run_experiments.py và tune.py
             "--max_length", "32"]  # chỉ train 2 epoch với chuỗi tối đa T=32 để toàn bộ smoke test xong trong vài chục giây
    run("tools/run_experiments.py", "--groups", "main", "batch", "ablation", "--seeds", "42",  # bước 5: chạy trọn 3 nhóm thực nghiệm với 1 seed
        "--output_dir", res, "--alpha", "0.3", *small)  # truyền thêm --alpha 0.3 để kiểm chứng luôn cơ chế gắn tag và truyền cờ SCL
    run("tools/tune.py", "--datasets", "vsfc", "--alphas", "0.3", "--taus", "0.1", "0.5",  # bước 6: chạy dò lưới 1x2 = 2 tổ hợp siêu tham số chỉ trên dev
        "--output_dir", tune, *small)  # lưu kết quả dò lưới riêng vào smoke_tmp/tune/

    summary = pd.read_csv(res / "summary.csv")  # đọc bảng tổng hợp kết quả từ nhóm thực nghiệm để xác minh số lượng run
    print(summary[["dataset", "method", "batch_size", "dev_macro_f1", "test_macro_f1"]].to_string())  # in bảng tóm tắt các run ra terminal
    # Mỗi dataset: 1 ML + 5 main + 6 batch + 4 ablation mới (ce_scl & ce_scl_full được skip) = 16 -> 32
    assert len(summary) == 32, f"Thiếu run (có {len(summary)})"  # xác nhận đúng 32 run duy nhất (đồng thời kiểm chứng cơ chế run_is_done bỏ qua 2 exp trùng giữa main và ablation)
    assert len(pd.read_csv(tune / "tuning.csv")) == 2  # xác nhận tune.py tổng hợp đủ 2 dòng ứng với (alpha=0.3, tau=0.1) và (alpha=0.3, tau=0.5)
    assert not list(tune.rglob("preds_test.csv")), "Tune không được đụng test"  # ràng buộc chống data leakage: dò siêu tham số tuyệt đối không đánh giá trên tập test
    # Kiểm tra artifact của run chính thức ce_scl_full
    run_dir = next(  # tìm thư mục đầu ra của run ce_scl_full (tập vsfc, seed 42, có đánh giá test)
        p for p in (res / "runs").iterdir()  # duyệt tất cả thư mục con trong smoke_tmp/results/runs/
        if p.name.startswith("vsfc__")  # đúng bộ dữ liệu vsfc
        and ("__ce_scl_full[" in p.name or "__ce_scl_full__" in p.name)  # đúng preset ce_scl_full (có hoặc không có [tag])
        and p.name.endswith("__seed42")  # đúng seed 42
        and "eval_test=False" not in p.name  # loại trừ các run chỉ đánh giá dev
    )
    for name in ("config.json", "metrics.json", "preds_dev.csv", "preds_test.csv",  # kiểm tra đủ 6 file hiện vật bắt buộc của một run DL hoàn chỉnh
                 "embeddings_dev.npz", "embeddings_test.npz"):  # gồm cả file nén embedding float16 của dev và test
        assert (run_dir / name).is_file(), f"Thiếu {name}"  # báo lỗi ngay nếu thiếu bất kỳ file nào
    assert not list(WORK.rglob("*.png")), "Không được sinh hình"  # đảm bảo pipeline huấn luyện thuần tính toán/lưu dữ liệu, không tự vẽ đồ thị
    print("SMOKE TEST: ĐẠT")  # xác nhận toàn bộ pipeline tích hợp đã thông suốt


if __name__ == "__main__":  # chỉ chạy kiểm thử khi gọi trực tiếp file tools/smoke_test.py
    main()  # khởi chạy smoke test