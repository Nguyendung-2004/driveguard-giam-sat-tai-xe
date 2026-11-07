from common import METRICS_DIR, read_json, write_json


def main():
    analysis = read_json(METRICS_DIR / "behavior_qode_analysis.json")
    totals = {"statefarm": 0, "khac": 0}
    for split in analysis.values():
        for info in split.values():
            for source, count in info["nguon"].items():
                totals["statefarm" if source == "statefarm" else "khac"] += count
    smoking_samples = sum(split["sigara_icme"]["nguon"].get("statefarm", 0) + sum(v for k, v in split["sigara_icme"]["nguon"].items() if k != "statefarm") for split in analysis.values())
    decision = {
        "gop_qode_vao_behavior": False,
        "ly_do": [
            f"{totals['statefarm']} / {totals['statefarm'] + totals['khac']} ảnh Qode có tên dạng pXXX_img_N.jpg, trùng tên file và nhãn gốc với State Farm (xem behavior_qode_analysis.json): gộp vào sẽ rò rỉ ảnh của tài xế val/test sang train.",
            "Các ảnh Qode còn lại là bản tăng cường 'aug_' của chính các ảnh đó và ảnh webcam 'adv_' chỉ thuộc lớp esneme (ngáp), tức là nguồn camera trùng khớp hoàn toàn với nhãn: không thể kiểm chứng mô hình không học lối tắt theo nguồn.",
            f"Lớp sigara_icme (hút thuốc) có {smoking_samples} ảnh trong cả train và validation nên Qode không cung cấp được dữ liệu hút thuốc; Qode không có lớp lái xe bình thường.",
        ],
        "cach_dung_qode": "Chỉ dùng ảnh webcam 'adv_' (esneme) làm nguồn âm ngoài miền để đo tỷ lệ cảnh báo giả của mô hình smoking, không dùng để huấn luyện.",
        "phan_tich": analysis,
    }
    metrics_path = METRICS_DIR / "behavior.json"
    metrics = read_json(metrics_path)
    metrics["qode_merge_decision"] = decision
    write_json(metrics_path, metrics)
    print(decision["ly_do"])


if __name__ == "__main__":
    main()
