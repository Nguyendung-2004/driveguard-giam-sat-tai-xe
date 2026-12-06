import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

from common import read_json, write_json
from eye_v2_common import V2_DIR
from paths import AI_MODEL_DIR, METRICS_DIR, MODELS_DIR

YAWN_V2_DIR = AI_MODEL_DIR / "data" / "processed" / "yawn_v2"


def sessions_for(spec):
    directory = Path(spec["_dir"])
    output = {"fp32": ort.InferenceSession(str(directory / spec["onnx_fp32"]), providers=["CPUExecutionProvider"])}
    if spec.get("onnx_int8"):
        output["int8"] = ort.InferenceSession(str(directory / spec["onnx_int8"]), providers=["CPUExecutionProvider"])
    return output


def score(spec, sessions, crops_batches, labels):
    from dgcore.preprocess import prepare_batch, signal_probabilities, softmax

    signal = next(iter(spec["class_to_signal"].values()))
    positive_class = next(iter(spec["class_to_signal"]))
    positive_index = spec["classes"].index(positive_class)
    correct = {key: 0 for key in sessions}
    for crops, label in zip(crops_batches, labels):
        batch = prepare_batch(crops, spec)
        for key, session in sessions.items():
            probabilities = softmax(session.run([spec["output_name"]], {spec["input_name"]: batch})[0]).mean(axis=0)
            predicted_positive = signal_probabilities(probabilities, spec)[signal] > 0.5
            correct[key] += int(predicted_positive == (label == positive_index))
    return {key: round(value / max(1, len(labels)), 6) for key, value in correct.items()}


def verify_eye(spec):
    sessions = sessions_for(spec)
    reported = read_json(METRICS_DIR / "eye_state.json")
    result = {}
    mrl = pd.read_csv(V2_DIR / "manifest_mrl.csv")
    mrl = mrl[mrl["split"] == "test"]
    ezra = pd.read_csv(V2_DIR / "manifest_ezra.csv")
    ezra = ezra[ezra["split"] == "test"]
    for source, frame, flag in (("mrl", mrl, cv2.IMREAD_GRAYSCALE), ("ezra", ezra, cv2.IMREAD_COLOR)):
        started = time.time()
        crops = [[cv2.imread(str(AI_MODEL_DIR / path), flag)] for path in frame["path"]]
        accuracy = score(spec, sessions, crops, frame["label_index"].tolist())
        expected = {"fp32": reported["test_by_source_fp32"][source]["accuracy"], "int8": reported["test_by_source_int8"][source]["accuracy"]}
        result[source] = {
            "images": int(len(frame)),
            "pipeline": "ảnh vùng mắt gốc → prepare_batch → onnxruntime → softmax → signal_probabilities['eye_closed'] > 0,5",
            "accuracy": accuracy,
            "reported_accuracy": {key: expected[key] for key in accuracy},
            "difference_points": {key: round((accuracy[key] - expected[key]) * 100, 4) for key in accuracy},
            "seconds": round(time.time() - started, 1),
        }
        print(f"[eye_state/{source}] {result[source]}", flush=True)
    return result


def verify_yawn(spec):
    import mediapipe as mp
    from dgcore.face_geometry import FaceObservation, crop_regions, face_box

    sessions = sessions_for(spec)
    reported = read_json(METRICS_DIR / "yawn.json")
    manifest = pd.read_csv(YAWN_V2_DIR / "manifest_bigamma.csv")
    test = manifest[(manifest["split"] == "test") & (manifest["label_index"] >= 0)].sort_values(["video", "frame", "face_rank_x"])
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=2, refine_landmarks=True, min_detection_confidence=0.5)
    crops, labels, mismatched = [], [], 0
    started = time.time()
    for video, part in test.groupby("video"):
        wanted = part.groupby("frame")
        from scan_yawn_videos import resolve_video

        capture = cv2.VideoCapture(str(resolve_video(video)))
        index = -1
        targets = set(part["frame"].tolist())
        while targets:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            if index not in targets:
                continue
            targets.discard(index)
            height, width = frame.shape[:2]
            detected = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            faces = [FaceObservation(points=np.array([(lm.x * width, lm.y * height, lm.z * width) for lm in face.landmark], dtype=np.float32), image_width=width, image_height=height) for face in detected.multi_face_landmarks or []]
            faces.sort(key=lambda item: face_box(item.points)[0])
            for row in wanted.get_group(index).itertuples(index=False):
                if row.face_rank_x >= len(faces):
                    mismatched += 1
                    continue
                crop = crop_regions(frame, faces[row.face_rank_x], "mouth")[0]
                crops.append([crop])
                labels.append(int(row.label_index))
        capture.release()
    mesh.close()
    accuracy = score(spec, sessions, crops, labels)
    expected = {"fp32": reported["test_by_source_fp32"]["bigamma"]["accuracy"], "int8": reported["test_by_source_int8"]["bigamma"]["accuracy"]}
    result = {
        "bigamma": {
            "frames_in_manifest": int(len(test)),
            "frames_evaluated": len(labels),
            "faces_missing_now": mismatched,
            "pipeline": "giải mã lại khung video → FaceMesh(static, tối đa 2 mặt, sắp theo x) → crop_regions('mouth') ảnh màu → prepare_batch → onnxruntime → softmax → signal_probabilities['yawn'] > 0,5",
            "accuracy": accuracy,
            "reported_accuracy": {key: expected[key] for key in accuracy},
            "difference_points": {key: round((accuracy[key] - expected[key]) * 100, 4) for key in accuracy},
            "note": "Báo cáo huấn luyện đọc vùng miệng PNG xám đã lưu (cv2 BGR→GRAY khi lưu); ở đây prepare_batch tự đổi BGR→GRAY nên kết quả phải trùng.",
            "seconds": round(time.time() - started, 1),
        }
    }
    print(f"[yawn/bigamma] {result['bigamma']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", default=["yawn"])
    args = parser.parse_args()
    from dgcore.preprocess import load_model_specs

    specs = load_model_specs(MODELS_DIR)
    for name in args.names:
        if name != "yawn":
            print(f"{name}: luồng này chỉ kiểm chứng yawn v2 (eye_state do luồng khác phụ trách), bỏ qua")
            continue
        spec = specs[name]
        if int(spec.get("version", "1").split(".")[0]) < 2:
            print(f"{name} chưa phải v2 trở lên, bỏ qua")
            continue
        result = verify_eye(spec) if name == "eye_state" else verify_yawn(spec)
        write_json(METRICS_DIR / f"{name}_verify_sources.json", {"name": name, "version": spec["version"], "loaded_by": "dgcore.preprocess.load_model_specs", "onnx_int8": spec.get("onnx_int8"), "sources": result})


if __name__ == "__main__":
    main()
