import logging
import time
from dataclasses import dataclass
from pathlib import Path

from dgcore.detection import decode_yolov8, detection_near_face_probabilities, detection_signal_probabilities, detection_size_ok, prepare_detection_input
from dgcore.face_geometry import crop_regions
from dgcore.preprocess import load_model_specs, prepare_batch, signal_probabilities, softmax

logger = logging.getLogger("edge_client.models")

FALLBACK_MODELS = {"eye_state": "EAR", "yawn": "MAR"}
SUPPORTED_TASKS = ("classification", "detection")
SUPPORTED_DETECTION_FORMATS = ("yolov8",)


class ModelLoadError(Exception):
    pass


@dataclass
class StepResult:
    signals: object
    ran: bool
    preprocess_ms: float
    inference_ms: float
    detections: object = None


def parse_model_names(value):
    if value is None:
        return ()
    if isinstance(value, str):
        items = value.replace(";", ",").split(",")
    else:
        items = list(value)
    names = []
    for item in items:
        name = str(item).strip()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def resolve_model_path(spec, precision):
    directory = Path(spec.get("_dir", "."))
    name = spec.get("name", "?")
    if precision == "int8":
        int8_name = spec.get("onnx_int8")
        if int8_name:
            candidate = directory / int8_name
            if candidate.exists():
                return candidate, "int8"
            logger.warning("Mô hình %s: không thấy file INT8 %s, dùng FP32", name, candidate.name)
        else:
            logger.warning("Mô hình %s không có bản INT8, dùng FP32", name)
    fp32_name = spec.get("onnx_fp32")
    if not fp32_name:
        raise ModelLoadError(f"Đặc tả {name} thiếu trường onnx_fp32")
    candidate = directory / fp32_name
    if not candidate.exists():
        raise ModelLoadError(f"Không thấy file ONNX {candidate}")
    return candidate, "fp32"


def create_session(path, intra_op_threads=None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    if intra_op_threads:
        options.intra_op_num_threads = int(intra_op_threads)
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class ModelRunner:
    task = "classification"

    def __init__(self, spec, precision="fp32", intra_op_threads=None):
        self.spec = spec
        self.name = spec["name"]
        self.version = str(spec.get("version", "0.0.0"))
        self.input_crop = spec.get("input_crop", "full_frame")
        self.requires_face = self.input_crop != "full_frame"
        self.every_n = max(1, int(spec.get("run_every_n_frames", 1) or 1))
        self.path, self.precision = resolve_model_path(spec, precision)
        self.session = create_session(self.path, intra_op_threads)
        self.input_name = spec.get("input_name") or self.session.get_inputs()[0].name
        self.output_name = spec.get("output_name") or self.session.get_outputs()[0].name
        self.signals = set(spec.get("class_to_signal", {}).values())
        self.frame_counter = 0
        self.run_count = 0
        self.last_signals = None
        self.last_probabilities = None
        self.last_input_shape = None
        self.last_preprocess_ms = 0.0
        self.last_inference_ms = 0.0

    def infer(self, crops):
        started = time.perf_counter()
        batch = prepare_batch(crops, self.spec)
        prepared = time.perf_counter()
        logits = self.session.run([self.output_name], {self.input_name: batch})[0]
        finished = time.perf_counter()
        probabilities = softmax(logits)
        mean_probabilities = probabilities.mean(axis=0)
        signals = signal_probabilities(mean_probabilities, self.spec)
        self.last_input_shape = tuple(batch.shape)
        self.last_probabilities = mean_probabilities
        self.last_signals = signals
        self.last_preprocess_ms = (prepared - started) * 1000.0
        self.last_inference_ms = (finished - prepared) * 1000.0
        self.run_count += 1
        return signals, mean_probabilities

    def reset(self):
        self.last_signals = None
        self.last_probabilities = None

    def step(self, frame, observation):
        index = self.frame_counter
        self.frame_counter += 1
        if self.requires_face and observation is None:
            self.reset()
            return StepResult(signals=None, ran=False, preprocess_ms=0.0, inference_ms=0.0)
        should_run = self.last_signals is None or index % self.every_n == 0
        if not should_run:
            return StepResult(signals=dict(self.last_signals), ran=False, preprocess_ms=0.0, inference_ms=0.0)
        started = time.perf_counter()
        crops = crop_regions(frame, observation, self.input_crop)
        crop_ms = (time.perf_counter() - started) * 1000.0
        if not crops:
            self.reset()
            return StepResult(signals=None, ran=False, preprocess_ms=crop_ms, inference_ms=0.0)
        signals, _ = self.infer(crops)
        return StepResult(signals=dict(signals), ran=True, preprocess_ms=crop_ms + self.last_preprocess_ms, inference_ms=self.last_inference_ms)


class DetectionRunner:
    task = "detection"

    def __init__(self, spec, precision="fp32", intra_op_threads=None):
        self.spec = spec
        self.name = spec["name"]
        self.version = str(spec.get("version", "0.0.0"))
        self.input_crop = spec.get("input_crop", "full_frame")
        if self.input_crop != "full_frame":
            raise ModelLoadError(f"Mô hình phát hiện {self.name} chỉ hỗ trợ input_crop full_frame (nhận {self.input_crop})")
        output_format = spec.get("output_format", "yolov8")
        if output_format not in SUPPORTED_DETECTION_FORMATS:
            raise ModelLoadError(f"Mô hình phát hiện {self.name}: định dạng đầu ra {output_format} chưa hỗ trợ")
        if not spec.get("classes") or not spec.get("input_size"):
            raise ModelLoadError(f"Đặc tả phát hiện {self.name} thiếu classes hoặc input_size")
        self.requires_face = False
        self.every_n = max(1, int(spec.get("run_every_n_frames", 1) or 1))
        self.path, self.precision = resolve_model_path(spec, precision)
        self.session = create_session(self.path, intra_op_threads)
        self.input_name = spec.get("input_name") or self.session.get_inputs()[0].name
        self.output_name = spec.get("output_name") or self.session.get_outputs()[0].name
        self.class_to_signal = dict(spec.get("class_to_signal", {}))
        self.signals = set(self.class_to_signal.values())
        self.frame_counter = 0
        self.run_count = 0
        self.last_detections = None
        self.last_input_shape = None
        self.last_preprocess_ms = 0.0
        self.last_inference_ms = 0.0

    def detect(self, frame):
        started = time.perf_counter()
        batch, letterbox_info = prepare_detection_input(frame, self.spec)
        prepared = time.perf_counter()
        output = self.session.run([self.output_name], {self.input_name: batch})[0]
        inferred = time.perf_counter()
        detections = decode_yolov8(output, self.spec, letterbox_info, frame.shape)
        finished = time.perf_counter()
        for detection in detections:
            detection["model"] = self.name
            detection["signal"] = self.class_to_signal.get(detection["class_name"])
        self.last_input_shape = tuple(batch.shape)
        self.last_detections = detections
        self.last_preprocess_ms = (prepared - started) * 1000.0 + (finished - inferred) * 1000.0
        self.last_inference_ms = (inferred - prepared) * 1000.0
        self.run_count += 1
        return detections

    def reset(self):
        self.last_detections = None

    def signal_probabilities(self, detections, observation):
        signals = {signal: 0.0 for signal in self.signals}
        for signal, value in detection_signal_probabilities(detections or [], self.spec, observation).items():
            signals[signal] = max(signals.get(signal, 0.0), float(value))
        if self.spec.get("near_face_signals", True):
            signals.update(detection_near_face_probabilities(detections or [], self.spec, observation))
        return signals

    def step(self, frame, observation):
        index = self.frame_counter
        self.frame_counter += 1
        should_run = self.last_detections is None or index % self.every_n == 0
        if should_run:
            self.detect(frame)
        signals = self.signal_probabilities(self.last_detections, observation)
        return StepResult(
            signals=signals,
            ran=should_run,
            preprocess_ms=self.last_preprocess_ms if should_run else 0.0,
            inference_ms=self.last_inference_ms if should_run else 0.0,
            detections=[dict(detection, oversize=not detection_size_ok(detection, self.spec, observation)) for detection in self.last_detections],
        )


def parse_signal_filters(value):
    filters = {}
    if not value:
        return filters
    if isinstance(value, dict):
        return {str(name): tuple(parse_model_names(signals)) for name, signals in value.items()}
    for item in str(value).split(";"):
        if "=" not in item:
            continue
        name, signals = item.split("=", 1)
        name = name.strip()
        if name:
            filters[name] = parse_model_names(signals)
    return filters


class ModelBank:
    def __init__(self, models_dir, precision="fp32", runner_factory=ModelRunner, intra_op_threads=None, disabled_models=None, detection_runner_factory=DetectionRunner, signal_filters=None):
        self.models_dir = Path(models_dir) if models_dir else None
        self.precision = precision
        self.runners = {}
        self.warnings = []
        self.disabled_models = parse_model_names(disabled_models)
        self.signal_filters = parse_signal_filters(signal_filters)
        self.skipped_models = []
        self.last_detections = []
        self._load(runner_factory, detection_runner_factory, intra_op_threads)
        self._warn_missing_signals()

    def _warn_missing_signals(self):
        from dgcore.constants import SIGNALS, SIGNAL_EVENT_TYPES

        if not self.runners:
            return
        missing = [signal for signal in SIGNAL_EVENT_TYPES if signal not in self.available_signals and signal not in ("eye_closed", "yawn")]
        if missing:
            self._warn(
                "Không có mô hình nào cung cấp tín hiệu: %s — các ngưỡng tương ứng không có tác dụng",
                ", ".join(f"{signal} ({SIGNALS.get(signal, signal)})" for signal in missing),
            )

    def _warn(self, message, *args):
        text = message % args if args else message
        self.warnings.append(text)
        logger.warning(text)

    def _load(self, runner_factory, detection_runner_factory, intra_op_threads):
        if self.models_dir is None or not self.models_dir.is_dir():
            self._warn("Không tìm thấy thư mục mô hình %s — chạy chế độ hình học dự phòng (EAR/MAR/tư thế đầu)", self.models_dir)
            return
        specs = load_model_specs(self.models_dir, tasks=SUPPORTED_TASKS)
        if not specs:
            self._warn("Thư mục %s chưa có đặc tả mô hình — chạy chế độ hình học dự phòng", self.models_dir)
        for name in self.disabled_models:
            if name not in specs:
                self._warn("Tùy chọn tắt mô hình: không có mô hình tên %s trong %s", name, self.models_dir)
        for name, spec in specs.items():
            if name in self.disabled_models:
                self.skipped_models.append(name)
                logger.info("Bỏ qua mô hình %s theo cấu hình tắt mô hình", name)
                continue
            factory = detection_runner_factory if spec.get("task") == "detection" else runner_factory
            try:
                runner = factory(spec, self.precision, intra_op_threads) if intra_op_threads else factory(spec, self.precision)
            except Exception as exc:
                self._warn("Không nạp được mô hình %s: %s", name, exc)
                continue
            self.runners[name] = runner
            logger.info(
                "Đã nạp mô hình %s v%s (%s, %s, vùng %s, %s, mỗi %d khung)",
                name,
                runner.version,
                "phát hiện đối tượng" if getattr(runner, "task", "classification") == "detection" else "phân loại",
                runner.precision.upper(),
                runner.input_crop,
                Path(runner.path).name,
                runner.every_n,
            )
        for name, feature in FALLBACK_MODELS.items():
            if name not in self.runners:
                self._warn("Thiếu mô hình %s — dùng đặc trưng hình học %s dự phòng", name, feature)

    @property
    def geometry_only(self):
        return not self.runners

    @property
    def available_signals(self):
        signals = set()
        for name, runner in self.runners.items():
            allowed = self.signal_filters.get(name)
            signals.update(signal for signal in runner.signals if allowed is None or signal in allowed)
        return signals

    @property
    def model_version(self):
        if not self.runners:
            return "geometry"
        versions = sorted({runner.version for runner in self.runners.values()})
        return "/".join(versions)[:40]

    def run(self, frame, observation, crop_source=None):
        probabilities = {}
        detections = []
        latency = {"preprocess_ms": 0.0, "inference_ms": 0.0, "models": {}, "detections": detections}
        for name, runner in self.runners.items():
            use_source = crop_source is not None and getattr(runner, "task", "classification") == "classification" and getattr(runner, "requires_face", False)
            result = runner.step(crop_source[0], crop_source[1]) if use_source else runner.step(frame, observation)
            latency["preprocess_ms"] += result.preprocess_ms
            latency["inference_ms"] += result.inference_ms
            latency["models"][name] = result.preprocess_ms + result.inference_ms
            if getattr(result, "detections", None):
                detections.extend(result.detections)
            if not result.signals:
                continue
            allowed = self.signal_filters.get(name)
            for signal, value in result.signals.items():
                if allowed is not None and signal not in allowed and not any(signal == f"{item}_near_face" for item in allowed):
                    continue
                probabilities[signal] = max(probabilities.get(signal, 0.0), float(value))
        self.last_detections = detections
        return probabilities, latency
