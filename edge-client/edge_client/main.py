import logging
import sys
import time
from collections import Counter, deque
from datetime import timedelta

from edge_client import __version__
from edge_client.config import parse_config

logger = logging.getLogger("edge_client")

QUIT_KEYS = {ord("q"), ord("Q"), 27}


def setup_logging(log_file=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def iso_local(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%S")


def vn_number(value, digits=2, suffix=""):
    if value is None:
        return "—"
    return f"{value:.{digits}f}".replace(".", ",") + suffix


class FpsMeter:
    def __init__(self, window=30):
        self._times = deque(maxlen=window)

    def tick(self):
        self._times.append(time.perf_counter())
        if len(self._times) < 2:
            return None
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0:
            return None
        return (len(self._times) - 1) / elapsed


class FramePacer:
    def __init__(self, fps_limit, clock=time.perf_counter, sleep=time.sleep, max_lag_seconds=1.0):
        self.fps_limit = float(fps_limit or 0.0)
        self.clock = clock
        self.sleep = sleep
        self.max_lag_seconds = max_lag_seconds
        self._origin = None
        self._count = 0

    def wait(self):
        if self.fps_limit <= 0:
            return 0.0
        now = self.clock()
        if self._origin is None:
            self._origin = now
            self._count = 0
        delay = self._origin + self._count / self.fps_limit - now
        if delay < -self.max_lag_seconds:
            self._origin = now
            self._count = 0
            delay = 0.0
        if delay > 0:
            self.sleep(delay)
        self._count += 1
        return max(0.0, delay)


class TkWindow:
    background = "#16202A"

    def __init__(self, title):
        import tkinter

        self._tkinter = tkinter
        self.root = tkinter.Tk()
        self.root.title(title)
        self.root.configure(background=self.background)
        self.label = tkinter.Label(self.root, background=self.background, borderwidth=0, highlightthickness=0)
        self.label.pack(fill="both", expand=True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Key>", self._on_key)
        self.closed = False
        self._key = -1
        self._photo = None

    @classmethod
    def create(cls, title):
        try:
            from PIL import ImageTk

            return cls(title)
        except Exception as error:
            logger.warning("Không mở được cửa sổ Tkinter: %s", error)
            return None

    def _on_key(self, event):
        if event.char:
            self._key = ord(event.char)
        elif event.keysym == "Escape":
            self._key = 27

    def _on_close(self):
        self.closed = True

    def show(self, image):
        import cv2
        from PIL import Image, ImageTk

        if self.closed:
            return 27
        picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        area_width, area_height = self.label.winfo_width(), self.label.winfo_height()
        if area_width > 1 and area_height > 1 and (area_width, area_height) != picture.size:
            scale = min(area_width / picture.width, area_height / picture.height)
            picture = picture.resize((max(1, int(picture.width * scale)), max(1, int(picture.height * scale))), Image.BILINEAR)
        try:
            self._photo = ImageTk.PhotoImage(picture)
            self.label.configure(image=self._photo)
            self.root.update()
        except self._tkinter.TclError:
            self.closed = True
            return 27
        key, self._key = self._key, -1
        return 27 if self.closed else key

    def close(self):
        try:
            self.root.destroy()
        except self._tkinter.TclError:
            pass


class DisplayWindow:
    title = "DriveGuard Edge"

    def __init__(self, enabled):
        self.enabled = False
        self.backend = None
        self._tk = None
        if not enabled:
            return
        import cv2

        try:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            self.enabled = True
            self.backend = "opencv"
            return
        except cv2.error:
            pass
        self._tk = TkWindow.create(self.title)
        if self._tk is None:
            logger.warning("Không có cửa sổ hiển thị (OpenCV bản headless, Tkinter lỗi) — tự chuyển sang --no-show")
            return
        self.enabled = True
        self.backend = "tk"
        logger.info("Hiển thị camera trực tiếp bằng cửa sổ Tkinter (nhấn q hoặc đóng cửa sổ để thoát)")

    def show(self, image):
        if not self.enabled:
            return -1
        if self.backend == "tk":
            return self._tk.show(image)
        import cv2

        try:
            cv2.imshow(self.title, image)
            return cv2.waitKey(1) & 0xFF
        except cv2.error:
            logger.warning("Không hiển thị được cửa sổ HUD — tắt hiển thị")
            self.enabled = False
            return -1

    def close(self):
        if not self.enabled:
            return
        if self.backend == "tk":
            self._tk.close()
            return
        import cv2

        try:
            cv2.destroyWindow(self.title)
        except cv2.error:
            pass


def build_heartbeat(telemetry, fps, latency_ms, model_version, captured_at):
    return {
        "trip_id": None,
        "state": telemetry["state"],
        "active_alerts": telemetry["active_alerts"],
        "face_detected": telemetry["face_detected"],
        "ear": telemetry["ear"],
        "mar": telemetry["mar"],
        "perclos": telemetry["perclos"],
        "yaw": telemetry["yaw"],
        "pitch": telemetry["pitch"],
        "fps": round(fps, 1) if fps is not None else None,
        "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
        "model_version": model_version,
        "captured_at": iso_local(captured_at),
    }


def build_event_payload(event, packet, trip_id=None):
    started_wall = packet.captured_at - timedelta(seconds=max(0.0, packet.timestamp - event.started_at))
    payload = event.to_payload()
    payload["trip_id"] = trip_id
    payload["started_at"] = iso_local(started_wall)
    return payload


def format_status_line(packet, analysis, analyzer, fps, latency, frame_result=None):
    from dgcore.constants import TELEMETRY_STATES

    telemetry = analysis.telemetry
    alerts = ", ".join(f"{alert['event_type']}:M{alert['level']}" for alert in telemetry["active_alerts"]) or "không"
    probabilities = " ".join(f"{signal}={vn_number(value, 2)}" for signal, value in sorted(analysis.smoothed.items()))
    parts = [
        f"t={vn_number(packet.timestamp, 1)}s",
        f"khung={packet.index}",
        f"mặt={'có' if telemetry['face_detected'] else 'không'}",
        f"EAR={vn_number(telemetry['ear'], 3)}",
        f"MAR={vn_number(telemetry['mar'], 3)}",
        f"yaw={vn_number(telemetry['yaw'], 1, '°')}",
        f"pitch={vn_number(telemetry['pitch'], 1, '°')}",
        f"PERCLOS={vn_number(telemetry['perclos'] * 100 if telemetry['perclos'] is not None else None, 1, '%')}",
        f"ngáp={analyzer.yawn_count}",
        f"trạng thái={TELEMETRY_STATES.get(telemetry['state'], telemetry['state'])}",
        f"cảnh báo=[{alerts}]",
        f"fps={vn_number(fps, 1)}",
        f"trễ={vn_number(latency['total_ms'], 1)}ms (mặt {vn_number(latency['landmark_ms'], 1)} · mô hình {vn_number(latency['models_ms'], 1)})",
    ]
    if probabilities:
        parts.append(f"xác suất[{probabilities}]")
    eye_ignored = getattr(analysis, "eye_ignored", None)
    if eye_ignored:
        from edge_client.analyzer import EYE_IGNORE_LABELS

        parts.append(f"bỏ qua mắt nhắm={EYE_IGNORE_LABELS.get(eye_ignored, eye_ignored)}")
    rejection = getattr(frame_result, "rejection_reason", None) if frame_result is not None else None
    if rejection:
        from dgcore.face_geometry import FACE_REJECTION_REASONS

        parts.append(f"loại mặt={FACE_REJECTION_REASONS.get(rejection, rejection)}")
    detections = getattr(frame_result, "detections", None) if frame_result is not None else None
    if detections:
        parts.append("vật thể[" + " ".join(f"{item['class_name']}={vn_number(item['confidence'], 2)}" for item in detections[:5]) + "]")
    return " ".join(parts)


def run(config):
    import cv2

    from dgcore.constants import EVENT_LEVELS, EVENT_TYPES

    from edge_client.alerts import AlertPlayer
    from edge_client.analyzer import TemporalAnalyzer
    from edge_client.camera import SourceError, create_source
    from edge_client.hud import HudRenderer
    from edge_client.models import ModelBank
    from edge_client.pipeline import Pipeline

    logger.info("DriveGuard Edge %s khởi động", __version__)
    try:
        source = create_source(config.source, loop=config.loop, image_fps=config.image_fps)
    except SourceError as exc:
        logger.error("%s", exc)
        return 2
    logger.info("Nguồn khung hình: %s", source.describe())

    model_bank = ModelBank(
        config.models_dir,
        config.precision,
        intra_op_threads=getattr(config, "threads", 0) or None,
        disabled_models=config.disable_models,
        signal_filters=getattr(config, "model_signals", "") or None,
    )
    logger.info(
        "Chế độ suy luận: %s (phiên bản %s)%s%s",
        "hình học dự phòng" if model_bank.geometry_only else f"{len(model_bank.runners)} mô hình ONNX {config.precision.upper()}",
        model_bank.model_version,
        f", đã tắt: {', '.join(model_bank.skipped_models)}" if model_bank.skipped_models else "",
        f", lọc tín hiệu: {model_bank.signal_filters}" if model_bank.signal_filters else "",
    )
    analyzer = TemporalAnalyzer(require_driver_for_objects=bool(getattr(config, "require_driver", False)))
    full_res_crops = bool(getattr(config, "full_res_crops", True))
    pipeline = Pipeline(model_bank, max_side=config.max_width, settings=analyzer.settings, full_resolution_crops=full_res_crops)
    logger.info(
        "Kích thước xử lý: %s; vùng cắt cho mô hình phân loại lấy từ %s",
        f"cạnh dài tối đa {config.max_width} px" if config.max_width else "giữ nguyên khung gốc",
        "khung gốc" if full_res_crops else "khung đã thu nhỏ",
    )

    worker = None
    if config.no_backend:
        logger.info("Chạy độc lập (--no-backend): không gửi dữ liệu lên trung tâm")
    else:
        from edge_client.backend_client import BackendClient, BackendWorker

        client = BackendClient(config.api, config.device_key, config.outbox_dir)
        worker = BackendWorker(client, driver_id=config.driver_id)
        logger.info("Kết nối backend %s", config.api)
        worker.start()
        settings = worker.pop_settings()
        if settings:
            analyzer.update_settings(settings)

    alert_player = AlertPlayer(muted=config.mute)
    hud = HudRenderer()
    display = DisplayWindow(config.show)
    writer = None
    meter = FpsMeter()
    pacer = FramePacer(config.fps_limit)
    frames = 0
    faces = 0
    alert_count = 0
    event_counter = Counter()
    latency_total = 0.0
    last_log_timestamp = None
    last_packet = None
    started = time.perf_counter()

    def handle_event(event, packet):
        payload = build_event_payload(event, packet, worker.trip_id if worker else None)
        event_counter[(event.event_type, event.level)] += 1
        logger.warning(
            "SỰ KIỆN %s · M%d %s — tin cậy %s, thời lượng %s giây, bắt đầu %s, chỉ số %s",
            EVENT_TYPES.get(event.event_type, event.event_type),
            event.level,
            EVENT_LEVELS.get(event.level, ""),
            vn_number(payload["confidence"], 2),
            vn_number(payload["duration_seconds"], 1),
            payload["started_at"],
            payload["metrics"],
        )
        if worker:
            worker.submit_event(payload, event.snapshot)

    try:
        while True:
            if config.max_frames and frames >= config.max_frames:
                logger.info("Đạt giới hạn %d khung", config.max_frames)
                break
            if config.max_seconds and time.perf_counter() - started >= config.max_seconds:
                logger.info("Đạt giới hạn %s giây chạy", vn_number(config.max_seconds, 1))
                break
            pacer.wait()
            packet = source.read()
            if packet is None:
                logger.info("Hết nguồn khung hình")
                break
            if worker:
                settings = worker.pop_settings()
                if settings:
                    changed = analyzer.update_settings(settings)
                    if changed:
                        logger.info("Cập nhật %d ngưỡng từ trung tâm: %s", len(changed), changed)

            result = pipeline.process(packet)
            analysis = analyzer.update(packet.timestamp, result.face_detected, result.features, result.probabilities, snapshot=packet.frame)
            fps = meter.tick()
            frames += 1
            faces += 1 if result.face_detected else 0
            latency_total += result.latency["total_ms"]
            last_packet = packet

            for alert in analysis.alerts:
                alert_count += 1
                alert_player.notify(alert["level"])
                logger.warning(
                    "CẢNH BÁO TẠI CHỖ M%d · %s — %s (t=%s giây)",
                    alert["level"],
                    EVENT_LEVELS.get(alert["level"], ""),
                    EVENT_TYPES.get(alert["event_type"], alert["event_type"]),
                    vn_number(packet.timestamp, 1),
                )
            for event in analysis.events:
                handle_event(event, packet)

            if worker:
                worker.update_telemetry(build_heartbeat(analysis.telemetry, fps, result.latency["total_ms"], model_bank.model_version, packet.captured_at))

            need_hud = display.enabled or config.save_video is not None or (worker is not None and worker.wants_frame())
            if need_hud:
                hud_frame = hud.render(
                    packet.frame,
                    analysis.telemetry,
                    frame_result=result,
                    fps=fps,
                    latency_ms=result.latency["total_ms"],
                    calibrating=analyzer.is_calibrating,
                    yawn_count=analyzer.yawn_count,
                    smoothed=analysis.smoothed,
                    neutral=(analyzer.neutral_yaw, analyzer.neutral_pitch) if analyzer.calibrated else None,
                    eye_ignored=analysis.eye_ignored,
                )
                if worker:
                    worker.offer_frame(hud_frame)
                if config.save_video is not None:
                    if writer is None:
                        config.save_video.parent.mkdir(parents=True, exist_ok=True)
                        height, width = hud_frame.shape[:2]
                        writer = cv2.VideoWriter(str(config.save_video), cv2.VideoWriter_fourcc(*"mp4v"), source.fps or 15.0, (width, height))
                    writer.write(hud_frame)
                key = display.show(hud_frame)
                if key in QUIT_KEYS:
                    logger.info("Người dùng nhấn phím thoát")
                    break

            if last_log_timestamp is None or packet.timestamp - last_log_timestamp >= config.log_interval:
                last_log_timestamp = packet.timestamp
                logger.info("%s", format_status_line(packet, analysis, analyzer, fps, result.latency, result))
    except KeyboardInterrupt:
        logger.info("Nhận Ctrl+C — đang kết thúc hành trình")
    finally:
        try:
            if last_packet is not None:
                for event in analyzer.flush(last_packet.timestamp):
                    handle_event(event, last_packet)
        finally:
            if worker:
                worker.stop(end_trip=True)
            alert_player.stop()
            source.close()
            pipeline.close()
            if writer is not None:
                writer.release()
            display.close()

    elapsed = time.perf_counter() - started
    logger.info(
        "Tổng kết: %d khung trong %s giây (%s khung/giây), phát hiện mặt %s%%, trễ trung bình %s ms, %d cảnh báo tại chỗ, %d sự kiện",
        frames,
        vn_number(elapsed, 1),
        vn_number(frames / elapsed if elapsed > 0 else None, 1),
        vn_number(100.0 * faces / frames if frames else None, 1),
        vn_number(latency_total / frames if frames else None, 1),
        alert_count,
        sum(event_counter.values()),
    )
    for (event_type, level), count in sorted(event_counter.items()):
        logger.info("  - %s M%d: %d", EVENT_TYPES.get(event_type, event_type), level, count)
    from edge_client.analyzer import CALIBRATION_SOURCE_LABELS

    logger.info(
        "Lọc khuôn mặt: loại %d khung mặt không hợp lệ (trong đó %d khung mặt quay ngang chỉ dùng tư thế), khởi tạo lại bám mặt %d lần; tư thế trung tính yaw %s°, pitch %s° (%s)",
        pipeline.rejected_count,
        pipeline.turned_face_frames,
        pipeline.tracking_resets,
        vn_number(analyzer.neutral_yaw, 1),
        vn_number(analyzer.neutral_pitch, 1),
        CALIBRATION_SOURCE_LABELS.get(analyzer.calibration_source, "chưa hiệu chỉnh"),
    )
    if worker:
        logger.info("Đồng bộ backend: %s", worker.stats)
    return 0


def main(argv=None):
    config = parse_config(argv)
    setup_logging(config.log_file)
    return run(config)


if __name__ == "__main__":
    sys.exit(main())
