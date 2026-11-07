import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from edge_client import EDGE_ROOT, PROJECT_ROOT

DEFAULT_API = "http://localhost:8000"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "ai-model" / "models"
DEFAULT_OUTBOX_DIR = EDGE_ROOT / "data" / "outbox"
DEFAULT_MAX_WIDTH = 640
DEFAULT_DISABLED_MODELS = "behavior,smoking"
DEFAULT_MODEL_SIGNALS = ""
DEFAULT_FULL_RES_CROPS = True
NO_DISABLED_MODELS_KEYWORDS = ("none", "khong")


@dataclass
class EdgeConfig:
    source: str
    fps_limit: float
    api: str
    device_key: str
    driver_id: object
    models_dir: Path
    precision: str
    show: bool
    mute: bool
    no_backend: bool
    max_frames: int
    max_seconds: float
    loop: bool
    log_file: object
    image_fps: float
    save_video: object
    log_interval: float
    outbox_dir: Path
    max_width: int = 640
    disable_models: tuple = ()
    threads: int = 0
    model_signals: str = ""
    full_res_crops: bool = True
    require_driver: bool = False


def _load_env_file():
    env_path = EDGE_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(env_path, override=False)


def _env(name, default=None):
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name):
    value = _env(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _env_float(name, default):
    value = _env(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_bool(name, default):
    value = _env(name)
    if value is None:
        return default
    return value.lower() in ("1", "true", "yes", "on")


def build_parser():
    _load_env_file()
    parser = argparse.ArgumentParser(
        prog="edge_client",
        description="DriveGuard — mô-đun xử lý tại biên: phát hiện hành vi mất an toàn của tài xế từ camera cabin.",
    )
    parser.add_argument("--source", default=_env("DG_SOURCE", "0"), help="Chỉ số webcam (vd 0), đường dẫn file video hoặc thư mục ảnh")
    parser.add_argument("--fps-limit", type=float, default=_env_float("DG_FPS_LIMIT", 0.0), help="Giới hạn số khung xử lý mỗi giây (0 = không giới hạn)")
    parser.add_argument("--api", default=_env("DG_API", DEFAULT_API), help="Địa chỉ backend DriveGuard")
    parser.add_argument("--device-key", default=_env("DG_DEVICE_KEY", "dgk_demo_001"), help="Khóa thiết bị gửi qua header X-Device-Key")
    parser.add_argument("--driver-id", type=int, default=_env_int("DG_DRIVER_ID"), help="Mã tài xế khi bắt đầu hành trình (mặc định tài xế đang phân công)")
    parser.add_argument("--models-dir", default=_env("DG_MODELS_DIR", str(DEFAULT_MODELS_DIR)), help="Thư mục chứa đặc tả và file ONNX")
    parser.add_argument("--precision", choices=("fp32", "int8"), default=_env("DG_PRECISION", "fp32"), help="Độ chính xác mô hình ONNX")
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=_env_bool("DG_SHOW", True), help="Hiển thị cửa sổ HUD")
    parser.add_argument("--mute", action="store_true", default=_env_bool("DG_MUTE", False), help="Tắt cảnh báo âm thanh")
    parser.add_argument("--no-backend", action="store_true", default=_env_bool("DG_NO_BACKEND", False), help="Chạy độc lập, không kết nối backend")
    parser.add_argument("--max-frames", type=int, default=0, help="Dừng sau số khung này (0 = không giới hạn)")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="Dừng sau số giây chạy thực này (0 = không giới hạn)")
    parser.add_argument("--loop", action="store_true", help="Lặp lại video / thư mục ảnh khi hết")
    parser.add_argument("--log-file", default=_env("DG_LOG_FILE"), help="Ghi log ra file")
    parser.add_argument("--image-fps", type=float, default=15.0, help="Tốc độ khung mô phỏng cho thư mục ảnh")
    parser.add_argument("--save-video", default=None, help="Lưu video HUD ra file mp4")
    parser.add_argument("--log-interval", type=float, default=1.0, help="Chu kỳ ghi log đặc trưng (giây theo dòng thời gian khung hình)")
    parser.add_argument("--outbox-dir", default=str(DEFAULT_OUTBOX_DIR), help="Thư mục hàng đợi sự kiện chưa gửi")
    parser.add_argument("--max-width", type=int, default=_env_int("DG_MAX_WIDTH") if _env_int("DG_MAX_WIDTH") is not None else DEFAULT_MAX_WIDTH, help="Thu nhỏ khung hình về cạnh dài tối đa này trước Face Mesh và mô hình (0 = giữ nguyên)")
    parser.add_argument(
        "--disable-models",
        default=_env("DG_DISABLE_MODELS", DEFAULT_DISABLED_MODELS),
        help=f"Danh sách tên mô hình bỏ qua, phân tách bằng dấu phẩy (mặc định \"{DEFAULT_DISABLED_MODELS}\"; truyền \"none\" để bật mọi mô hình)",
    )
    parser.add_argument("--threads", type=int, default=_env_int("DG_THREADS") or 0, help="Số luồng intra-op của onnxruntime cho mỗi mô hình (0 = mặc định của onnxruntime, dùng mọi lõi)")
    parser.add_argument(
        "--model-signals",
        default=_env("DG_MODEL_SIGNALS", DEFAULT_MODEL_SIGNALS),
        help="Chỉ lấy một số tín hiệu của từng mô hình, dạng \"ten_mo_hinh=tin_hieu1,tin_hieu2;ten_khac=...\" (vd \"behavior=hands_off_wheel\" khi bật behavior cho camera góc bên); để trống = lấy mọi tín hiệu",
    )
    parser.add_argument(
        "--full-res-crops",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("DG_FULL_RES_CROPS", DEFAULT_FULL_RES_CROPS),
        help="Cắt vùng mắt/miệng/mặt cho mô hình phân loại từ khung gốc (landmark nhân theo tỷ lệ) thay vì từ khung đã thu nhỏ",
    )
    parser.add_argument(
        "--require-driver",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("DG_REQUIRE_DRIVER", False),
        help="Bỏ cảnh báo điện thoại/hút thuốc/ăn uống khi không thấy mặt tài xế quá 2 giây (chống báo nhầm khi ghế trống lúc demo; tắt mặc định vì Face Mesh bỏ sót mặt nghiêng)",
    )
    return parser


def _resolve_path(value):
    if value is None:
        return None
    return Path(value).expanduser().resolve()


def parse_config(argv=None):
    args = build_parser().parse_args(argv)
    return EdgeConfig(
        source=str(args.source),
        fps_limit=max(0.0, float(args.fps_limit)),
        api=args.api.rstrip("/"),
        device_key=args.device_key,
        driver_id=args.driver_id,
        models_dir=_resolve_path(args.models_dir),
        precision=args.precision,
        show=bool(args.show),
        mute=bool(args.mute),
        no_backend=bool(args.no_backend),
        max_frames=max(0, int(args.max_frames)),
        max_seconds=max(0.0, float(args.max_seconds)),
        loop=bool(args.loop),
        log_file=_resolve_path(args.log_file),
        image_fps=float(args.image_fps) if args.image_fps > 0 else 15.0,
        save_video=_resolve_path(args.save_video),
        log_interval=max(0.1, float(args.log_interval)),
        outbox_dir=_resolve_path(args.outbox_dir),
        max_width=max(0, int(args.max_width)),
        disable_models=_parse_names(args.disable_models),
        threads=max(0, int(args.threads)),
        model_signals=str(args.model_signals or ""),
        full_res_crops=bool(args.full_res_crops),
        require_driver=bool(args.require_driver),
    )


def _parse_names(value):
    names = []
    for item in str(value or "").replace(";", ",").split(","):
        name = item.strip()
        if name.lower() in NO_DISABLED_MODELS_KEYWORDS:
            continue
        if name and name not in names:
            names.append(name)
    return tuple(names)
