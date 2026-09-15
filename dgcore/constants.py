EVENT_TYPES = {
    "drowsiness": "Buồn ngủ",
    "yawning": "Ngáp nhiều lần",
    "head_turned": "Quay mặt khỏi hướng đường",
    "phone_usage": "Sử dụng điện thoại",
    "smoking": "Hút thuốc",
    "hands_off_wheel": "Rời tay khỏi vô lăng",
    "drinking": "Ăn uống khi lái xe",
    "no_face": "Không nhận diện được tài xế",
}

EVENT_LEVELS = {
    1: "Nhắc nhở",
    2: "Cảnh báo",
    3: "Nguy hiểm",
}

EVENT_STATUSES = {
    "new": "Mới",
    "acknowledged": "Đã xác nhận",
    "resolved": "Đã xử lý",
    "false_alarm": "Cảnh báo giả",
}

SIGNALS = {
    "eye_closed": "Mắt nhắm",
    "yawn": "Ngáp",
    "phone_usage": "Dùng điện thoại",
    "smoking": "Hút thuốc",
    "hands_off_wheel": "Rời tay khỏi vô lăng",
    "drinking": "Ăn uống",
    "looking_away": "Nhìn ra ngoài hướng đường",
}

SIGNAL_EVENT_TYPES = {
    "eye_closed": "drowsiness",
    "yawn": "yawning",
    "phone_usage": "phone_usage",
    "smoking": "smoking",
    "hands_off_wheel": "hands_off_wheel",
    "drinking": "drinking",
    "looking_away": "head_turned",
}

AUXILIARY_SIGNALS = {
    "phone_usage_near_face": "Điện thoại gần mặt",
    "smoking_near_face": "Thuốc lá gần mặt",
    "drinking_near_face": "Đồ uống gần mặt",
}

ROLES = {
    "admin": "Quản trị viên",
    "manager": "Quản lý đội xe",
    "driver": "Tài xế",
}

TELEMETRY_STATES = {
    "calibrating": "Đang hiệu chỉnh",
    "normal": "Bình thường",
    "level1": "Nhắc nhở",
    "level2": "Cảnh báo",
    "level3": "Nguy hiểm",
    "no_face": "Không thấy tài xế",
}

DEFAULT_SETTINGS = {
    "calibration_seconds": (3.0, "Thời gian hiệu chỉnh tư thế đầu trung tính khi bắt đầu (giây)"),
    "smoothing_window_seconds": (0.5, "Cửa sổ làm mượt xác suất mô hình (giây)"),
    "episode_gap_tolerance_seconds": (1.5, "Khoảng ngắt tối đa vẫn coi là cùng một đợt hành vi (giây)"),
    "event_cooldown_seconds": (10.0, "Thời gian chờ tối thiểu giữa hai sự kiện cùng loại (giây)"),
    "ear_closed_threshold": (0.21, "Ngưỡng EAR dưới mức này coi là mắt nhắm (dự phòng khi không có mô hình)"),
    "eye_closed_prob_threshold": (0.6, "Ngưỡng xác suất mắt nhắm của mô hình"),
    "eye_closed_seconds_level2": (2.0, "Nhắm mắt liên tục bao lâu thì cảnh báo mức 2 (giây)"),
    "eye_closed_seconds_level3": (3.0, "Nhắm mắt liên tục bao lâu thì cảnh báo mức 3 (giây)"),
    "perclos_window_seconds": (60.0, "Cửa sổ tính PERCLOS (giây)"),
    "perclos_level1": (0.15, "Tỷ lệ PERCLOS cảnh báo mức 1"),
    "perclos_level2": (0.30, "Tỷ lệ PERCLOS cảnh báo mức 2"),
    "mar_yawn_threshold": (0.5, "Ngưỡng MAR coi là đang há miệng ngáp (dự phòng khi không có mô hình)"),
    "yawn_prob_threshold": (0.6, "Ngưỡng xác suất ngáp của mô hình"),
    "yawn_min_seconds": (1.2, "Thời gian há miệng tối thiểu để tính là một lần ngáp (giây)"),
    "yawn_window_seconds": (300.0, "Cửa sổ đếm số lần ngáp (giây)"),
    "yawn_count_level1": (2.0, "Số lần ngáp trong cửa sổ để cảnh báo mức 1"),
    "yawn_count_level2": (4.0, "Số lần ngáp trong cửa sổ để cảnh báo mức 2"),
    "head_yaw_threshold_deg": (30.0, "Góc quay ngang so với tư thế trung tính (độ)"),
    "head_pitch_threshold_deg": (15.0, "Góc cúi / ngửa so với tư thế trung tính (độ)"),
    "head_turn_seconds_level1": (2.0, "Quay mặt bao lâu thì mức 1 (giây)"),
    "head_turn_seconds_level2": (4.0, "Quay mặt bao lâu thì mức 2 (giây)"),
    "head_turn_seconds_level3": (6.0, "Quay mặt bao lâu thì mức 3 (giây)"),
    "looking_away_prob_threshold": (0.6, "Ngưỡng xác suất nhìn ra ngoài hướng đường của mô hình hành vi (chỉ có tác dụng khi thiết bị bật mô hình behavior — mặc định tắt)"),
    "phone_prob_threshold": (0.4, "Ngưỡng xác suất dùng điện thoại"),
    "phone_seconds_level2": (1.5, "Dùng điện thoại bao lâu thì mức 2 (giây)"),
    "phone_seconds_level3": (4.0, "Dùng điện thoại bao lâu thì mức 3 (giây)"),
    "smoking_prob_threshold": (0.6, "Ngưỡng xác suất hút thuốc"),
    "smoking_seconds_level1": (2.0, "Hút thuốc bao lâu thì mức 1 (giây)"),
    "hands_off_prob_threshold": (0.6, "Ngưỡng xác suất rời tay khỏi vô lăng (chỉ có tác dụng khi thiết bị bật mô hình behavior — mặc định tắt, chưa có nguồn tín hiệu)"),
    "hands_off_seconds_level2": (2.0, "Rời tay khỏi vô lăng bao lâu thì mức 2 (giây; cần mô hình behavior — mặc định tắt)"),
    "hands_off_seconds_level3": (5.0, "Rời tay khỏi vô lăng bao lâu thì mức 3 (giây; cần mô hình behavior — mặc định tắt)"),
    "drinking_prob_threshold": (0.3, "Ngưỡng xác suất ăn uống"),
    "drinking_seconds_level1": (3.0, "Ăn uống bao lâu thì mức 1 (giây)"),
    "no_face_seconds_level1": (5.0, "Không thấy khuôn mặt bao lâu thì mức 1 (giây)"),
    "no_face_seconds_level2": (10.0, "Không thấy khuôn mặt bao lâu thì mức 2 (giây)"),
    "calibration_max_abs_yaw_deg": (15.0, "Chỉ nhận mẫu hiệu chỉnh khi |yaw| không vượt quá (độ)"),
    "calibration_max_abs_pitch_deg": (15.0, "Chỉ nhận mẫu hiệu chỉnh khi |pitch| không vượt quá (độ)"),
    "calibration_max_seconds": (10.0, "Thời gian có mặt tối đa để thu mẫu hiệu chỉnh, quá thì dùng tư thế trung tính 0/0 (giây)"),
    "recalibration_window_seconds": (60.0, "Cửa sổ trung vị trượt để tái hiệu chỉnh tư thế trung tính (giây, 0 = tắt)"),
    "face_detection_confidence": (0.7, "Độ tin cậy tối thiểu khi Face Mesh phát hiện khuôn mặt mới"),
    "face_tracking_confidence": (0.5, "Độ tin cậy tối thiểu để Face Mesh tiếp tục bám khuôn mặt"),
    "face_min_size_ratio": (0.12, "Cạnh khung mặt tối thiểu so với cạnh ngắn của khung hình"),
    "face_min_inside_ratio": (0.7, "Tỷ lệ diện tích khung mặt tối thiểu nằm trong khung hình"),
    "face_min_eye_distance_ratio": (0.2, "Tỷ lệ tối thiểu khoảng cách hai khóe mắt ngoài / chiều cao mặt"),
    "face_max_eye_distance_ratio": (1.2, "Tỷ lệ tối đa khoảng cách hai khóe mắt ngoài / chiều cao mặt"),
    "eye_closed_max_pitch_down_deg": (12.0, "Cúi hoặc ngửa đầu quá góc này so với trung tính (khi mắt vẫn mở ngay trước đó) thì tạm không xét mắt nhắm (độ, 0 = tắt)"),
    "eye_closed_max_yaw_deg": (30.0, "Quay ngang quá góc này so với trung tính thì không xét mắt nhắm (độ, 0 = tắt)"),
}


def default_settings_values():
    return {key: value for key, (value, _) in DEFAULT_SETTINGS.items()}
