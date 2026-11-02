export const VEHICLE_TYPES = {
  bus: 'Xe khách',
  truck: 'Xe tải',
  container: 'Xe container',
  van: 'Xe van'
}

export const VEHICLE_STATUSES = {
  active: 'Đang hoạt động',
  maintenance: 'Đang bảo dưỡng',
  inactive: 'Ngừng hoạt động'
}

export const DRIVER_STATUSES = {
  active: 'Đang làm việc',
  suspended: 'Tạm đình chỉ',
  inactive: 'Nghỉ việc'
}

export const TRIP_STATUSES = {
  ongoing: 'Đang chạy',
  completed: 'Đã kết thúc'
}

export const LICENSE_CLASSES = ['B2', 'C', 'D', 'E', 'FB2', 'FC', 'FD', 'FE']

export const LEVEL_TONES = {
  1: { text: 'text-amber', bg: 'bg-amber-soft', border: 'border-amber', fill: 'bg-amber', hex: '#B7791F' },
  2: { text: 'text-orange', bg: 'bg-orange-soft', border: 'border-orange', fill: 'bg-orange', hex: '#C4551A' },
  3: { text: 'text-red', bg: 'bg-red-soft', border: 'border-red', fill: 'bg-red', hex: '#B42318' }
}

export const STATE_BORDER = {
  normal: 'border-l-safe',
  level1: 'border-l-amber',
  level2: 'border-l-orange',
  level3: 'border-l-red',
  no_face: 'border-l-slate',
  calibrating: 'border-l-slate',
  offline: 'border-l-offline'
}

export const EVENT_STATUS_TONES = {
  new: 'bg-signal-soft text-signal',
  acknowledged: 'bg-amber-soft text-amber',
  resolved: 'bg-safe-soft text-safe',
  false_alarm: 'bg-mist text-slate'
}

export const CHART_COLORS = {
  grid: '#D8DEE5',
  slate: '#5B6875',
  ink: '#1F2A36',
  signal: '#1D5FA8',
  safe: '#2E7D4F',
  amber: '#B7791F',
  orange: '#C4551A',
  red: '#B42318',
  offline: '#8A94A0',
  mist: '#EEF1F4'
}

export const SETTING_GROUPS = [
  { key: 'general', title: 'Chung', prefixes: ['calibration_', 'smoothing_', 'episode_', 'event_cooldown'] },
  { key: 'drowsiness', title: 'Buồn ngủ (mắt nhắm, PERCLOS)', prefixes: ['ear_', 'eye_closed', 'perclos_'] },
  { key: 'yawning', title: 'Ngáp', prefixes: ['mar_', 'yawn_'] },
  { key: 'head_turned', title: 'Quay mặt khỏi hướng đường', prefixes: ['head_', 'looking_away'] },
  { key: 'phone_usage', title: 'Sử dụng điện thoại', prefixes: ['phone_'] },
  { key: 'smoking', title: 'Hút thuốc', prefixes: ['smoking_'] },
  { key: 'hands_off_wheel', title: 'Rời tay khỏi vô lăng', prefixes: ['hands_off'] },
  { key: 'drinking', title: 'Ăn uống khi lái xe', prefixes: ['drinking_'] },
  { key: 'no_face', title: 'Không nhận diện được tài xế', prefixes: ['no_face'] }
]
