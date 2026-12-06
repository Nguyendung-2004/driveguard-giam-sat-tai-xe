# DriveGuard — Hệ thống giám sát và phát hiện hành vi nguy hiểm của tài xế theo thời gian thực dựa vào học sâu

DriveGuard dùng camera đặt trong cabin để theo dõi tài xế. Mô-đun xử lý tại biên (edge client) chạy trên máy tính hoặc thiết bị biên, phát hiện các hành vi nguy hiểm và cảnh báo ngay tại chỗ bằng âm thanh và hình ảnh theo 3 mức. Mỗi sự kiện kèm khung hình minh chứng được gửi về trung tâm quản lý. Trên trung tâm quản lý, người dùng theo dõi đội xe theo thời gian thực, tra cứu lịch sử sự kiện và xem thống kê hành vi của từng tài xế.

## Hành vi phát hiện được

| Hành vi | Nguồn tín hiệu |
|---------|----------------|
| Buồn ngủ, nhắm mắt lâu | Mô hình `eye_state` + chỉ số EAR, PERCLOS |
| Ngáp | Mô hình `yawn` + chỉ số MAR |
| Quay mặt, không nhìn đường | Tư thế đầu (yaw, pitch) từ điểm mốc khuôn mặt |
| Dùng điện thoại | Mô hình phát hiện vật thể `dms_objects` |
| Hút thuốc | Mô hình phát hiện vật thể `dms_objects` |
| Ăn uống | Mô hình phát hiện vật thể `dms_objects` |
| Không thấy mặt tài xế | MediaPipe Face Mesh |

## Công nghệ

- **Học sâu:** PyTorch 2.5 + torchvision, Ultralytics YOLO11n, MediaPipe Face Mesh, OpenCV, ONNX + ONNX Runtime (lượng tử hóa INT8)
- **Edge client:** Python 3.12, OpenCV, ONNX Runtime, MediaPipe
- **Backend:** FastAPI, SQLAlchemy 2, MySQL 8, JWT, WebSocket
- **Frontend:** React 19, Vite 6, Tailwind CSS 4, Recharts, lucide-react
- **Kiểm thử:** pytest (backend, edge client), Playwright (E2E)

## Cấu trúc thư mục

```
dgcore/        gói Python dùng chung: hằng số sự kiện, ngưỡng, hình học khuôn mặt, tiền xử lý
ai-model/      tải dữ liệu, huấn luyện, đánh giá, xuất ONNX
  models/      mô hình ONNX FP32 + INT8 đang dùng (đã có sẵn trong mã nguồn)
  reports/     số liệu và biểu đồ đánh giá
  src/         mã huấn luyện từng mô hình
  data/        dữ liệu huấn luyện (tải từ Google Drive, xem mục Dataset)
edge-client/   mô-đun giám sát tại biên
backend/       máy chủ FastAPI (cổng 8000)
frontend/      giao diện web React (cổng 5173)
docs/          hợp đồng API, CSDL, giao thức thiết bị, đặc tả mô hình, hệ thống giao diện
setup.bat      cài toàn bộ môi trường
run.bat        chạy từng thành phần
taikhoan.txt   tài khoản mặc định
cachchay.txt   hướng dẫn chạy chi tiết
```

## Dataset

Dữ liệu huấn luyện quá lớn để đưa vào mã nguồn nên được lưu trên Google Drive. Ai có link đều xem và tải được.

| Nội dung | Link |
|----------|------|
| **Toàn bộ dữ liệu huấn luyện** (khoảng 54 GB, dạng `.zip`) | https://drive.google.com/drive/folders/1r0jeVlAgx1qQyzk-qzErhI8Q10yIE0HN |
| Dữ liệu gốc `raw/` (20 tệp zip, khoảng 38 GB) | https://drive.google.com/drive/folders/1ND5-ycmze8noi6z1q0K_VvWoNGZ4ONPq |
| Dữ liệu đã xử lý `processed/` (13 tệp zip, khoảng 17 GB) | https://drive.google.com/drive/folders/1B3fzFj712yvmSQ2sLQE9AcRH3-SqNOa7 |
| Mô tả dataset: ảnh trang nguồn, ảnh thư mục, đường dẫn từng bộ | https://drive.google.com/drive/folders/13HBmbJ8ygjHAVD_60tqDPFoPPDTrauK9 |

> **Chỉ cần dataset khi muốn huấn luyện lại mô hình.** Để chạy hệ thống thì không cần tải, vì mô hình ONNX đã có sẵn trong `ai-model/models/`.

### Cách tải và giải nén

1. Mở link **Toàn bộ dữ liệu huấn luyện**, tải thư mục `raw`, `processed`, tệp `demo.zip` và `giai_nen_du_lieu.bat`. Muốn tiết kiệm dung lượng thì chỉ tải các tệp zip của mô hình cần huấn luyện, theo bảng dưới.
2. Đặt tất cả vào `ai-model/data/` để có cấu trúc:
   ```
   ai-model/data/
     giai_nen_du_lieu.bat
     demo.zip
     raw/*.zip
     processed/*.zip
   ```
3. Chạy `giai_nen_du_lieu.bat`. Script giải nén từng tệp zip ngay tại chỗ.
4. Giải nén xong, xóa các tệp `.zip` để lấy lại dung lượng ổ đĩa. Ổ đĩa cần trống khoảng 120 GB trong lúc giải nén.

### Nội dung dữ liệu gốc (`raw/`)

| Tệp zip | Bộ dữ liệu | Dùng cho | Nguồn |
|---------|------------|----------|-------|
| `closed_open_eyes.zip` | Closed/Open Eyes, 22.000 ảnh mắt nhắm/mở | `eye_state` | HuggingFace |
| `mrl_eye.zip` | MRL Eye Dataset, 84.898 ảnh mắt hồng ngoại, 37 người | `eye_state` | Đại học Kỹ thuật Ostrava |
| `ezra23_eye_closed.zip` | Ezra23, 3.486 ảnh mắt thật | `eye_state` | HuggingFace |
| `mpiigaze.zip` | MPIIGaze, ảnh mắt nhìn xuống (đánh giá báo nhầm) | `eye_state` | Viện Max Planck |
| `yawning_people.zip` | Yawning People, 10.007 ảnh ngáp/không ngáp | `yawn` | HuggingFace |
| `det_bigamma.zip` | Khung hình ngáp khi lái xe | `yawn` | HuggingFace |
| `dmd_drowsiness.zip` | DMD Drowsiness, 16 video, 13 tài xế thật, nhãn từng khung | `yawn` | Vicomtech (bản sao HuggingFace) |
| `det_dms_kien.zip` | DMS, ảnh + nhãn YOLO | `dms_objects` | HuggingFace |
| `det_anywaylabs.zip` | Ảnh điện thoại/thuốc lá/đồ uống | `dms_objects` | HuggingFace |
| `det_manuka.zip` | Ảnh tài xế dùng điện thoại, hút thuốc | `dms_objects` | HuggingFace |
| `det_vibrant.zip` | Ảnh tài xế dùng điện thoại | `dms_objects` | HuggingFace |
| `det_phone_harsh.zip`, `det_phone_mahek.zip` | Ảnh điện thoại bổ sung | `dms_objects` | HuggingFace |
| `det_dmd.zip` | DMD Distraction, 10.432 khung trích, 14 tài xế | `dms_objects` | Vicomtech |
| `smoking_img_final.zip` | 2.920 ảnh hút thuốc | `smoking` | HuggingFace |
| `smoker_img_new.zip` | 1.120 ảnh hút thuốc | `smoking` | HuggingFace |
| `qode_smoker.zip` | QoDe smoker, 6.508 ảnh | `smoking` | HuggingFace |
| `qode.zip` | QoDe driver behaviors (chỉ dùng để kiểm tra trùng lặp) | `behavior` | HuggingFace |
| `statefarm.zip` | State Farm Distracted Driver, 22.424 ảnh, 10 lớp | `behavior` | Kaggle |

### Nội dung dữ liệu đã xử lý (`processed/`)

Đây là dữ liệu đã cắt vùng, chia tập train/val/test và lưu checkpoint. Tải phần này để huấn luyện lại mà không phải chạy bước tiền xử lý.

| Tệp zip | Nội dung |
|---------|----------|
| `eye_state.zip`, `eye_state_v2.zip`, `eye_state_v3.zip` | Ảnh mắt đã cắt, manifest, kết quả chia tập, lần chạy huấn luyện |
| `yawn.zip`, `yawn_v2.zip`, `yawn_v3.zip` | Ảnh miệng/mặt đã cắt, chia tập theo tài xế |
| `dms_objects.zip` | Tập YOLO đã gộp (20.193 ảnh), nhãn giả, các lần huấn luyện |
| `dmd.zip` | Khung DMD đã trích, chia tập theo tài xế |
| `behavior.zip` | Mảng numpy State Farm, chia tập theo tài xế |
| `smoking.zip` | Mảng numpy hút thuốc, tập ngoài miền |
| `checkpoints.zip` | Trọng số PyTorch đã huấn luyện |
| `detector_weights.zip` | Trọng số YOLO |

### Giấy phép dữ liệu

Dữ liệu thuộc về các nhóm tác giả gốc và chỉ được dùng cho mục đích học tập, nghiên cứu. **DMD** dùng giấy phép CC BY-NC-ND 4.0: không dùng thương mại, không phát hành bản sửa đổi. **State Farm** chỉ được dùng theo điều khoản của cuộc thi trên Kaggle. Khi sử dụng, cần trích dẫn nguồn của từng bộ theo danh mục tài liệu tham khảo trong báo cáo.

## Mô hình

| Mô hình | Phiên bản | Kiến trúc | Lớp | Trạng thái |
|---------|-----------|-----------|-----|------------|
| `eye_state` | 2.0.0 | ResNet18 | closed, open | Bật |
| `yawn` | 3.0.0 | CNN nhỏ | no_yawn, yawn | Bật |
| `dms_objects` | 2.0.0 | YOLO11n | phone, cigarette, drink | Bật, chạy mỗi 4 khung |
| `behavior` | 1.0.0 | ResNet18 | 10 lớp State Farm | Tắt mặc định |
| `smoking` | 1.1.0 | ResNet18 | no_smoking, smoking | Tắt mặc định |

Mỗi mô hình có bản FP32 và INT8 trong `ai-model/models/`, đi kèm tệp `.json` đặc tả tiền xử lý. Số liệu đánh giá chi tiết nằm trong `ai-model/reports/`.

## Yêu cầu hệ thống

- Windows 10/11
- Python 3.12 (bắt buộc; bản khác có thể làm MediaPipe lỗi)
- MySQL 8 (user `root`, mật khẩu `root`)
- Node.js 20 trở lên
- Webcam, chỉ cần khi giám sát trực tiếp
- GPU NVIDIA + CUDA, chỉ cần khi huấn luyện lại; suy luận chạy trên CPU

## Cài đặt và chạy

```
setup.bat              cài môi trường ảo .venv, gói Python, gói web, kiểm tra MySQL
run.bat seed           tạo CSDL driveguard và dữ liệu mẫu
run.bat backend        máy chủ tại http://127.0.0.1:8000 (tài liệu API: /docs)
run.bat frontend       giao diện web tại http://localhost:5173
run.bat edge           giám sát qua webcam, gửi sự kiện về máy chủ
run.bat camera         mở webcam xem trực tiếp, không cần máy chủ
run.bat test           chạy toàn bộ kiểm thử
```

Mỗi lệnh `run.bat` chạy trong một cửa sổ riêng. Thứ tự khi demo:

1. Bật MySQL.
2. `run.bat backend`.
3. `run.bat frontend`, đăng nhập bằng tài khoản quản lý.
4. Mở trang **Giám sát trực tiếp**.
5. Ở cửa sổ khác, chạy `run.bat edge` và ngồi trước webcam.

Chạy thử trên video có sẵn, không cần webcam:

```
cd edge-client
..\.venv\Scripts\python.exe -m edge_client.main --source data\demo\scenario.mp4 --api http://127.0.0.1:8000 --threads 4
```

Tham số và cách chạy thủ công xem trong `cachchay.txt`.

## Tài khoản mặc định

| Vai trò | Email | Mật khẩu |
|---------|-------|----------|
| Quản trị viên | admin@driveguard.vn | Admin@123 |
| Quản lý đội xe | quanly@driveguard.vn | Quanly@123 |
| Tài xế | taixe01@driveguard.vn … taixe08@driveguard.vn | Taixe@123 |

Khóa thiết bị biên và danh sách đầy đủ nằm trong `taikhoan.txt`.

## Chức năng web

- **Quản lý đội xe:** tổng quan, giám sát trực tiếp qua WebSocket, tra cứu và xử lý sự kiện, quản lý tài xế, phương tiện, thiết bị biên, lịch sử hành trình, thống kê hành vi, trang **Phân tích thử** (ảnh, video, camera trình duyệt).
- **Quản trị viên:** toàn bộ chức năng của quản lý đội xe, thêm quản lý người dùng và cấu hình ngưỡng cảnh báo; thiết bị biên tự đồng bộ ngưỡng mới.
- **Tài xế:** tổng quan cá nhân, điểm an toàn, lịch sử hành trình, lịch sử sự kiện, đổi mật khẩu.

## Huấn luyện lại mô hình

Sau khi tải và giải nén dataset vào `ai-model/data/`:

```
.venv\Scripts\python.exe -m pip install -r ai-model/requirements.txt
```

Mã huấn luyện của từng mô hình nằm trong `ai-model/src/`. Lệnh cụ thể, siêu tham số và kết quả của từng mô hình xem trong `ai-model/README.md`. Mô hình mới xuất ra ONNX sẽ ghi vào `ai-model/models/`, edge client tự nạp khi khởi động.

## Lưu ý

- Dùng `http://127.0.0.1:8000` thay cho `localhost`; trên Windows, `localhost` chậm khi máy chủ chưa bật.
- Mất mạng thì cảnh báo tại chỗ vẫn hoạt động. Sự kiện được xếp hàng trong `edge-client/data/outbox` và gửi bù khi có mạng lại.
- Không đặt dự án trong thư mục OneDrive vì file dễ bị khóa khi đồng bộ.
- Cấu hình máy chủ nằm trong `backend/.env`, cấu hình thiết bị biên nằm trong `edge-client/.env`.
- Mỗi lần chạy `run.bat seed`, toàn bộ dữ liệu mẫu bị xóa rồi tạo lại.
