# Tái lập thực nghiệm: Contrastive Attribution Stability and Classification Reliability under IoT Traffic Scenario Shift

Kho này chứa quá trình chạy lại thực nghiệm của bài báo trên theo gói hướng dẫn v1 (bài toán phân biệt DoS và DDoS trên CICIoT2023 và CICIoMT2024, ba mô hình HGB, RF, MLP). Lần chạy hoàn tất ngày 26/12/2026.

## Cấu trúc thư mục

```
reproduction_attribution_iot/
├── data/        dữ liệu đầu vào (không đưa lên git, xem .gitignore)
│   ├── CICIoT2023/    149 tệp .pcap.csv đã chọn
│   └── CICIoMT2024/   72 tệp CSV của WiFI_and_MQTT/attacks/CSV/{train,test}
├── tools/       script tải dữ liệu từ máy chủ CIC và kiểm tra tệp tải về
└── v1/
    ├── IoT_Attribution_Reproduction/     code, thiết kế đã khóa (protocol/), hướng dẫn gốc
    ├── CODE IoT_Attribution_Reproduction.zip   gói v1 gốc, chưa sửa
    ├── Huong_dan_CODE Thuc_nghiem_IoT.pdf      hướng dẫn thực nghiệm
    └── reproduction_results_iotcode_20261226.zip   kết quả gửi giảng viên (kèm tệp .sha256)
```

Thư mục kết quả đầy đủ của lần chạy (checkpoint, tệp score và quyết định theo bản ghi, khoảng 2 GB) đã được xóa. Muốn có lại phải chạy lại (xem mục "Chạy lại").

## Điểm khác với giao thức v1 gốc

Chỉ có đầu vào CICIoT2023 bị thay đổi, vì không có tệp `ciciot2023.parquet` của nhóm nghiên cứu:

- CICIoT2023 được đọc từ các tệp CSV chính thức của CIC (chỉ 149 nguồn được chọn; 89 nguồn niêm phong không được tải hay mở). Mỗi tệp lấy 3.000 bản ghi hợp lệ bằng seed riêng, nên mẫu 447.000 bản ghi **khác** mẫu của bài báo. Số liệu phía CICIoT2023 không trùng từng chữ số với bài báo.
- Đầu vào CICIoT2023 chỉ kiểm được bằng số dòng từng tệp (manifest không có SHA-256 từng tệp). Tệp `DoS-UDP_Flood7` có dòng cuối bị cắt cụt ngay từ nguồn và được bỏ qua.
- Ba đặc trưng của bộ Full (`Tot sum`, `Number`, `Variance`) được ghép theo ý nghĩa với `total_sum`, `packet_count`, `packet_size_variance`, không đối chiếu được với tệp gốc. Chúng chỉ ảnh hưởng hai cấu hình Full.
- CICIoMT2024 giữ đúng giao thức: cả 72 tệp khớp SHA-256 với manifest.

Danh sách đầy đủ các thay đổi trong code nằm ở `v1/IoT_Attribution_Reproduction/CHANGES_FROM_PUBLISHED_V1.md`. Kết quả cần được báo cáo là có lệch giao thức ở bước đầu vào và lấy mẫu CICIoT2023.

## Kết quả chính

- Toàn bộ 2.705 checkpoint được xác minh. Kiểm tra cấu trúc đều đạt: 10.953.000 lượt đánh giá, 39 cấu hình đánh giá ban đầu, 39 phép so sánh cặp, 10.800 (2023) và 4.800 (2024) lần thử cận.
- Khi kịch bản kiểm tra không có trong huấn luyện, độ chính xác cân bằng giảm từ khoảng 0,69 (kịch bản đã biểu diễn) xuống 0,28 đến 0,50, phần lớn ở mức đoán ngẫu nhiên. Mô hình gần như không nhận ra lớp DoS (recall 0,0 đến 0,4% trên CICIoT2023) và nghiêng về dự đoán DDoS.
- Thêm hai tệp thuộc kịch bản kiểm tra vào huấn luyện làm recall DoS tăng lên 1 đến 52%, nhưng mức cải thiện không đều giữa các kịch bản. CICIoMT2024 dao động mạnh giữa các mô hình và lần lặp.
- Cận Hoeffding và Bernstein phủ đúng kỳ vọng thật trong 100% các lần thử và không có chứng nhận dấu sai nào. Ước lượng điểm cho hàng triệu chứng nhận sai ở mẫu nhỏ.
- Khi mẫu nhỏ, phần lớn trường hợp chưa xác định được dấu (Bernstein: 99% ở cỡ mẫu 50, 2,8% ở cỡ mẫu 5.000).
- Dấu khớp hoàn toàn với ngưỡng xác suất trên cả 10.953.000 lượt đánh giá.
- Chín trong 117 lần huấn luyện MLP có cảnh báo hội tụ, được giữ nguyên theo quy trình.

Kết quả chỉ áp dụng cho phân loại nhị phân DoS/DDoS trên hai bộ dữ liệu này, không suy rộng thành mức lỗi của hệ thống phát hiện xâm nhập hay độc lập ở cấp phiên bắt gói.

## Chạy lại

Môi trường: Python 3.12.9 với các thư viện ghim trong `v1/IoT_Attribution_Reproduction/requirements.txt` (đã dùng môi trường conda `iot312`). Không cần GPU. Chạy trên Linux nên không bảo đảm trùng số liệu với môi trường gốc.

1. **Dữ liệu.** Tải từ máy chủ CIC sau khi đăng ký form trên trang chính thức ([CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html), [CICIoMT2024](https://www.unb.ca/cic/datasets/iomt-dataset-2024.html)). Script nhận cookie `Token` của phiên đăng ký qua biến môi trường `CIC_COOKIE`:
   ```bash
   CIC_COOKIE='Token=...' python3 tools/download_ciciomt2024.py data/CICIoMT2024
   CIC_COOKIE='Token=...' python3 tools/download_ciciot2023.py  data/CICIoT2023
   ```
   Cuối mỗi lần chạy script tự kiểm tra: SHA-256 cho CICIoMT2024 (phải ra `72/72`), số dòng cho CICIoT2023 (phải ra `149/149`). Máy chủ CIC có lúc rất chậm, script tự thử lại và chỉ giữ tệp đã qua kiểm tra. Bản Kaggle không dùng được: nội dung khác bản CIC (CICIoMT2024: 39 cột thay vì 45, không khớp SHA-256) hoặc không có thông tin tệp nguồn (CICIoT2023).
2. **Cấu hình.** Trong `v1/IoT_Attribution_Reproduction/`, sao chép `paths.example.json` thành `paths.json` và sửa ba đường dẫn: `ciciot2023_root` và `ciciomt2024_root` (thư mục dữ liệu), `output` (thư mục kết quả mới, phải nằm ngoài thư mục code và thư mục dữ liệu).
3. **Lệnh** (chạy trong `v1/IoT_Attribution_Reproduction/`):
   ```bash
   python verify_package.py      # PACKAGE PASS
   python run.py selftest        # SELFTEST PASS
   python run.py prepare         # PREPARE PASS, kiểm tra units/CP00_inventory
   python run.py freeze          # khóa mã băm vào LOCK.json
   python run.py run             # chạy toàn bộ, khoảng 1 giờ
   python run.py status
   ```
   Sau khi `freeze` không được sửa code, dữ liệu hay môi trường, và không di chuyển dữ liệu đầu vào (`LOCK.json` ghi đường dẫn của chúng). Nếu bị ngắt, chạy lại đúng lệnh `run`. Hướng dẫn chi tiết: `v1/Huong_dan_CODE Thuc_nghiem_IoT.pdf`.
