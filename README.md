# Rally Lab – phân tích video cầu lông

## Chạy (chỉ cần Python 3.9+)
```
cd backend
pip install -r requirements.txt
python run.py
```
Trình duyệt tự mở http://localhost:8000 (lần đầu YOLOv8 tự tải trọng số `yolov8n.pt`, cần internet).

## Dùng
1. Chọn video quay cố định, thấy rõ toàn sân.
2. Nhấp 4 góc ngoài cùng sân đôi theo thứ tự: xa-trái, xa-phải, gần-phải, gần-trái.
3. Chọn Đôi/Đơn, bấm Phân tích. Xong có thể phát video để xem số chạm tăng theo thời gian thực.

## Phát triển giao diện
```
cd frontend && npm install && npm run dev      # http://localhost:5173 (proxy /api -> 8000)
npm run build                                   # xuất ra backend/static
```

## Cấu trúc
- backend/analyzer.py : nhận diện người, theo dõi cầu, phát hiện chạm, pha cầu, In/Out, quãng đường
- backend/server.py   : FastAPI (tải video, tiến độ, kết quả) và phục vụ giao diện
- frontend/           : React + Vite

## Giới hạn hiện tại
- Cầu được tìm bằng chuyển động + màu trắng (không cần huấn luyện) nên có thể nhiễu. Cách nâng cấp: thay bằng TrackNetV3 hoặc YOLO huấn luyện riêng cho cầu, chỉ cần sửa khối "quả cầu" trong analyze().
- Tốc độ cú đánh là ước lượng (khoảng cách hai người đánh liên tiếp / thời gian bay), thường thấp hơn tốc độ thật.
- Điểm rơi lấy từ vị trí cuối cùng của cầu, có sai số vài chục cm.
