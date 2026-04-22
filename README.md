# Demo Chuyển Đổi Model YOLO

Dự án này tập trung vào quy trình chuyển đổi một model YOLO đã train sang các
định dạng phù hợp hơn cho triển khai:

```text
best.pt -> best.onnx -> best_fp16.onnx -> best_int8.onnx
```

Model detect `glasses_box` chỉ là ví dụ nhỏ để tạo ra file `best.pt` dùng cho
việc test chuyển đổi. Bạn có thể thay bằng model YOLO khác và dùng lại các script
export trong project này.

## So Sánh Kích Thước

Bảng dưới đây là kích thước thực tế của model demo hiện tại:

| Định dạng | File | Kích thước | Ghi chú |
| --- | --- | ---: | --- |
| PyTorch | `best.pt` | 5.94 MB | File model gốc sau khi train |
| ONNX FP32 | `best.onnx` | 11.67 MB | ONNX chuẩn, thường tương thích rộng |
| ONNX FP16 | `best_fp16.onnx` | 5.87 MB | Nhỏ hơn FP32, phù hợp GPU/edge hỗ trợ FP16 |
| ONNX INT8 | `best_int8.onnx` | 3.21 MB | Nhỏ nhất, phù hợp edge nhưng cần kiểm tra accuracy |

Kích thước có thể thay đổi nếu bạn train lại model, đổi kiến trúc YOLO, đổi
`imgsz`, hoặc đổi cách quantize.

## Cài Đặt

```powershell
pip install -r requirements.txt
```

Nếu dùng môi trường ảo trong project:

```powershell
.\venv\Scripts\activate
pip install -r requirements.txt
```

## Các File Chính

```text
create_dataset.py      Tạo dataset YOLO nhỏ từ video.mp4
preview_dataset.py     Xem nhanh label YOLO
train.py               Train model YOLO nhỏ và tạo best.pt
detect.py              Test model .pt hoặc .onnx
api_server.py          Mở HTTP API để máy khác gọi model
export_onnx_fp16.py    Export best.pt sang ONNX FP32, rồi convert sang FP16
export_onnx_int8.py    Quantize ONNX INT8 để giảm dung lượng cho edge
```

## 1. Tạo Model Demo

Phần này chỉ dùng để tạo một file `best.pt` mẫu.

Tạo dataset từ `video.mp4`:

```powershell
python create_dataset.py --video video.mp4 --overwrite
```

Một vài tùy chọn hữu ích:

```powershell
python create_dataset.py --every 10 --max-frames 100
python create_dataset.py --mode manual --every 20 --max-frames 50
python create_dataset.py --bbox 100,120,300,220
python create_dataset.py --roi-width 800 --roi-height 600
```

Kiểm tra label:

```powershell
python preview_dataset.py --show
```

Train:

```powershell
python train.py --epochs 50
```

Model sau khi train thường nằm ở:

```text
runs/detect/glasses_box_demo/weights/best.pt
```

Nếu thư mục run bị lồng hoặc đổi tên, hãy truyền đúng đường dẫn `best.pt` cho các
script export bằng `--weights`.

## 2. Export Sang ONNX FP32 Và FP16

Dùng khi bạn cần file ONNX chuẩn hoặc bản ONNX FP16 nhỏ hơn.

```powershell
python export_onnx_fp16.py
```

Script sẽ:

```text
1. tự tìm file runs/**/best.pt mới nhất nếu không truyền --weights
2. export ra best.onnx
3. convert tiếp sang best_fp16.onnx
```

Ví dụ truyền đường dẫn cụ thể:

```powershell
python export_onnx_fp16.py --weights runs/detect/glasses_box_demo/weights/best.pt
```

Một vài tùy chọn:

```powershell
python export_onnx_fp16.py --device 0
python export_onnx_fp16.py --imgsz 640 --opset 13
python export_onnx_fp16.py --pure-fp16
```

Mặc định `best_fp16.onnx` giữ input/output là FP32 để dễ tương thích runtime hơn,
nhưng phần trọng số bên trong model được chuyển sang FP16.

## 3. Export Sang ONNX INT8

Dùng INT8 khi FP16 vẫn còn quá lớn cho thiết bị edge.

```powershell
python export_onnx_int8.py --reuse-onnx
```

Script sẽ:

```text
1. dùng lại best.onnx nếu file đã tồn tại
2. dùng ảnh trong dataset/images để calibration
3. ghi best_int8.onnx cạnh file best.pt
```

Chi tiết quan trọng: script mặc định giữ phần output head cuối của YOLO ở FP32.
Việc này tránh lỗi phổ biến khi quantize model nhỏ, khiến confidence/class score
bị thành toàn số 0 sau khi export INT8.

Một vài tùy chọn:

```powershell
python export_onnx_int8.py --calibration-samples 64
python export_onnx_int8.py --format qoperator
python export_onnx_int8.py --format qdq --opset 13
python export_onnx_int8.py --weights runs/detect/glasses_box_demo/weights/best.pt
```

Không nên dùng tùy chọn này trừ khi bạn đang thử nghiệm:

```powershell
python export_onnx_int8.py --quantize-output-head
```

Tùy chọn đó quantize mạnh hơn, nhưng có thể làm hỏng confidence score ở YOLO
detection head.

## 4. Test Model Sau Khi Chuyển Đổi

Cùng một script `detect.py` có thể test `.pt`, ONNX FP32, ONNX FP16 hoặc ONNX
INT8.

```powershell
python detect.py --weights runs/detect/glasses_box_demo/weights/best.pt --source video.mp4
python detect.py --weights runs/detect/glasses_box_demo/weights/best.onnx --source video.mp4
python detect.py --weights runs/detect/glasses_box_demo/weights/best_fp16.onnx --source video.mp4
python detect.py --weights runs/detect/glasses_box_demo/weights/best_int8.onnx --source video.mp4
```

Test bằng webcam:

```powershell
python detect.py --weights runs/detect/glasses_box_demo/weights/best_int8.onnx --source 0 --show
```

Nếu demo bị nhiễu nhiều, tăng ngưỡng confidence:

```powershell
python detect.py --weights runs/detect/glasses_box_demo/weights/best_int8.onnx --source video.mp4 --conf 0.6
```

## 5. Mở HTTP API Cho Máy Khác Gọi

File `api_server.py` tạo một API HTTP đơn giản để máy khác gửi ảnh đến và nhận
kết quả detect dạng JSON.

Chạy server:

```powershell
python api_server.py
```

Mặc định API chạy tại:

```text
http://0.0.0.0:8001
```

Trên máy khác cùng mạng LAN, thay `SERVER_IP` bằng IP của máy đang chạy API:

```text
http://SERVER_IP:8001
```

Nếu muốn chỉ định model khác:

```powershell
$env:MODEL_WEIGHTS="runs/detect/glasses_box_demo/weights/best_int8.onnx"
python api_server.py
```

Nếu muốn đổi host/port:

```powershell
$env:API_HOST="0.0.0.0"
$env:API_PORT="9000"
python api_server.py
```

Các endpoint chính:

```text
GET  /health      Kiểm tra API còn sống không
GET  /model       Xem model path và class names
POST /detect      Gửi ảnh để detect
GET  /docs        Giao diện Swagger tự động của FastAPI
```

Gọi API bằng `curl`:

```bash
curl -X POST "http://SERVER_IP:8000/detect?conf=0.25&imgsz=640" \
  -F "file=@test.jpg"
```

Gọi API bằng PowerShell:

```powershell
Invoke-RestMethod `
  -Uri "http://SERVER_IP:8000/detect?conf=0.25&imgsz=640" `
  -Method Post `
  -Form @{ file = Get-Item ".\test.jpg" }
```

Gọi API bằng Python từ máy khác:

```python
import requests

url = "http://SERVER_IP:8000/detect"
params = {"conf": 0.25, "imgsz": 640}

with open("test.jpg", "rb") as image_file:
    response = requests.post(
        url,
        params=params,
        files={"file": image_file},
        timeout=30,
    )

print(response.json())
```

Response mẫu:

```json
{
  "filename": "test.jpg",
  "image": {
    "width": 1280,
    "height": 720
  },
  "weights": "runs/detect/runs/detect/glasses_box_demo/weights/best_int8.onnx",
  "count": 1,
  "detections": [
    {
      "class_id": 0,
      "class_name": "glasses_box",
      "confidence": 0.89,
      "box": {
        "x1": 320.5,
        "y1": 180.2,
        "x2": 640.8,
        "y2": 420.9,
        "width": 320.3,
        "height": 240.7
      }
    }
  ]
}
```

## File Output Nên Giữ

Trong thư mục `weights`, các file quan trọng là:

```text
best.pt          Model PyTorch gốc sau khi train
best.onnx        Bản ONNX FP32
best_fp16.onnx   Bản ONNX FP16
best_int8.onnx   Bản ONNX INT8 để test edge
```

Các file INT8 thử nghiệm khác có thể xóa nếu không còn dùng. Trước khi triển khai
thật, luôn test lại model INT8 trên ảnh hoặc video gần với môi trường thực tế.
