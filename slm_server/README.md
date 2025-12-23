# SLM Server Setup Guide

## 🎯 Overview

SLM (Small Language Model) server sử dụng **LLaMA 3.2 1B Instruct** + **LoRA adapter** để đóng vai bệnh nhân trong hội thoại khám bệnh.

## 📦 Requirements

- Python 3.9+
- RAM: 2GB+ (model 4-bit chỉ ~600MB)
- GPU: Optional (NVIDIA với CUDA, chạy CPU cũng OK)

## 🚀 Installation

### 1. Install Dependencies

```bash
cd slm_server
pip install -r requirements.txt
```

**Note**: Nếu có GPU NVIDIA, cài torch với CUDA:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 2. Verify Adapter Files

Kiểm tra folder `parent_bot_ft/` có đủ files:
- `adapter_model.safetensors`
- `adapter_config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `chat_template.jinja`

### 3. Test Model Loading

```bash
python model_loader.py
```

Expected output:
```
[SLM] Loading model on device: cuda/cpu
[SLM] Step 1: Loading tokenizer...
[SLM] Step 2: Loading base model (4-bit quantized)...
[SLM] Step 3: Loading LoRA adapter...
[SLM] ✓ Model loaded successfully!
```

## 🏃 Running the Server

### Option 1: Batch Script (Windows)
```bash
start_slm_server.bat
```

### Option 2: Direct Python
```bash
python slm_api.py
```

Server sẽ chạy tại: **http://localhost:8002**

## 🔌 API Endpoints

### Health Check
```bash
GET http://localhost:8002/health
```

Response:
```json
{
  "status": "healthy",
  "model": "LLaMA 3.2 1B + LoRA",
  "device": "cuda",
  "ready": true
}
```

### Chat (Streaming)
```bash
POST http://localhost:8002/api/chat
Content-Type: application/json

{
  "sessionId": "rag_12345",
  "case": "Bé Minh 3 tuổi bị sốt cao 39 độ",
  "standard": "Lâm sàng: Sốt cao, ho có đờm...",
  "messages": [
    {"role": "user", "content": "Bé sốt từ bao giờ?"}
  ],
  "stream": true
}
```

Response: Server-Sent Events (SSE)
```
data: {"token": "Dạ"}
data: {"token": " bé"}
data: {"token": " sốt"}
data: {"done": true}
```

## 🔧 Configuration

### Adjust Generation Parameters

In `model_loader.py`:
```python
def generate(self, prompt, 
             max_new_tokens=256,    # Max response length
             temperature=0.7,       # 0.7 = balanced, 1.0 = creative
             top_p=0.9):           # Nucleus sampling
```

### Modify System Prompt

In `model_loader.py` → `format_chat_prompt()`:
```python
system_prompt = f"""Bạn là người nhà/bệnh nhân nhi...
CASE BỆNH: {case}
THÔNG TIN CHUẨN: {standard}
...
"""
```

## 🐛 Troubleshooting

### Error: Model not found
```
[ERROR] Failed to load model: unsloth/llama-3.2-1b-instruct-unsloth-bnb-4bit not found
```
**Solution**: Kiểm tra internet connection, model sẽ tự động download lần đầu (~600MB)

### Error: CUDA out of memory
```
RuntimeError: CUDA out of memory
```
**Solution**: Model đã dùng 4-bit quantization. Nếu vẫn lỗi, close các ứng dụng khác hoặc chạy trên CPU:
```python
self.device = "cpu"  # Force CPU in model_loader.py
```

### Error: Port 8002 already in use
```
OSError: [WinError 10048] Address already in use
```
**Solution**: 
- Kill process đang dùng port 8002
- Hoặc đổi port trong `slm_api.py`: `uvicorn.run(app, port=8003)`

### Slow Response
- **CPU mode**: 5-10 giây cho response
- **GPU mode**: 1-2 giây
- **Solution**: Giảm `max_new_tokens` hoặc dùng GPU

## 📊 Performance

| Hardware | Load Time | Response Time |
|----------|-----------|---------------|
| CPU (8 cores) | ~30s | 5-10s |
| GPU (RTX 3060) | ~10s | 1-2s |
| GPU (RTX 4090) | ~5s | <1s |

## 🔄 Integration Flow

```
Frontend (App.tsx)
    ↓ User asks question
    ↓ Check: isRAGMode?
    ↓ YES → Call SLM
    ↓
slmService.ts
    ↓ POST /api/chat
    ↓
SLM Server (port 8002)
    ↓ Load session data (case + standard)
    ↓ Format prompt
    ↓ LLaMA 3.2 1B + LoRA
    ↓ Generate response
    ↓ Stream tokens
    ↓
Frontend displays response
```

## ✅ Testing

### Test với curl:
```bash
curl -X POST http://localhost:8002/api/chat \
  -H "Content-Type: application/json" \
  -d "{\"sessionId\":\"test_123\",\"case\":\"Bé Minh 3 tuổi sốt cao\",\"standard\":\"Sốt 39 độ, ho có đờm\",\"messages\":[{\"role\":\"user\",\"content\":\"Bé sốt từ bao giờ?\"}],\"stream\":false}"
```

### Test với Python:
```python
import requests

response = requests.post('http://localhost:8002/api/chat', json={
    'sessionId': 'test_123',
    'case': 'Bé Minh 3 tuổi bị sốt cao',
    'standard': 'Lâm sàng: Sốt 39 độ',
    'messages': [{'role': 'user', 'content': 'Bé sốt từ bao giờ?'}],
    'stream': False
})

print(response.json())
```

## 📝 Notes

- Model sẽ tự động download base model (~600MB) lần đầu chạy
- LoRA adapter (~8MB) đã có sẵn trong `parent_bot_ft/`
- Model load vào RAM/VRAM khi server khởi động
- Mỗi request chỉ inference, không train lại

## 🔗 Related Files

- `model_loader.py` - Load model + format prompt
- `slm_api.py` - FastAPI endpoints
- `requirements.txt` - Python dependencies
- `start_slm_server.bat` - Windows startup script

---

**Ready to use!** 🚀
