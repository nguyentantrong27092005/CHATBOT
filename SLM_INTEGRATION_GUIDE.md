# 🚀 SLM Integration - Setup Guide

## Tổng quan thay đổi

Hệ thống đã được nâng cấp để sử dụng **SLM (Small Language Model)** cho hội thoại khám bệnh trong **RAG Mode**.

### Trước đây:
```
RAG Mode: Gemini tạo case → Gemini chat → Gemini đánh giá
```

### Bây giờ:
```
RAG Mode: Gemini + RAG tạo case → SLM chat → Gemini + RAG đánh giá
              ✅ Keep                 ⭐ NEW         ✅ Keep
```

## 🎯 Lợi ích

1. **Chính xác hơn**: SLM đọc case + standard answer → Trả lời đúng với ca bệnh
2. **Nhất quán hơn**: Câu trả lời khớp với đáp án chuẩn để đánh giá chính xác
3. **Nhanh hơn**: Model 1B parameters, response 1-2s
4. **Rẻ hơn**: Self-hosted, không tốn API cost
5. **Tùy chỉnh được**: Đã finetune cho medical domain

---

## 📦 Cài đặt

### 1. Install SLM Dependencies

```bash
cd slm_server
pip install -r requirements.txt
```

**Có GPU NVIDIA?** Install PyTorch với CUDA:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 2. Verify Adapter Files

Check folder `parent_bot_ft/` có đủ:
- ✅ adapter_model.safetensors
- ✅ adapter_config.json  
- ✅ tokenizer.json
- ✅ chat_template.jinja

### 3. Test Load Model

```bash
cd slm_server
python model_loader.py
```

Expected:
```
[SLM] Loading model on device: cuda/cpu
[SLM] ✓ Model loaded successfully!
[TEST] Generating response...
[RESPONSE] Dạ bé sốt 2 ngày rồi ạ...
```

---

## 🏃 Chạy hệ thống

### Terminal 1: RAG Backend (giữ nguyên)
```bash
cd rag_project
python api_server_fastapi.py
```
→ Port 8001

### Terminal 2: SLM Server (NEW)
```bash
cd slm_server
python slm_api.py
```
→ Port 8002

### Terminal 3: Frontend
```bash
npm run dev
```
→ Port 3000

---

## 🔄 Flow hoạt động

### PHASE 3: Tạo ca bệnh (KHÔNG ĐỔI)

```
User chọn bệnh: "Tiếp cận trẻ tím"
    ↓
Frontend → RAG Backend (port 8001)
    POST /api/start-case
    ↓
Backend:
    1. RAG tìm triệu chứng
    2. Gemini tạo case: "Bé Minh 3 tuổi tím môi..."
    3. RAG lấy đáp án chuẩn
    ↓
Response: { case, standard, ... }
    ↓
Frontend cache session data
```

### PHASE 4: Hội thoại (THAY ĐỔI - DÙNG SLM)

```
User: "Bé sốt từ bao giờ?"
    ↓
Frontend check: isRAGMode? → YES
    ↓
Frontend → SLM Server (port 8002)
    POST /api/chat
    {
        sessionId: "rag_123",
        case: "Bé Minh tím môi...",      ← từ cache
        standard: "Lâm sàng: ...",      ← từ cache
        messages: [...]
    }
    ↓
SLM Server:
    1. Load LLaMA 3.2 1B + LoRA
    2. Format prompt với case + standard
    3. Generate response (streaming)
    ↓
Response (SSE): "Dạ bé tím từ sáng nay ạ..."
    ↓
Frontend hiển thị real-time
```

### PHASE 6: Đánh giá (KHÔNG ĐỔI)

```
User nộp chẩn đoán
    ↓
Frontend → RAG Backend (port 8001)
    POST /api/evaluate
    ↓
Gemini so sánh với standard answer
    ↓
Response: { điểm, nhận xét, ... }
```

---

## 🔍 Code Changes

### 1. Backend: `api_server_fastapi.py`

**Added**: Return `standard` in `/api/start-case` response
```python
class StartCaseResponse(BaseModel):
    # ...
    standard: str  # NEW - Để frontend cache cho SLM
```

### 2. Frontend: `services/slmService.ts` (NEW)

Service gọi SLM API với streaming support:
```typescript
await slmService.chatStream(
    sessionId,
    case,
    standard,
    messages,
    (token) => { /* update UI */ }
);
```

### 3. Frontend: `App.tsx`

**Modified**: `handleSendMessage()` check RAG mode
```typescript
if (currentSession.isRAGMode) {
    // Use SLM
    await slmService.chatStream(...);
} else {
    // Use Gemini
    await sendMessageStream(...);
}
```

### 4. Frontend: `services/ragService.ts`

**Added**: Cache session data
```typescript
sessionCache: Map<string, { case, standard }>

generateCase() {
    // ... 
    this.sessionCache.set(sessionId, { case, standard });
}
```

---

## 🧪 Testing

### 1. Test SLM Server
```bash
curl http://localhost:8002/health
```

Expected:
```json
{
  "status": "healthy",
  "model": "LLaMA 3.2 1B + LoRA",
  "ready": true
}
```

### 2. Test Full Flow

1. Mở http://localhost:3000
2. Click "Bắt đầu ca mới (RAG Mode)"
3. Chọn bệnh từ danh sách
4. Đợi case được tạo
5. Chat với bệnh nhân → SLM sẽ trả lời
6. Kiểm tra terminal SLM server có log không

**Expected logs:**
```
[INFO] Chat request for session: rag_123
[INFO] Prompt length: 1234 chars
[INFO] Streaming: True
```

---

## 🐛 Troubleshooting

### SLM Server không khởi động

**Error**: `Module not found: transformers`
```bash
pip install -r slm_server/requirements.txt
```

**Error**: `CUDA out of memory`
→ Chạy trên CPU: Sửa `model_loader.py` line 26:
```python
self.device = "cpu"  # Force CPU
```

### Frontend không gọi SLM

**Check**: Terminal Frontend có log này không?
```
[App] Using SLM for RAG mode chat
[App] RAG session data: { caseLength: 123, standardLength: 456 }
```

**Nếu KHÔNG**: Session data không được cache
→ Check `ragService.ts` → `generateCase()` có cache không

**Nếu CÓ**: SLM server không chạy
→ Check http://localhost:8002/health

### Response quá chậm

CPU mode: 5-10s mỗi response
→ **Solution**: Dùng GPU hoặc giảm `max_new_tokens` trong `model_loader.py`

---

## 📊 Performance

| Mode | Hardware | Response Time |
|------|----------|---------------|
| SLM (CPU) | 8 cores | 5-10s |
| SLM (GPU) | RTX 3060 | 1-2s |
| Gemini API | N/A | 2-3s |

---

## 🔗 Files Changed

### New Files:
- `slm_server/slm_api.py` - FastAPI server
- `slm_server/model_loader.py` - Load LLaMA + LoRA
- `slm_server/requirements.txt` - Dependencies
- `slm_server/start_slm_server.bat` - Startup script
- `services/slmService.ts` - Frontend service

### Modified Files:
- `App.tsx` - Check RAG mode → call SLM
- `services/ragService.ts` - Cache session data
- `rag_project/api_server_fastapi.py` - Return standard in response

---

## ✅ Checklist Hoàn Tất

- [x] SLM server code
- [x] Model loader với streaming
- [x] Frontend slmService
- [x] App.tsx integration
- [x] Backend API update
- [x] Session cache mechanism
- [x] Documentation

---

## 🎉 Ready to Use!

Chạy 3 terminals:
1. `python rag_project/api_server_fastapi.py` (port 8001)
2. `python slm_server/slm_api.py` (port 8002)
3. `npm run dev` (port 3000)

→ Hệ thống hoàn chỉnh với SLM cho RAG mode! 🚀
