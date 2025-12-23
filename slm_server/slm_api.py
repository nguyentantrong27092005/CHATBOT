"""
FastAPI Server for SLM (Small Language Model)
Serves the finetuned LLaMA 3.2 1B model for patient conversation
Port: 8002
"""
import sys
import io
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import json

# Fix encoding for Vietnamese
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from model_loader import SLMModelLoader

app = FastAPI(
    title="SLM Chat API",
    description="Finetuned LLaMA 3.2 1B for medical patient conversation",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model on startup
print("[*] Initializing SLM model...")
try:
    model_loader = SLMModelLoader()
    print("[OK] SLM model ready!")
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    model_loader = None


# Pydantic models
class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    sessionId: str
    case: str
    standard: str
    messages: List[Message]
    stream: Optional[bool] = True


class ChatResponse(BaseModel):
    response: str
    success: bool


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    ready: bool


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    if model_loader is None:
        return HealthResponse(
            status="error",
            model="LLaMA 3.2 1B + LoRA",
            device="unknown",
            ready=False
        )
    
    return HealthResponse(
        status="healthy",
        model="LLaMA 3.2 1B + LoRA",
        device=model_loader.device,
        ready=True
    )


@app.post("/api/chat")
async def chat_with_slm(request: ChatRequest):
    """
    Chat endpoint with streaming support
    
    Input:
        - sessionId: Session identifier
        - case: Patient case description
        - standard: Standard medical answer
        - messages: Chat history
        - stream: Enable streaming (default: True)
    
    Output:
        - Streaming response or full response
    """
    if model_loader is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        print(f"\n[INFO] Chat request for session: {request.sessionId}")
        print(f"[INFO] Messages count: {len(request.messages)}")
        
        # Format messages
        messages_dict = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        
        # Format prompt with case + standard
        prompt = model_loader.format_chat_prompt(
            case=request.case,
            standard=request.standard,
            messages=messages_dict
        )
        
        print(f"[INFO] Prompt length: {len(prompt)} chars")
        print(f"[INFO] Streaming: {request.stream}")
        
        if request.stream:
            # Streaming response
            def generate_stream():
                try:
                    for token in model_loader.generate(
                        prompt, 
                        max_new_tokens=150,  # Shorter responses
                        temperature=0.85,     # More natural
                        top_p=0.9,
                        stream=True
                    ):
                        # Send as SSE format
                        yield f"data: {json.dumps({'token': token})}\n\n"
                    
                    # Send done signal
                    yield f"data: {json.dumps({'done': True})}\n\n"
                except Exception as e:
                    print(f"[ERROR] Stream generation error: {e}")
                    yield f"data: {json.dumps({'error': str(e)})}\n\n"
            
            return StreamingResponse(
                generate_stream(),
                media_type="text/event-stream"
            )
        else:
            # Non-streaming response
            response = model_loader.generate(
                prompt,
                max_new_tokens=150,
                temperature=0.85,
                top_p=0.9,
                stream=False
            )
            
            print(f"[INFO] Response length: {len(response)} chars")
            
            return ChatResponse(
                response=response,
                success=True
            )
    
    except Exception as e:
        print(f"[ERROR] Chat error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    
    print("=" * 80)
    print("[*] Starting SLM API Server")
    print(f"[*] Server: http://localhost:8002")
    print(f"[*] Health: http://localhost:8002/health")
    print(f"[*] Model: LLaMA 3.2 1B Instruct + LoRA")
    print("=" * 80)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8002,
        log_level="info"
    )
