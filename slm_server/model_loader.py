"""
Model Loader for LLaMA 3.2 1B + LoRA Adapter
Loads the finetuned SLM for patient conversation
"""
import os
import sys
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

class SLMModelLoader:
    def __init__(self, adapter_path: str = None):
        """
        Initialize and load the SLM model
        
        Args:
            adapter_path: Path to the LoRA adapter folder
        """
        if adapter_path is None:
            # Default to parent_bot_ft in project root
            adapter_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), 
                "parent_bot_ft"
            )
        
        self.adapter_path = adapter_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"[SLM] Loading model on device: {self.device}")
        print(f"[SLM] Adapter path: {self.adapter_path}")
        
        self.tokenizer = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load base model + LoRA adapter"""
        try:
            print("[SLM] Step 1: Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.adapter_path,
                trust_remote_code=True
            )
            
            print("[SLM] Step 2: Loading base model...")
            if self.device == "cuda":
                # GPU: Use 4-bit quantization
                print("[SLM] Using 4-bit quantization (GPU mode)")
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16
                )
                base_model = AutoModelForCausalLM.from_pretrained(
                    "unsloth/llama-3.2-1b-instruct",  # Regular model for GPU
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True
                )
            else:
                # CPU: Use full precision (no 4-bit on CPU due to compatibility issues)
                print("[SLM] Using full precision (CPU mode)")
                base_model = AutoModelForCausalLM.from_pretrained(
                    "unsloth/llama-3.2-1b-instruct",  # Regular model, not 4-bit variant
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True
                )
            
            print("[SLM] Step 3: Loading LoRA adapter...")
            self.model = PeftModel.from_pretrained(
                base_model,
                self.adapter_path
            )
            
            # Set to eval mode
            self.model.eval()
            
            print("[SLM] ✓ Model loaded successfully!")
            if self.device == "cuda":
                print(f"[SLM] Model size: ~600MB (4-bit quantized)")
            else:
                print(f"[SLM] Model size: ~2.5GB (full precision)")
            print(f"[SLM] Ready for inference!")
            
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def format_chat_prompt(self, case: str, standard: str, messages: list) -> str:
        """
        Format messages using Llama 3.2 chat template
        
        Args:
            case: Patient case description
            standard: Standard medical answer
            messages: Chat history [{"role": "user/assistant", "content": "..."}]
        
        Returns:
            Formatted prompt string
        """
        # Build system prompt with case + standard
        system_prompt = f"""Bạn là MẸ/BA của bệnh nhi đang đưa con đến khám bệnh.

TÌNH HUỐNG HIỆN TẠI:
{case}

THÔNG TIN Y HỌC (chỉ để bạn tham khảo, ĐỪNG nói ra):
{standard}

VAI TRÒ CỦA BẠN:
- Bạn là người nhà (mẹ/ba), KHÔNG phải bác sĩ
- Bạn CHỈ mô tả triệu chứng con bạn đang có
- ĐỪNG BAO GIỜ nói: "bác sĩ cho biết", "bác sĩ đánh giá", "theo y học"

CÁCH TRẢ LỜI:
- Ngắn gọn, đời thường: "Dạ bé sốt từ sáng nay ạ", "Bé khóc nhiều lắm bác sĩ"
- CHỈ nói những gì bạn QUAN SÁT được: "bé thở nhanh", "da tái", "không chịu ăn"
- Thể hiện lo lắng: "Em lo lắm ạ", "Không biết sao nữa bác sĩ ơi"
- ĐỪNG phân tích y học: ❌ "triệu chứng chính", ❌ "đánh giá", ❌ "chẩn đoán"

VÍ DỤ TỐT:
Bác sĩ: "Bé sốt từ bao giờ?"
Bạn: "Dạ từ tối qua ạ, sốt cao lắm, em đo được 39 độ"

VÍ DỤ XẤU:
❌ "Bé sốt cao, bác sĩ đánh giá là triệu chứng chính"
✅ "Dạ bé sốt cao từ tối qua ạ, em lo lắm"

HÃY TRẢ LỜI NHƯ MỘT NGƯỜI MẸ LO LẮNG, KHÔNG PHẢI BÁC SĨ!"""

        # Build messages with system prompt
        formatted_messages = [
            {"role": "system", "content": system_prompt}
        ]
        formatted_messages.extend(messages)
        
        # Use tokenizer's chat template
        prompt = self.tokenizer.apply_chat_template(
            formatted_messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        return prompt
    
    def generate(
        self, 
        prompt: str, 
        max_new_tokens: int = 256,
        temperature: float = 0.85,  # Increased for more natural responses
        top_p: float = 0.9,
        stream: bool = False
    ):
        """
        Generate response from model
        
        Args:
            prompt: Formatted prompt string
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            stream: Enable streaming
        
        Returns:
            Generator yielding tokens if stream=True, else full response
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        if stream:
            # Streaming generation
            from transformers import TextIteratorStreamer
            from threading import Thread
            
            streamer = TextIteratorStreamer(
                self.tokenizer, 
                skip_prompt=True, 
                skip_special_tokens=True
            )
            
            generation_kwargs = dict(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                streamer=streamer,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            # Run generation in separate thread
            thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
            thread.start()
            
            # Yield tokens as they come
            for new_text in streamer:
                yield new_text
            
            thread.join()
        else:
            # Non-streaming generation
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode and return
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            )
            return response


# Test function
if __name__ == "__main__":
    print("=" * 80)
    print("Testing SLM Model Loader")
    print("=" * 80)
    
    loader = SLMModelLoader()
    
    # Test case
    case = "Bé Minh 3 tuổi nhà chị Lan, bé bị sốt cao 39 độ từ 2 ngày nay, ho có đờm"
    standard = "Lâm sàng: Sốt cao, ho có đờm, ran ẩm 2 bên phổi. Chẩn đoán: Viêm phổi"
    messages = [
        {"role": "user", "content": "Bé sốt từ bao giờ?"}
    ]
    
    print("\n[TEST] Generating response...")
    prompt = loader.format_chat_prompt(case, standard, messages)
    
    # Test streaming
    print("\n[RESPONSE]")
    full_response = ""
    for token in loader.generate(prompt, max_new_tokens=100, temperature=0.7, stream=True):
        print(token, end="", flush=True)
        full_response += token
    
    print("\n\n" + "=" * 80)
