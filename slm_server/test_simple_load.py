"""
Simple Model Loader - No 4-bit quantization for easier testing
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

print("Loading tokenizer...")
adapter_path = r"D:\chatbot_med\medchat\huy_chabot\parent_bot_ft"
tokenizer = AutoTokenizer.from_pretrained(adapter_path)

print("Loading base model (full precision)...")
base_model = AutoModelForCausalLM.from_pretrained(
    "unsloth/llama-3.2-1b-instruct",  # Regular model, not 4-bit
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

print("✓ Model loaded successfully!")
print(f"Device: {next(model.parameters()).device}")

# Test inference
messages = [
    {"role": "user", "content": "Hello, how are you?"}
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt")

print("\nGenerating response...")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=50)
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"Response: {response}")
