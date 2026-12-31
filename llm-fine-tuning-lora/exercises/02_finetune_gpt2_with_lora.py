"""Fine-tune GPT-2 with LoRA on a tiny illustrative text dataset.

This is a learning demo, not a useful production fine-tuning dataset.
"""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model

MODEL_NAME = "gpt2"
OUTPUT_DIR = "llm-fine-tuning-lora-output"
TEXTS = [
    "Question: What is machine learning? Answer: Machine learning is a field of AI that learns patterns from data.",
    "Question: What is supervised learning? Answer: Supervised learning trains on examples with known target labels.",
    "Question: What is overfitting? Answer: Overfitting happens when a model memorizes training data and generalizes poorly.",
    "Question: What is a neural network? Answer: A neural network is a model made of connected computational layers.",
    "Question: What is an optimizer? Answer: An optimizer updates model parameters to reduce the training loss.",
    "Question: What is an embedding? Answer: An embedding represents an item as a vector of numbers.",
]

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["c_attn"],
    fan_in_fan_out=True,
)
model = get_peft_model(model, config).to(device)
model.print_trainable_parameters()

encoded = tokenizer(
    TEXTS, padding=True, truncation=True, max_length=96, return_tensors="pt"
)
input_ids = encoded["input_ids"].to(device)
attention_mask = encoded["attention_mask"].to(device)
labels = input_ids.clone()
labels[attention_mask == 0] = -100

optimizer = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad), lr=2e-4
)
model.train()
for step in range(60):
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    loss = outputs.loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (step + 1) % 10 == 0:
        print(f"Step {step + 1:02d}/60 | loss: {loss.item():.4f}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\nLoRA adapter and tokenizer saved to: {OUTPUT_DIR}")
