"""Compare trainable parameter counts for a base GPT-2 model and a LoRA model."""
from transformers import AutoModelForCausalLM
from peft import LoraConfig, TaskType, get_peft_model

MODEL_NAME = "gpt2"

def report(model, label):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{label}")
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Trainable percentage: {100 * trainable / total:.4f}%")

base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
report(base_model, "Base GPT-2 (all parameters trainable)")

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["c_attn"],
    fan_in_fan_out=True,  # GPT-2 uses Conv1D projection layers.
)
lora_model = get_peft_model(base_model, config)
lora_model.print_trainable_parameters()
report(lora_model, "GPT-2 with LoRA (only adapter parameters trainable)")
