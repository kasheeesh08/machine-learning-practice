"""Compare how LoRA rank changes the number of trainable parameters."""
from transformers import AutoModelForCausalLM
from peft import LoraConfig, TaskType, get_peft_model

MODEL_NAME = "gpt2"
for rank in (1, 2, 4, 8, 16, 32):
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.0,
        target_modules=["c_attn"],
        fan_in_fan_out=True,
    )
    model = get_peft_model(base, config)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"rank={rank:2d} | trainable={trainable:>9,} "
        f"| total={total:>10,} | share={100 * trainable / total:.4f}%"
    )
    del model, base
