# LLM Fine-Tuning and LoRA

This is an **additional practice topic** after the topics available in the CampusX source archive. It is not an official CampusX source folder.

## Exercises

1. `01_compare_full_finetuning_and_lora.py` — compare trainable parameter counts.
2. `02_finetune_gpt2_with_lora.py` — train LoRA adapters on a tiny illustrative dataset.
3. `03_load_lora_adapter_and_generate.py` — reload the saved adapter and generate text.
4. `04_experiment_with_lora_rank.py` — compare trainable parameter counts across LoRA ranks.

## Setup

Activate the repository's existing `.venv`, then install:

```powershell
python -m pip install torch transformers peft
```

The scripts download GPT-2 from Hugging Face on first run. Internet access and disk space are required. CPU training may be slow. A CUDA GPU is helpful but not required for this small demonstration.

## Run order

Run exercise 02 before exercise 03 because exercise 03 loads the adapter saved by exercise 02.

```powershell
python .\llm-fine-tuning-lora\exercises\01_compare_full_finetuning_and_lora.py
python .\llm-fine-tuning-lora\exercises\02_finetune_gpt2_with_lora.py
python .\llm-fine-tuning-lora\exercises\03_load_lora_adapter_and_generate.py
python .\llm-fine-tuning-lora\exercises\04_experiment_with_lora_rank.py
```

Exercise 02 writes its adapter files to `llm-fine-tuning-lora-output` in the current working directory. Do not commit that generated model folder unless you intentionally want to version model artifacts.

## Concepts

- **Fine-tuning:** continuing model training on a task- or domain-specific dataset.
- **Full fine-tuning:** updating all model parameters.
- **PEFT:** parameter-efficient fine-tuning; updates a small subset of parameters or adds small trainable modules.
- **LoRA:** freezes the original weights and learns low-rank update matrices.
- **Rank (r):** controls the capacity/size of the LoRA update.
- **Adapter:** the small set of learned parameters that can be saved separately from the base model.

The embedded dataset is intentionally tiny and only demonstrates the workflow. It is not sufficient to produce a reliable domain assistant. The exercises demonstrate LoRA mechanics, not production-quality instruction tuning or QLoRA.
