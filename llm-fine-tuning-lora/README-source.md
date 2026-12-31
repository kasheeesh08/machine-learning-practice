# Topic notes

This folder is an additional hands-on module on parameter-efficient fine-tuning of causal language models. It is not an official folder from the supplied CampusX archive.

The exercises use GPT-2 and PEFT's LoRA implementation. GPT-2's attention projections use Conv1D layers, so the LoRA configuration sets `fan_in_fan_out=True`. The small hardcoded dataset is illustrative only; it is not suitable for evaluating real task performance. QLoRA, quantized training, and large-scale instruction tuning are not implemented here.
