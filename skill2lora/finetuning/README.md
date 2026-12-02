# Fine-tuning: approved data → compatible adapter

**Working research baseline:** `skill2lora/core.py` trains Qwen2.5-0.5B LoRA with PEFT and supervised response-only loss. **Local, unpublished extensions:** 3B training, shuffled epochs, dev checkpoint selection and improved memory checks.

Only use reviewed, provenance-tracked datasets in end-to-end claims. Record model revision, device, seed, optimizer/LoRA hyperparameters, token window and training/inference costs. Compare results to full-skill and condensed-prompt baselines. Preserve existing commands until the alternative engine passes independent tests.
