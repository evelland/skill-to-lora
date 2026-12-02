# Original synthetic Qwen inbox-triage demo

The original code under `skill2lora/{core.py,fixture.py,__main__.py}` and `scripts/demo.sh` is **not moved or rewritten** by the platform refactor.

Pipeline: deterministic known-answer synthetic inbox messages → Qwen2.5-0.5B LoRA → compare base, full-SKILL.md prompting, and adapter without skill text → exact JSON evaluation report. It is a reproducible smoke benchmark, **not** proof of general skill internalization.

```bash
python3 -m venv .venv
source .venv/bin/activate
# Intel Mac: python -m pip install -e ".[teacher-intel]"
# Apple Silicon/Linux: python -m pip install -e ".[teacher]"
python -m unittest discover -s tests -v
python -m skill2lora generate-demo
python -m skill2lora train --device auto --steps 60
python -m skill2lora evaluate --device auto
python -m skill2lora report
```

`bash scripts/demo.sh` automates the original run, downloads model weights and may be expensive on CPU. Do not run it in CI or in a teammate's shared environment without an explicit compute plan. Local generated outputs go in `runs/` and should not be committed. Keep the original skill at `skills/inbox-triage/SKILL.md`.
