# CLI — terminal experience

The original CLI `python -m skill2lora` remains unchanged for `generate-demo`, `distill`, `train`, `evaluate`, and `report`.

New local preview commands:

```bash
python -m skill2lora.platform.cli inspect skills/inbox-triage/SKILL.md
python -m skill2lora.platform.cli preview skills/inbox-triage/SKILL.md
python -m skill2lora.platform.cli preview --harness "Route urgent user reports to a human."
python -m skill2lora.platform.cli serve
```

These only inspect source and preview steps; none start a training job. Future commands should use the same service/job contract as the website.
