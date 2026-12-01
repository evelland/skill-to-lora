"""Simple one-module CLI: python -m skill2lora ..."""
import argparse
import json
from pathlib import Path
from . import fixture, core

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_SKILL = "skills/inbox-triage/SKILL.md"


def main():
    p = argparse.ArgumentParser(description="Small, honest Skill-to-LoRA proof of concept")
    sub = p.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate-demo", help="Generate known-answer synthetic train/test examples")
    gen.add_argument("--out", default="runs/demo/data")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--train-per-family", type=int, default=20)
    gen.add_argument("--test-per-family", type=int, default=6)

    dist = sub.add_parser("distill", help="Generate unverified teacher demonstrations from your SKILL.md and prompts")
    dist.add_argument("--skill", required=True)
    dist.add_argument("--prompts", required=True, help="JSONL rows with {id,prompt}; use a separate held-out test")
    dist.add_argument("--out", required=True)
    dist.add_argument("--model", default=DEFAULT_MODEL)
    dist.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    dist.add_argument("--max-new-tokens", type=int, default=96)

    train = sub.add_parser("train", help="Train a LoRA adapter on response-labelled JSONL")
    train.add_argument("--data", default="runs/demo/data/train.jsonl")
    train.add_argument("--out", default="runs/demo/adapter")
    train.add_argument("--model", default=DEFAULT_MODEL)
    train.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    train.add_argument("--steps", type=int, default=60)
    train.add_argument("--grad-accum", type=int, default=4)
    train.add_argument("--lr", type=float, default=2e-4)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-length", type=int, default=512)

    ev = sub.add_parser("evaluate", help="Compare no skill, full skill and adapter on unseen rows")
    ev.add_argument("--test", default="runs/demo/data/test.jsonl")
    ev.add_argument("--skill", default=DEFAULT_SKILL)
    ev.add_argument("--adapter", default="runs/demo/adapter")
    ev.add_argument("--out", default="runs/demo/comparison.json")
    ev.add_argument("--model", default=DEFAULT_MODEL)
    ev.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    ev.add_argument("--max-new-tokens", type=int, default=96)

    report = sub.add_parser("report", help="Render a Markdown summary of a completed evaluation")
    report.add_argument("--comparison", default="runs/demo/comparison.json")
    report.add_argument("--out", default="runs/demo/report.md")

    args = p.parse_args()
    if args.command == "generate-demo":
        print(json.dumps(fixture.write(args.out, args.seed, args.train_per_family, args.test_per_family), indent=2))
    elif args.command == "distill":
        print(f"Wrote {core.distill(args.prompts, args.skill, args.model, args.out, args.device, args.max_new_tokens)} unverified teacher demonstrations")
    elif args.command == "train":
        print(json.dumps(core.train(args.data, args.model, args.out, args.device, args.seed,
                                    args.steps, args.lr, args.grad_accum, args.max_length), indent=2))
    elif args.command == "report":
        dest = Path(args.out)
        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite report: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(core.markdown_report(json.loads(Path(args.comparison).read_text())))
        print(f"Wrote {dest}")
    elif args.command == "evaluate":
        report = core.evaluate(args.test, args.skill, args.model, args.adapter, args.out,
                               args.device, args.max_new_tokens)
        print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
