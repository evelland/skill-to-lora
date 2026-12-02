# Evaluation: how do we know specialization helped?

**Working narrow baseline:** `skill2lora/core.py` compares no-skill, full-skill and adapter outputs using exact JSON on synthetic triage tasks.

Future independent evaluation: real agent tool-use and final task outcomes, unseen source groups, counterfactual pairs, regressions, failures/abstentions, latency, dollar cost and amortization. The evaluator must not use training labels as trusted ground truth. Use sealed test sets and consistent model revisions/cost methodology across alternatives.
