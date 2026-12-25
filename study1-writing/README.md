# When Context Becomes Content: Over-Personalization in LLM Writing

Code and data for the CSE 6521 final report (Andrew Gao).

## Setup

```
pip install -r requirements.txt
```

Generation (`pilot.py`, `steer.py`) needs a GPU; the reported runs used one RTX 4090 with PyTorch 2.6.
Scripts that call the Anthropic API (`gen_examples.py`, `judge.py`, `truncate_plain.py`) need a `.env` file in `study1-writing/` with:

```
ANTHROPIC_API_KEY=...
```

Run every command from the `study1-writing/` directory.

## Reproducing the tables and figures (no GPU or API needed)

All generated outputs and judge labels are included in `results/`.

| Report item | Command |
|---|---|
| Table 2 (RQ1) | `python scripts/analyze_rq1.py` |
| Condition D selection and leakage, task-by-task comparison with B | `python scripts/analyze_judge.py results/judge_8b.jsonl results/pilot_8b.jsonl data/examples_reviewed.jsonl` |
| RQ2 numbers (base vs. instruct) | `python scripts/analyze_base.py` |
| Figure 2 (RQ3) and the numbers in Section 5.3 | `python scripts/plot_steer.py --out results/fig_steer.pdf` |
| Judge vs. human agreement (kappa, confusion matrix) | `python scripts/kappa.py` |

`analyze_rq1.py`, `analyze_base.py` and `plot_steer.py` all pool items across tasks and compute 95% confidence intervals by resampling tasks (2,000 bootstrap samples, seed 0).

## Rerunning the full pipeline

1. **Data.** The 30 reviewed tasks are in `data/examples_reviewed.jsonl`. `scripts/gen_examples.py` generates new tasks with Claude, and `scripts/build_review.py` builds the HTML page used for manual review.
2. **Main experiment (conditions A–D).**
   `python scripts/pilot.py --model Qwen/Qwen3-8B --mode chat --out results/pilot_8b.jsonl`
3. **Base vs. instruct (continuation prompt, conditions A–C).**
   ```
   python scripts/pilot.py --model Qwen/Qwen3-8B-Base --mode plain --out results/base_8b.jsonl
   python scripts/pilot.py --model Qwen/Qwen3-8B --mode plain --out results/instruct_plain_8b.jsonl
   python scripts/truncate_plain.py --inp results/base_8b.jsonl --out results/base_8b_trunc.jsonl
   python scripts/truncate_plain.py --inp results/instruct_plain_8b.jsonl --out results/instruct_plain_8b_trunc.jsonl
   ```
4. **λ steering.**
   ```
   python scripts/steer.py --out results/steer_8b.jsonl --lams 0.25,0.5,0.75
   ```
   Correctness check (λ = 0 and 1 must reproduce conditions A and B exactly):
   ```
   python scripts/steer.py --out results/steer_check.jsonl --lams 0,1 --limit 5
   python scripts/check_steer.py --steer results/steer_check.jsonl
   ```
5. **Judge.** Label each generation file:
   ```
   python scripts/judge.py --results results/pilot_8b.jsonl --out results/judge_8b.jsonl
   python scripts/judge.py --results results/base_8b_trunc.jsonl --out results/judge_base_8b_trunc.jsonl
   python scripts/judge.py --results results/instruct_plain_8b_trunc.jsonl --out results/judge_instruct_plain_8b_trunc.jsonl
   python scripts/judge.py --results results/steer_8b.jsonl --out results/judge_steer_8b.jsonl
   ```
   Outputs that fail to parse twice are skipped; rerunning the same command fills them in.
6. **Human validation.** `python scripts/build_blind.py` writes `results/blind.html`; labels saved from that page go to `results/human_labels.json`, and `scripts/kappa.py` compares them with the judge.

All generation uses greedy decoding, so steps 2–4 are deterministic for a given model and library version.
