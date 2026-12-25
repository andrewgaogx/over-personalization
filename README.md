# Over-Personalization in LLM Writing

When an LLM is given background information about a user, it tends to write all of it into the text. A good human writer selects. This repo measures that gap and looks at where it comes from and whether it can be turned down.

## Study 1: When Context Becomes Content

30 writing tasks (application letters, homework write-ups, email replies), each with six background items labeled *core* or *optional*. An LLM judge, validated against blind human labels (Cohen's κ = 0.76), marks how each item is used in Qwen3-8B's output.

| Condition | Core items used | Optional items used |
|---|---|---|
| No context | 23% | 6% |
| Full context | 99% | 85% |
| Full context + "you don't need to use everything" | 98% | 76% |
| Model selects items first, then writes | 96% | 80% |

**Findings**

- **No sensitivity to relevance.** Clearly irrelevant items are used as often as plausibly useful ones (89% vs. 81%).
- **The model does not follow its own selection.** 67% of the items it chose to leave out still appear in the text.
- **Post-training amplifies the tendency.** Under the same prompt format, the base model uses 66% of optional items and the instruct model 82%.
- **A global knob is not enough.** Mixing next-token predictions with and without context (λ steering) lowers how much context is used, but not which items are used.

![Item usage under λ steering](study1-writing/results/fig_steer.png)

*λ = 0 is no context, λ = 1 is full context. Error bars are 95% bootstrap confidence intervals over tasks.*

**What is implemented**

- `pilot.py`: generation under four prompting conditions, for base and instruct models
- `steer.py`: a custom decoding loop with two forward passes and separate KV caches, checked to reproduce the unsteered outputs exactly at λ = 0 and λ = 1
- `judge.py`, `build_blind.py`, `kappa.py`: LLM judge, blind labeling page, and human agreement
- `analyze_*.py`, `plot_steer.py`: all tables and figures, with task-level bootstrap

## Repository layout

```
study1-writing/
├── README.md     # setup and full reproduction steps
├── scripts/      # generation, steering, judging, analysis
├── data/         # writing tasks and background items
└── results/      # model outputs, judge labels, human labels
```

All outputs and labels are included, so the tables and figures can be reproduced without a GPU or API key:

```
cd study1-writing
pip install -r requirements.txt
python scripts/analyze_rq1.py
python scripts/analyze_base.py
python scripts/plot_steer.py
```

## Author

Andrew Gao, The Ohio State University
