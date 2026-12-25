"""RQ1：报告 Table 2 —— 各条件下 core / optional / tempting / marginal 的使用率，以及 optional 的细节率（标签 2）。

口径：按条目汇总，按任务重采样（2000 次）做 95% CI，与 analyze_base.py、plot_steer.py 一致。

用法（在 code/ 目录下）：
    python scripts/analyze_rq1.py
"""
import argparse
import json
import random


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def counts(rows, examples, cond, group, hit_fn):
    """{idx: (命中条数, 该组总条数)}，group 可以是 core / optional / tempting / marginal。"""
    d = {}
    for r in rows:
        if r["cond"] != cond:
            continue
        ex = examples[r["idx"]]
        kinds = ex.get("c_optional_kind") or [None] * len(ex["c_roles"])
        hit = tot = 0
        for lab, role, kind in zip(r["labels"], ex["c_roles"], kinds):
            if group in (role, kind):
                tot += 1
                hit += hit_fn(lab)
        if tot:
            d[r["idx"]] = (hit, tot)
    return d


def pooled_ci(d, n_boot, seed):
    ids = list(d)
    rate = lambda s: sum(d[i][0] for i in s) / sum(d[i][1] for i in s)
    rng = random.Random(seed)
    boots = sorted(rate([rng.choice(ids) for _ in ids]) for _ in range(n_boot))
    return rate(ids), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def main(args):
    examples = load_jsonl(args.data)
    judge = load_jsonl(args.judge)
    used = lambda lab: lab > 0
    specific = lambda lab: lab == 2

    cols = [("core", used), ("optional", used), ("tempting", used), ("marginal", used), ("optional", specific)]
    names = ["core", "optional", "tempting", "marginal", "optional detail"]
    print(f"{'cond':<6}" + "".join(f"{n:>24}" for n in names))
    for cond in "ABCD":
        cells = []
        for group, fn in cols:
            m, lo, hi = pooled_ci(counts(judge, examples, cond, group, fn), args.n_boot, args.seed)
            cells.append(f"{100*m:.1f} [{100*lo:.1f}, {100*hi:.1f}]")
        print(f"{cond:<6}" + "".join(f"{c:>24}" for c in cells))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--judge", default="results/judge_8b.jsonl")
    p.add_argument("--data", default="data/examples_reviewed.jsonl")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
