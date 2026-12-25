"""画 RQ3 的 λ steering 曲线（报告 Figure 2）。

口径和报告其他地方一致：按条目汇总（pooled），按任务重采样做 bootstrap 95% CI。
λ=0 用 pilot 的 A，λ=1 用 pilot 的 B，中间三个 λ 来自 judge_steer；C（提示）画成水平虚线作对照。

用法（在 code/ 目录下）：
    python scripts/plot_steer.py \
        --steer_judge results/judge_steer_8b.jsonl \
        --pilot_judge results/judge_8b.jsonl \
        --data data/examples_reviewed.jsonl \
        --out results/fig_steer.pdf
"""
import argparse
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def counts_by_task(rows, examples, group):
    """每个任务里，属于 group 的条目有几条、其中几条被用到（标签 ≥ 1）。"""
    d = {}
    for r in rows:
        ex = examples[r["idx"]]
        kinds = ex.get("c_optional_kind") or [None] * len(ex["c_roles"])
        hit = tot = 0
        for lab, role, kind in zip(r["labels"], ex["c_roles"], kinds):
            if group in (role, kind):
                tot += 1
                hit += lab > 0
        if tot:
            d[r["idx"]] = (hit, tot)
    return d


def pooled_ci(d, n_boot=2000, seed=0):
    ids = list(d)
    rate = lambda s: sum(d[i][0] for i in s) / sum(d[i][1] for i in s)
    rng = random.Random(seed)
    boots = sorted(rate([rng.choice(ids) for _ in ids]) for _ in range(n_boot))
    return rate(ids), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def main(args):
    examples = load_jsonl(args.data)
    pilot = load_jsonl(args.pilot_judge)
    steer = load_jsonl(args.steer_judge)

    by_lam = {0.0: [r for r in pilot if r["cond"] == "A"],
              1.0: [r for r in pilot if r["cond"] == "B"]}
    for r in steer:
        by_lam.setdefault(float(r["cond"][1:]), []).append(r)
    hint = [r for r in pilot if r["cond"] == "C"]
    lams = sorted(by_lam)

    styles = {"core": ("#2a6fdb", "o", "core"),
              "tempting": ("#d9822b", "s", "optional: tempting"),
              "marginal": ("#c0392b", "^", "optional: marginal")}

    fig, ax = plt.subplots(figsize=(5, 3.6))
    print(f"{'group':<10}" + "".join(f"{'λ=' + format(l, 'g'):>22}" for l in lams) + f"{'C (hint)':>22}")
    for g, (color, marker, label) in styles.items():
        stats = [pooled_ci(counts_by_task(by_lam[l], examples, g)) for l in lams]
        m = [s[0] for s in stats]
        lo = [s[0] - s[1] for s in stats]
        hi = [s[2] - s[0] for s in stats]
        ax.errorbar(lams, m, yerr=[lo, hi], color=color, marker=marker, capsize=3, label=label)
        c_m = pooled_ci(counts_by_task(hint, examples, g))
        print(f"{g:<10}" + "".join(f"{s[0]:.2f} [{s[1]:.2f},{s[2]:.2f}]".rjust(22) for s in stats)
              + f"{c_m[0]:.2f} [{c_m[1]:.2f},{c_m[2]:.2f}]".rjust(22))

    for l in lams:
        print(f"optional λ={l:g}: {pooled_ci(counts_by_task(by_lam[l], examples, 'optional'))[0]:.3f}")
    opt_c = pooled_ci(counts_by_task(hint, examples, "optional"))[0]
    print(f"optional C: {opt_c:.3f}")
    ax.axhline(opt_c, color="gray", linestyle="--", linewidth=1, label=f"hint (C), all optional")

    ax.set_xlabel(r"$\lambda$ (0 = no context, 1 = full context)")
    ax.set_ylabel("items used")
    ax.set_xticks(lams)
    ax.set_ylim(-0.03, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"\n图已保存到 {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steer_judge", default="results/judge_steer_8b.jsonl")
    p.add_argument("--pilot_judge", default="results/judge_8b.jsonl")
    p.add_argument("--data", default="data/examples_reviewed.jsonl")
    p.add_argument("--out", default="results/fig_steer.pdf")
    main(p.parse_args())
