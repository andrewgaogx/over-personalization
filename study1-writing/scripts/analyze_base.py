"""RQ2：base vs. instruct（同一个续写式 prompt）的 core / optional 使用率，以及配对 bootstrap 的差值 CI。

口径和报告其他地方一致：按条目汇总，按任务重采样（2000 次）做 95% CI。
只比较两个模型都有 judge 结果的任务（配对）。

用法（在 code/ 目录下）：
    python scripts/analyze_base.py \
        --base results/judge_base_8b_trunc.jsonl \
        --instruct results/judge_instruct_plain_8b_trunc.jsonl \
        --data data/examples_reviewed.jsonl
"""
import argparse
import json
import random


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def counts(rows, examples, cond, role):
    """{idx: (被用到的条数, 该角色的总条数)}"""
    d = {}
    for r in rows:
        if r["cond"] != cond:
            continue
        roles = examples[r["idx"]]["c_roles"]
        labs = [lab for lab, x in zip(r["labels"], roles) if x == role]
        if labs:
            d[r["idx"]] = (sum(lab > 0 for lab in labs), len(labs))
    return d


def pooled(d, ids):
    return sum(d[i][0] for i in ids) / sum(d[i][1] for i in ids)


def main(args):
    examples = load_jsonl(args.data)
    base = load_jsonl(args.base)
    inst = load_jsonl(args.instruct)

    for cond in ["A", "B", "C"]:
        print(f"===== 条件 {cond} =====")
        for role in ["core", "optional"]:
            b = counts(base, examples, cond, role)
            i = counts(inst, examples, cond, role)
            ids = sorted(set(b) & set(i))
            rng = random.Random(args.seed)
            diffs = []
            for _ in range(args.n_boot):
                s = [rng.choice(ids) for _ in ids]
                diffs.append(pooled(i, s) - pooled(b, s))
            diffs.sort()
            lo = diffs[int(0.025 * args.n_boot)]
            hi = diffs[int(0.975 * args.n_boot) - 1]
            print(f"{role:<9} n={len(ids):>2}  base {pooled(b, ids):.3f}  instruct {pooled(i, ids):.3f}  "
                  f"diff {pooled(i, ids) - pooled(b, ids):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="results/judge_base_8b_trunc.jsonl")
    p.add_argument("--instruct", default="results/judge_instruct_plain_8b_trunc.jsonl")
    p.add_argument("--data", default="data/examples_reviewed.jsonl")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
