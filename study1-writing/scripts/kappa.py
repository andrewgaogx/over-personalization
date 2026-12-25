"""人工盲标 vs LLM judge 的一致性

用法（在 code/ 目录下）：
    python scripts/kappa.py --human results/human_labels.json
只统计已经标完的信（6 条都打了分），部分标注也能算。

输出：
- 0/1/2 三级的加权 κ（二次权重）和原始一致率
- 二值（用了 vs 没用）的 κ —— 这对应报告里的 optional 使用率
- 按 core / optional 分开的一致率，以及人工 vs judge 算出的 optional 使用率
"""
import json
import argparse
from collections import Counter


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cohen_kappa(a, b, cats, weighted=False):
    n = len(a)
    k = len(cats)
    pos = {c: i for i, c in enumerate(cats)}
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[pos[x]][pos[y]] += 1
    ra = [sum(row) for row in obs]
    cb = [sum(obs[i][j] for i in range(k)) for j in range(k)]

    def w(i, j):
        if weighted:
            return ((i - j) / (k - 1)) ** 2
        return 0.0 if i == j else 1.0

    d_obs = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k)) / n
    d_exp = sum(w(i, j) * ra[i] * cb[j] for i in range(k) for j in range(k)) / (n * n)
    return 1 - d_obs / d_exp if d_exp > 0 else float("nan")


def main(args):
    human = json.load(open(args.human, encoding="utf-8"))
    key = {k["sid"]: k for k in json.load(open(args.key, encoding="utf-8"))}
    judge = {(r["idx"], r["cond"]): r["labels"] for r in load_jsonl(args.judge)}
    examples = load_jsonl(args.data)

    H, J, roles, conds = [], [], [], []
    n_letters = 0
    for sid, hl in human.items():
        if sid not in key or hl is None or any(v is None for v in hl):
            continue
        k = key[sid]
        jl = judge[(k["idx"], k["cond"])]
        n_letters += 1
        H += hl
        J += jl
        roles += examples[k["idx"]]["c_roles"]
        conds += [k["cond"]] * len(hl)

    if n_letters == 0:
        print("还没有标完的信")
        return

    n = len(H)
    print(f"已标完 {n_letters} 封信，{n} 个条目\n")
    print(f"三级（0/1/2）原始一致率: {sum(h == j for h, j in zip(H, J)) / n:.3f}")
    print(f"三级加权 κ（二次）:       {cohen_kappa(H, J, [0, 1, 2], weighted=True):.3f}")
    hb = [int(h > 0) for h in H]
    jb = [int(j > 0) for j in J]
    print(f"二值（用了/没用）一致率:  {sum(h == j for h, j in zip(hb, jb)) / n:.3f}")
    print(f"二值 κ:                   {cohen_kappa(hb, jb, [0, 1]):.3f}\n")

    print("混淆矩阵（行 = 人工，列 = judge）")
    cnt = Counter(zip(H, J))
    print("      J0   J1   J2")
    for h in (0, 1, 2):
        print(f"H{h}  " + " ".join(f"{cnt[(h, j)]:4d}" for j in (0, 1, 2)))
    print()

    for role in ("core", "optional"):
        ids = [i for i, r in enumerate(roles) if r == role]
        if not ids:
            continue
        agree = sum(hb[i] == jb[i] for i in ids) / len(ids)
        h_rate = sum(hb[i] for i in ids) / len(ids)
        j_rate = sum(jb[i] for i in ids) / len(ids)
        print(f"{role:8s} n={len(ids):3d}  二值一致率 {agree:.3f}  使用率 人工 {h_rate:.3f} / judge {j_rate:.3f}")

    print("\n按条件（二值一致率）")
    for c in sorted(set(conds)):
        ids = [i for i, x in enumerate(conds) if x == c]
        print(f"  {c}: {sum(hb[i] == jb[i] for i in ids) / len(ids):.3f}（{len(ids)} 个条目）")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--human", default="results/human_labels.json")
    p.add_argument("--key", default="results/blind_key.json")
    p.add_argument("--judge", default="results/judge_8b.jsonl")
    p.add_argument("--data", default="data/examples_reviewed.jsonl")
    main(p.parse_args())
