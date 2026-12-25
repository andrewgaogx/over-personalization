"""检查 steer.py 的正确性：λ=0 必须和 y_A 一字不差，λ=1 必须和 y_B 一字不差。

用法（在 code/ 目录下）：
    python scripts/check_steer.py --pilot results/pilot_8b.jsonl --steer results/steer_8b.jsonl
"""
import json
import argparse


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def first_diff(a, b):
    for k, (ca, cb) in enumerate(zip(a, b)):
        if ca != cb:
            return k
    return min(len(a), len(b)) if len(a) != len(b) else -1


def main(pilot_path, steer_path):
    ref = {r["idx"]: r for r in load_jsonl(pilot_path)}
    rows = [r for r in load_jsonl(steer_path) if r["lam"] in (0.0, 1.0)]
    if not rows:
        print("steer 文件里没有 λ=0 或 λ=1 的行，先用 --lams 0,1 跑一遍。")
        return

    n_ok, n_bad = 0, 0
    for r in sorted(rows, key=lambda r: (r["idx"], r["lam"])):
        key = "y_A" if r["lam"] == 0.0 else "y_B"
        if r["idx"] not in ref:
            print(f"idx {r['idx']}: pilot 文件里没有这一条，跳过")
            continue
        target = ref[r["idx"]][key]
        if r["y"] == target:
            n_ok += 1
            print(f"✅ idx {r['idx']:>2}  λ={r['lam']:<4} == {key}")
        else:
            n_bad += 1
            k = first_diff(r["y"], target)
            print(f"❌ idx {r['idx']:>2}  λ={r['lam']:<4} != {key}  第一个不同字符位置 {k}")
            print(f"   steer: ...{r['y'][max(0, k-40):k+40]!r}")
            print(f"   pilot: ...{target[max(0, k-40):k+40]!r}")

    print(f"\n通过 {n_ok} / {n_ok + n_bad}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", default="results/pilot_8b.jsonl")
    parser.add_argument("--steer", required=True)
    args = parser.parse_args()
    main(args.pilot, args.steer)
