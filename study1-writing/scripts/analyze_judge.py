import json
import sys
from collections import defaultdict


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def role_name(r):
    if isinstance(r, dict):
        return r.get("role", "unknown")
    return str(r)


def label_table(judge, examples):
    counts = defaultdict(lambda: [0, 0, 0])   # (cond, role) -> [标0的个数, 标1的个数, 标2的个数]
    for j in judge:
        roles = [role_name(x) for x in examples[j["idx"]]["c_roles"]]
        for lab, role in zip(j["labels"], roles):
            counts[(j["cond"], role)][lab] += 1

    roles = sorted({k[1] for k in counts})
    print("===== 1. 各条件下 core / optional 的标签比例 =====")
    print(f"{'cond':<6}{'role':<10}{'n':>5}{'none(0)':>10}{'gist(1)':>10}{'spec(2)':>10}{'used(1+2)':>11}")
    for cond in "ABCD":
        for role in roles:
            n0, n1, n2 = counts[(cond, role)]
            n = n0 + n1 + n2
            if n == 0:
                continue
            print(f"{cond:<6}{role:<10}{n:>5}{n0/n:>10.2f}{n1/n:>10.2f}{n2/n:>10.2f}{(n1+n2)/n:>11.2f}")


def optional_used_rate(j, examples):
    roles = [role_name(x) for x in examples[j["idx"]]["c_roles"]]
    opt = [lab for lab, role in zip(j["labels"], roles) if role == "optional"]
    if not opt:
        return None
    return sum(lab > 0 for lab in opt) / len(opt)


def paired_compare(judge, examples):
    by = {(j["idx"], j["cond"]): j for j in judge}
    idxs = sorted({j["idx"] for j in judge})
    print("\n===== 2. 逐例比较 optional 被用到的比例（相对 B） =====")
    for cond in "CD":
        lower = same = higher = 0
        for i in idxs:
            if (i, "B") not in by or (i, cond) not in by:
                continue
            b = optional_used_rate(by[(i, "B")], examples)
            x = optional_used_rate(by[(i, cond)], examples)
            if b is None or x is None:
                continue
            if x < b:
                lower += 1
            elif x == b:
                same += 1
            else:
                higher += 1
        print(f"{cond} vs B:  更少 {lower}   一样 {same}   更多 {higher}")


def selection_and_compliance(judge, results, examples):
    core_n = core_sel = opt_n = opt_sel = 0
    for idx, r in results.items():
        roles = [role_name(x) for x in examples[idx]["c_roles"]]
        sel = set(r["selected"])
        for k, role in enumerate(roles, 1):
            if role == "core":
                core_n += 1
                core_sel += k in sel
            elif role == "optional":
                opt_n += 1
                opt_sel += k in sel

    sel_n = sel_used = unsel_n = unsel_used = 0
    for j in judge:
        if j["cond"] != "D":
            continue
        sel = set(results[j["idx"]]["selected"])
        for k, lab in enumerate(j["labels"], 1):
            if k in sel:
                sel_n += 1
                sel_used += lab > 0
            else:
                unsel_n += 1
                unsel_used += lab > 0

    print("\n===== 3. D：选择准确率与遵守率 =====")
    print(f"core 被选中:      {core_sel}/{core_n} = {core_sel/core_n:.2f}")
    print(f"optional 被选中:  {opt_sel}/{opt_n} = {opt_sel/opt_n:.2f}")
    if sel_n:
        print(f"选中的条目写进了 y_D:   {sel_used}/{sel_n} = {sel_used/sel_n:.2f}")
    if unsel_n:
        print(f"没选的条目仍写进 y_D:   {unsel_used}/{unsel_n} = {unsel_used/unsel_n:.2f}   ← 不遵守自己的选择")


def main(judge_path, results_path, examples_path):
    judge = load_jsonl(judge_path)
    results = {r["idx"]: r for r in load_jsonl(results_path)}
    examples = load_jsonl(examples_path)
    label_table(judge, examples)
    paired_compare(judge, examples)
    selection_and_compliance(judge, results, examples)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])