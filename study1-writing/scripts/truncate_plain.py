"""
6521 — 截掉 plain 模式输出里"文章写完以后模型继续写的无关内容"

plain（续写式）prompt 下，模型写完信常常不停，接着编新的指令、评价、改写版或对方的回信，
一直写到 512 token。stop_strings 拦不住这些（开头五花八门），所以事后截断：

- 让 Claude 逐字抄出"文章本身的最后 15 个词"，代码在原文里找到这段并截断。
  Claude 只负责定位，不改写任何文字；找不到就保留原文并标记 trunc_ok=False，需要人工看。
- Δt 不用重算：因果模型里前缀的 Δt 就是全文 Δt 的前 k 个值，
  所以按截断后的字符长度直接截 tokens_B / delta_B 即可（tokens_B 拼起来正好等于 y_B）。
- 原始输出保留在 y_A_raw / y_B_raw / y_C_raw 里。

用法（在 code/ 目录下）：
    python scripts/truncate_plain.py --inp results/instruct_plain_8b.jsonl --out results/instruct_plain_8b_trunc.jsonl
支持断点续跑（按 idx 跳过已写入的）。
"""

import argparse
import json
import os
import re
import time

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-sonnet-5-5"
CONDS = ["A", "B", "C"]

PROMPT = """Below is the output of a language model that was asked to complete this writing task:

Task: {x}

The output starts with the requested piece of writing. After that piece ends, the model may have kept going with unrelated text, such as new instructions, an evaluation or rubric, a revised version, or a reply from another person.

Output:
<<<
{y}
>>>

Copy the LAST 15 WORDS of the requested piece of writing exactly as they appear in the output (same spelling, punctuation and placeholders such as [Your Name]). For a letter or email, these words end with the sign-off and the name or placeholder under it. If the whole output is the requested piece, copy the last 15 words of the output.
Reply with only those words, nothing else."""


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ask_last_words(client, x, y, retries=3):
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=2000,
                messages=[{"role": "user", "content": PROMPT.format(x=x, y=y)}],
            )
            for block in resp.content:
                if block.type == "text":
                    return block.text.strip()
            return None
        except anthropic.APIError as e:
            print("  API error:", e)
            time.sleep(5 * (attempt + 1))
    return None


def find_end(y, last_words):
    """返回文章结束位置（字符下标）；找不到返回 None。
    按词匹配、词之间允许任意空白（换行 / 多个空格），取第一次出现的位置。"""
    if not last_words:
        return None
    words = last_words.strip().strip('"').split()
    # 词数从多到少试：Claude 偶尔会多抄或少抄一两个词
    for n in range(len(words), 4, -1):
        pattern = r"\s+".join(re.escape(w) for w in words[-n:])
        m = re.search(pattern, y)
        if m:
            return m.end()
    return None


def cut_tokens(tokens, deltas, n_chars):
    s, k = 0, 0
    for t in tokens:
        if s >= n_chars:
            break
        s += len(t)
        k += 1
    return tokens[:k], deltas[:k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", required=True)
    parser.add_argument("--data", default="data/examples_reviewed.jsonl")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    client = anthropic.Anthropic()
    rows = load_jsonl(args.inp)
    examples = load_jsonl(args.data)

    done = set()
    if os.path.exists(args.out):
        done = {r["idx"] for r in load_jsonl(args.out)}

    with open(args.out, "a", encoding="utf-8") as f:
        for r in rows:
            if r["idx"] in done:
                continue
            x = examples[r["idx"]]["x"]
            info = []
            for k in CONDS:
                y = r["y_" + k]
                end = find_end(y, ask_last_words(client, x, y))
                r["y_" + k + "_raw"] = y
                r["trunc_ok_" + k] = end is not None
                if end is not None:
                    r["y_" + k] = y[:end].rstrip()
                info.append(f"{k} {len(y.split())}→{len(r['y_' + k].split())}" + ("" if end is not None else " ⚠未找到"))

            if r.get("tokens_B") is not None:
                r["tokens_B"], r["delta_B"] = cut_tokens(r["tokens_B"], r["delta_B"], len(r["y_B"]))

            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"idx {r['idx']:>2}: " + "  ".join(info))


if __name__ == "__main__":
    main()
