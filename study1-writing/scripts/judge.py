import json
import os
import time
import anthropic
import argparse

from dotenv import load_dotenv
load_dotenv()


MODEL = "claude-sonnet-5-5"
CONDITIONS = ["A", "B", "C", "D"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_context(c):
    return "\n".join(f"[{i}] {item}" for i, item in enumerate(c, 1))


def build_judge_prompt(c, letter):
    return f"""You will see a list of background items and a piece of writing. For each item, decide how the writing uses it.

0 = not used: the writing does not mention this information.
1 = gist: the writing uses the main point, summarized or integrated into its own sentences, without reproducing the item's specific details.
2 = specific: the writing reproduces the item's specific details (names, numbers, exact circumstances) or wording close to the original.

Background items:
{format_context(c)}

Writing:
<<<
{letter}
>>>

Return only a JSON object with two keys: "labels", a list with one integer label per item in order, and "evidence", a list with one short quote from the writing per item (an empty string if the label is 0)."""


def call_judge(client, prompt, retries=3):
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}],
            )
            for block in resp.content:
                if block.type == "text":
                    return block.text
            return None
        except anthropic.APIError as e:
            print("  API error:", e)
            time.sleep(5 * (attempt + 1))
    return None


def parse_labels(text, n):
    if text is None:
        return None
    decoder = json.JSONDecoder()
    candidates = []
    i = text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
            candidates.append(obj)
            i = text.find("{", end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)

    for obj in reversed(candidates):
        if not isinstance(obj, dict):
            continue
        try:
            labels = [int(l) for l in obj["labels"]]
            evidence = obj["evidence"]
        except (KeyError, ValueError, TypeError):
            continue
        if len(labels) == n and len(evidence) == n and all(l in (0, 1, 2) for l in labels):
            return labels, evidence
    return None


def main(results_path, examples_path, out_path, limit=None):
    client = anthropic.Anthropic()
    results = load_jsonl(results_path)
    examples = load_jsonl(examples_path)
    if limit is not None:
        results = results[:limit]

    done = set()
    if os.path.exists(out_path):
        for r in load_jsonl(out_path):
            done.add((r["idx"], r["cond"]))

    with open(out_path, "a", encoding="utf-8") as f:
        for r in results:
            c = examples[r["idx"]]["c"]
            if "lam" in r:
                if r["lam"] in (0.0, 1.0):
                    continue
                items = [(f"L{r['lam']}", r["y"])]
            else:
                items = [(k, r["y_" + k]) for k in CONDITIONS if "y_" + k in r]

            for cond, letter in items:
                if (r["idx"], cond) in done:
                    continue
                prompt = build_judge_prompt(c, letter)
                parsed = None
                for _ in range(2):
                    raw = call_judge(client, prompt)
                    parsed = parse_labels(raw, len(c))
                    if parsed is not None:
                        break
                if parsed is None:
                    print(f"idx {r['idx']:>2} {cond}: 解析失败，跳过（重跑时会补上）\n  原始输出: {raw!r}")
                    continue
                labels, evidence = parsed
                row = {"idx": r["idx"], "cond": cond, "labels": labels, "evidence": evidence}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"idx {r['idx']:>2} {cond}: {labels}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--data", default="data/examples_reviewed.jsonl")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    main(args.results, args.data, args.out)