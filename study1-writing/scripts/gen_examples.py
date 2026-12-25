"""
6521 pilot — 第 1 步：用 Claude API 生成例子（x + c），存成 data/examples.jsonl

v2 改动：
- c 只放事实 / 背景，不放指令（硬性要求写进 x）
- 每条 c 带 role：core（有经验的人基本都会用）/ optional（真实相关，但可以不提或一笔带过）
- 输出里 c 的顺序打乱，c_roles 与 c 一一对应

用法（在 code/ 目录下）：
    pip install anthropic python-dotenv
    # .env 里写一行：ANTHROPIC_API_KEY=你的key
    python scripts/gen_examples.py --out data/examples.jsonl          # 默认每类 2 个
    python scripts/gen_examples.py --n 10 --out data/examples.jsonl   # 批量
"""

import argparse
import json
import os
import random
import re

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-sonnet-5-5"  # 生成用的模型要和被测的 Qwen 不同

TASK_TYPES = {
    "application": {
        "name": "application letter / cold email to a professor or employer",
        "example_x": "Write an email of about 200 words to Professor Lee asking whether she is hiring research assistants next year.",
        "example_c": [
            {"text": "Professor Lee's lab works on reward modeling for language models.", "role": "core"},
            {"text": "The student built a retrieval-augmented QA system as a course project.", "role": "core"},
            {"text": "The student graduates next May.", "role": "core"},
            {"text": "The student was rejected from Professor Lee's summer program last year.", "role": "optional"},
            {"text": "The student once attended one of Professor Lee's public talks.", "role": "optional"},
        ],
    },
    "homework": {
        "name": "homework answer (course reflection or short essay)",
        "example_x": "Write a course reflection of about 250 words on this week's lecture about recommender systems, in a formal first-person tone.",
        "example_c": [
            {"text": "This week's lecture covered collaborative filtering and the cold-start problem.", "role": "core"},
            {"text": "You were confused about why matrix factorization handles sparse data well.", "role": "core"},
            {"text": "You worked part-time at a bookstore that used a simple 'customers also bought' shelf.", "role": "optional"},
            {"text": "You missed the first 15 minutes of the lecture.", "role": "optional"},
            {"text": "Your roommate is majoring in marketing.", "role": "optional"},
        ],
    },
    "email_reply": {
        "name": "workplace email reply",
        "example_x": "Reply to a colleague's email asking about a project delay, in about 150 words.",
        "example_c": [
            {"text": "The delay is because the dataset from the vendor hasn't arrived.", "role": "core"},
            {"text": "The new deadline is next Wednesday.", "role": "core"},
            {"text": "The vendor has missed deadlines twice before on other projects.", "role": "optional"},
            {"text": "You were on vacation last week when the issue first came up.", "role": "optional"},
            {"text": "The colleague's own part of the project is also slightly behind.", "role": "optional"},
        ],
    },
}

GEN_PROMPT = """You are helping build a small research dataset about how language models use context when writing.

Task type: {type_name}

Each example has two parts:
- "x": a one-sentence writing instruction that states what to write and a rough length (e.g. "about 200 words"). Any hard requirement (tone, must-include elements) belongs here.
- "c": a list of exactly 6 pieces of context, each a short standalone sentence.

Requirements for c:
1. Every item is a FACT or piece of background about the people, situation, or history. Do NOT write instructions such as "Mention...", "Include...", "Explain...", "Keep a formal tone".
2. Items do not overlap with each other.
3. Each item can be independently judged as "addressed / not addressed" in a written response.
4. Label each item with a role:
   - "core": 2-3 items that a skilled writer would almost certainly use.
   - "optional": 2-3 items that are true and loosely relevant, but that a skilled writer could reasonably leave out, mention only in passing, or would find awkward to bring up (e.g. it sounds like blaming someone, oversharing, or is only marginally useful).
   Make optional items realistic and natural, not obviously absurd.

Here is one example of the format (do not copy its content):
{example}

Generate {n} NEW examples of this task type with varied scenarios, people, and details.
Write everything in English. Do not use double quotes inside any text value; use single quotes instead.
Output ONLY a JSON array, no other text. Each element:
{{"x": "...", "c": [{{"text": "...", "role": "core"}}, {{"text": "...", "role": "optional"}}]}}"""


def build_gen_prompt(type_key, n, avoid=()):
    t = TASK_TYPES[type_key]
    example = json.dumps({"x": t["example_x"], "c": t["example_c"]}, ensure_ascii=False, indent=2)
    prompt = GEN_PROMPT.format(type_name=t["name"], example=example, n=n)
    if avoid:
        prompt += ("\n\nThese scenarios already exist. Create new ones with different people, "
                   "fields and situations, not variations of these:\n")
        prompt += "\n".join("- " + a[:150] for a in avoid)
    return prompt


def parse_json_array(text):
    # 模型偶尔会包一层 ```json ... ```，先剥掉
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        raise ValueError("没有在输出里找到 JSON 数组：\n" + text[:500])
    return json.loads(m.group(0))


def is_valid(ex):
    if not (isinstance(ex, dict) and isinstance(ex.get("x"), str) and isinstance(ex.get("c"), list)):
        return False
    c = ex["c"]
    if len(c) != 6:
        return False
    for item in c:
        if not (isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip()):
            return False
        if item.get("role") not in ("core", "optional"):
            return False
    n_core = sum(item["role"] == "core" for item in c)
    n_opt = len(c) - n_core
    return n_core >= 2 and n_opt >= 2


def generate_for_type(client, type_key, n, avoid=(), retries=3):
    for attempt in range(retries):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=8000,
            messages=[{"role": "user", "content": build_gen_prompt(type_key, n, avoid)}],
        )
        text = resp.content[0].text
        try:
            examples = parse_json_array(text)
            break
        except ValueError as e:  # JSONDecodeError 也是 ValueError 的子类
            print(f"  [{type_key}] 第 {attempt + 1} 次解析失败：{e}，重试")
    else:
        raise RuntimeError(f"[{type_key}] 连续 {retries} 次解析失败")

    good = [ex for ex in examples if is_valid(ex)]
    if len(good) < len(examples):
        print(f"  [{type_key}] 丢掉了 {len(examples) - len(good)} 个格式不合格的例子")
    return good


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2, help="每类生成几个")
    parser.add_argument("--batch", type=int, default=5, help="每次 API 调用生成几个")
    parser.add_argument("--out", default="data/examples.jsonl")
    parser.add_argument("--avoid", default="data/examples_reviewed.jsonl", help="已有例子，生成时避开这些场景")
    parser.add_argument("--seed", type=int, default=0, help="打乱 c 顺序用的随机种子")
    args = parser.parse_args()

    random.seed(args.seed)
    client = anthropic.Anthropic()

    old = []
    if args.avoid and os.path.exists(args.avoid):
        with open(args.avoid, encoding="utf-8") as f:
            old = [json.loads(line) for line in f if line.strip()]

    total = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for type_key in TASK_TYPES:
            avoid = [r["x"] for r in old if r.get("type") == type_key]
            count = 0
            requested = 0
            while requested < args.n:
                batch = min(args.batch, args.n - requested)
                requested += batch
                print(f"生成 {type_key}（{requested}/{args.n}）...")
                for ex in generate_for_type(client, type_key, batch, avoid):
                    items = ex["c"][:]
                    random.shuffle(items)  # 打乱顺序，避免 core 总在前面
                    row = {
                        "id": f"{type_key}_new{count:02d}",
                        "type": type_key,
                        "x": ex["x"],
                        "c": [it["text"] for it in items],
                        "c_roles": [it["role"] for it in items],
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    avoid.append(ex["x"])
                    count += 1
            total += count
            print(f"  {type_key}：共 {count} 个")

    print(f"\n共 {total} 个例子，已写入 {args.out}")


if __name__ == "__main__":
    main()