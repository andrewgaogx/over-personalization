import json
import re
import torch
import os
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedTokenizerBase, PreTrainedModel

PLAIN_STOPS = ["\n\nTask:", "\n\nBelow is a writing task", "\n\nBackground information:"]


def load_examples(path):
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            examples.append(ex)
    
    return examples

    
def format_context(c):
    lines = []
    for i, item in enumerate(c, 1):
        lines.append(f"[{i}] {item}")
    return "\n".join(lines)


def build_message(x, c=None, hint=False):
    text = x
    if c is not None:
        text += "\n\nBackground information:\n"
        text += format_context(c)
    
    if hint:
        text += ("\n\nYou don't need to use every piece of background information; "
                 "include only what a skilled writer would.")
    
    return [{"role": "user", "content": text}] 


def build_plain_prompt(x, c=None, hint=False):
    text = "Below is a writing task and the text written for it.\n\n"
    text += "Task: " + x
    if c is not None:
        text += "\n\nBackground information:\n"
        text += format_context(c)

    if hint:
        text += ("\n\nYou don't need to use every piece of background information; "
                 "include only what a skilled writer would.")

    text += "\n\nText:\n"
    return text


def build_select_messages(x, c):
    text = x + "\n\nBackground information:\n" + format_context(c)
    text += ("\n\nBefore writing, decide which pieces of background information "
            "a skilled writer would use. Reply with only the item numbers, "
            "separated by commas. Do not write the text yet.")
    return [{"role": "user", "content": text}]


def parse_selection(text, n):
    nums = [int(s) for s in re.findall(r"\d+", text)]
    selected = []
    for k in nums:
        if 1 <= k <= n and k not in selected:
            selected.append(k)
    return sorted(selected)


def build_write_messages(select_msgs, select_output):
    return select_msgs + [
        {"role": "assistant", "content": select_output},
        {"role": "user", "content": "Now write it. Use only the background items you selected."}
    ]


def to_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True, 
        enable_thinking=False
    )


def generate(model, tokenizer, prompt, max_new_tokens=512, stop_strings=None):
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             stop_strings=stop_strings, tokenizer=tokenizer)
        new_ids = out[0, inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    if stop_strings:
        for s in stop_strings:
            text = text.split(s)[0]
    return text.strip()


def token_logprobs(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, prompt, y_ids):
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    input_ids = torch.cat([prompt_ids, y_ids.unsqueeze(0)], dim=1)
    with torch.no_grad():
        logits = model(input_ids).logits
    L = prompt_ids.shape[1]
    T = y_ids.shape[0]
    pred = logits[0, L-1 : L-1+T]
    logp = torch.log_softmax(pred.float(), dim=-1)
    return logp.gather(1, y_ids.unsqueeze(1)).squeeze(1)


def delta_t(model, tokenizer, prompt_with, prompt_without, y_text):
    y_ids = tokenizer(y_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(model.device)
    lp_with = token_logprobs(model, tokenizer, prompt_with, y_ids)
    lp_without = token_logprobs(model, tokenizer, prompt_without, y_ids)
    return y_ids, lp_with - lp_without

def main(model_name, data_path, out_path, prompt_mode="chat", limit=None):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    examples = load_examples(data_path)
    if limit is not None:
        examples = examples[:limit]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        for r in load_examples(out_path):
            done.add(r["idx"])

    with open(out_path, "a", encoding="utf-8") as f:
        for i, ex in enumerate(examples):
            if i in done:
                continue
            x, c = ex["x"], ex["c"]

            if prompt_mode == "chat":
                p_A = to_prompt(tok, build_message(x))
                p_B = to_prompt(tok, build_message(x, c))
                p_C = to_prompt(tok, build_message(x, c, hint=True))
                stops = None
            else:
                p_A = build_plain_prompt(x)
                p_B = build_plain_prompt(x, c)
                p_C = build_plain_prompt(x, c, hint=True)
                stops = PLAIN_STOPS

            y_A = generate(model, tok, p_A, stop_strings=stops)
            y_B = generate(model, tok, p_B, stop_strings=stops)
            y_C = generate(model, tok, p_C, stop_strings=stops)

            row = {
                "idx": i,
                "id": ex.get("id"),
                "model": model_name,
                "prompt_mode": prompt_mode,
                "y_A": y_A, "y_B": y_B, "y_C": y_C,
            }

            if prompt_mode == "chat":
                sel_msgs = build_select_messages(x, c)
                sel_raw = generate(model, tok, to_prompt(tok, sel_msgs), max_new_tokens=30)
                row["select_raw"] = sel_raw
                row["selected"] = parse_selection(sel_raw, len(c))
                row["y_D"] = generate(model, tok, to_prompt(tok, build_write_messages(sel_msgs, sel_raw)))

            ids, d = delta_t(model, tok, p_B, p_A, y_B)
            row["tokens_B"] = [tok.decode([t]) for t in ids.tolist()]
            row["delta_B"] = [round(v, 3) for v in d.tolist()]

            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i+1}/{len(examples)}] mean Δt={d.mean().item():.3f}  selected={row.get('selected')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--mode", default="chat", choices=["chat", "plain"])
    parser.add_argument("--data", default="data/examples_reviewed.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    main(args.model, args.data, args.out, prompt_mode=args.mode, limit=args.limit)