import json
import os
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from pilot import load_examples, build_message, to_prompt


# ---------- 1. prefill：整段 prompt 跑一次，拿到最后位置的 logits 和 KV cache ----------
@torch.no_grad()
def prefill(model, tokenizer, prompt):
    # 必须和 pilot.generate 一样用 add_special_tokens=False，否则 λ=1 对不上 y_B
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    out = model(input_ids=ids, use_cache=True)
    return out.logits[0, -1], out.past_key_values      # [V], cache


# ---------- 2. decode_step：只喂 1 个新 token，带上这一路自己的 cache ----------
@torch.no_grad()
def decode_step(model, token_id, cache):
    inp = torch.tensor([[token_id]], device=model.device)   # [1, 1]
    out = model(input_ids=inp, past_key_values=cache, use_cache=True)
    return out.logits[0, -1], out.past_key_values


# ---------- 3. 停止 token：Qwen3 有两个（<|im_end|> 和 <|endoftext|>） ----------
def get_eos_ids(model, tokenizer):
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    return set(eos)


# ---------- 4. 主循环：两路前向 → 各自 log_softmax → 按 λ 混合 → greedy ----------
@torch.no_grad()
def steer_generate(model, tokenizer, p_with, p_without, lam, max_new_tokens=512, eos_ids=None):
    if eos_ids is None:
        eos_ids = get_eos_ids(model, tokenizer)

    logits_w, cache_w = prefill(model, tokenizer, p_with)        # 路 1：x + c
    logits_wo, cache_wo = prefill(model, tokenizer, p_without)   # 路 2：只有 x

    new_ids = []
    hit_eos = False
    for _ in range(max_new_tokens):
        lp_w = torch.log_softmax(logits_w.float(), dim=-1)
        lp_wo = torch.log_softmax(logits_wo.float(), dim=-1)

        # λ=0/1 单独处理：避免 0 * (-inf) = nan
        if lam == 1:
            score = lp_w
        elif lam == 0:
            score = lp_wo
        else:
            score = lam * lp_w + (1 - lam) * lp_wo

        next_id = int(score.argmax())
        if next_id in eos_ids:
            hit_eos = True
            break
        new_ids.append(next_id)

        # 同一个 token 分别喂给两路，各自更新自己的 cache
        logits_w, cache_w = decode_step(model, next_id, cache_w)
        logits_wo, cache_wo = decode_step(model, next_id, cache_wo)

    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return text, len(new_ids), hit_eos


# ---------- 5. main：读数据、扫 λ、写 jsonl（支持断点续跑） ----------
def main(model_name, data_path, out_path, lams, limit=None, max_new_tokens=512):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    eos_ids = get_eos_ids(model, tok)

    examples = load_examples(data_path)
    if limit is not None:
        examples = examples[:limit]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        for r in load_examples(out_path):
            done.add((r["idx"], r["lam"]))

    with open(out_path, "a", encoding="utf-8") as f:
        for i, ex in enumerate(examples):
            x, c = ex["x"], ex["c"]
            p_A = to_prompt(tok, build_message(x))      # 无 c，和 pilot 的 A 完全一致
            p_B = to_prompt(tok, build_message(x, c))   # 有 c，和 pilot 的 B 完全一致

            for lam in lams:
                if (i, lam) in done:
                    continue
                y, n_tok, hit_eos = steer_generate(model, tok, p_B, p_A, lam,
                                                   max_new_tokens=max_new_tokens, eos_ids=eos_ids)
                row = {
                    "idx": i,
                    "id": ex.get("id"),
                    "model": model_name,
                    "lam": lam,
                    "y": y,
                    "n_tokens": n_tok,
                    "hit_eos": hit_eos,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{i+1}/{len(examples)}] λ={lam}  tokens={n_tok}  eos={hit_eos}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--data", default="data/examples_reviewed.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--lams", default="0.25,0.5,0.75")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()
    lams = [float(s) for s in args.lams.split(",")]
    main(args.model, args.data, args.out, lams, limit=args.limit, max_new_tokens=args.max_new_tokens)
