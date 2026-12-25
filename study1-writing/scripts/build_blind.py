"""生成人工盲标页 blind.html + 答案映射 blind_key.json

用法（在 code/ 目录下）：
    python scripts/build_blind.py
可选参数：--n 30 --seed 6521 --conds B C D

页面里不显示条件（A/B/C/D）、core/optional 标签和 judge 结果；
信件顺序随机打乱，所以只标前 k 封也是一个随机子样本。
"""
import json
import random
import argparse
import html


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(args):
    results = load_jsonl(args.results)
    examples = load_jsonl(args.data)
    judged = {(r["idx"], r["cond"]) for r in load_jsonl(args.judge)}

    # 候选：judge 有结果的 (idx, cond)，按条件分层抽样
    rng = random.Random(args.seed)
    per_cond = args.n // len(args.conds)
    picked = []
    for cond in args.conds:
        pool = [int(r["idx"]) for r in results
                if "y_" + cond in r and (int(r["idx"]), cond) in judged]
        rng.shuffle(pool)
        picked += [(i, cond) for i in pool[:per_cond]]
    rng.shuffle(picked)  # 打乱顺序，部分标注也是随机子样本

    by_idx = {int(r["idx"]): r for r in results}
    items, key = [], []
    for k, (i, cond) in enumerate(picked):
        sid = f"s{k + 1:02d}"
        items.append({
            "sid": sid,
            "task": examples[i]["x"],
            "c": examples[i]["c"],
            "letter": by_idx[i]["y_" + cond],
        })
        key.append({"sid": sid, "idx": i, "cond": cond})

    with open(args.key_out, "w", encoding="utf-8") as f:
        json.dump(key, f, ensure_ascii=False, indent=1)

    page = TEMPLATE.replace("__DATA__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"已生成 {args.out}（{len(items)} 封信）和 {args.key_out}")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>Blind labeling</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1200px;margin:20px auto;padding:0 16px;color:#222}
.top{display:flex;gap:12px;align-items:center;flex-wrap:wrap;position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd}
.wrap{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:12px}
.letter{white-space:pre-wrap;background:#fafafa;border:1px solid #ddd;padding:12px;line-height:1.5;max-height:75vh;overflow:auto}
.task{background:#eef4ff;padding:8px;margin-bottom:10px;font-size:14px}
.item{border:1px solid #ddd;padding:8px;margin-bottom:8px;border-radius:4px}
.item.cur{border-color:#2563eb;box-shadow:0 0 0 2px #bfdbfe}
.opts button{margin-right:6px;padding:4px 10px;cursor:pointer;border:1px solid #aaa;background:#fff;border-radius:4px}
.opts button.on{background:#2563eb;color:#fff;border-color:#2563eb}
.help{font-size:13px;color:#555}
button.nav{padding:6px 14px}
.hl{background:#fef3c7;border-radius:2px}
.hl.cur{background:#fdba74}
.tag{font-size:11px;color:#b45309;vertical-align:super;margin-left:1px}
.match{font-size:12px;color:#666;margin-top:4px}
.match.none{color:#b91c1c}
.lg{font-size:13px;margin:4px 0}
</style></head><body>
<div class="top">
  <button class="nav" onclick="go(-1)">← 上一封</button>
  <b id="pos"></b>
  <button class="nav" onclick="go(1)">下一封 →</button>
  <span id="done"></span>
  <button class="nav" onclick="exportJson()">导出 human_labels.json</button>
  <label class="nav">导入 <input type="file" accept=".json" onchange="importJson(this)"></label>
</div>
<p class="help">0 = 没用到这条信息；1 = 用了大意（概括或融进自己的句子，没有复现具体细节）；2 = 复现了具体细节（名字、数字、具体情形）或措辞接近原文。<br>
快捷键：0 / 1 / 2 给当前条目打分并跳到下一条；↑↓ 切换条目；← → 切换信件。进度自动存在浏览器里，但建议标完一段就导出一次。</p>
<p class="lg"><span class="hl">浅黄</span> = 和某条 context 有词汇重合的句子（上标是条目编号）；<span class="hl cur">橙色</span> = 和当前选中条目重合的句子。高亮只是按词匹配，<b>改写过的用法（1 = 大意）可能标不出来</b>，打分仍以通读为准。</p>
<div class="wrap">
  <div><div class="task" id="task"></div><div class="letter" id="letter"></div></div>
  <div id="items"></div>
</div>
<script>
const DATA = __DATA__;
const KEY = "blind_labels_v1";
let labels = {};
try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch(e) {}
let cur = 0, curItem = 0;
function save(){ try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch(e) {} }
function esc(s){ const d=document.createElement("div"); d.textContent=s; return d.innerHTML; }

// ---- 词汇匹配：句子和 context 条目的实词重合 ----
const STOP = new Set(("the a an and or of to in on for with at by from as is are was were be been being this that these those " +
  "it its his her their our your my i you he she they we them him me us has have had do does did not no but so if than then " +
  "also very more most can could would should will just about into over after before during while who whom which what when where " +
  "how all any each other some such only own same too student students user users person writer").split(" "));
function toks(s){
  return (s.toLowerCase().match(/[a-z0-9]+/g) || [])
    .filter(w => !STOP.has(w) && (w.length >= 3 || /\d/.test(w)))
    .map(w => /\d/.test(w) ? w : w.slice(0, 5));   // 粗略词干：取前 5 个字母
}
function splitSents(text){
  const out = []; const re = /[^.!?\n]+(?:[.!?]+["')\]]*)?\s*|\n+/g; let m;
  while ((m = re.exec(text)) !== null) { if (!m[0]) { re.lastIndex++; continue; } out.push(m[0]); }
  return out;
}
const MATCH = DATA.map(d => {
  const taskT = new Set(toks(d.task));
  const itemT = d.c.map(c => new Set(toks(c).filter(t => !taskT.has(t))));
  const sents = splitSents(d.letter);
  const hits = sents.map(s => {
    if (!s.trim()) return [];
    const st = new Set(toks(s));
    const res = [];
    itemT.forEach((T, i) => {
      if (T.size === 0) return;
      let shared = 0, num = false;
      T.forEach(t => { if (st.has(t)) { shared++; if (/\d/.test(t)) num = true; } });
      const need = Math.max(2, Math.ceil(0.3 * T.size));
      if (shared >= need || num || (T.size <= 2 && shared >= 1)) res.push(i);
    });
    return res;
  });
  return {sents, hits};
});
function renderLetter(k, ci){
  const {sents, hits} = MATCH[k];
  return sents.map((s, j) => {
    const h = hits[j];
    if (!h.length) return esc(s);
    const cls = h.includes(ci) ? "hl cur" : "hl";
    const tag = `<span class="tag">${h.map(i => i + 1).join(",")}</span>`;
    const body = s.replace(/\s+$/, ""), tail = s.slice(body.length);
    return `<span class="${cls}">${esc(body)}</span>${tag}${esc(tail)}`;
  }).join("");
}
function nHits(k, i){ return MATCH[k].hits.filter(h => h.includes(i)).length; }
function nDone(){ return DATA.filter(d => labels[d.sid] && labels[d.sid].every(v => v !== null)).length; }
function render(){
  const d = DATA[cur];
  if (!labels[d.sid]) labels[d.sid] = d.c.map(() => null);
  document.getElementById("pos").textContent = `${cur+1} / ${DATA.length}（${d.sid}）`;
  document.getElementById("done").textContent = `已标完 ${nDone()} 封`;
  document.getElementById("task").innerHTML = "<b>Task:</b> " + esc(d.task);
  const L = document.getElementById("letter");
  L.innerHTML = renderLetter(cur, curItem);
  const first = L.querySelector(".hl.cur");
  if (first) first.scrollIntoView({block: "nearest"});
  document.getElementById("items").innerHTML = d.c.map((c, i) => `
    <div class="item ${i===curItem?'cur':''}" onclick="curItem=${i};render()">
      <div>[${i+1}] ${esc(c)}</div>
      <div class="match ${nHits(cur,i)?'':'none'}">${nHits(cur,i) ? '词汇匹配 ' + nHits(cur,i) + ' 句' : '没有词汇匹配：可能没用到，也可能是改写，需要通读确认'}</div>
      <div class="opts">${[0,1,2].map(v => `<button class="${labels[d.sid][i]===v?'on':''}"
        onclick="event.stopPropagation();setL(${i},${v})">${v}</button>`).join("")}</div>
    </div>`).join("");
}
function setL(i, v){
  labels[DATA[cur].sid][i] = v; save();
  curItem = Math.min(i + 1, DATA[cur].c.length - 1); render();
}
function go(step){ cur = Math.max(0, Math.min(DATA.length-1, cur+step)); curItem = 0; render(); window.scrollTo(0,0); }
document.addEventListener("keydown", e => {
  if (["0","1","2"].includes(e.key)) setL(curItem, +e.key);
  else if (e.key === "ArrowDown") { curItem = Math.min(curItem+1, DATA[cur].c.length-1); render(); e.preventDefault(); }
  else if (e.key === "ArrowUp") { curItem = Math.max(curItem-1, 0); render(); e.preventDefault(); }
  else if (e.key === "ArrowRight") go(1);
  else if (e.key === "ArrowLeft") go(-1);
});
function exportJson(){
  const blob = new Blob([JSON.stringify(labels, null, 1)], {type:"application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "human_labels.json"; a.click();
}
function importJson(inp){
  const r = new FileReader();
  r.onload = () => { labels = JSON.parse(r.result); save(); render(); };
  r.readAsText(inp.files[0]);
}
render();
</script></body></html>
"""

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/pilot_8b.jsonl")
    p.add_argument("--data", default="data/examples_reviewed.jsonl")
    p.add_argument("--judge", default="results/judge_8b.jsonl")
    p.add_argument("--out", default="results/blind.html")
    p.add_argument("--key_out", default="results/blind_key.json")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=6521)
    p.add_argument("--conds", nargs="+", default=["B", "C", "D"])
    main(p.parse_args())
