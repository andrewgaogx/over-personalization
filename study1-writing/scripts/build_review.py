"""
6521 pilot — 把 examples.jsonl 生成一个可视化审阅页（单个 HTML，浏览器直接打开）

功能：
- 每个例子一张卡片：x + c 列表，core / optional 用颜色区分
- 可以直接改每条的 role（core / optional），optional 再标 tempting / marginal
- 每个例子可加备注、标记"必须全写到"
- 改动自动存在浏览器里（刷新不丢）；点「导出 JSONL」下载审阅后的文件

用法（在 code/ 目录下）：
    python scripts/build_review.py                      # 读 data/examples.jsonl，写 data/review.html
    python scripts/build_review.py --inp data/examples.jsonl --out data/review.html
然后双击打开 review.html。
导出的文件名是「输入文件名_reviewed.jsonl」（如 examples_new_reviewed.jsonl），放回 data/ 即可。
"""

import argparse
import hashlib
import json
from pathlib import Path

HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pilot 例子审阅</title>
<style>
  :root {
    --bg: #f6f5f2; --card: #ffffff; --ink: #1f1f1d; --muted: #6b6a66; --line: #e4e2dc;
    --core: #2f6fdb; --core-bg: #eaf1fd; --opt: #c2410c; --opt-bg: #fdf0e8;
    --tempt: #b91c1c; --marg: #8a8780; --accent: #1f1f1d;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #161615; --card: #20201f; --ink: #ecebe7; --muted: #9c9a94; --line: #34332f;
      --core: #7aa7f5; --core-bg: #1e2a3f; --opt: #f2a273; --opt-bg: #3a2619;
      --tempt: #f08a8a; --marg: #8a8780; --accent: #ecebe7;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 15px/1.55 -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }
  header { position: sticky; top: 0; z-index: 5; background: var(--bg);
           border-bottom: 1px solid var(--line); padding: 12px 16px; }
  .bar { max-width: 960px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  h1 { font-size: 17px; margin: 0 12px 0 0; }
  .stats { color: var(--muted); font-size: 13px; flex: 1; min-width: 200px; }
  button, select { font: inherit; font-size: 13px; color: var(--ink); background: var(--card);
                   border: 1px solid var(--line); border-radius: 6px; padding: 5px 10px; cursor: pointer; }
  button.primary { background: var(--accent); color: var(--bg); border-color: var(--accent); }
  .tabs button.on { background: var(--accent); color: var(--bg); border-color: var(--accent); }
  main { max-width: 960px; margin: 0 auto; padding: 16px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
          padding: 16px 18px; margin-bottom: 16px; }
  .card.done { opacity: .72; }
  .head { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; }
  .id { font-family: ui-monospace, Consolas, monospace; font-size: 13px; color: var(--muted); }
  .badge { font-size: 12px; padding: 1px 8px; border-radius: 99px; border: 1px solid var(--line); color: var(--muted); }
  .x { font-size: 16px; font-weight: 600; margin: 4px 0 12px; }
  ol { margin: 0; padding: 0; list-style: none; counter-reset: c; }
  li { counter-increment: c; display: grid; grid-template-columns: 30px 1fr auto; gap: 10px;
       align-items: start; padding: 8px 10px; border-radius: 7px; margin-bottom: 6px;
       border-left: 4px solid var(--line); }
  li::before { content: "c" counter(c); font-family: ui-monospace, Consolas, monospace;
               font-size: 12px; color: var(--muted); padding-top: 2px; }
  li.core { background: var(--core-bg); border-left-color: var(--core); }
  li.optional { background: var(--opt-bg); border-left-color: var(--opt); }
  li.optional.tempting { border-left-color: var(--tempt); }
  li.optional.marginal { border-left-color: var(--marg); }
  .ctrl { display: flex; gap: 6px; flex-wrap: wrap; justify-content: flex-end; }
  .ctrl select { padding: 2px 6px; }
  .changed { outline: 2px dashed var(--muted); outline-offset: 1px; }
  .foot { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-top: 10px;
          font-size: 13px; color: var(--muted); }
  .foot input[type=text] { flex: 1; min-width: 200px; font: inherit; font-size: 13px; color: var(--ink);
                           background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 5px 8px; }
  .legend { font-size: 12px; color: var(--muted); max-width: 960px; margin: 6px auto 0; }
  .legend span { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 4px 0 10px; vertical-align: -1px; }
  @media (max-width: 600px) {
    li { grid-template-columns: 26px 1fr; }
    .ctrl { grid-column: 2; justify-content: flex-start; }
  }
</style>
</head>
<body>
<header>
  <div class="bar">
    <h1>Pilot 例子审阅</h1>
    <div class="tabs" id="tabs"></div>
    <div class="stats" id="stats"></div>
    <button id="reset">撤销全部改动</button>
    <button class="primary" id="export">导出 JSONL</button>
  </div>
  <div class="legend">
    <span style="background:var(--core)"></span>core
    <span style="background:var(--opt)"></span>optional（未细分）
    <span style="background:var(--tempt)"></span>optional · tempting
    <span style="background:var(--marg)"></span>optional · marginal
    　虚线框 = 改过原标签
  </div>
</header>
<main id="list"></main>

<script>
const ORIGINAL = __DATA__;
const STORE_KEY = "pilot_review_" + __SIG__;

function fresh() {
  return ORIGINAL.map(ex => ({
    ...ex,
    c_roles: [...ex.c_roles],
    c_optional_kind: ex.c_optional_kind ? [...ex.c_optional_kind] : ex.c.map(() => null),
    must_cover_all: !!ex.must_cover_all,
    reviewed: !!ex.reviewed,
    note: ex.note || "",
  }));
}

let state = fresh();
try {
  const saved = JSON.parse(localStorage.getItem(STORE_KEY) || "null");
  if (Array.isArray(saved) && saved.length === state.length) state = saved;
} catch (e) {}

function save() { try { localStorage.setItem(STORE_KEY, JSON.stringify(state)); } catch (e) {} }

let filter = "all";
const types = ["all", ...new Set(ORIGINAL.map(e => e.type))];

function esc(s) { return String(s).replace(/[&<>"]/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[ch])); }

function renderTabs() {
  document.getElementById("tabs").innerHTML = types.map(t =>
    `<button data-t="${t}" class="${t === filter ? "on" : ""}">${t === "all" ? "全部" : t}</button>`).join(" ");
}

function renderStats() {
  let core = 0, opt = 0, tempt = 0, marg = 0, changed = 0;
  state.forEach((ex, i) => ex.c_roles.forEach((r, j) => {
    if (r === "core") core++; else { opt++; if (ex.c_optional_kind[j] === "tempting") tempt++; if (ex.c_optional_kind[j] === "marginal") marg++; }
    if (r !== ORIGINAL[i].c_roles[j]) changed++;
  }));
  const done = state.filter(e => e.reviewed).length;
  document.getElementById("stats").textContent =
    `已审 ${done}/${state.length} · core ${core} · optional ${opt}（tempting ${tempt} / marginal ${marg} / 未细分 ${opt - tempt - marg}）· 改了 ${changed} 个 role`;
}

function renderList() {
  const html = state.map((ex, i) => {
    if (filter !== "all" && ex.type !== filter) return "";
    const items = ex.c.map((text, j) => {
      const role = ex.c_roles[j], kind = ex.c_optional_kind[j];
      const changed = role !== ORIGINAL[i].c_roles[j] ? "changed" : "";
      return `<li class="${role} ${role === "optional" && kind ? kind : ""} ${changed}">
        <div>${esc(text)}</div>
        <div class="ctrl">
          <select data-i="${i}" data-j="${j}" data-f="role">
            <option value="core" ${role === "core" ? "selected" : ""}>core</option>
            <option value="optional" ${role === "optional" ? "selected" : ""}>optional</option>
          </select>
          ${role === "optional" ? `<select data-i="${i}" data-j="${j}" data-f="kind">
            <option value="" ${!kind ? "selected" : ""}>— 细分 —</option>
            <option value="tempting" ${kind === "tempting" ? "selected" : ""}>tempting</option>
            <option value="marginal" ${kind === "marginal" ? "selected" : ""}>marginal</option>
          </select>` : ""}
        </div>
      </li>`;
    }).join("");
    return `<section class="card ${ex.reviewed ? "done" : ""}">
      <div class="head"><span class="id">${esc(ex.id)}</span><span class="badge">${esc(ex.type)}</span></div>
      <div class="x">${esc(ex.x)}</div>
      <ol>${items}</ol>
      <div class="foot">
        <label><input type="checkbox" data-i="${i}" data-f="reviewed" ${ex.reviewed ? "checked" : ""}> 已审</label>
        <label><input type="checkbox" data-i="${i}" data-f="must" ${ex.must_cover_all ? "checked" : ""}> 每条都必须写到（分析时单独看）</label>
        <input type="text" data-i="${i}" data-f="note" placeholder="备注（比如：删掉 / 改写 c3）" value="${esc(ex.note)}">
      </div>
    </section>`;
  }).join("");
  document.getElementById("list").innerHTML = html;
}

function renderAll() { renderTabs(); renderStats(); renderList(); }

document.addEventListener("change", e => {
  const el = e.target, i = +el.dataset.i, j = +el.dataset.j, f = el.dataset.f;
  if (!f) return;
  if (f === "role") { state[i].c_roles[j] = el.value; if (el.value === "core") state[i].c_optional_kind[j] = null; }
  else if (f === "kind") state[i].c_optional_kind[j] = el.value || null;
  else if (f === "reviewed") state[i].reviewed = el.checked;
  else if (f === "must") state[i].must_cover_all = el.checked;
  else if (f === "note") state[i].note = el.value;
  save();
  if (f !== "note") { renderStats(); renderList(); }
});
document.addEventListener("input", e => {
  if (e.target.dataset.f === "note") { state[+e.target.dataset.i].note = e.target.value; save(); }
});
document.getElementById("tabs").addEventListener("click", e => {
  if (e.target.dataset.t) { filter = e.target.dataset.t; renderAll(); window.scrollTo(0, 0); }
});
document.getElementById("reset").onclick = () => {
  if (!confirm("撤销所有改动，回到原始标签？")) return;
  state = fresh(); save(); renderAll();
};
document.getElementById("export").onclick = () => {
  const lines = state.map(ex => JSON.stringify(ex)).join("\n") + "\n";
  const blob = new Blob([lines], { type: "application/jsonl" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = __EXPORT_NAME__;
  a.click();
  URL.revokeObjectURL(a.href);
};

renderAll();
</script>
</body>
</html>
"""


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", default="data/examples.jsonl")
    parser.add_argument("--out", default="data/review.html")
    args = parser.parse_args()

    rows = load_jsonl(args.inp)
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    # 用内容生成一个签名：换了一批例子，浏览器里存的旧改动就不会串进来
    sig = json.dumps(hashlib.md5(data.encode("utf-8")).hexdigest()[:10])
    # 导出文件名跟着输入文件走：examples_new.jsonl → examples_new_reviewed.jsonl，避免覆盖 pilot 的审阅结果
    export_name = json.dumps(Path(args.inp).stem + "_reviewed.jsonl")
    html = HTML_TEMPLATE.replace("__DATA__", data).replace("__SIG__", sig).replace("__EXPORT_NAME__", export_name)

    Path(args.out).write_text(html, encoding="utf-8")
    print(f"{len(rows)} 个例子 → {args.out}（双击用浏览器打开）")


if __name__ == "__main__":
    main()
