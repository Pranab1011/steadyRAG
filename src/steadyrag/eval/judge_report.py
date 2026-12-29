"""Stage 10 report: one HTML file with the judge's metrics and every reply, filterable.

For each stage 8 reply it shows the question, the reply, the five passages (cited ones
and dataset-labelled relevant ones marked), and the judge's verdict with its claims.
Filters: condition, split, answered or refused, each verdict field, whether a labelled
relevant passage was in the top 5, and free text. Everything is embedded, so the file
opens offline.

Usage:
  python -m steadyrag.eval.judge_report miracl-en --subset subset-100k-sib10-seed0 --answers-tag haiku
  -> reports/stage10_judge_<tag>.html
"""

import argparse
import json
from pathlib import Path

from steadyrag.datasets import REPO_ROOT, dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels
from steadyrag.datasets.topics import load_topics
from steadyrag.embed import read_passages
from steadyrag.eval.split import split_questions
from steadyrag.search.compare import N_TUNE


def build_rows(answers: list[dict], verdicts: dict[str, dict], qrels: dict, tune: set) -> list[dict]:
    rows = []
    for a in answers:
        key = f"{a['condition']}|{a['question_id']}"
        v = verdicts.get(key, {})
        relevant = {d for d, label in qrels.get(a["question_id"], {}).items() if label > 0}
        rows.append({
            "key": key, "condition": a["condition"], "split": "tune" if a["question_id"] in tune else "held-out",
            "question": a["question"], "refused": a.get("refused"), "answer": a.get("answer", ""),
            "citations": a.get("citations") or [], "passages": a["passage_ids"],
            "relevant": [d in relevant for d in a["passage_ids"]], "error": a.get("error") or v.get("error"),
            "answerable": v.get("answerable"), "faithful": v.get("faithful"),
            "citations_correct": v.get("citations_correct"), "claims": v.get("claims") or [],
            "latency_ms": a.get("latency_ms"),
        })
    return rows


def render(title: str, summary: dict, stage8: dict, rows: list[dict], passages: dict) -> str:
    data = json.dumps({"title": title, "summary": summary, "stage8": stage8, "rows": rows, "passages": passages},
                      ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.replace("__TITLE__", title).replace("__DATA__", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--answers-tag", default="")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    base = dataset_dir(args.dataset)
    manifest = load_manifest(args.dataset)
    res = base / "results" / args.subset
    suffix = f"_{args.answers_tag}" if args.answers_tag else ""
    answers = [json.loads(line) for line in open(res / f"stage8_answers{suffix}.jsonl")]
    verdicts = {}
    for line in open(res / f"stage10_judge{suffix}.jsonl"):
        v = json.loads(line)
        verdicts[v["key"]] = v
    summary = json.loads((res / f"stage10_judge{suffix}.json").read_text())
    stage8 = json.loads((res / f"stage8_answers{suffix}.json").read_text())
    qrels = load_qrels(base / manifest["files"]["qrels-dev"]["path"])
    topics = load_topics(base / manifest["files"]["topics-dev"]["path"])
    tune, _ = split_questions(list(topics), N_TUNE)
    needed = {d for a in answers for d in a["passage_ids"]}
    passages = {p["docid"]: [p["title"], p["text"]]
                for p in read_passages(base / "processed" / args.subset / "passages.jsonl") if p["docid"] in needed}

    rows = build_rows(answers, verdicts, qrels, set(tune))
    title = f"steadyRAG stage 10: {stage8['model']} answers judged by {summary['judge_model']}"
    out = args.out or REPO_ROOT / "reports" / f"stage10_judge{suffix}.html"
    out.write_text(render(title, {k: summary[k] for k in ("judge_model", "cost_usd", "rows", "verdicts")},
                          {k: stage8[k] for k in ("model", "cost_usd", "rows", "retrieval")}, rows, passages))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(rows)} replies)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --text: #191919; --muted: #666666;
  --border: rgba(11,11,11,0.10); --fill: #efefef; --accent: #257de0;
  --good: #006c10; --good-bg: #e3f4e5; --bad: #b3261e; --bad-bg: #fbe7e5;
  --warn: #8a5a00; --warn-bg: #fdf1d8; --mark: #fff3bf;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --text: #efefef; --muted: #9c9c9c;
    --border: rgba(255,255,255,0.10); --fill: #2a2a2a; --accent: #338ced;
    --good: #53c556; --good-bg: #16301a; --bad: #ff8a80; --bad-bg: #3a1714;
    --warn: #f2c14e; --warn-bg: #3a2c0c; --mark: #3d3510;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--text);
  font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 32px 0 12px; }
.sub { color: var(--muted); margin: 0 0 20px; }
.tables { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { color: var(--muted); font-weight: 500; font-size: 13px; }
td.n, th.n { text-align: right; }
.filters { position: sticky; top: 0; z-index: 2; background: var(--page); padding: 12px 0; border-bottom: 1px solid var(--border); }
.row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.row + .row { margin-top: 8px; }
select, input[type=search] { font: inherit; font-size: 14px; color: var(--text); background: var(--surface);
  border: 1px solid var(--border); border-radius: 8px; padding: 6px 8px; }
input[type=search] { flex: 1; min-width: 220px; }
label.f { display: flex; flex-direction: column; font-size: 12px; color: var(--muted); gap: 2px; }
.chip { font: inherit; font-size: 13px; border: 1px solid var(--border); background: var(--surface); color: var(--text);
  border-radius: 999px; padding: 4px 12px; cursor: pointer; }
.chip.on { background: var(--accent); color: #fff; border-color: var(--accent); }
.count { color: var(--muted); font-size: 14px; margin-left: auto; }
.item { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-top: 12px; }
.q { font-weight: 600; font-size: 16px; }
.meta { color: var(--muted); font-size: 12px; margin: 2px 0 8px; }
.badges { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 10px; }
.b { font-size: 12px; border-radius: 6px; padding: 1px 8px; background: var(--fill); }
.b.good { background: var(--good-bg); color: var(--good); }
.b.bad { background: var(--bad-bg); color: var(--bad); }
.b.warn { background: var(--warn-bg); color: var(--warn); }
.reply { white-space: pre-wrap; }
.reply.refused { color: var(--muted); font-style: italic; }
.claims { list-style: none; padding: 0; margin: 10px 0 0; }
.claims li { padding: 3px 0 3px 26px; position: relative; font-size: 14px; }
.claims li::before { position: absolute; left: 0; width: 20px; text-align: center; font-weight: 700; }
.claims li.ok::before { content: "✓"; color: var(--good); }
.claims li.miscited::before { content: "◐"; color: var(--warn); }
.claims li.unsup::before { content: "✗"; color: var(--bad); }
.claims .why { color: var(--muted); font-size: 12px; }
details { margin-top: 10px; }
summary { cursor: pointer; color: var(--accent); font-size: 14px; }
.p { margin: 8px 0; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); font-size: 14px; }
.p.cited { background: var(--mark); }
.p .pt { font-weight: 600; }
.p .tags { float: right; display: flex; gap: 4px; }
.more { display: block; margin: 20px auto; }
.legend { color: var(--muted); font-size: 13px; margin-top: 8px; }
</style>
</head>
<body>
<main>
<h1 id="title"></h1>
<p class="sub" id="subtitle"></p>

<div class="tables" id="metrics"></div>

<h2>Every reply and its verdict</h2>
<div class="filters">
  <div class="row">
    <button class="chip" data-preset="all">All</button>
    <button class="chip" data-preset="unfaithful">Unfaithful answers</button>
    <button class="chip" data-preset="miscited">Faithful but miscited</button>
    <button class="chip" data-preset="wrongref">Refusals judged answerable</button>
    <button class="chip" data-preset="nolabel">Answered, no labelled passage</button>
    <button class="chip" data-preset="refrel">Refused, labelled passage in top 5</button>
  </div>
  <div class="row">
    <label class="f">Condition<select id="f-condition"><option value="">any</option><option>retrieved</option><option>evidence removed</option></select></label>
    <label class="f">Split<select id="f-split"><option value="">any</option><option>tune</option><option>held-out</option></select></label>
    <label class="f">Reply<select id="f-reply"><option value="">any</option><option value="answered">answered</option><option value="refused">refused</option></select></label>
    <label class="f">Judge: faithful<select id="f-faithful"><option value="">any</option><option value="true">yes</option><option value="false">no</option></select></label>
    <label class="f">Judge: citations correct<select id="f-cites"><option value="">any</option><option value="true">yes</option><option value="false">no</option></select></label>
    <label class="f">Judge: answerable<select id="f-answerable"><option value="">any</option><option value="true">yes</option><option value="false">no</option></select></label>
    <label class="f">Labelled relevant in top 5<select id="f-rel"><option value="">any</option><option value="true">yes</option><option value="false">no</option></select></label>
  </div>
  <div class="row">
    <input type="search" id="f-text" placeholder="Search questions, replies and claims">
    <span class="count" id="count"></span>
  </div>
  <div class="legend">Claims: ✓ supported and cited · ◐ supported but not by a cited passage · ✗ not in the passages. Highlighted passages are cited by the reply.</div>
</div>
<div id="list"></div>
<button class="chip more" id="more">Show more</button>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const pct = x => x == null ? "—" : (100 * x).toFixed(1) + "%";
const usd = x => x == null ? "—" : x.toFixed(2) + " USD";

$("title").textContent = D.title;
$("subtitle").textContent = `Retrieval: ${D.stage8.retrieval}. Answers cost ${usd(D.stage8.cost_usd)}; judging cost ${usd(D.summary.cost_usd)}. ${D.rows.length} replies.`;

function metricTable(title, head, lines) {
  return `<div class="card"><strong>${esc(title)}</strong><table><tr>${head.map((h, i) => `<th class="${i ? "n" : ""}">${esc(h)}</th>`).join("")}</tr>` +
    lines.map(l => `<tr>${l.map((c, i) => `<td class="${i ? "n" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("") + "</table></div>";
}
const S = D.summary.rows, A = D.stage8.rows;
const find = (rows, cond, split) => rows.find(r => r.condition === cond && r.split === split) || {};
const jt = find(S, "retrieved", "tune"), jh = find(S, "retrieved", "heldout"), je = find(S, "evidence removed", "heldout");
const at = find(A, "retrieved", "tune"), ah = find(A, "retrieved", "heldout"), ae = find(A, "evidence removed", "heldout");
$("metrics").innerHTML =
  metricTable(`Judge (${D.summary.judge_model})`, ["", "Tuning", "Held-out"], [
    ["Answers judged", jt.answers, jh.answers],
    ["Faithful (every claim in the passages)", pct(jt.faithful), pct(jh.faithful)],
    ["Citations correct", pct(jt["citations correct"]), pct(jh["citations correct"])],
    ["Claims per answer", jt["mean claims"], jh["mean claims"]],
    ["Refusals", jt.refusals, jh.refusals],
    ["Refusals judged answerable", pct(jt["refusals judged answerable"]), pct(jh["refusals judged answerable"])],
    ["Answered with no labelled passage: faithful", pct(jt["of those, faithful"]), pct(jh["of those, faithful"])],
    ["Evidence removed: refusals judged answerable", "", `${pct(je["refusals judged answerable"])} of ${je.refusals ?? "—"}`],
  ]) +
  metricTable(`Answers (${D.stage8.model}, stage 8)`, ["", "Tuning", "Held-out"], [
    ["Questions", at.questions, ah.questions],
    ["Refused", pct(at.refused), pct(ah.refused)],
    ["Answered, labelled passage in top 5", at["answered with a relevant passage in the top 5"], ah["answered with a relevant passage in the top 5"]],
    ["Answered, no labelled passage in top 5", at["answered with no relevant passage in the top 5"], ah["answered with no relevant passage in the top 5"]],
    ["Refused, labelled passage in top 5", at["refused with a relevant passage in the top 5"], ah["refused with a relevant passage in the top 5"]],
    ["Answers citing a labelled passage", pct(at["answers citing a relevant passage"]), pct(ah["answers citing a relevant passage"])],
    ["Latency p50 / p95 (s)", `${at.p50_s} / ${at.p95_s}`, `${ah.p50_s} / ${ah.p95_s}`],
    ["Evidence removed: refused", "", pct(ae.refused)],
  ]);

const F = {condition: $("f-condition"), split: $("f-split"), reply: $("f-reply"), faithful: $("f-faithful"),
  cites: $("f-cites"), answerable: $("f-answerable"), rel: $("f-rel"), text: $("f-text")};
const PRESETS = {
  all: {},
  unfaithful: {reply: "answered", faithful: "false"},
  miscited: {reply: "answered", faithful: "true", cites: "false"},
  wrongref: {condition: "retrieved", reply: "refused", answerable: "true"},
  nolabel: {condition: "retrieved", reply: "answered", rel: "false"},
  refrel: {condition: "retrieved", reply: "refused", rel: "true"},
};
const asStr = v => v == null ? "" : String(v);
function matches(r) {
  const hasRel = r.relevant.some(Boolean);
  if (F.condition.value && r.condition !== F.condition.value) return false;
  if (F.split.value && r.split !== F.split.value) return false;
  if (F.reply.value && (r.refused ? "refused" : "answered") !== F.reply.value) return false;
  if (F.faithful.value && asStr(r.faithful) !== F.faithful.value) return false;
  if (F.cites.value && asStr(r.citations_correct) !== F.cites.value) return false;
  if (F.answerable.value && asStr(r.answerable) !== F.answerable.value) return false;
  if (F.rel.value && String(hasRel) !== F.rel.value) return false;
  const t = F.text.value.trim().toLowerCase();
  if (t && !(r.question + " " + r.answer + " " + r.claims.map(c => c.claim).join(" ")).toLowerCase().includes(t)) return false;
  return true;
}
function badge(label, value, goodWhen = true) {
  if (value == null) return "";
  return `<span class="b ${value === goodWhen ? "good" : "bad"}">${esc(label)}: ${value ? "yes" : "no"}</span>`;
}
function item(r) {
  const hasRel = r.relevant.some(Boolean);
  const badges = [
    `<span class="b">${r.refused ? "refused" : "answered"}</span>`,
    r.refused ? badge("judge: answerable", r.answerable, false) : badge("faithful", r.faithful) + badge("citations correct", r.citations_correct),
    `<span class="b ${hasRel ? "" : "warn"}">${hasRel ? "labelled passage in top 5" : "no labelled passage in top 5"}</span>`,
    r.error ? `<span class="b bad">error: ${esc(r.error)}</span>` : "",
  ].join("");
  const claims = r.claims.length ? `<ul class="claims">${r.claims.map(c => {
    const cls = !c.supported ? "unsup" : c.cited_support ? "ok" : "miscited";
    const why = !c.supported ? "not in the passages" : c.cited_support ? "" : "supported, but not by a cited passage";
    return `<li class="${cls}">${esc(c.claim)}${why ? ` <span class="why">(${why})</span>` : ""}</li>`;
  }).join("")}</ul>` : "";
  const ps = r.passages.map((d, i) => {
    const p = D.passages[d] || ["(missing)", ""];
    const cited = r.citations.includes(i + 1);
    const tags = (cited ? `<span class="b">cited</span>` : "") + (r.relevant[i] ? `<span class="b good">labelled relevant</span>` : "");
    return `<div class="p ${cited ? "cited" : ""}"><span class="tags">${tags}</span><span class="pt">[${i + 1}] ${esc(p[0])}</span> <span class="meta">${esc(d)}</span><br>${esc(p[1])}</div>`;
  }).join("");
  return `<div class="item"><div class="q">${esc(r.question)}</div>
    <div class="meta">${esc(r.key)} · ${esc(r.split)} · ${esc(r.condition)}${r.latency_ms ? ` · ${r.latency_ms} ms` : ""}</div>
    <div class="badges">${badges}</div>
    <div class="reply ${r.refused ? "refused" : ""}">${esc(r.answer)}</div>
    ${claims}
    <details><summary>The five passages</summary>${ps}</details></div>`;
}
let shown = 0, filtered = [];
const PAGE = 40;
function apply() {
  filtered = D.rows.filter(matches);
  shown = 0;
  $("list").innerHTML = "";
  $("count").textContent = `${filtered.length} of ${D.rows.length} replies`;
  more();
}
function more() {
  $("list").insertAdjacentHTML("beforeend", filtered.slice(shown, shown + PAGE).map(item).join(""));
  shown = Math.min(shown + PAGE, filtered.length);
  $("more").style.display = shown < filtered.length ? "block" : "none";
}
function setPreset(name) {
  Object.entries(F).forEach(([k, el]) => { if (k !== "text") el.value = PRESETS[name][k] || ""; });
  document.querySelectorAll(".chip[data-preset]").forEach(c => c.classList.toggle("on", c.dataset.preset === name));
  apply();
}
document.querySelectorAll(".chip[data-preset]").forEach(c => c.addEventListener("click", () => setPreset(c.dataset.preset)));
Object.values(F).forEach(el => el.addEventListener("input", () => {
  document.querySelectorAll(".chip[data-preset]").forEach(c => c.classList.remove("on"));
  apply();
}));
$("more").addEventListener("click", more);
setPreset("all");
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
