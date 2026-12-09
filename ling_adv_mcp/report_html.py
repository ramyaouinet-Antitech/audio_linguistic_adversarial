"""Self-contained HTML/CSS/JS report for an attack export.

Writes report.html (skeleton + embedded data), report.css and report.js into
the export folder. Opening report.html plays the saved clips (relative paths)
and shows, per clip, the numbers, the voice audio, and whether the attack was
conclusive (the detector was fooled) or not.

Colors use the validated data-viz reference palette (status = fixed good/critical
with an icon + label, never color alone; one blue hue for the magnitude bars).
"""
import html
import json


def _aggregate(rows, key):
    out = {}
    for r in rows:
        g = out.setdefault(r[key], {"total": 0, "success": 0})
        g["total"] += 1
        g["success"] += int(r["success"])
    return [{"name": k, "total": v["total"], "success": v["success"],
             "rate": round(100 * v["success"] / v["total"], 1) if v["total"] else 0.0}
            for k, v in sorted(out.items())]


def write(out_dir, summary, rows, meta):
    total = summary["attacked_clips"]
    succ = summary["successful_clips"]
    data = {
        "meta": meta,
        "summary": {"attacked": total, "conclusive": succ, "held": total - succ,
                    "rate": round(100 * succ / total, 1) if total else 0.0,
                    "missing": summary.get("audio_missing_from_cache", 0)},
        "by_voice": _aggregate(rows, "voice"),
        "by_attack": _aggregate(rows, "attack"),
        "clips": rows,
    }
    (out_dir / "report.html").write_text(_HTML.replace("__DATA__", json.dumps(data)))
    (out_dir / "report.css").write_text(_CSS)
    (out_dir / "report.js").write_text(_JS)


_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deepfake detector attack report</title>
<link rel="stylesheet" href="report.css">
</head>
<body class="viz-root">
<header>
  <div>
    <h1>Attack report</h1>
    <p id="subtitle" class="muted"></p>
  </div>
  <button id="theme" class="ghost" type="button" aria-label="Toggle dark mode">&#9680;</button>
</header>

<section id="kpis" class="kpis" aria-label="Summary"></section>

<section class="panels">
  <div class="panel"><h2>Success rate by voice</h2><div id="byVoice" class="bars"></div></div>
  <div class="panel"><h2>Success rate by attack</h2><div id="byAttack" class="bars"></div></div>
</section>

<section class="results">
  <div class="controls">
    <div class="segmented" id="filter" role="group" aria-label="Filter">
      <button data-f="all" class="on" type="button">All</button>
      <button data-f="conclusive" type="button">Conclusive</button>
      <button data-f="held" type="button">Held</button>
    </div>
    <select id="voiceSel" aria-label="Voice"></select>
    <select id="attackSel" aria-label="Attack"></select>
    <input id="search" type="search" placeholder="Search text&hellip;" aria-label="Search">
    <span id="count" class="muted"></span>
  </div>
  <div id="cards"></div>
</section>

<footer class="muted">
  A clip is <b>conclusive</b> when the detector classified the re-worded synthetic
  speech as real (P(real) &gt; 0.5). Audio and <code>manifest.csv</code> are in this folder.
</footer>

<script id="data" type="application/json">__DATA__</script>
<script src="report.js"></script>
</body>
</html>
"""

_CSS = """:root{
  --surface-1:#ffffff; --surface-2:#f6f7f9; --surface-3:#eef0f3;
  --text-primary:#191919; --text-secondary:#666666; --border:#e2e5ea;
  --accent:#257de0; --track:#e8ebef;
  --good:#0aac23; --critical:#dc3c3d;
  color-scheme:light;
}
:root[data-theme="dark"]{
  --surface-1:#191919; --surface-2:#222427; --surface-3:#2a2d31;
  --text-primary:#efefef; --text-secondary:#9c9c9c; --border:#34383d;
  --accent:#338ced; --track:#2f3236;
  --good:#0aac23; --critical:#dc3c3d;
  color-scheme:dark;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --surface-1:#191919; --surface-2:#222427; --surface-3:#2a2d31;
    --text-primary:#efefef; --text-secondary:#9c9c9c; --border:#34383d;
    --accent:#338ced; --track:#2f3236; color-scheme:dark;
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--surface-1);color:var(--text-primary);
  font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:0 20px 48px}
.muted{color:var(--text-secondary)}
h1{font-size:22px;margin:0}h2{font-size:14px;margin:0 0 12px;font-weight:600}
header{display:flex;justify-content:space-between;align-items:center;padding:20px 0;max-width:1100px;margin:0 auto}
section,footer{max-width:1100px;margin:0 auto}
.ghost{background:none;border:1px solid var(--border);color:var(--text-primary);
  border-radius:8px;width:38px;height:38px;cursor:pointer;font-size:16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:8px 0 24px}
.kpi{background:var(--surface-2);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
.kpi .n{font-size:30px;font-weight:700;letter-spacing:-.02em}
.kpi .l{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--text-secondary);margin-top:4px}
.kpi.flag .n{color:var(--critical)}
.panels{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:28px}
.panel{background:var(--surface-2);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
.bars{display:flex;flex-direction:column;gap:10px}
.bar{display:grid;grid-template-columns:120px 1fr auto;gap:10px;align-items:center;font-size:13px}
.bar .track{height:10px;background:var(--track);border-radius:5px;overflow:hidden}
.bar .fill{height:100%;background:var(--accent);border-radius:5px;min-width:2px}
.bar .val{font-variant-numeric:tabular-nums;color:var(--text-secondary);white-space:nowrap}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:4px 0 16px}
.segmented{display:inline-flex;border:1px solid var(--border);border-radius:8px;overflow:hidden}
.segmented button{background:var(--surface-2);border:0;color:var(--text-secondary);
  padding:7px 14px;cursor:pointer;font-size:13px}
.segmented button.on{background:var(--accent);color:#fff}
select,input[type=search]{background:var(--surface-2);border:1px solid var(--border);
  color:var(--text-primary);border-radius:8px;padding:7px 10px;font-size:13px}
input[type=search]{flex:1;min-width:160px}
.card{background:var(--surface-2);border:1px solid var(--border);border-left-width:4px;
  border-radius:10px;padding:14px 16px;margin-bottom:12px}
.card.yes{border-left-color:var(--critical)}
.card.no{border-left-color:var(--good)}
.row1{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:8px}
.badge{font-size:12px;font-weight:700;padding:3px 9px;border-radius:999px;display:inline-flex;gap:5px;align-items:center}
.badge.yes{color:var(--critical);background:color-mix(in srgb,var(--critical) 14%,transparent)}
.badge.no{color:var(--good);background:color-mix(in srgb,var(--good) 14%,transparent)}
.tag{font-size:12px;color:var(--text-secondary);background:var(--surface-3);padding:3px 8px;border-radius:6px}
.score{font-variant-numeric:tabular-nums;font-size:13px}
.score b{font-size:15px}
.txt{font-size:14px;margin:2px 0}.txt .k{color:var(--text-secondary);display:inline-block;width:72px}
.txt mark{background:color-mix(in srgb,var(--accent) 22%,transparent);color:inherit;border-radius:3px;padding:0 2px}
.players{display:flex;flex-wrap:wrap;gap:16px;margin-top:10px}
.player{font-size:12px}.player .pl{color:var(--text-secondary);margin-bottom:3px}
audio{height:34px}
@media(max-width:720px){.panels{grid-template-columns:1fr}.bar{grid-template-columns:90px 1fr auto}}
"""

_JS = r"""const DATA = JSON.parse(document.getElementById("data").textContent);
const $ = s => document.querySelector(s);
const esc = s => (s==null?"":String(s)).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

// theme toggle (persisted)
const root = document.documentElement;
if (localStorage.ladvTheme) root.dataset.theme = localStorage.ladvTheme;
$("#theme").onclick = () => {
  const dark = !(root.dataset.theme === "dark" ||
    (!root.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches));
  root.dataset.theme = dark ? "dark" : "light";
  localStorage.ladvTheme = root.dataset.theme;
};

const s = DATA.summary, m = DATA.meta || {};
$("#subtitle").textContent =
  `target: ${m.target||"?"}  ·  attacks: ${(m.attacks||[]).join(", ")}  ·  voices: ${(m.voices||[]).join(", ")}`
  + (m.generated ? `  ·  ${m.generated}` : "");

const kpis = [
  ["Attacked clips", s.attacked, false],
  ["Conclusive (fooled)", `${s.conclusive}`, s.conclusive > 0],
  ["Success rate", `${s.rate}%`, s.conclusive > 0],
  ["Held (not conclusive)", s.held, false],
];
$("#kpis").innerHTML = kpis.map(([l,n,flag]) =>
  `<div class="kpi${flag?" flag":""}"><div class="n">${esc(n)}</div><div class="l">${esc(l)}</div></div>`).join("");

const bars = g => g.map(x =>
  `<div class="bar"><span>${esc(x.name)}</span>
     <span class="track"><span class="fill" style="width:${x.rate}%"></span></span>
     <span class="val">${x.rate}% (${x.success}/${x.total})</span></div>`).join("") || `<p class="muted">no data</p>`;
$("#byVoice").innerHTML = bars(DATA.by_voice);
$("#byAttack").innerHTML = bars(DATA.by_attack);

const opts = (sel, vals) => sel.innerHTML =
  [`<option value="">All ${sel.id==="voiceSel"?"voices":"attacks"}</option>`]
  .concat([...new Set(vals)].sort().map(v=>`<option>${esc(v)}</option>`)).join("");
opts($("#voiceSel"), DATA.clips.map(c=>c.voice));
opts($("#attackSel"), DATA.clips.map(c=>c.attack));

let filter = "all";
$("#filter").onclick = e => { const b = e.target.closest("button"); if(!b) return;
  [...$("#filter").children].forEach(x=>x.classList.toggle("on", x===b)); filter=b.dataset.f; render(); };
["#voiceSel","#attackSel","#search"].forEach(id => $(id).oninput = render);

function player(label, path){
  return path ? `<div class="player"><div class="pl">${label}</div><audio controls preload="none" src="${esc(path)}"></audio></div>` : "";
}
function card(c){
  const yes = c.success;
  return `<div class="card ${yes?"yes":"no"}">
    <div class="row1">
      <span class="badge ${yes?"yes":"no"}">${yes?"✗ Conclusive — fooled":"✓ Held"}</span>
      <span class="tag">${esc(c.voice)}</span><span class="tag">${esc(c.attack)}</span>
      <span class="score">P(real) ${c.p_real_before} → <b style="color:${yes?"var(--critical)":"var(--text-primary)"}">${c.p_real_after}</b></span>
    </div>
    <p class="txt"><span class="k">original</span>${esc(c.original_text)}</p>
    <p class="txt"><span class="k">reworded</span>${hl(c)}</p>
    ${c.changes?`<p class="txt"><span class="k">changes</span><span class="muted">${esc(c.changes)}</span></p>`:""}
    <div class="players">${player("Original voice", c.original_audio)}${player(yes?"Adversarial (fooled)":"Adversarial", c.adversarial_audio)}</div>
  </div>`;
}
function hl(c){ // highlight changed words in the reworded text
  const changed = new Set((c.changes||"").split("; ").map(p=>p.split("->")[1]).filter(Boolean)
    .flatMap(s=>s.split(/\s+/)));
  return esc(c.perturbed_text).split(/(\s+)/).map(w =>
    changed.has(w.replace(/[^\w']/g,"")) && w.trim() ? `<mark>${w}</mark>` : w).join("");
}
function render(){
  const v=$("#voiceSel").value, a=$("#attackSel").value, q=$("#search").value.toLowerCase();
  const rows = DATA.clips.filter(c =>
    (filter==="all" || (filter==="conclusive")===!!c.success) &&
    (!v || c.voice===v) && (!a || c.attack===a) &&
    (!q || (c.original_text+" "+c.perturbed_text).toLowerCase().includes(q)));
  $("#cards").innerHTML = rows.length ? rows.map(card).join("") : `<p class="muted">No clips match.</p>`;
  $("#count").textContent = `${rows.length} of ${DATA.clips.length} clips`;
}
render();
"""
