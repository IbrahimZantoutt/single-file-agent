import threading
import queue
import json
import asyncio

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
import uvicorn

from agents import run_agent, MODEL, MODELS

app = FastAPI()

# ── Session state (single user — local tool) ─────────────────────────────────

_log_q: queue.Queue = queue.Queue()
_approval_event  = threading.Event()
_approval_result = [None]
_ask_event       = threading.Event()
_ask_result      = [None]
_session_history: list = []          # persists conversation across queries

# ── HTML ──────────────────────────────────────────────────────────────────────

def _build_html() -> str:
    model_opts = "\n".join(
        f'<option value="{m}"{"selected" if m == MODEL else ""}>{m}</option>'
        for m in MODELS
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Local Agent</title>
<style>
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
:root{{
  --bg:#0d1117;--surface:#161b22;--border:#30363d;
  --text:#c9d1d9;--muted:#8b949e;
  --blue:#58a6ff;--green:#3fb950;--red:#f85149;
  --yellow:#e3b341;--cyan:#79c0ff;
}}
body{{background:var(--bg);color:var(--text);font-family:'Cascadia Code','Fira Code',Consolas,monospace;font-size:13px;height:100vh;display:flex;flex-direction:column;overflow:hidden}}

header{{background:var(--surface);border-bottom:1px solid var(--border);padding:8px 16px;display:flex;align-items:center;gap:12px;flex-shrink:0}}
header h1{{color:var(--blue);font-size:14px;letter-spacing:1px;margin-right:auto}}
header label{{color:var(--muted);font-size:11px}}
select{{background:#21262d;color:var(--text);border:1px solid var(--border);border-radius:4px;padding:4px 8px;font-family:inherit;font-size:12px;cursor:pointer}}
select:focus{{outline:none;border-color:var(--blue)}}
.badge{{background:#21262d;border:1px solid var(--border);border-radius:4px;padding:3px 10px;font-size:11px;color:var(--muted)}}

.layout{{display:flex;flex:1;overflow:hidden}}

.sidebar{{width:260px;background:var(--surface);border-right:1px solid var(--border);display:flex;flex-direction:column;gap:10px;padding:12px;flex-shrink:0}}
.sidebar label{{color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.6px}}
textarea{{background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:4px;padding:8px;font-family:inherit;font-size:12px;resize:none;width:100%;flex:1;min-height:0}}
textarea:focus{{outline:none;border-color:var(--blue)}}
.btn-run{{background:#238636;color:#fff;border:none;border-radius:4px;padding:9px;font-family:inherit;font-size:13px;cursor:pointer}}
.btn-run:hover{{background:#2ea043}}
.btn-run:disabled{{background:#21262d;color:var(--muted);cursor:not-allowed}}
.btn-new{{background:transparent;color:var(--muted);border:1px solid var(--border);border-radius:4px;padding:7px;font-family:inherit;font-size:12px;cursor:pointer}}
.btn-new:hover{{color:var(--text);border-color:var(--muted)}}
.hint{{color:var(--muted);font-size:10px;text-align:center}}
hr{{border:none;border-top:1px solid var(--border)}}

.output{{flex:1;overflow-y:auto;padding:14px 18px;scroll-behavior:smooth}}
.ln{{margin:1px 0;line-height:1.6}}
.ln.dim{{color:var(--muted)}}
.ln.step{{color:var(--muted);margin-top:14px;font-size:11px}}
.ln.call{{color:var(--cyan)}}
.ln.call .arr{{color:var(--muted)}}
.ln.result{{color:var(--muted);white-space:pre-wrap;padding-left:18px;border-left:2px solid #21262d;margin-left:2px}}
.ln.final-hdr{{color:var(--green);margin-top:14px}}
.ln.final{{color:var(--green);white-space:pre-wrap}}
.ln.err{{color:var(--red)}}
.ln.agentmd{{color:var(--blue);font-size:11px}}
.ln.fallback{{color:var(--yellow);font-size:11px}}
.query-sep{{border:none;border-top:1px solid var(--border);margin:18px 0 10px;opacity:.5}}

.diff{{background:#0d1117;border:1px solid var(--border);border-radius:4px;padding:8px 10px;margin:3px 0 3px 20px;font-size:12px;white-space:pre;overflow-x:auto}}
.diff .del{{color:var(--red)}}
.diff .add{{color:var(--green)}}
.diff .meta{{color:var(--muted)}}

#overlay{{display:none;position:fixed;inset:0;background:rgba(0,0,0,.78);z-index:50;align-items:center;justify-content:center}}
#overlay.show{{display:flex}}
.approval{{background:var(--surface);border:1px solid var(--yellow);border-radius:8px;padding:20px;max-width:740px;width:93%;max-height:84vh;display:flex;flex-direction:column;gap:12px}}
.approval h3{{color:var(--yellow);font-size:13px}}
.ap-path{{color:var(--muted);font-size:11px}}
.approval .diff{{flex:1;overflow-y:auto;max-height:52vh}}
.ap-btns{{display:flex;gap:8px}}
.btn-ok{{background:#238636;color:#fff;border:none;border-radius:4px;padding:8px 24px;font-family:inherit;cursor:pointer}}
.btn-ok:hover{{background:#2ea043}}
.btn-no{{background:#da3633;color:#fff;border:none;border-radius:4px;padding:8px 24px;font-family:inherit;cursor:pointer}}
.btn-no:hover{{background:var(--red)}}

.ln.ask-q{{color:var(--yellow);margin-top:12px;font-size:12px}}
.ln.ask-q::before{{content:'? ';opacity:.7}}
.ln.ask-ans{{color:var(--cyan);padding-left:16px;margin-bottom:4px}}
.ask-container{{padding:6px 0 10px 16px;display:flex;flex-direction:column;gap:6px;max-width:480px}}
.ask-choice{{background:#21262d;color:var(--text);border:1px solid var(--border);border-radius:4px;padding:7px 16px;font-family:inherit;font-size:12px;cursor:pointer;text-align:left;transition:border-color .15s,color .15s}}
.ask-choice:hover{{border-color:var(--blue);color:var(--blue)}}
.ask-free{{display:flex;gap:6px}}
.ask-input{{background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:4px;padding:6px 10px;font-family:inherit;font-size:12px;flex:1}}
.ask-input:focus{{outline:none;border-color:var(--blue)}}
.ask-submit{{background:#21262d;color:var(--text);border:1px solid var(--border);border-radius:4px;padding:6px 14px;font-family:inherit;font-size:12px;cursor:pointer}}
.ask-submit:hover{{border-color:var(--blue);color:var(--blue)}}
</style>
</head>
<body>

<header>
  <h1>&#62;_ Local Agent</h1>
  <label>Model</label>
  <select id="mdl">{model_opts}</select>
  <label>Edit mode</label>
  <select id="mode">
    <option value="auto">Auto — apply edits immediately</option>
    <option value="ask">Ask — confirm before every edit</option>
  </select>
  <span class="badge" id="badge">idle</span>
</header>

<div class="layout">
  <div class="sidebar">
    <label>Task / Error message</label>
    <textarea id="task" placeholder="Describe task or paste a traceback…"></textarea>
    <button class="btn-run" id="rbtn" onclick="run()">&#9654; Run Agent</button>
    <button class="btn-new" id="nbtn" onclick="newSession()">&#10226; New Session</button>
    <hr>
    <div class="hint">Ctrl+Enter to run &nbsp;·&nbsp; Ctrl+K to clear output</div>
  </div>
  <div class="output" id="out"></div>
</div>

<div id="overlay">
  <div class="approval">
    <h3>&#9888; Proposed file edit</h3>
    <div class="ap-path" id="ap-path"></div>
    <div class="diff" id="ap-diff"></div>
    <div class="ap-btns">
      <button class="btn-ok" onclick="respond(true)">&#10003; Approve</button>
      <button class="btn-no" onclick="respond(false)">&#10007; Reject</button>
    </div>
  </div>
</div>

<script>
const out  = document.getElementById('out');
const rbtn = document.getElementById('rbtn');
const badge = document.getElementById('badge');
let es = null;
let lastTool = null;

document.getElementById('task').addEventListener('keydown', e => {{
  if (e.ctrlKey && e.key === 'Enter') run();
  if (e.ctrlKey && e.key === 'k') out.innerHTML = '';
}});

const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');

function ln(cls, html) {{
  const d = document.createElement('div');
  d.className = 'ln ' + cls;
  d.innerHTML = html;
  out.appendChild(d);
  out.scrollTop = out.scrollHeight;
}}

function renderDiff(raw) {{
  return (raw || '').split('\\n').map(l => {{
    if (l.startsWith('---') || l.startsWith('+++')) return '<span class="meta">' + esc(l) + '</span>';
    if (l.startsWith('-')) return '<span class="del">' + esc(l) + '</span>';
    if (l.startsWith('+')) return '<span class="add">' + esc(l) + '</span>';
    if (l.startsWith('@@')) return '<span class="meta">' + esc(l) + '</span>';
    return esc(l);
  }}).join('\\n');
}}

function setBadge(txt, col) {{
  badge.textContent = txt;
  badge.style.color = col || 'var(--muted)';
}}

function addDiff(raw) {{
  const d = document.createElement('div');
  d.className = 'diff';
  d.innerHTML = renderDiff(raw);
  out.appendChild(d);
  out.scrollTop = out.scrollHeight;
}}

async function newSession() {{
  await fetch('/clear', {{method: 'POST'}});
  out.innerHTML = '';
  setBadge('idle', '');
}}

function run() {{
  const task = document.getElementById('task').value.trim();
  if (!task) return;
  const model = document.getElementById('mdl').value;
  const mode  = document.getElementById('mode').value;

  // Clear textarea immediately so user can type the next query
  document.getElementById('task').value = '';

  // Add a separator if there's already output (continuing session)
  if (out.children.length > 0) {{
    const hr = document.createElement('hr');
    hr.className = 'query-sep';
    out.appendChild(hr);
  }}

  rbtn.disabled = true;
  setBadge('running…', 'var(--yellow)');
  if (es) es.close();

  es = new EventSource('/stream?' + new URLSearchParams({{task, model, edit_mode: mode}}));

  es.onmessage = e => {{
    const ev = JSON.parse(e.data);
    switch (ev.type) {{
      case 'start':
        ln('dim', 'Task : ' + esc(ev.task));
        ln('dim', 'Model: ' + esc(ev.model));
        break;
      case 'agentmd':
        ln('agentmd', '&#128203; AGENT.md loaded (' + ev.lines + ' lines)');
        break;
      case 'step':
        ln('step', '── step ' + ev.n + ' ' + '─'.repeat(38));
        break;
      case 'fallback':
        ln('fallback', '[fallback] ' + ev.count + ' inline tool call(s) parsed');
        break;
      case 'tool_call':
        lastTool = ev.name;
        ln('call', '<span class="arr">&#8594;</span> <b>' + esc(ev.name) + '</b>(' + esc(ev.args_str) + ')');
        break;
      case 'tool_result': {{
        // read_file: suppress content — the call line is enough
        if (lastTool === 'read_file') break;
        // ask_user answer is shown inline by sendAnswer()
        if (lastTool === 'ask_user') break;
        const txt = ev.preview || '';
        // run_shell / run: suppress clean output, only show errors/failures
        if (lastTool === 'run_shell' || lastTool === 'run') {{
          const hasError = /\[error\]|\[stderr\]|traceback|error:|failed|exception/i.test(txt);
          if (!hasError) break;
        }}
        const di = txt.indexOf('--- a/');
        if (di !== -1) {{
          const before = txt.slice(0, di).trim();
          if (before) ln('result', esc(before));
          addDiff(txt.slice(di));
        }} else {{
          ln('result', esc(txt));
        }}
        break;
      }}
      case 'ask_user': {{
        ln('ask-q', esc(ev.question));
        const box = document.createElement('div');
        box.className = 'ask-container';
        box.id = 'ask-box';
        if (ev.choices && ev.choices.length) {{
          ev.choices.forEach(c => {{
            const btn = document.createElement('button');
            btn.className = 'ask-choice';
            btn.textContent = c;
            btn.onclick = () => sendAnswer(c);
            box.appendChild(btn);
          }});
        }} else {{
          const row = document.createElement('div');
          row.className = 'ask-free';
          const inp = document.createElement('input');
          inp.type = 'text'; inp.className = 'ask-input'; inp.id = 'ask-inp';
          inp.placeholder = 'Type your answer\u2026';
          inp.onkeydown = e => {{ if (e.key === 'Enter') sendAnswer(inp.value.trim()); }};
          const btn = document.createElement('button');
          btn.className = 'ask-submit'; btn.textContent = 'Submit';
          btn.onclick = () => sendAnswer(inp.value.trim());
          row.appendChild(inp); row.appendChild(btn);
          box.appendChild(row);
          setTimeout(() => inp.focus(), 40);
        }}
        out.appendChild(box);
        out.scrollTop = out.scrollHeight;
        break;
      }}
      case 'pending_edit':
        document.getElementById('ap-path').textContent = ev.path;
        document.getElementById('ap-diff').innerHTML   = renderDiff(ev.diff);
        document.getElementById('overlay').classList.add('show');
        break;
      case 'final':
        ln('final-hdr', '── FINAL ANSWER ' + '─'.repeat(42));
        ln('final', esc(ev.text));
        break;
      case 'max_steps':
        ln('err', '[max steps reached]');
        break;
      case 'err':
        ln('err', '[ERROR] ' + esc(ev.text));
        break;
      case 'done':
        rbtn.disabled = false;
        setBadge('done', 'var(--green)');
        es.close();
        break;
    }}
  }};

  es.onerror = () => {{ rbtn.disabled = false; setBadge('error', 'var(--red)'); }};
}}

async function respond(ok) {{
  document.getElementById('overlay').classList.remove('show');
  await fetch(ok ? '/approve' : '/reject', {{method: 'POST'}});
}}

async function sendAnswer(val) {{
  if (!val) return;
  const box = document.getElementById('ask-box');
  if (box) {{
    const d = document.createElement('div');
    d.className = 'ln ask-ans';
    d.textContent = '\u203a ' + val;
    box.replaceWith(d);
  }}
  await fetch('/answer', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{answer: val}})
  }});
}}
</script>
</body>
</html>"""

HTML = _build_html()

# ── SSE stream ────────────────────────────────────────────────────────────────

@app.get("/stream")
async def stream(task: str, model: str = MODEL, edit_mode: str = "auto"):
    log_q: queue.Queue = queue.Queue()

    def on_event(ev: dict):
        log_q.put(ev)

    def approval_fn(path: str, old: str, new: str, diff: str) -> bool:
        _approval_event.clear()
        on_event({"type": "pending_edit", "path": path, "old": old, "new": new, "diff": diff})
        _approval_event.wait()
        return bool(_approval_result[0])

    def ask_fn(question: str, choices: list) -> str:
        _ask_event.clear()
        on_event({"type": "ask_user", "question": question, "choices": choices})
        _ask_event.wait()
        return str(_ask_result[0])

    def worker():
        try:
            run_agent(
                task, model=model,
                on_event=on_event,
                edit_approval_fn=approval_fn if edit_mode == "ask" else None,
                ask_user_fn=ask_fn,
                history=_session_history,   # persistent across queries
            )
        except Exception as e:
            on_event({"type": "err", "text": str(e)})
        finally:
            on_event({"type": "done"})

    threading.Thread(target=worker, daemon=True).start()

    async def generate():
        loop = asyncio.get_event_loop()
        while True:
            ev = await loop.run_in_executor(None, log_q.get)
            yield f"data: {json.dumps(ev)}\n\n"
            if ev.get("type") == "done":
                break

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

# ── Session / approval endpoints ─────────────────────────────────────────────

@app.post("/approve")
def approve():
    _approval_result[0] = True
    _approval_event.set()
    return {"ok": True}

@app.post("/reject")
def reject():
    _approval_result[0] = False
    _approval_event.set()
    return {"ok": True}

@app.post("/answer")
async def answer(req: Request):
    body = await req.json()
    _ask_result[0] = body.get("answer", "")
    _ask_event.set()
    return {"ok": True}

@app.post("/clear")
def clear_session():
    _session_history.clear()
    return {"ok": True}

# ── Index ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    return HTML

# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Local Agent running → http://localhost:7860")
    uvicorn.run(app, host="0.0.0.0", port=7860, log_level="info")
