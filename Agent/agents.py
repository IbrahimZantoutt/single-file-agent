import ollama
import json
import subprocess
import tempfile
import os
import glob
import re
import difflib

# ── Configuration ─────────────────────────────────────────────────────────────

MODELS = [
    "minimax-m2.5:cloud",
    "qwen2.5-coder:7b",
]
MODEL     = MODELS[0]   # default — first in the list
MAX_STEPS = 15

# Directory containing this file — always excluded from file tree, search, and edits
AGENT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Tool Schemas (what the model sees) ────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Surgically replace a string in a file.\n"
                "  replace_all=false (default): old_string must appear EXACTLY once — "
                "if it appears multiple times, either add more surrounding context to make it unique, "
                "OR set replace_all=true.\n"
                "  replace_all=true: replaces every occurrence — use when the same fix applies everywhere."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path":        {"type": "string",  "description": "Path to the file."},
                    "old_string":  {"type": "string",  "description": "Exact text to find."},
                    "new_string":  {"type": "string",  "description": "Text to replace it with."},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences. Default false."}
                },
                "required": ["path", "old_string", "new_string"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write (create or overwrite) a file with the given content. Use for new files or when the whole file needs replacing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path":    {"type": "string", "description": "Path to write."},
                    "content": {"type": "string", "description": "Full file content."}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run any shell command and return stdout + stderr. Use to run scripts, install packages, execute tests, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run",
            "description": "Execute a Python code snippet directly and return its output. Use for quick calculations or one-off verification snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source code to execute."}
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Search the filesystem.\n"
                "  mode='files'   — find files by glob pattern (e.g. '*.py')\n"
                "  mode='content' — grep inside files for a regex pattern"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob (files) or regex (content)."},
                    "path":    {"type": "string", "description": "Directory to search. Default: current directory."},
                    "mode":    {"type": "string", "enum": ["files", "content"], "description": "Search mode."}
                },
                "required": ["pattern"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": (
                "Ask the user a question and wait for their response. "
                "Use ONLY when you genuinely cannot proceed without human input — "
                "e.g. ambiguous task scope, a key decision the user must make, or missing information "
                "you cannot discover by reading files. "
                "Do NOT use for things you can figure out yourself."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question to ask the user."},
                    "choices": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional 2-4 choices. If provided, user picks one; otherwise free text."
                    }
                },
                "required": ["question"]
            }
        }
    }
]

# ── Tool Implementations ──────────────────────────────────────────────────────

def _is_agent_path(path: str) -> bool:
    """Return True if the resolved path is inside the agent's own directory."""
    try:
        return os.path.abspath(path).startswith(AGENT_DIR + os.sep) or \
               os.path.abspath(path) == AGENT_DIR
    except Exception:
        return False


def tool_read_file(path: str) -> str:
    try:
        path = os.path.expanduser(path)
        if _is_agent_path(path):
            return "[error] Cannot access agent internals — this folder is off-limits."
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        lines = content.splitlines()
        if len(lines) > 300:
            content = "\n".join(lines[:300]) + f"\n\n[... truncated — {len(lines)} total lines]"
        return content
    except FileNotFoundError:
        return f"[error] File not found: {path}"
    except Exception as e:
        return f"[error] {e}"


def tool_run(code: str) -> str:
    with tempfile.NamedTemporaryFile(
        suffix=".py", mode="w", delete=False, encoding="utf-8"
    ) as f:
        f.write(code)
        tmp_path = f.name
    try:
        result = subprocess.run(
            ["python", tmp_path],
            capture_output=True, text=True, timeout=15
        )
        output = result.stdout
        if result.stderr:
            output += f"\n[stderr]\n{result.stderr}"
        return output.strip() or "[no output]"
    except subprocess.TimeoutExpired:
        return "[error] Execution timed out (15 s)"
    except Exception as e:
        return f"[error] {e}"
    finally:
        os.unlink(tmp_path)


def tool_search(pattern: str, path: str = ".", mode: str = "files") -> str:
    path = os.path.expanduser(path)

    if mode == "files":
        hits = sorted(set(
            glob.glob(os.path.join(path, "**", pattern), recursive=True) +
            glob.glob(os.path.join(path, pattern))
        ))
        hits = [h for h in hits if not _is_agent_path(h)]
        return "\n".join(hits) or f"[no files matching '{pattern}' in '{path}']"

    # mode == "content"
    hits = []
    for fp in glob.glob(os.path.join(path, "**", "*"), recursive=True):
        if not os.path.isfile(fp) or _is_agent_path(fp):
            continue
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for lineno, line in enumerate(f, 1):
                    if re.search(pattern, line):
                        hits.append(f"{fp}:{lineno}: {line.rstrip()}")
                        if len(hits) >= 50:
                            return "\n".join(hits) + "\n[truncated at 50 results]"
        except Exception:
            pass
    return "\n".join(hits) or f"[no content matches for '{pattern}' in '{path}']"


def tool_edit_file(path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    try:
        path = os.path.expanduser(path)
        if _is_agent_path(path):
            return "[error] Cannot access agent internals — this folder is off-limits."
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        count = content.count(old_string)
        if count == 0:
            return f"[error] String not found in {path}"
        if count > 1 and not replace_all:
            return (
                f"[error] String appears {count} times. "
                f"Set replace_all=true to fix all occurrences at once, "
                f"or include more surrounding lines in old_string to make it unique."
            )
        new_content = content.replace(old_string, new_string) if replace_all else content.replace(old_string, new_string, 1)
        diff = _make_diff(path, content, new_content)

        if _edit_approval_fn is not None:
            approved = _edit_approval_fn(path, old_string, new_string, diff)
            if not approved:
                return f"[skipped] Edit to {path} rejected by user"

        with open(path, "w", encoding="utf-8") as f:
            f.write(new_content)
        replaced = count if replace_all else 1
        return f"[ok] Replaced {replaced} occurrence(s) in {path}\n{diff}"
    except FileNotFoundError:
        return f"[error] File not found: {path}"
    except Exception as e:
        return f"[error] {e}"


def tool_write_file(path: str, content: str) -> str:
    try:
        path = os.path.expanduser(path)
        if _is_agent_path(path):
            return "[error] Cannot access agent internals — this folder is off-limits."

        if _edit_approval_fn is not None:
            preview = "\n".join(content.splitlines()[:20])
            suffix  = "\n..." if len(content.splitlines()) > 20 else ""
            approved = _edit_approval_fn(path, "", content, f"(new file)\n{preview}{suffix}")
            if not approved:
                return f"[skipped] Write to {path} rejected by user"

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        lines = content.splitlines()
        total = len(lines)
        PREVIEW = 10
        diff_lines = [
            f"--- a/{os.path.basename(path)}",
            f"+++ b/{os.path.basename(path)}",
            f"@@ -0,0 +1,{total} @@",
        ] + [f"+{l}" for l in lines[:PREVIEW]]
        if total > PREVIEW:
            diff_lines.append(f"+... ({total - PREVIEW} more lines)")
        return f"[ok] Wrote {total} lines to {path}\n" + "\n".join(diff_lines)
    except Exception as e:
        return f"[error] {e}"


def tool_run_shell(command: str) -> str:
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=30
        )
        output = result.stdout
        if result.stderr:
            output += f"\n[stderr]\n{result.stderr}"
        return output.strip() or "[no output]"
    except subprocess.TimeoutExpired:
        return "[error] Command timed out (30 s)"
    except Exception as e:
        return f"[error] {e}"


def tool_ask_user(question: str, choices: list = None) -> str:
    choices = choices or []
    if _ask_user_fn is not None:
        return _ask_user_fn(question, choices)
    # CLI fallback — read from terminal directly
    print(f"\n? {question}")
    if choices:
        for i, c in enumerate(choices, 1):
            print(f"  {i}. {c}")
        while True:
            try:
                idx = int(input("Enter number: ").strip()) - 1
                if 0 <= idx < len(choices):
                    return choices[idx]
                print(f"Please enter 1–{len(choices)}")
            except (ValueError, EOFError):
                return choices[0]
    else:
        try:
            return input("> ").strip()
        except EOFError:
            return ""


TOOL_DISPATCH = {
    "read_file":  tool_read_file,
    "edit_file":  tool_edit_file,
    "write_file": tool_write_file,
    "run_shell":  tool_run_shell,
    "run":        tool_run,
    "search":     tool_search,
    "ask_user":   tool_ask_user,
}

# Set by run_agent — tool_edit_file/write_file check this
_edit_approval_fn = None   # callable(path, old, new, diff) -> bool
# Set by run_agent — tool_ask_user checks this
_ask_user_fn = None        # callable(question, choices) -> str

# ── Helpers ───────────────────────────────────────────────────────────────────

_TREE_SKIP = {
    ".git", "__pycache__", ".venv", "venv", ".env",
    "node_modules", ".pytest_cache", ".mypy_cache", "dist", "build",
}

def build_file_tree(root: str = ".", max_depth: int = 4) -> str:
    """
    Return a compact ASCII tree of the working directory.
    Injected into the system prompt so the model knows the full layout
    before it makes any tool calls.
    """
    lines = []

    def _walk(path: str, prefix: str, depth: int):
        if depth > max_depth:
            return
        try:
            # dirs first, then files, both sorted
            entries = sorted(os.listdir(path),
                             key=lambda e: (os.path.isfile(os.path.join(path, e)), e.lower()))
        except PermissionError:
            return
        entries = [e for e in entries
                   if e not in _TREE_SKIP and not e.startswith(".")
                   and os.path.abspath(os.path.join(path, e)) != AGENT_DIR]
        for i, entry in enumerate(entries):
            is_last = i == len(entries) - 1
            full = os.path.join(path, entry)
            connector = "└── " if is_last else "├── "
            if os.path.isdir(full):
                lines.append(f"{prefix}{connector}{entry}/")
                _walk(full, prefix + ("    " if is_last else "│   "), depth + 1)
            else:
                lines.append(f"{prefix}{connector}{entry}")

    root_abs = os.path.abspath(root)
    lines.append(os.path.basename(root_abs) + "/")
    _walk(root_abs, "", 0)
    return "\n".join(lines)


def _make_diff(path: str, before: str, after: str) -> str:
    """Generate a unified diff string between two content strings."""
    lines = list(difflib.unified_diff(
        before.splitlines(),
        after.splitlines(),
        fromfile=f"a/{os.path.basename(path)}",
        tofile=f"b/{os.path.basename(path)}",
        lineterm="",
        n=2,
    ))
    return "\n".join(lines)


def _get(obj, *keys):
    """Safely access nested dict keys or object attributes."""
    for k in keys:
        if obj is None:
            return None
        obj = obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)
    return obj


def _normalise_tool_calls(raw_calls: list) -> list:
    """Convert tool_call objects (or dicts) into plain dicts for message history."""
    out = []
    for tc in raw_calls:
        name = _get(tc, "function", "name")
        args = _get(tc, "function", "arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        out.append({"function": {"name": name, "arguments": args}})
    return out


def _parse_inline_tool_calls(content: str) -> list:
    """
    Fallback for models that output tool calls as JSON text in content
    instead of using the structured tool_calls field.

    Handles these formats:
      {"name": "fn", "arguments": {...}}
      {"function": {"name": "fn", "arguments": {...}}}
      ```json\\n{...}\\n```
    """
    if not content:
        return []

    # Strip markdown code fences
    text = re.sub(r'```(?:json|python)?\s*', '', content).strip()

    def _extract(obj: dict):
        # {"name": "fn", "arguments": {...}}
        if "name" in obj and "arguments" in obj:
            args = obj["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            return {"function": {"name": obj["name"], "arguments": args}}
        # {"function": {"name": "fn", "arguments": {...}}}
        if "function" in obj and isinstance(obj["function"], dict):
            fn = obj["function"]
            if "name" in fn:
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                return {"function": {"name": fn["name"], "arguments": args}}
        return None

    # Try the whole text as one JSON object first
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            call = _extract(obj)
            if call:
                return [call]
    except json.JSONDecodeError:
        pass

    # Scan for JSON objects anywhere inside the text
    calls = []
    for match in re.finditer(r'\{(?:[^{}]|\{[^{}]*\})*\}', content, re.DOTALL):
        try:
            obj = json.loads(match.group())
            if isinstance(obj, dict):
                call = _extract(obj)
                if call and call not in calls:
                    calls.append(call)
        except Exception:
            pass

    return calls

# ── Agent Loop ────────────────────────────────────────────────────────────────

def run_agent(task: str, model: str = MODEL, max_steps: int = MAX_STEPS,
              on_event=None, edit_approval_fn=None, ask_user_fn=None,
              history: list = None) -> str:
    """
    Agentic loop:
        user task → model → tool_call → result → model → ... → final answer

    on_event(dict)     — structured event callback for the UI (optional)
    edit_approval_fn   — callable(path, old, new, diff) -> bool for ask mode (optional)
    ask_user_fn        — callable(question, choices) -> str for user questions (optional)
    history (list)     — pass the same list across calls to maintain session memory.
                         Pass an empty list [] for a fresh session; the list is mutated
                         in place so the caller always holds the up-to-date conversation.
    """
    global _edit_approval_fn, _ask_user_fn
    _edit_approval_fn = edit_approval_fn
    _ask_user_fn = ask_user_fn

    def emit(event_type: str, **kwargs):
        """Send a structured event to the UI, and/or print for CLI."""
        ev = {"type": event_type, **kwargs}
        if on_event:
            on_event(ev)
        else:
            # CLI fallback — keep existing terminal output
            if event_type == "start":
                print(f"\n{'='*60}\nTASK : {kwargs['task']}\nMODEL: {kwargs['model']}\n{'='*60}")
            elif event_type == "agentmd":
                print(f"  [AGENT.md] loaded ({kwargs['lines']} lines)")
            elif event_type == "step":
                print(f"\n[step {kwargs['n']}]")
            elif event_type == "fallback":
                print(f"  [fallback] parsed {kwargs['count']} inline tool call(s) from content")
            elif event_type == "tool_call":
                print(f"  → {kwargs['name']}({kwargs['args_str']})")
            elif event_type == "tool_result":
                print(f"  ← {kwargs['preview']}")
            elif event_type == "final":
                print(f"\n{'─'*60}\nFINAL ANSWER\n{'─'*60}\n{kwargs['text']}")
            elif event_type == "max_steps":
                print("\n[max steps reached]")

    emit("start", task=task, model=model)

    cwd = os.getcwd().replace("\\", "/")
    tree = build_file_tree(cwd)

    # ── Load AGENT.md if it exists ────────────────────────────────────────────
    agent_md_path = os.path.join(cwd, "AGENT.md")
    if os.path.exists(agent_md_path):
        try:
            with open(agent_md_path, "r", encoding="utf-8") as f:
                agent_md = f.read().strip()
            emit("agentmd", lines=len(agent_md.splitlines()))
        except Exception:
            agent_md = ""
    else:
        agent_md = ""

    agent_md_section = (
        "PROJECT MEMORY — AGENT.md (written by you or the user in a previous session):\n"
        f"```\n{agent_md}\n```\n\n"
        if agent_md else
        "PROJECT MEMORY — no AGENT.md found in this directory yet.\n\n"
    )

    system_content = (
        "You are an autonomous coding agent. You act entirely on your own — "
        "you never ask the user to run code, read files, or provide information.\n\n"
        f"Current working directory: {cwd}\n\n"
        + agent_md_section +
        "FILE TREE (full layout of the working directory):\n"
        f"```\n{tree}\n```\n\n"
        "TOOLS:\n"
        "  read_file(path)                          — read a file\n"
        "  edit_file(path, old_string, new_string)  — surgical in-place edit (PREFERRED for fixes)\n"
        "  write_file(path, content)                — create or overwrite a whole file\n"
        "  run_shell(command)                       — run any shell command (python, pip, etc.)\n"
        "  run(code)                                — run a Python snippet directly\n"
        "  search(pattern, path='.', mode='files')  — glob files or grep content\n\n"
        "FILE NAVIGATION:\n"
        "  - Use the file tree to identify relevant files BEFORE calling tools.\n"
        "  - When the user mentions a project/folder, start with its entry point "
        "(main.py, __init__.py, or most central file) — not unrelated files.\n"
        "  - After reading a file, trace its imports and read those too.\n\n"
        "FIXING BUGS:\n"
        "  1. read the buggy file\n"
        "  2. read files it depends on to confirm correct method/variable names\n"
        "  3. use edit_file to apply the fix — do NOT just describe it\n"
        "     • if the same string appears multiple times, use replace_all=true\n"
        "     • never guess method names — verify them by reading the source first\n"
        "  4. use run_shell to run the fixed script and confirm it works\n\n"
        "AGENT.md — PROJECT MEMORY:\n"
        "  - AGENT.md persists project knowledge across sessions.\n"
        "  - Write or update it as your LAST tool call when the session involved:\n"
        "      • exploring a project's architecture or purpose for the first time\n"
        "      • fixing a bug that required reading multiple files to understand\n"
        "      • learning something about the codebase a future session shouldn't re-discover\n"
        "  - Do NOT write it for: quick one-off tasks, single-file edits, simple calculations.\n"
        "  - Include: project purpose, key files & roles, architecture, gotchas, run instructions.\n"
        "  - Keep it under 60 lines. Use markdown headings. Path: AGENT.md (current working directory)\n\n"
        "STRICT RULES:\n"
        "  - NEVER describe a fix without applying it — always use edit_file or write_file\n"
        "  - NEVER say 'please run' or 'please read' — do it yourself\n"
        "  - NEVER write open()/subprocess in Python — use the tools\n"
        "  - Call one tool at a time. Only give a final answer after verifying with run_shell."
    )

    system_msg = {"role": "system", "content": system_content}
    user_msg   = {"role": "user",   "content": task}

    if history is None:
        history = []

    if not history:
        # ── Fresh session ──────────────────────────────────────────────────────
        history.extend([system_msg, user_msg])
    else:
        # ── Continue session — refresh file tree, append new user turn ─────────
        history[0] = system_msg   # updated tree / AGENT.md, same conversation
        history.append(user_msg)

    messages = history

    for step in range(1, max_steps + 1):
        resp = ollama.chat(model=model, messages=messages, tools=TOOLS)

        # Normalise: handle both object-style and dict-style responses
        msg        = resp.message if hasattr(resp, "message") else resp["message"]
        content    = _get(msg, "content") or ""
        raw_calls  = _get(msg, "tool_calls") or []
        tool_calls = _normalise_tool_calls(raw_calls)

        # ── Fallback: model may have printed the tool call as JSON text ────────
        if not tool_calls:
            tool_calls = _parse_inline_tool_calls(content)
            if tool_calls:
                emit("fallback", count=len(tool_calls))
                content = ""

        # ── No tool calls → model is done ─────────────────────────────────────
        if not tool_calls:
            emit("final", text=content)
            _edit_approval_fn = None
            _ask_user_fn = None
            return content

        # ── Store assistant turn ───────────────────────────────────────────────
        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls
        })

        # ── Execute each tool, feed result back ───────────────────────────────
        emit("step", n=step)
        for tc in tool_calls:
            fn   = tc["function"]["name"]
            args = tc["function"]["arguments"]

            args_str = json.dumps(args, ensure_ascii=False)
            if len(args_str) > 120:
                args_str = args_str[:120] + "…"
            emit("tool_call", name=fn, args=args, args_str=args_str)

            handler = TOOL_DISPATCH.get(fn)
            result  = handler(**args) if handler else f"[unknown tool: {fn}]"

            preview = result[:300] + ("…" if len(result) > 300 else "")
            emit("tool_result", text=result, preview=preview)

            messages.append({"role": "tool", "content": result})

    emit("max_steps")
    _edit_approval_fn = None
    _ask_user_fn = None
    return content

# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # python agents.py "your task here"
        task = " ".join(sys.argv[1:])
    else:
        # interactive prompt
        print(f"Agent ready  (model: {MODEL})")
        print("Type your task and press Enter. Ctrl+C to exit.\n")
        task = input("Task: ").strip()
        if not task:
            print("No task given.")
            sys.exit(0)

    run_agent(task)
