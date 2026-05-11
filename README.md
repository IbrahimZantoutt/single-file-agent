# Single File Agent

A minimal, self-contained AI coding agent in a single file. Give it a task, and it reads, edits, and executes files autonomously using a clean agentic loop — no orchestration overhead, no configuration required.

Useful as a starting point for building your own agent, or for simple coding tasks where you want direct control over what the agent does.

Runs locally using [Ollama](https://ollama.com).

---

## Features

- **6 core tools:** read file, edit file (string replacement), write file, run shell command, execute Python snippet
- **Edit approval modal** — the agent proposes every file change before applying it, so you stay in control
- **Streaming output** — responses stream token by token via SSE
- **Session memory** — conversation history persists across messages within a session
- **Model selector** — switch between any locally available Ollama model from the UI

---

## Tech Stack

- **LLM:** Ollama (local)
- **Backend:** Python, FastAPI
- **Frontend:** HTML + vanilla JS, Server-Sent Events (SSE)

---

## Getting Started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running

```bash
ollama pull qwen2.5-coder:7b
```

### Setup

```bash
git clone https://github.com/IbrahimZantoutt/single-file-agent.git
cd single-file-agent
pip install fastapi uvicorn ollama
```

### Run

```bash
python Agent/ui.py
```

Open [http://localhost:8000](http://localhost:8000), type a task, and watch the agent work.

---

## Project Structure

```
Agent/
├── agents.py    # Agentic loop, tool definitions, and tool execution
└── ui.py        # FastAPI server and streaming frontend
```
