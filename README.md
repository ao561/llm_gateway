# llm_gateway

A small LLM gateway built with FastAPI. It currently forwards chat requests to Ollama.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Install [Ollama](https://ollama.com), start it, and pull a model:

```sh
ollama pull llama3.2
```

## Run

```sh
uvicorn app.main:app --reload
```

```sh
curl http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"model": "llama3.2", "messages": [{"role": "user", "content": "Say hello"}]}'
```

Streaming is not supported yet. Unknown request fields are passed through to Ollama.

## Configuration

See `.env.example`.

## Test

```sh
pytest
```
