# Tested Windows environment · 9 December 2026

This version snapshot records the main packages used in the validation runs. [Normal installation, services and environment variables](INTEGRATION.md)

| Layer | Observed versions or settings |
|---|---|
| Host | Windows 11 build 26300, CPython 3.13.7 x64, Ryzen 9 5900HX, 27.86 GiB usable RAM, RTX 3050 Laptop GPU with 4 GiB VRAM. Measured tensor inference used CPU. |
| Retrieval | LlamaIndex core 0.14.26, Chroma vector adapter 0.7.0, Hugging Face embedding adapter 0.9.0, ChromaDB 1.5.9, Sentence Transformers 6.3.0, PyTorch 2.15.0+cpu, NumPy 2.5.5 |
| App and orchestration | Streamlit 1.68.0, LangGraph 1.3.0, LangChain 1.5.3, LangChain Core 1.9.2, LangChain Groq 1.2.1, FastMCP 4.2.7, Pydantic 2.14.4 |
| Evaluation transport | Ragas 0.4.4, Instructor 1.18.0, Groq SDK 1.7.0, HTTPX 0.29.0 |
| Graph and rails | Neo4j Community 5.26.35, Python driver 5.28.8, NeMo Guardrails 0.25.0 in the isolated overlay. Legacy LLMRails deprecation warnings were observed. |
| Model IDs | BAAI/bge-small-en-v1.5, sentence-transformers/all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L-6-v2, openai/gpt-oss-20b, qwen/qwen3.8-27b, allam-2-7b. The frozen judge was openai/gpt-oss-120b. |
| Local inference | Ollama expects a loopback daemon with one downloaded model. The adapter and offline boundary were tested with simulated HTTP. An actual local model run is pending a reachable daemon and teammate hardware. |

`python -m pip check` passed in the base environment. The main v3 local and cloud case replays used the base environment, with NeMo disabled and its overlay absent from the import path. Live NeMo tests used the separate overlay alongside the live HTTP MCP service. Dependency resolution on a clean teammate checkout remains pending.
