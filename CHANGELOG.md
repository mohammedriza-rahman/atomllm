# Changelog

All notable changes to AtomLLM will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] — 2026-02-18

### 🎉 Initial Release

#### Added
- `Model` class — load and run free local AI models with one line of code
- `Model.auto()` — automatically selects the best model for your hardware
- `model.ask()` — single-turn Q&A with optional system prompt and temperature control
- `model.stream()` — streaming token-by-token output
- `model.chat()` — interactive multi-turn terminal chat with history
- `list_models()` — hardware-aware model browser with tier and task filtering
- `get_model_info()` — fetch full metadata for any model
- `detect_hardware()` — detect RAM, CPU, GPU and assign a hardware tier
- `atom` CLI — terminal commands: `list`, `ask`, `chat`, `hardware`, `info`, `version`
- Built-in registry of 15 curated free models across 4 hardware tiers
- Weekly remote registry updates (falls back to offline list gracefully)
- Automatic model caching to `~/.cache/atomllm/`
- Auto CPU/GPU device detection

#### Models Included (v0.1)
- **Potato:** SmolLM2 135M, Qwen 2.5 0.5B, TinyLlama 1.1B, Gemma 3 1B, DeepSeek R1 1.5B
- **Basic:** SmolLM2 1.7B, Qwen 2.5 1.5B, Llama 3.2 1B, EXAONE 3.5 2.4B, Phi-3.5 Mini
- **Mid:** Llama 3.2 3B, Qwen 2.5 Coder 3B, Gemma 3 4B, Mistral 7B
- **High:** Phi-4 14B, Llama 3.1 8B

---

## Upcoming

### [0.2.0] — Planned
- GGUF/llama.cpp backend for better CPU-only performance
- Improved streaming reliability
- `atom benchmark` CLI command
- Better error messages with actionable suggestions

### [0.3.0] — Planned
- Vision model support (image understanding)
- `Model.from_hf()` convenience constructor

### [1.0.0] — Planned
- NPM package (`npm install atomllm`)
- Stable API commitment
- Browser-local inference via ONNX
