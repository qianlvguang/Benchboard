# Benchboard

Standalone evaluation suite and data recipe accounting toolkit for `Qwen3.8-Flash-Next` and subsequent Qwen multimodal models.

## Pillars (General Capability)

1. **STEM Reasoning** (`35%`) — `GPQA Diamond`, `AIME 25/26`, `SuperGPQA (STEM)`, `HLE`, `MMMU-Pro`, `MathVision`, `VisuLogic`, `CharXiv (RQ)`
2. **Multimodal Vision** (`20%`) — `MMStar`, `HallusionBench`, `ZeroBench`, `HRBench`, `BLINK`, `MuirBench`, `OCRBench v2`
3. **World Knowledge & Humanities (Objective)** (`15%`) — `Chinese-SimpleQA`, `SimpleQA`, `ChineseSimpleVQA`, `SimpleVQA`, `CMMLU`/`C-Eval` (filtered), `CCBench`, `MMLU-Pro` (filtered), `SuperGPQA` (humanities/social science)
4. **Multilingual (EU 15 + Americas)** (`15%`) — `PolyMath`, `Global-MMLU`, `MMLU-ProX`, `INCLUDE`, `Kaleidoscope`, `MTVQA`
5. **Instruction Following** (`15%`) — `IFBench`, `IFEval`, `Multi-IF`, `MM-IFEval` (native `VLMEvalKit`), `JSONSchemaBench` (`disable_constrained_decoding: true`)

Zero Agent, zero RAG, zero Tool/Function Calling/MCP, zero Coding/SQL.

## Offline Verification

Core modules and offline unit tests use pure Python stdlib (no third-party packages required):

```bash
python3 -m unittest discover -s tests -v
```

See [docs/DESIGN.md](docs/DESIGN.md) for the full design specification.
