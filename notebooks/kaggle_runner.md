# Kaggle GPU Overflow Notes (`nahiwin`)

Use Kaggle GPUs only for runs exceeding the RTX 3060 12 GB budget (e.g., `Qwen2.5-14B/32B-Instruct`, vLLM comparisons, or large multi-seed sweeps).

## Safety Rules
- Never commit or print `~/.kaggle/nahiwin_access_token`.
- Keep exact dataset SHA-256 manifests and random seeds identical to RTX 3060 configs so comparisons stay matched.
- Save raw per-example JSONL outputs and `nvidia-smi` telemetry with every notebook run.
