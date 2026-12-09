# Strata Qwen4-35B-A3B Tuning

Configs, a CUDA patch and adapter weights for running Qwen4-35B-A3B (`UD-IQ4_XS`) and the 72-layer `Looped-Qwen4-35B-A3B-Sol62` on [Niko1221/Strata](https://github.com/Niko1221/Strata) with a 12 GB RTX 3080 Ti.

## Results

RTX 3080 Ti 12 GB, `UD-IQ4_XS`, `int8` KV:

| Engine / Config | Eff. Layers | Avg Speed | Peak Speed | Spec Acc. | Total `<think>` Tok | AIME Math `<think>` | 4-Task Wall-Clock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock Qwen4-35B-A3B (`T=1`) | 40L | 227.7 tok/s | 237.2 tok/s | 52.3% | 9,042 | 2,817 (FAIL) | 41.80 s |
| Orig Looped (`T=3`, Strata CUDA) | 72L | 140.5 tok/s | 152.2 tok/s | 59.3% | 7,328 (-19.0%) | 1,158 (PASS) | 57.26 s |
| Sol62 Quota + ThinkOnly (`T=2`) | 56L | 187.9 tok/s | 215.8 tok/s | 63.1% (72.5% pk) | 7,157 (-20.8%) | 663 (PASS) | 43.03 s |
| Sol62-v1 Post-Trained (`T=2`) | 56L | 168.3 tok/s | 192.7 tok/s | 63.9% | 6,576 (-27.3%) | 607 (PASS) | 43.94 s |
| Sol62-v1 Post-Trained (`T=3`) | 72L | 142.3 tok/s | 163.9 tok/s | 63.8% (67.2% pk) | 4,933 (-45.4%) | 543 (PASS) | 43.78 s |

## Reproduce

1. Apply `looped-sol62/patch/strata-looped-sol62.patch` to a Strata checkout, copy `looped-sol62/patch/loop_adapter.hpp` to `engine/include/strata/core/`, and build.
2. Set `STRATA_LOOP_ADAPTER` to `looped-sol62/weights/loop_adapter_sol62_v1.safetensors`, `STRATA_LOOP_DEPTH` to `2` or `3`, and `STRATA_LOOP_THINK_ONLY=1`.
3. Run with `--expert-profile looped-sol62/profiles/expert-profile-sol62-quota.bin --kv int8`.

For the non-looped model, start from `configs/config-512k-lossless.json` or `configs/config-64k-stable-peak.json` and replace the local model paths with your own.

## More

- [docs/looped-sol62.md](docs/looped-sol62.md): Sol62 port, held-out validation and repo contents.
- [docs/dual-gpu-benchmarks.md](docs/dual-gpu-benchmarks.md): RTX PRO 6000 and RTX 3080 Ti tuning tables, and the upstream PR ([Niko1221/Strata#7936](https://github.com/Niko1221/Strata/pull/7936)).
- `mcp/strata_subagent_mcp.py`: stdio MCP server for a local Strata endpoint.

## License

MIT
