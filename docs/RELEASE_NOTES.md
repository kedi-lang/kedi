# Unreleased

## Native GEPA evaluation

- Install `kedi[gepa]` in place of `kedi[dspy]`. The new extra brings in
  `gepa>=0.1.4,<0.2` without DSPy or LiteLLM.
- `--optimizer-model` now defaults to the target span's normal model. Set it
  only to override the current target. Check `KEDI_OPTIMIZER_MODEL` in
  existing environments. Reflection uses a separate adapter and defaults to
  the runtime model. Choose it with `--optimizer-reflection-model`.
- Existing optimized prefix and score JSON files retain their format. Old
  DSPy search checkpoints cannot resume. Back up both JSON files and the
  checkpoint directory before running `--optimizer-fresh`, which deletes all
  three and starts from source.

See the [GEPA guide](GEPA_GUIDE.md) for model selection, costs and validation.
