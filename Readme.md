# OxDiff

A light-weight Rust library to run Stable Diffusion pipelines on ONNX runtimes, keeping the dependencies small for easier integeration.

## Requirements

An ONNX checkpoint exported via [Olive](https://github.com/microsoft/Olive) or
[Optimum](https://huggingface.co/docs/optimum).


## Examples

Generate an image:

```bash
cargo run --example run_pipeline -- \
  --checkpoint /path/to/checkpoint \
  --prompt "a blue parrot" \
  --ep cpu \
  --out output.png
```