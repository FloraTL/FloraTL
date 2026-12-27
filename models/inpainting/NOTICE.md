# LaMa background restoration model

The program downloads the unmodified `lama_fp32.onnx` model distributed by
[Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX), revision
`c3c0c9e468934d62e79c329e35d82dd09ff8c444`, under Apache License 2.0.

- Original research and code: [advimman/lama](https://github.com/advimman/lama)
- Original copyright: Copyright 2021 Samsung Research
- ONNX export: [Carve-Photos/lama](https://github.com/Carve-Photos/lama)
- Model SHA-256: `1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6`
- License text: `LICENSE.txt` in this directory

The model runs locally through ONNX Runtime. Image processing never downloads
models or uploads images. The application has its own coordinate-preserving
tiling, masking and compositing implementation; it does not bundle the research
repository's training code. Model output is an estimate of the hidden background.
