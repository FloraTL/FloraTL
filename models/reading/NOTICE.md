# CharSpot base text reading model

The program downloads the `model_fast.onnx` model (renamed to
`charspot_base.onnx`) and includes its character list, unmodified, distributed by
[muscgab/manga-ocr-charspot-base](https://huggingface.co/muscgab/manga-ocr-charspot-base),
revision `7c923948cd77515fdec9c09c1d11d77ca318ac2c`, under Apache License 2.0.

- Code: [muscgab/manga-ocr-charspot](https://github.com/muscgab/manga-ocr-charspot),
  revision `eebd986149367f045b6525a9f59eb8e88a942440`, Apache License 2.0.
  `server/app/ocr/speech_reader.py` adapts its image preparation and character
  list loading.
- Model SHA-256: `b5c0f3a20efe42569be2ea21d2a1cc4a976665736d772f01ac543f3ef74d7c2c`
- License text: `LICENSE.txt` in this directory
- The author states that training used text labels of the
  [animetext-ocr](https://huggingface.co/datasets/JustANormalTinkerer/animetext-ocr)
  dataset (CC BY-NC-SA 4.0) and private manga crops, and releases the weights
  under Apache License 2.0 without any training images.

The model runs locally through ONNX Runtime. Reading a page never downloads
models or uploads images.

# Kanji readings

`kanji_readings.txt` lists the Japanese readings (field `kJapanese`) of the kanji
in Shift JIS, taken from `Unihan_Readings.txt` of the
[Unicode Han Database](https://www.unicode.org/reports/tr38/), Unicode 18.0.0,
and converted to hiragana.
Copyright © 1991-2026 Unicode, Inc., used under the Unicode License V3
(`LICENSE-UNICODE.txt` in this directory).
