# CharSpot v2 base text reading model

The program downloads the `model_fast.onnx` model (renamed to
`charspot_v2_base.onnx`) and includes its character list, unmodified, distributed by
[muscgab/manga-ocr-charspot-v2-base](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base),
revision `3f3bbaed5d98be333f4b61d39cc83edde42ad571`, under Apache License 2.0.

- Code: [muscgab/manga-ocr-charspot](https://github.com/muscgab/manga-ocr-charspot),
  revision `eebd986149367f045b6525a9f59eb8e88a942440`, Apache License 2.0.
  `server/app/ocr/speech_reader.py` adapts its image preparation and character
  list loading.
- Model SHA-256: `c61c913a4ee3161552feb298c9ffa59b713de17c12c481d6fc9b01ca95240107`
- License text: `LICENSE.txt` in this directory
- The author states that training used crops of the
  [animetext-ocr](https://huggingface.co/datasets/JustANormalTinkerer/animetext-ocr)
  dataset (CC BY-NC-SA 4.0), private manga crops and drawn ones, with labels voted
  by several text readers, and releases the weights under Apache License 2.0
  without any training images.

The model runs locally through ONNX Runtime. Reading a page never downloads
models or uploads images.

# Kanji readings

`kanji_readings.txt` lists the Japanese readings (field `kJapanese`) of the kanji
in Shift JIS, taken from `Unihan_Readings.txt` of the
[Unicode Han Database](https://www.unicode.org/reports/tr38/), Unicode 18.0.0,
and converted to hiragana.
Copyright © 1991-2026 Unicode, Inc., used under the Unicode License V3
(`LICENSE-UNICODE.txt` in this directory).

# Usual words

`usual_words.txt` lists the words in kanji that occur at least twice in the Japanese
sentences of [Tatoeba](https://tatoeba.org), exported on 2026-12-31 and used under
[CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). Only the
words were taken out of them; the sentences themselves are not included. The program
reads the ruby of words that are not in this list.
