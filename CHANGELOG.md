# Changelog

**English** | [한국어](docs/CHANGELOG.ko.md) | [日本語](docs/CHANGELOG.ja.md) | [简体中文](docs/CHANGELOG.zh-CN.md) | [繁體中文](docs/CHANGELOG.zh-TW.md)

What changed in each version of Floranslate. The files are on the [Releases](https://github.com/Floranslate/Floranslate/releases) page. To update, close Floranslate and run the new setup file; your settings, name dictionary and downloaded models are kept.

## [1.0.3](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.3) - 2027-01-01

### Changed

- The app is now called Floranslate instead of FloraTL. Your settings, name dictionary and downloaded models are kept. If you use the ZIP, delete the old FloraTL folder and its shortcuts yourself.
- **Sound effects drawn on the artwork of Japanese comics are no longer translated by default.** To translate them, turn on `Translation` → `Translate sound effects`. Short words in speech bubbles and other meaningful text outside them are still translated.
- Dialogue in Japanese comics is read with a newer model, CharSpot v2. After updating, press `Install everything` once to download it (about 0.2 GB). The earlier model is then removed.
- Japanese pages you have already translated are read once more the first time you open them.

### Added

- A dictionary of Japanese idioms and greetings, so that they are not translated word for word. It is used when a Hy-MT3 model on your PC translates Japanese into Korean, and you can turn it off in `Translation` → `Japanese phrase dictionary`.
- A dictionary of common Japanese sound effects.
- When a Hy-MT3 model translates Japanese into Korean, it is also told how names and unusual words are read, based on the furigana printed beside them.

### Fixed

- Some speech bubbles and short words were left out.
- The text of different speech bubbles or panels was joined together, and sound effects close to each other were read as one.
- Text on black panels was cut off, or the original stayed under the translation.
- A translation could run out of a spiky speech bubble.
- Parts of outlined letters were left behind.

## [1.0.2](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.2) - 2026-12-30

### Added

- The app, the Chrome extension, the messages and the setup program are available in English, Korean, Japanese and Chinese (Simplified and Traditional). You choose the language during installation and can change it in `Settings` → `Language`.
- When you change the display language, the app asks whether to change the language it translates into as well. You can keep your answer for the next time, and change it later in `Settings`.
- README and changelog in Japanese and Chinese (Simplified and Traditional).

### Changed

- When translating into a language other than Korean with local AI, text that comes back with letters of the original left in it is translated once more.

## [1.0.1](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.1) - 2026-12-30

### Added

- Choose a separate model for Japanese, English and Chinese, and download or delete models one by one.
- Bring your own translation model from a Hugging Face address or a GGUF file on your PC.
- Set the spelling of a name separately for each language you translate into.

### Changed

- The default translation model is now the smaller and faster Hy-MT3 1.8B. Hy-MT3 7B, which is more accurate but slower, can be downloaded in `Storage`.

### Fixed

- The text of touching balloons was mixed up, or a translation was covered by another balloon.
- Text could not be read when the name of the Windows user folder was in Korean.

## [1.0.0](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.0) - 2026-12-27

- First public version.
