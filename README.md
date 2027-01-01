<p align="center">
  <img src="extension/icons/128.png" width="112" alt="Floranslate icon">
</p>

<h1 align="center">Floranslate</h1>

<p align="center">
  A Windows app that translates the <b>text inside the images</b> of comics you read in Chrome, right where it appears
</p>

<p align="center">
  <b>English</b> |
  <a href="README.ko.md">한국어</a> |
  <a href="README.ja.md">日本語</a> |
  <a href="README.zh-CN.md">简体中文</a> |
  <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <img alt="Windows 10, 11 (64-bit)" src="https://img.shields.io/badge/Windows-10%20%7C%2011%20(x64)-c8742e">
  <img alt="Chrome extension, Manifest V3" src="https://img.shields.io/badge/Chrome-Manifest%20V3-c8742e">
  <a href="LICENSE"><img alt="License: PolyForm Noncommercial 1.0.0" src="https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-555"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#translation-services">Translation services</a> ·
  <a href="#troubleshooting">Troubleshooting</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

> **Note:** This project was called FloraTL until January 1, 2027. Version 1.0.2 and earlier still use the old name in the app and in the file names.

Your browser's built-in translation skips text that is part of an image. Floranslate reads the comic on your screen, translates it and puts the translation where the original text was. The image itself is left untouched, so you can switch back to the original at any time.

> [!NOTE]
> Reading and erasing the text and restoring the background all happen **on your PC**. If you stay with the default, local AI, the dialogue never leaves your PC either.

## Features

- **Translation in place**: Line breaks and font size adapt to the shape of each speech bubble, and the translation stays put when you scroll.
- **Keeps going**: Once you start translating in a tab, Floranslate carries on as you turn the page or scroll. Bubbles appear one by one as they are finished.
- **Made for Japanese comics**: Reads vertical text and furigana, tells panels apart and translates them in reading order. For webtoons and other comics that read left to right, you can switch the direction.
- **Background restoration**: Speech bubbles are cleared with their background color. Where text covers the artwork, the LaMa model fills in what was behind it.
- **Name dictionary for each work**: Collects character names and keeps their spelling consistent throughout a work. You can add names in bulk or export them to a file.
- **Choice of translation service**: Use local AI or LibreTranslate for free, or ChatGPT or Gemini with your own account. With these, you pick the model and the effort level.
- **Five display languages**: English, Korean, Japanese and Chinese (Simplified and Traditional). You choose one during installation and can change it later in `Settings`.
- **Choice of font**: Download any of 7 recommended free fonts from the app, or use your own font files and the fonts installed in Windows.
- **Memory management**: Unloads the models when you have not translated for a while, or right away with `Unload models` in the app, and frees RAM and graphics memory as soon as you turn translation off.

**Floranslate focuses on translating Japanese and English comics into Korean.** It reads Japanese, English and Chinese (Simplified and Traditional), and can detect the language automatically. It can also translate into these languages, with names kept separately for each of them. The recommended fonts and the readings taken from furigana are for Korean only.

## How it works

```mermaid
flowchart LR
    A["Chrome extension<br>takes the visible comic"] --> B["Read the text<br>PaddleOCR · CharSpot"]
    subgraph PC["Translation engine on your PC (127.0.0.1)"]
        B --> C["Translate<br>local AI or the chosen service"]
        B --> D["Erase text · restore background<br>LaMa"]
    end
    C --> E["Chrome extension<br>shows it in place"]
    D --> E
```

## Requirements

- Windows 10 (1809 or later) or 11, 64-bit
- Google Chrome
- An internet connection and disk space for the installation. The table below shows the download sizes. Once installed, Floranslate takes up a little more (about 9 GB for the NVIDIA setup).

You do not need a graphics card. The app picks a setup that suits your PC during installation, and you can change it later in `Settings`.

| Setup | Reads text on | Download |
|---|---|---:|
| NVIDIA with 6 GB or more (RTX 30 series or later) | Graphics card | about 7.1 GB |
| Any other PC (AMD, integrated graphics, no graphics card) | CPU | about 4.0 GB |

- Both setups use the same translation model, Hy-MT3 1.8B.
- Hy-MT3 7B is more accurate than 1.8B, but takes about four times as long to translate. If you want it, download it in `Storage` (3.5 GB, 8 GB of graphics memory or more recommended).
- Choose the usual model and those for Japanese, English and Chinese in `Translation`, and download or delete each model in `Storage`.
- You can also bring another translation model. In `Storage`, enter a Hugging Face address or choose a GGUF file on your PC. The app has not checked such a model, so its quality and terms of use are yours to check.
- Reading text on an NVIDIA graphics card needs driver 528 or later.
- So far, only the NVIDIA 8 GB setup has been tested on real hardware.

## Installation

### 1. Install the app

1. Download `Floranslate-<version>-Setup.exe` from [Releases](https://github.com/Floranslate/Floranslate/releases/latest), run it and choose your language. It does not need administrator rights. To use Floranslate without installing it, extract `Floranslate-<version>-Windows-x64.zip` into a new folder and run `Floranslate.exe`.
2. In the app, press **Install everything**. This downloads the text reader, its models and the local AI. If you close the app or lose your connection, the download picks up where it left off.

Everything is stored in `%LOCALAPPDATA%\WebImageTranslator`.

### 2. Connect the Chrome extension

You only do this once. The app's `Chrome` screen shows the same steps.

1. In the app, press **Open Chrome**. This also copies the path of the extension folder.
2. On the `chrome://extensions` page that opens, turn on **Developer mode**.
3. Press **Load unpacked**, paste the copied path and select the folder.

The extension now connects to the app automatically. It is updated together with the app, so leave Developer mode on.

## Usage

1. Start Floranslate and open a comic in Chrome.
2. Press **Start translating** on the app's home screen. You can also click the extension's button in Chrome and choose **Translate the images on screen**.
3. After that, just turn the page or scroll. Floranslate keeps translating.

| To do this | Use |
|---|---|
| Switch between original and translation | `Original` at the bottom right of the page, or `Original / translation` in the popup |
| Translate only one area | `Translate a selected area` in the popup |
| Translate again from scratch | `Translate again from scratch` in the popup |
| Change the reading direction for webtoons or Japanese comics | `Reading direction` in the popup |
| Translate a favorite site as soon as it opens | `Always translate this site on opening` in the popup |
| Decide how a name is spelled, separately for each language you translate into | `Suggested names` in the popup, or `Works & names` in the app |
| Choose the model and effort of ChatGPT or Gemini | `Translation` → `Model`, `Effort` in the app |
| Translate sound effects drawn on the artwork of Japanese comics (off by default) | `Translation` → `Translate sound effects` in the app |
| Choose whether to translate signs and other text outside balloons | `Translation` → `Text outside balloons` in the app |
| Choose whether to use the dictionary of Japanese idioms and greetings (on by default, local AI into Korean only) | `Translation` → `Japanese phrase dictionary` in the app |
| Choose whether AI redraws the picture where letters were erased | `Translation` → `Repaint the background` in the app |
| Change the language of the app and the extension | `Settings` → `Language` in the app. It asks whether to change the translation language too |
| Unload the models from the graphics card when you are done reading | `Unload models` on the home screen of the app |
| Stop translating and free the memory | Turn off the translation switch in the popup or the app |

## Translation services

Choose one in the app's `Translation`. If you choose an external service, the app first tells you what is sent and where, and only uses it once you agree.

| Service | Leaves your PC | You need | Cost |
|---|---|---|---|
| **Local AI** (Ollama + Hy-MT3, default) | Nothing | Included in the installation | Free |
| **Light translation** (LibreTranslate) | Nothing | Download in `Storage`, about 1 GB | Free, lower quality |
| **ChatGPT subscription** (experimental) | The text that was read and name spellings | ChatGPT sign-in | Uses your subscription's limit |
| **Gemini subscription** | The text that was read and name spellings | [Antigravity CLI](https://antigravity.google/docs/install), installed and signed in | Uses your subscription's limit |

- With an external service, you choose the **model** and the **effort** separately. Once your account is connected, the models you can use appear in the list. At a higher effort the model thinks longer, so it is slower and uses more of your limit. The available levels depend on the model.
- The ChatGPT subscription **has not been tested with a real account yet.**
- Text sent to Gemini may be used to improve Google's products and may be reviewed by people. You can turn this off in Antigravity's settings.
- Use external services only with your own account, for yourself, on your own PC.
- If a translation fails, Floranslate does not quietly switch to another service. You can turn on `If it fails, use another method`, and even then it only uses translators running on your PC.

## Privacy and permissions

- The translation engine only runs on `127.0.0.1`, so other devices cannot reach it, and only an extension with the connection code can use it.
- Images never leave your PC, whichever translation service you choose.
- The authors of Floranslate do not collect usage data or personal information. The app does connect to sites such as Hugging Face, PyPI and GitHub to download programs, models and fonts.
- If you translate with Gemini, Google's program on your PC may send details such as your Windows version and the path of the working folder along with the text. The path contains your Windows user name. What is sent to an external service falls under that company's terms and privacy policy.
- The extension asks for access to all sites because it has to read the comic on your screen each time you turn the page, without another click. What it reads goes only to the engine on your PC.
- Your ChatGPT sign-in is stored encrypted with your Windows account, though this cannot protect it from other programs running under the same account. The app neither reads nor stores your Gemini sign-in.
- There is no feature for saving or exporting translated images.

> [!IMPORTANT]
> Some sites forbid translation or screen capture in their terms. Please check the terms of the sites you use and respect the copyright of the works you read.

## Troubleshooting

<details>
<summary><b>The extension does not connect</b></summary>

In the app's `Chrome` screen, press **New connection** and wait about a minute. If that does not help, remove the extension in `chrome://extensions` and add it again [as described above](#2-connect-the-chrome-extension).

</details>

<details>
<summary><b>Nothing happens when I press Start in the app</b></summary>

Make sure Chrome is open and the tab with the comic is in front. If Chrome has been idle, it can take about a minute. The extension's button always starts right away.

</details>

<details>
<summary><b>The first page takes unusually long</b></summary>

If you have just started the app or have not used it for a while, the models need to be loaded first. You can set a longer time in `Settings` → `Free memory when idle` to wait less often, but graphics memory stays in use for longer.

</details>

<details>
<summary><b>My games are running slowly</b></summary>

Turn translation off in the popup or the app while you play. This frees all the memory, and automatic translation pauses until you turn it back on. `Unload models` in the app frees the same memory but leaves translation on, so the models load again when you turn a page.

</details>

<details>
<summary><b>Some images are not translated</b></summary>

Small images, such as covers in a list, are skipped on purpose. To translate one, select it with `Translate a selected area`. DRM-protected content, videos and Chrome's own pages cannot be translated.

</details>

<details>
<summary><b>A name is translated incorrectly</b></summary>

Enter its spelling in `Works & names` in the app or `Suggested names` in the popup. The page you are reading is updated right away.

</details>

<details>
<summary><b>The app says my model is not available</b></summary>

Your account may no longer offer that model. Open `Translation` in the app again to refresh the list, then choose another one.

</details>

<details>
<summary><b>Other errors</b></summary>

First try `Settings` → `Restart the translation engine`. If that does not help, you can find the details in `Settings` → `Logs`.

</details>

## Known limitations

- Messy handwriting and sound effects drawn into the artwork may be missed or misread.
- Where text covered the artwork, the model guesses what was behind it, so the result can differ from the real drawing.
- Dialogue can end up in the wrong order if panels have no borders or the artwork spills out of them.
- If an image looks small on your screen, zoom in before translating for better results.
- Text on the page may flicker briefly while the screen is being read.

## License

Floranslate is released under the [PolyForm Noncommercial License 1.0.0](LICENSE). This is only a summary; the license text is what counts.

- You are free to use, modify and share Floranslate for noncommercial purposes. Commercial use requires separate permission.
- When you share the original or a modified version, credit the source by including the license text (or a link to it) and the `Required Notice:` line at the top of `LICENSE`.
- Floranslate is provided as is, without any warranty. Translations are made by AI and can be wrong. As far as the law allows, the authors are not liable for damage caused by using it.

The models, libraries and fonts that Floranslate uses come with their own licenses. See the [third-party notices](THIRD_PARTY_NOTICES.md) for the full list.

Floranslate is an unofficial program and is not affiliated with OpenAI or Google. ChatGPT, Gemini, Chrome and other product names are trademarks of their owners.
