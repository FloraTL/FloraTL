# 更新紀錄

[English](../CHANGELOG.md) | [한국어](CHANGELOG.ko.md) | [日本語](CHANGELOG.ja.md) | [简体中文](CHANGELOG.zh-CN.md) | **繁體中文**

Floranslate 各版本的變更內容。安裝檔在 [Releases](https://github.com/Floranslate/Floranslate/releases) 頁面。更新時請先關閉 Floranslate，再執行新的安裝程式。設定、人名詞典和已下載的模型都會保留。

## [1.0.2](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.2) - 2026-12-30

### 新增

- 應用程式、Chrome 擴充功能、提示訊息和安裝程式支援繁體中文、簡體中文、英文、日文和韓文。安裝時選擇語言，之後可以在`設定` → `介面語言`中變更。
- 變更介面語言時，會詢問是否同時變更翻譯語言。可以讓應用程式以後沿用您的選擇，也可以在`設定`中重新變更。
- 新增日文和中文（簡體、繁體）的 README 和更新紀錄。

### 變更

- 使用本機 AI 翻譯成韓文以外的語言時，如果譯文中殘留原文的文字，會再翻譯一次。

## [1.0.1](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.1) - 2026-12-30

### 新增

- 可以為日文、英文、中文分別選擇模型，並逐一下載或刪除模型。
- 可以透過 Hugging Face 網址或電腦上的 GGUF 檔案新增其他翻譯模型。
- 可以依翻譯語言分別設定人名的譯名。

### 變更

- 預設翻譯模型改為更小、更快的 Hy-MT3 1.8B。更準確但較慢的 Hy-MT3 7B 可以在`儲存空間`中下載。

### 修正

- 修正了相連的對話框文字混在一起，或譯文被其他對話框遮住的問題。
- 修正了 Windows 使用者資料夾名稱為韓文時無法辨識文字的問題。

## [1.0.0](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.0) - 2026-12-27

- 首個公開版本。
