# 更新日志

[English](../CHANGELOG.md) | [한국어](CHANGELOG.ko.md) | [日本語](CHANGELOG.ja.md) | **简体中文** | [繁體中文](CHANGELOG.zh-TW.md)

Floranslate 各版本的变更内容。安装文件在 [Releases](https://github.com/Floranslate/Floranslate/releases) 页面。更新时请先关闭 Floranslate，再运行新的安装程序。设置、人名词典和已下载的模型都会保留。

## [1.0.2](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.2) - 2026-12-30

### 新增

- 应用、Chrome 扩展程序、提示信息和安装程序支持简体中文、繁体中文、英语、日语和韩语。安装时选择语言，之后可以在`设置` → `界面语言`中更改。
- 更改界面语言时，会询问是否同时更改翻译语言。可以让应用以后沿用您的选择，也可以在`设置`中重新更改。
- 新增日语和中文（简体、繁体）的 README 和更新日志。

### 变更

- 使用本地 AI 翻译成韩语以外的语言时，如果译文中残留原文的文字，会再翻译一次。

## [1.0.1](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.1) - 2026-12-30

### 新增

- 可以为日语、英语、中文分别选择模型，并逐个下载或删除模型。
- 可以通过 Hugging Face 地址或电脑上的 GGUF 文件添加其他翻译模型。
- 可以按翻译语言分别设置人名的译名。

### 变更

- 默认翻译模型改为更小、更快的 Hy-MT3 1.8B。更准确但较慢的 Hy-MT3 7B 可以在`存储空间`中下载。

### 修复

- 修复了相连的对话框文字混在一起，或译文被其他对话框遮住的问题。
- 修复了 Windows 用户文件夹名称为韩文时无法识别文字的问题。

## [1.0.0](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.0) - 2026-12-27

- 首个公开版本。
