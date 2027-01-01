# 패치 내역

[English](../CHANGELOG.md) | **한국어** | [日本語](CHANGELOG.ja.md) | [简体中文](CHANGELOG.zh-CN.md) | [繁體中文](CHANGELOG.zh-TW.md)

Floranslate의 버전마다 바뀐 점입니다. 설치 파일은 [Releases](https://github.com/Floranslate/Floranslate/releases)에 있습니다. 업데이트하려면 Floranslate를 닫고 새 설치 파일을 실행하세요. 설정, 이름 사전, 받아 둔 모델은 그대로 남습니다.

## [1.0.2](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.2) - 2026-12-30

### 추가

- 앱, Chrome 확장, 안내 문구, 설치 프로그램을 한국어, 영어, 일본어, 중국어(간체·번체)로 쓸 수 있습니다. 언어는 설치할 때 고르고 `설정` → `언어`에서 바꿀 수 있습니다.
- 화면의 언어를 바꾸면 번역할 언어도 함께 바꿀지 물어봅니다. 고른 답을 다음에도 그대로 쓰게 할 수 있고, `설정`에서 다시 바꿀 수 있습니다.
- 일본어와 중국어(간체·번체) README와 패치 내역을 추가했습니다.

### 변경

- 로컬 AI로 한국어가 아닌 언어로 번역할 때, 번역문에 원문 글자가 남으면 한 번 더 번역합니다.

## [1.0.1](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.1) - 2026-12-30

### 추가

- 일본어, 영어, 중국어에 쓸 모델을 따로 고르고, 모델을 하나씩 받거나 지울 수 있습니다.
- Hugging Face 주소나 PC에 있는 GGUF 파일로 다른 번역 모델을 직접 넣을 수 있습니다.
- 이름의 표기를 번역할 언어마다 따로 등록할 수 있습니다.

### 변경

- 기본 번역 모델을 더 작고 빠른 Hy-MT3 1.8B로 바꿨습니다. 더 정확하지만 느린 Hy-MT3 7B는 `저장 공간`에서 따로 받을 수 있습니다.

### 수정

- 붙어 있는 말풍선의 글이 섞이거나, 번역문이 다른 말풍선에 가려지던 문제를 고쳤습니다.
- 사용자 폴더 이름이 한글일 때 글자를 읽지 못하던 문제를 고쳤습니다.

## [1.0.0](https://github.com/Floranslate/Floranslate/releases/tag/v1.0.0) - 2026-12-27

- 처음 공개하는 버전입니다.
