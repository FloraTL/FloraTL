# 외부 자료 표시

이 프로그램의 코드는 [PolyForm Noncommercial 1.0.0](LICENSE)을 따릅니다. 아래 자료는 만든 사람이 따로 있고, 각자의 라이선스를 그대로 따릅니다.

## 소스에 들어 있는 것

| 자료 | 쓰는 곳 | 라이선스 |
|---|---|---|
| [manga-ocr-charspot](https://github.com/muscgab/manga-ocr-charspot) | `server/app/ocr/speech_reader.py`의 이미지 준비와 글자 목록 읽기(고쳐 씀), `models/reading/charspot_vocab.json` | Apache-2.0. [전문](models/reading/LICENSE.txt), [설명](models/reading/NOTICE.md) |
| [Tencent Hy-MT3](https://huggingface.co/tencent/Hy-MT3-7B) | `server/app/core/local_model.py`의 대화 형식(Ollama 형식으로 옮겨 씀) | Apache-2.0, Copyright (C) 2026 Tencent. [전문](models/reading/LICENSE.txt) |
| [Unicode Han Database](https://www.unicode.org/reports/tr38/) | `models/reading/kanji_readings.txt`(히라가나로 바꿈) | Unicode License V3. [전문](models/reading/LICENSE-UNICODE.txt) |
| [Tatoeba](https://tatoeba.org) 일본어 예문 | `models/reading/usual_words.txt`(두 번 이상 나온 한자 낱말만 뽑음. 예문은 들어 있지 않음) | [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). [설명](models/reading/NOTICE.md) |
| 추천 글꼴 7종의 견본 그림 | `desktop/ui/samples` | 글꼴은 SIL OFL 1.1. 글꼴 파일은 들어 있지 않습니다 |

## 빌드한 프로그램과 확장에 함께 들어가는 것

전문은 설치 폴더의 `licenses`에 있습니다.

| 자료 | 라이선스 |
|---|---|
| Python 3.12 | PSF License |
| Python에 들어 있는 라이브러리(OpenSSL, libffi, bzip2, Expat, libmpdec 등) | 각자의 라이선스. 전문은 설치 폴더의 `licenses/python-incorporated.txt`와 [Python 문서](https://docs.python.org/3.12/license.html) |
| Microsoft Visual C++ 런타임(`MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`) | Microsoft 재배포 조건. 고치지 않고 그대로 넣음. Windows에서만 쓸 수 있고, 따로 떼어 고치거나 분석할 수 없음 |
| Inno Setup(설치 파일의 설치·제거 부분) | [Inno Setup License](https://jrsoftware.org/files/is/license.txt), Copyright (C) 1997-2026 Jordan Russell, Portions Copyright (C) 2000-2026 Martijn Laan |
| PyInstaller 실행 부분 | GPL-2.0 이상, 만든 프로그램에는 적용하지 않는다는 예외 |
| pywebview, psutil, pycparser, pyreadline3 | BSD |
| pythonnet, clr_loader, bottle, setuptools | MIT |
| proxy_tools(Werkzeug에서 나온 코드) | BSD. [전문](licenses/proxy_tools.txt) |
| cffi | MIT-0 |
| typing_extensions | PSF-2.0 |
| packaging | Apache-2.0 또는 BSD-2-Clause |
| ujson | BSD, TCL |
| Microsoft WebView2 SDK | BSD 형식. [전문](licenses/webview2.txt) |
| Vite가 확장에 넣는 보조 코드 | MIT. [전문](licenses/vite.txt) |

## 설치할 때 원래 배포처에서 받는 것

이 저장소와 설치 파일에는 들어 있지 않습니다. 사용자의 PC가 직접 받으며, 받아서 쓰면 아래 라이선스가 적용됩니다. 받는 주소는 `desktop/components.json`과 `server/app/core/fonts.py`에 있습니다.

| 자료 | 라이선스 |
|---|---|
| [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), PaddlePaddle, PP-OCR 모델 | Apache-2.0 |
| [CharSpot v2 base](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base) 읽기 모델 | Apache-2.0. 학습에 CC BY-NC-SA 4.0 자료의 글자 정보를 썼다고 제작자가 밝힘([설명](models/reading/NOTICE.md)) |
| [LaMa](https://github.com/advimman/lama) 배경 복원 모델([ONNX 변환본](https://huggingface.co/Carve/LaMa-ONNX)) | Apache-2.0, Copyright 2021 Samsung Research([설명](models/inpainting/NOTICE.md)) |
| Hy-MT3 번역 모델([7B 변환본](https://huggingface.co/mradermacher/Hy-MT3-7B-i1-GGUF), [1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF)) | Apache-2.0 |
| [Ollama](https://github.com/ollama/ollama) | MIT |
| ONNX Runtime | MIT |
| NVIDIA CUDA 라이브러리(NVIDIA 그래픽 카드일 때) | [NVIDIA CUDA 사용권 계약](https://docs.nvidia.com/cuda/eula/index.html) |
| [LibreTranslate](https://github.com/LibreTranslate/LibreTranslate)(가벼운 번역을 고를 때) | AGPL-3.0. 고치지 않고 별도 프로그램으로 실행 |
| [uv](https://github.com/astral-sh/uv)(가벼운 번역을 고를 때) | MIT 또는 Apache-2.0 |
| 추천 글꼴 7종(고를 때, [Google Fonts](https://github.com/google/fonts)) | SIL OFL 1.1. 글꼴과 함께 전문을 받음 |
| 그 밖의 Python 패키지(`server/requirements-engine.txt`) | 패키지마다 다르며, 설치된 패키지 폴더에 전문이 있음 |
| Microsoft Visual C++ 런타임([msvc-runtime](https://pypi.org/project/msvc-runtime/)) | Microsoft 재배포 조건 |

## 상표

ChatGPT는 OpenAI, Gemini·Antigravity·Chrome은 Google, Windows는 Microsoft의 상표입니다. 그 밖의 제품 이름도 각 소유자의 상표입니다. 어떤 서비스와 함께 쓸 수 있는지 알리려고 적은 것이며, Floranslate는 이 회사들이 만들거나 보증하거나 후원한 프로그램이 아닙니다.
