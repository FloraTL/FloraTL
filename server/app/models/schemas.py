from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator
from app.core.glossary import WorkContext


ProviderId = Literal[
    "libretranslate", "ollama", "chatgpt", "antigravity",
]
# Who receives the recognized text. Everything else stays on this computer.
CLOUD_RECIPIENTS = {
    "antigravity": "Google", "chatgpt": "OpenAI",
}
ProviderState = Literal[
    "ready", "not_installed", "not_running", "missing_model", "missing_language",
    "missing_api_key", "unauthorized", "signed_out", "rate_limited", "out_of_memory", "unavailable", "checking"
]


class ProviderStatus(BaseModel):
    provider_id: ProviderId
    display_name: str
    status: ProviderState
    message: str
    model: str | None = None


class TranslationItem(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=10_000)
    context: str | None = Field(default=None, max_length=2_000)
    glossary: dict[str, str] = Field(default_factory=dict, max_length=100)
    glossary_scope: str = Field(default='', max_length=200)
    # Glossary names read automatically: preferred, but not worth losing a sentence.
    unconfirmed_names: list[str] = Field(default_factory=list, max_length=100)
    # How unusual words are read, from the ruby of the page.
    readings: dict[str, str] = Field(default_factory=dict, max_length=100)


class TranslationResult(BaseModel):
    id: str
    source_text: str
    translated_text: str
    success: bool = True
    error: str | None = None
    cached: bool = False


class TextTranslationRequest(BaseModel):
    work_context: WorkContext | None = None
    work_id: str | None = Field(default=None, max_length=100)
    job_id: str | None = Field(default=None, pattern=r"^job-[A-Za-z0-9-]{1,80}$")
    items: list[TranslationItem] = Field(min_length=1, max_length=200)
    source_language: str = Field(default="auto", min_length=2, max_length=16)
    target_language: str = Field(default="ko", min_length=2, max_length=16)
    provider: ProviderId = "ollama"
    fallback_enabled: bool = False
    cloud_consent: bool = False

    @model_validator(mode="after")
    def validate_total_size(self):
        if sum(len(item.text) for item in self.items) > 100_000:
            raise ValueError("More than 100,000 characters")
        if self.provider in CLOUD_RECIPIENTS and not self.cloud_consent:
            raise ValueError(f"The user has not agreed to send text to {CLOUD_RECIPIENTS[self.provider]}")
        return self


class TextTranslationResponse(BaseModel):
    job_id: str
    requested_provider: ProviderId
    actual_provider: ProviderId
    results: list[TranslationResult]


class OCRPreprocessOptions(BaseModel):
    scale: float = Field(default=1.0, ge=1.0, le=4.0)
    contrast: float = Field(default=1.0, ge=0.5, le=3.0)
    denoise: bool = False
    grayscale: bool = False
    deskew: bool = False
    orientation: bool = True
    small_text: bool = True
    manga_mode: bool = False
    min_confidence: float = Field(default=0.55, ge=0, le=1)


class Box(BaseModel):
    x: float
    y: float
    width: float
    height: float


class ReadingHint(BaseModel):
    base_text: str
    reading: str
    confidence: float
    polygon: list[list[float]] = Field(default_factory=list)
    source: str = 'separate_ruby'


class OCRRegion(BaseModel):
    reading_hints: list[ReadingHint] = Field(default_factory=list)
    # Names and coined words, as their ruby says them.
    printed_readings: dict[str, str] = Field(default_factory=dict)
    id: str
    source_text: str
    confidence: float
    box: Box
    polygon: list[list[float]] = Field(default_factory=list)
    # Keep individual OCR rows/columns after dialogue grouping. A group's
    # enclosing rectangle also contains whitespace and sometimes artwork.
    source_polygons: list[list[list[float]]] = Field(default_factory=list)
    annotation_polygons: list[list[list[float]]] = Field(default_factory=list)
    script_candidate: str = "unknown"
    orientation: Literal["horizontal", "vertical"] = "horizontal"
    source_font_size: float | None = None
    letter_size: float | None = None
    # A short word the reader of the dialogue is sure of, however large it is drawn. Known while a page is read only.
    surely_read: bool = Field(default=False, exclude=True)
    # and one that belongs to no line beside it, being lettering of another kind.
    stands_alone: bool = Field(default=False, exclude=True)


class OCRResponse(BaseModel):
    job_id: str
    ocr_model: str
    source_language: str
    preprocessing: OCRPreprocessOptions
    regions: list[OCRRegion]
    image_width: int
    image_height: int


class BackgroundPatch(BaseModel):
    box: Box
    image_data_url: str


class LayoutShape(BaseModel):
    """Free room inside a balloon: strips from the top, each with its left and right end."""
    y: float
    row_height: float
    spans: list[tuple[float, float]]


class ImageRegion(OCRRegion):
    translated_text: str
    translation_success: bool = True
    translation_error: str | None = None
    background_mode: Literal["white", "outline"] = "white"
    text_box: Box | None = None
    layout_shape: LayoutShape | None = None
    background_patch: BackgroundPatch | None = None
    text_color: str | None = None
    # Around the letters, where the picture behind them would hide some.
    text_outline: str | None = None
    # Degrees by which text_box is turned clockwise around its middle.
    text_angle: float | None = None


class ImageTranslationResponse(BaseModel):
    job_id: str
    requested_provider: ProviderId
    actual_provider: ProviderId
    ocr_model: str
    source_language: str
    target_language: str
    regions: list[ImageRegion]
    image_width: int
    image_height: int


class OCRModelAction(BaseModel):
    model_id: str


class OCRModelInfo(BaseModel):
    id: str
    display_name: str
    languages: list[str]
    group: str
    version: str
    supported: bool
    installed: bool
    loaded: bool
    download_size: int | None = None
    disk_usage: int | None = None
    last_used_at: float | None = None
    error: str | None = None
