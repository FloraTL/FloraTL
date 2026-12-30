export type ProviderId =
  | "libretranslate" | "ollama" | "chatgpt" | "antigravity";
export type CloudService = "chatgpt" | "antigravity";

/** What the program keeps for the window and for Chrome. */
export interface SharedSettings {
  provider: ProviderId;
  sourceLanguage: string;
  targetLanguage: string;
  /** Which top corner of a page is read first. */
  readingDirection: "ltr" | "rtl";
  fallbackEnabled: boolean;
  /** After one translation, following pages in that tab are translated too. */
  continueOnPageTurn: boolean;
  /** A fresh translation also ignores names learned from other pages. */
  freshForgetsNames: boolean;
  mangaMode: boolean;
  minConfidence: number;
  /** Services the user agreed to send recognized text to, each asked separately. */
  cloudConsents: CloudService[];
  autoTranslateDomains: string[];
}
export interface Settings extends SharedSettings {
  serverUrl: string;
  pairingToken: string;
  /** Copy of the server's switch, so that open tabs stay quiet while it is off. */
  translationEnabled: boolean;
  letters: Letters;
  /** Of the texts; empty until the program was asked. */
  interfaceLanguage: string;
}
/** `version` is that of the extension the program put on the disk. */
export interface SharedAnswer { settings: SharedSettings; imported: boolean; translationEnabled: boolean; version: string; letters?: Letters; interfaceLanguage?: string }
/** How translations are drawn: with a font file of the program (`key`), a font of Windows (`family`) or the usual one. */
export interface Letters { key: string; family: string; weights: string; weight: number; scale: number;
  /** For the language of the translations: its fonts and its name in HTML. */
  usual?: string; language?: string }

export interface BackgroundPatch {
  box: CaptureRect;
  image_data_url: string;
  clip_box?: CaptureRect | null;
  // Native-canvas OCR is mapped back to CSS coordinates, while the PNG keeps
  // its original pixel grid for sharp restoration.
  pixel_width?: number;
  pixel_height?: number;
}
/** Free room inside a balloon: strips from the top, each with its left and right end. */
export interface LayoutShape { y: number; row_height: number; spans: [number, number][] }
export interface ImageRegion {
  id: string; source_text: string; translated_text: string; confidence: number;
  box: { x: number; y: number; width: number; height: number };
  layout_shape?: LayoutShape | null;
  text_box?: { x: number; y: number; width: number; height: number } | null;
  polygon?: number[][];
  source_polygons?: number[][][];
  annotation_polygons?: number[][][];
  background_patch?: BackgroundPatch | null;
  text_color?: string | null;
  text_outline?: string | null;
  text_angle?: number | null;
  source_font_size?: number | null;
  /** Size of the original letters; source_font_size is the width of their box. */
  letter_size?: number | null;
  orientation?: "horizontal" | "vertical";
  background_mode?: "white" | "outline";
  translation_success?: boolean;
  translation_error?: string;
}

export interface CaptureRect { x: number; y: number; width: number; height: number }
export interface CaptureSelection extends CaptureRect {
  /** Separate comic pages, stacked for OCR. */
  segments?: CaptureRect[];
  /** Pictures inside the area. Everything around them is blanked before OCR. */
  images?: CaptureRect[];
  /** Page size in CSS pixels; differs from the tab size when zoomed. */
  viewport?: { width: number; height: number };
}
export interface NativeCanvasPage {
  image_data_url: string;
  screen: CaptureRect;
  pixel_width: number;
  pixel_height: number;
}
export interface NativeCanvasCapture {
  pages: NativeCanvasPage[];
  viewport_width: number;
  viewport_height: number;
}
export interface ImageTranslationResponse {
  job_id: string; requested_provider: ProviderId; actual_provider: ProviderId; ocr_model: string;
  image_width: number; image_height: number; regions: ImageRegion[];
}

/** Finished balloons of a page that is still being translated. */
export type PartialTranslation = Pick<ImageTranslationResponse, "image_width" | "image_height" | "regions">;

export interface WorkContext { url: string; canonical_url?: string; series_url?: string; title?: string; partial_url?: boolean }
export interface NameEntry { source_text: string; reading: string; target_text: string; status: 'confirmed'|'candidate'|'rejected'; locked: boolean; confidence: number; source_kind: string; conflicts?: string[]; suggestions?: string[] }
/** A name the user has not decided on, with spellings to choose from. */
export interface NameCandidate extends NameEntry { options: string[]; count: number; sentence: string }
export interface NameCandidates { work: Omit<Work, 'entries'>; names: NameCandidate[] }
export interface Work { id: string; title: string; revision: number; automatic?: number; entries: NameEntry[]; bindings: string[] }
export type RuntimeMessage =
  | { type: 'GET_WORK_CONTEXT' }
  | { type: "RUN_ACTION"; action: "images" | "fresh" | "select" | "toggle" | "cancel" }
  | { type: "TRANSLATION_STATE"; enabled?: boolean }
  | { type: "AUTO_STATE"; start?: boolean }
  | { type: "CANCEL_STALE" }
  | { type: "FONT_FILE"; key: string }
  | { type: "CONTENT_ACTION"; action: string }
  | { type: "CAPTURE_TRANSLATE"; selection?: CaptureSelection; native_capture?: NativeCanvasCapture; work_context?: WorkContext; request_id?: string; fresh?: boolean }
  | { type: "PARTIAL_RESULT"; request_id: string; result: PartialTranslation }
  | { type: "PROGRESS"; stage: string; done: number; total: number }
  | { type: "JOB_USED_PROVIDER"; provider: ProviderId };
