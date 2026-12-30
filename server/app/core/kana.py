"""Conservative reading-to-Hangul suggestions; user spelling takes precedence."""
import re
import unicodedata

_ROWS = [
    ('あいうえお', '아 이 우 에 오'), ('かきくけこ', '카 키 쿠 케 코'),
    ('がぎぐげご', '가 기 구 게 고'), ('さしすせそ', '사 시 스 세 소'),
    ('ざじずぜぞ', '자 지 즈 제 조'), ('たちつてと', '타 치 츠 테 토'),
    ('だぢづでど', '다 지 즈 데 도'), ('なにぬねの', '나 니 누 네 노'),
    ('はひふへほ', '하 히 후 헤 호'), ('ばびぶべぼ', '바 비 부 베 보'),
    ('ぱぴぷぺぽ', '파 피 푸 페 포'), ('まみむめも', '마 미 무 메 모'),
    ('やゆよ', '야 유 요'), ('らりるれろ', '라 리 루 레 로'), ('わをゐゑ', '와 오 이 에'),
]
_MAP = {k: v for keys, values in _ROWS for k, v in zip(keys, values.split())}
for stem, values in {'き':'캬 큐 쿄', 'ぎ':'갸 규 교', 'し':'샤 슈 쇼', 'じ':'자 주 조', 'ち':'차 추 초', 'に':'냐 뉴 뇨', 'ひ':'햐 휴 효', 'び':'뱌 뷰 뵤', 'ぴ':'퍄 퓨 표', 'み':'먀 뮤 묘', 'り':'랴 류 료'}.items():
    _MAP.update({stem+k:v for k,v in zip('ゃゅょ', values.split())})
_MAP.update(dict(zip('ふぁ ふぃ ふぇ ふぉ てぃ でぃ とぅ どぅ しぇ じぇ ちぇ うぃ うぇ うぉ ゔぁ ゔぃ ゔぇ ゔぉ ゔ'.split(), '파 피 페 포 티 디 투 두 셰 제 체 위 웨 워 바 비 베 보 부'.split())))


def hiragana(text: str) -> str:
    text = unicodedata.normalize('NFKC', text).strip()
    return ''.join(chr(ord(c)-0x60) if 'ァ' <= c <= 'ヶ' else c for c in text)


def katakana(text: str) -> str:
    return ''.join(chr(ord(c)+0x60) if 'ぁ' <= c <= 'ゖ' else c for c in text)


def kana_to_hangul(reading: str) -> str:
    text = hiragana(reading)
    result = ''
    i = 0
    while i < len(text):
        c = text[i]
        if c in 'っん':
            if not result or not '가' <= result[-1] <= '힣' or (ord(result[-1])-0xac00) % 28:
                return ''
            result = result[:-1] + chr(ord(result[-1]) + (19 if c == 'っ' else 4))
            i += 1
            continue
        if c == 'ー':
            if not result:
                return ''
            i += 1
            continue
        token = text[i:i+2] if text[i:i+2] in _MAP else c
        if token not in _MAP:
            return ''
        result += _MAP[token]
        i += len(token)
    return result


_VOWELS = 'aiueo'
_ROMAN = {'': 'あいうえお', 'k': 'かきくけこ', 'g': 'がぎぐげご', 's': 'さしすせそ', 'z': 'ざじずぜぞ', 't': 'たちつてと', 'd': 'だぢづでど',
          'n': 'なにぬねの', 'h': 'はひふへほ', 'b': 'ばびぶべぼ', 'p': 'ぱぴぷぺぽ', 'm': 'まみむめも', 'r': 'らりるれろ'}
_ROMAJI = {kana: stem + vowel for stem, row in _ROMAN.items() for kana, vowel in zip(row, _VOWELS)}
_ROMAJI |= dict(zip('し じ ち ぢ つ づ ふ や ゆ よ わ を ゐ ゑ ん ゔ'.split(), 'shi ji chi ji tsu zu fu ya yu yo wa o i e n vu'.split()))
_ROMAJI |= {kana + small: stem + vowel for kana, stem in zip('きぎしじちにひびぴみり', 'ky gy sh j ch ny hy by py my ry'.split())
            for small, vowel in zip('ゃゅょ', 'auo')}
_ROMAJI |= dict(zip('ふぁ ふぃ ふぇ ふぉ てぃ でぃ とぅ どぅ しぇ じぇ ちぇ うぃ うぇ うぉ ゔぁ ゔぃ ゔぇ ゔぉ'.split(),
                    'fa fi fe fo ti di tu du she je che wi we wo va vi ve vo'.split()))


def romaji(reading: str) -> list[str]:
    """English choices for a reading, as names are usually written: Yuto before Yuuto."""
    text = hiragana(reading)
    full, short, i, double = '', '', 0, False
    while i < len(text):
        token = text[i:i+2] if text[i:i+2] in _ROMAJI else text[i]
        i += len(token)
        if token == 'っ':
            double = True
            continue
        if token == 'ー':
            continue
        sound = _ROMAJI.get(token)
        if sound is None:
            return []
        if double:
            sound, double = ('t' if sound.startswith('ch') else sound[0]) + sound, False
        full += sound
        if not (token == 'う' and short[-1:] in ('o', 'u') or token == 'お' and short[-1:] == 'o'):
            short += sound
    return [value.capitalize() for value in dict.fromkeys((short, full)) if value] if not double else []


def finish_hangul(text: str) -> str:
    """Spell one or two katakana that a model left in the middle of a Hangul word: 에ント리 becomes 엔트리."""
    def spelled(match: re.Match[str]) -> str:
        before, kana = match[1], match[2]
        if kana[0] in 'ンッ':
            if (ord(before) - 0xac00) % 28:
                return match[0]
            before = chr(ord(before) + (4 if kana[0] == 'ン' else 19))
        rest = kana.lstrip('ンッ')
        # Loanwords end these in 으: カート is 카트, not 카토.
        value = kana_to_hangul(rest).replace('토', '트').replace('도', '드')
        return before + value if value or not rest else match[0]
    return re.sub(r'([가-힣])([ァ-ヴ][ァ-ヴー]?)(?=[가-힣])', spelled, text)


def unvoiced(text: str) -> str:
    """The reading without the small marks that tell ぎ from き."""
    return ''.join(c for c in unicodedata.normalize('NFD', hiragana(text)) if c not in '\u3099\u309a')


def spellings(reading: str) -> list[str]:
    """Hangul choices for a reading: every kana, then with long vowels shortened."""
    text = hiragana(reading)
    # Which one is right depends on the word (さとう 사토, but まつうら 마츠우라).
    short = re.sub(r'(?<=[おこごそぞとどのほぼぽもろょよ])[うお]|(?<=[うくぐすずつづぬふぶぷむるゅゆ])う', '', text)
    return [value for value in dict.fromkeys((kana_to_hangul(text), kana_to_hangul(short))) if value]
