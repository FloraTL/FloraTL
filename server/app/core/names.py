"""Find Japanese personal names in dialogue by how people are addressed or introduced."""
from __future__ import annotations

import re
from collections.abc import Iterable

KANJI = '一-龯々'
_HONORIFIC = 'さん|ちゃん|くん|君|様|さま|先輩|先生|殿|どの'
# "I am called …". Endings such as です also follow ordinary words.
_INTRODUCED = 'って(?:いいます|言います|いうんだ|言うんだ|名前)|と(?:いいます|言います|申します|もうします|いう名前|いう者)'
_NAME = re.compile(
    rf'(?<![{KANJI}])([{KANJI}]{{1,7}}?|[ァ-ヴー]{{2,8}})(?:[…・‥]*)(?={_HONORIFIC}|{_INTRODUCED})'
)
_RUN = re.compile(rf'[{KANJI}]+')
_KATAKANA = re.compile(r'[ァ-ヴー]{2,}')
_PRONOUN = re.compile(r'^(?:私|僕|俺|我)(?=.{2})')
_TITLE = re.compile(r'(?:先輩|先生|君|様|殿|氏|達|家)$')
# Glyphs the recognizer returns although Japanese does not use them.
_VARIANTS = str.maketrans('吳吴术户戶黃靑凉步查', '呉呉木戸戸黄青涼歩査')
# People who are addressed politely without being named.
_COMMON = frozenset('''
神 女神 仏 王 女王 王子 王女 姫 殿 皇帝 陛下 閣下 聖女 勇者 魔王 天使 悪魔 精霊 妖精
父 母 兄 姉 弟 妹 祖父 祖母 叔父 叔母 伯父 伯母 爺 婆 親父 息子 娘 嫁 婿 旦那 奥 主人 坊 嬢 孫 赤 子供
皆 客 他人 何 誰 貴方 貴女 彼 彼女 相手 友達 仲間 先方 人 男 女 子 者 上 下 前 後 新人 本人 大人 若者
店員 店長 部長 課長 係長 社長 会長 委員長 班長 隊長 団長 船長 校長 教頭 館長 所長 院長 学長 部員 会員 社員 職員 駅員
医者 看護師 警官 警察 刑事 探偵 運転手 記者 作家 漫画家 編集 弁護士 教師 教授 助手 生徒 学生 新入生 担任 監督 選手
大家 隣 近所 魚屋 八百屋 花屋 肉屋 本屋 芸者 料理長 執事 御者 騎士 兵士 忍者 侍 巫女 魔女 吸血鬼
猫 犬 熊 兎 狐 狸 鳥 猿 虎 豚 牛 馬 魚 蛇 亀 象 鬼 猫又
同 多 異 仕 模 有 左 然 各 両 一 諸 主 暴 夫 若 御 逆 外 別 貴 尊 宮 お
お父 お母 お兄 お姉 お嬢 お客 奥方 若旦那 若奥 部活 生活 保健 顧問 副部長 副会長
'''.split())
_COMMON_KATAKANA = frozenset('ママ パパ オーナー マスター ナース ドクター コーチ マネージャー リーダー ボス アイドル ファン メイド シェフ ゲスト オバ オジ オネエ ネコ ワン ニャン クマ ウサギ ゾウ'.split())


def normalize(text: str) -> str:
    """Replace look-alike glyphs, so that one name has one spelling."""
    return text.translate(_VARIANTS)


def find_names(text: str) -> list[tuple[str, int, int]]:
    """Return ``(name, start, end)`` for everyone addressed or introduced in ``text``."""
    found = []
    for match in _NAME.finditer(normalize(text)):
        name, start, end = match[1], match.start(1), match.end(1)
        pronoun = _PRONOUN.match(name)
        if pronoun:
            name, start = name[1:], start + 1
        if name in _COMMON or name in _COMMON_KATAKANA or name.endswith(('屋', '者', '長', '員')):
            continue
        found.append((name, start, end))
    return found


def _composed(run: str, names: frozenset[str]) -> list[str] | None:
    """Split a run of kanji into known names, such as family and given name."""
    if not run:
        return []
    for name in sorted(names, key=len, reverse=True):
        if run.startswith(name):
            rest = _composed(run[len(name):], names)
            if rest is not None:
                return [name, *rest]
    return None


_LATIN_LETTER = 'A-Za-zÀ-ÖØ-öø-ÿ'


def is_latin_name(name: str) -> bool:
    return re.search(f'[{_LATIN_LETTER}]', name) is not None and re.search(r'[ぁ-ヿ㐀-鿿]', name) is None


def latin_names_in(text: str, known: Iterable[str]) -> dict[str, str]:
    """Names in Latin script as they are written in ``text``, with the known name.

    Only whole words count: Al is not in Also. Comics are often lettered in
    capitals, so EMILY is Emily, but "will" is not Will.
    """
    found: dict[str, str] = {}
    for name in sorted(filter(is_latin_name, known), key=len, reverse=True):
        words = r'\s+'.join(map(re.escape, name.split()))
        for match in re.finditer(rf"(?<![{_LATIN_LETTER}]){words}(?![{_LATIN_LETTER}])", text, re.IGNORECASE):
            written = match[0]
            if ' '.join(written.split()) in (name, name.upper()) and not any(written in longer for longer in found):
                found[written] = name
    return found


def names_in(text: str, known: Iterable[str]) -> set[str]:
    """Known names that occur in ``text`` as names, not inside longer words."""
    names = frozenset(name for name in known if name and not is_latin_name(name))
    found = {name for name in names if not _RUN.fullmatch(name) and re.search(
        rf'(?<![ァ-ヴー]){re.escape(name)}(?![ァ-ヴー])' if _KATAKANA.fullmatch(name) else re.escape(name), text)}
    kanji = frozenset(name for name in names if _RUN.fullmatch(name))
    for run in _RUN.findall(text):
        for candidate in (run, _PRONOUN.sub('', run), _TITLE.sub('', run), _TITLE.sub('', _PRONOUN.sub('', run))):
            parts = _composed(candidate, kanji)
            if parts:
                found.update(parts)
                break
    return found


def is_kanji(name: str) -> bool:
    return bool(_RUN.fullmatch(name))


def is_called(text: str, reading: str) -> bool:
    """Whether ``text`` calls someone in hiragana: へいすけ…？ or みやぎくん！

    Inside a sentence the same kana are usually part of other words.
    """
    call = re.fullmatch(rf'[「『…‥・ー〜\s]*{re.escape(reading)}(?P<honorific>さん|ちゃん|くん|さま|せんぱい|先輩)?[…‥・ーっッ〜！？!?。、」』\s]*', text)
    return bool(call) and (len(reading) > 2 or bool(call['honorific']))
