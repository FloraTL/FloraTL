"""Japanese set phrases that small models take word for word, for Korean.

``水に流す`` came out as washing something away. Telling the model the Korean of such
a phrase made the lines around it worse, so it is asked about the same sentence in
plain Japanese instead: ``水に流せない`` as ``なかったことにできない``. Names of things
get their Korean word right in the sentence, and a balloon that is nothing but
a greeting or a call is answered without the model.

Only what came out better in a comparison is listed.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

from app.models.schemas import TranslationItem

# How the plain words are conjugated: 1 and 5 for the two groups of verbs, 3 for する,
# i and n for the two kinds of adjectives. With a particle in front they replace it too.
_PHRASES = """
気が利く = 気配りができる1 | 気が散る = 集中できなくなる5 | 気が進まない = やりたくないi | 気が短い = 怒りっぽいi | 気が遠くなる = 頭がぼうっとなる5 | 気が多い = 浮気っぽいi
気を持たせる = 期待させる1 | 顔が広い = 知り合いが多いi | 顔に泥を塗る = 恥をかかせる1 | の顔に泥を塗る = に恥をかかせる1 | 顔から火が出る = 顔が真っ赤になる5 | 顔を立てる = メンツを立てる1
合わせる顔がない = 申し訳なくて会えないi | 目がない = 大好きn | に目がない = が大好きn | には目がない = は大好きn | 目が高い = センスがいいi | 目をつける = 注目する3 | 目を盗む = 目を避ける1
目の敵にする = 敵視する3 | 目も当てられない = ひどすぎる1 | には目も当てられない = がひどすぎる1 | 目に浮かぶ = はっきり思い浮かぶ5 | 長い目で見る = 長期的に見る1 | 口が滑る = 余計なことを言う5
口が悪い = 言葉遣いが悪いi | 手も足も出ない = 何もできないi | 手のひらを返す = 態度をがらりと変える1 | 頭にくる/頭に来る = 腹が立つ5 | 頭が上がらない = 逆らえないi | 頭が切れる = 頭がいいi
肩を持つ = 味方をする3 | 馬鹿を見る = 損をする3 | 猫をかぶる/猫を被る = いい子のふりをする3 | 油を売る = 怠けて遊ぶ5 | 水に流す = なかったことにする3 | 水を差す = 邪魔をする3
に水を差す = を邪魔する3 | 水臭い = 冷たいi | 図に乗る = 偉そうにする3 | 筋がいい = 素質がある5 | 堪忍袋の緒が切れる = 我慢できなくなる5
開いた口が塞がらない/開いた口がふさがらない = 呆れて言葉が出ないi | 羽目を外す = 遊んで騒ぐ5 | 鯖を読む/サバを読む = ごまかす5 | シラを切る = 知らないふりをする3 | 虫の居所が悪い = 機嫌が悪いi
歯が立たない = 敵わないi | 割に合わない = 得にならないi | 身も蓋もない = 露骨すぎる1 | 腑に落ちない = 納得できないi | 隅に置けない = 侮れないi | 満更でもない = 嫌ではないi
空気が読めない = 雰囲気が読めないi | 猫の手も借りたいほど忙しい = とても忙しいi | 猫の手も借りたい = 忙しくてたまらないi | 穴があったら入りたい = 消えてしまいたいi | 一肌脱ぐ = 力を貸す5
カマをかける/鎌をかける = 떠보기をする3 | 尻尾を出す = 正体を現す5 | 二枚舌を使う = 嘘をつく5
"""
_WORDS = """
痴漢 = 치한 | 享年 = 향년 | 葬儀屋 = 장의사 | 幼なじみ = 소꿉친구 | 体育祭 = 체육 대회 | 赤点 = 낙제점 | 上履き = 실내화 | 片思い/片想い = 짝사랑
両想い/両思い = 서로 좋아하는 사이 | 初詣 = 새해 첫 참배 | お年玉 = 세뱃돈 | 羅刹 = 나찰 | 婚約破棄 = 파혼 | 張り込み = 잠복 | 遺影 = 영정 사진 | 割り勘 = 더치페이 | 始発 = 첫차
踏切 = 건널목 | 縁側 = 툇마루 | 座布団 = 방석 | 押し入れ = 벽장 | 町内会 = 동네 주민회 | 仮病 = 꾀병 | 絆創膏 = 반창고 | 味噌汁 = 된장국 | 肉じゃが = 고기감자조림
八百長/出来レース = 승부 조작 | 悪あがき = 발악 | 図星 = 정곡 | 高嶺の花 = 오르지 못할 나무 | 弱虫/意気地なし = 겁쟁이 | 尻拭い = 뒤치다꺼리 | 大きなお世話 = 쓸데없는 참견
身の程知らず = 분수도 모르는 놈 | 当てずっぽう = 어림짐작 | いい気味 = 고소하다 | 猫舌 = 뜨거운 걸 못 먹는 체질 | 三日坊主 = 작심삼일 | 井の中の蛙 = 우물 안 개구리
棚からぼた餅 = 굴러 들어온 떡 | 火の車 = 파산 직전 | 袋の鼠 = 독 안에 든 쥐 | 水入らず = 오붓한 시간 | 夜逃げ = 야반도주 | 門限 = 통금 | 箱入り娘 = 곱게 자란 딸 | 赤の他人 = 생판 남
身から出た錆 = 자업자득 | 家族水入らず = 가족끼리 오붓한 시간
"""
# Whole balloons.
_LINES = """
行ってきます/いってきます = 다녀오겠습니다 | 行ってらっしゃい/いってらっしゃい = 다녀와 | 行ってらっしゃいませ/いってらっしゃいませ = 다녀오세요 | ただいま = 다녀왔습니다 | おかえり/お帰り = 어서 와
おかえりなさい/お帰りなさい/いらっしゃいませ = 어서 오세요 | おかえりなさいませ/お帰りなさいませ = 어서 오십시오 | いただきます = 잘 먹겠습니다
ごちそうさま/ご馳走様/ごちそうさまでした/ご馳走様でした = 잘 먹었습니다 | お疲れ様でした/おつかれさまでした/お疲れさまでした = 수고하셨습니다 | お疲れ様です/おつかれさまです/お疲れさまです = 수고하십니다
お疲れ様/おつかれさま/お疲れさま = 수고했어 | お邪魔します/おじゃまします/失礼します/失礼いたします = 실례하겠습니다 | 失礼しました/失礼いたしました = 실례했습니다 | お世話になりました = 신세 많이 졌습니다
よろしくお願いします/よろしくおねがいします = 잘 부탁드립니다 | よろしくね/よろしくな = 잘 부탁해 | お大事に = 몸조리 잘하세요 | おやすみ = 잘 자 | おやすみなさい/お休みなさい = 안녕히 주무세요
おはようございます = 좋은 아침입니다 | おはよう = 좋은 아침 | こんにちは/こんばんは = 안녕하세요 | はじめまして/初めまして = 처음 뵙겠습니다 | 久しぶり/ひさしぶり/久しぶりだな/久しぶりだね = 오랜만이야
お久しぶりです = 오랜만입니다 | またね/またな = 또 봐 | また明日/またあした = 내일 봐 | もしもし = 여보세요 | ありがとう = 고마워 | ありがとうございます/ありがとうございました = 감사합니다
どういたしまして = 천만에요 | ごめん/ごめんね/ごめんな = 미안해 | ごめんなさい = 죄송해요 | 申し訳ありません/申し訳ございません/申し訳ありませんでした = 죄송합니다 | おめでとう = 축하해
おめでとうございます = 축하합니다 | お願い/おねがい/頼む = 부탁이야 | お願いします/おねがいします = 부탁드립니다 | 頼んだぞ = 부탁한다 | なんてこった/何てこった = 맙소사 | しまった = 아차
ちくしょう/ちっくしょう/ちきしょう/くそ/くそっ/クソ/クソっ/クソッ = 젠장 | ふざけるな/ふざけんな/冗談じゃない = 웃기지 마 | ざまあみろ/ざまぁみろ = 꼴좋다 | やれやれ = 이거 참 | なるほど = 그렇군
なるほどね = 그렇구나 | 了解です/了解しました/わかりました/分かりました/かしこまりました/承知しました = 알겠습니다 | 分かった/わかった = 알았어 | 分からない/わからない = 모르겠어 | 知らない = 몰라
あのさ/あのね = 있잖아 | あの/あのう/あのー/ねえ/ねぇ = 저기 | えっと/ええと/えーと/えーっと = 음 | ほらね = 거봐 | だよね = 그렇지 | ですよね = 그렇죠 | だろうな = 그렇겠지
当たり前だ/当然だ/もちろん/もちろんだ = 당연하지 | もちろんです = 물론입니다 | 黙れ = 닥쳐 | うるさい = 시끄러워 | 離せ/放せ = 놔 | やめろ/やめて = 그만해 | やめてください = 그만하세요
任せて/任せろ/まかせて/まかせろ = 나한테 맡겨 | 任せてください = 맡겨 주세요 | 待って/待て/ちょっと待って/ちょっと待て = 기다려 | 待ってください/ちょっと待ってください = 기다려 주세요
逃げろ/逃げて = 도망쳐 | 急げ/急いで = 서둘러 | 危ない/あぶない = 위험해 | 助けて = 도와줘 | 助けてくれ = 살려 줘 | 行こう = 가자 | 静かに = 조용히 해 | 気をつけて/気を付けて = 조심해
頑張れ/がんばれ/頑張って/がんばって = 힘내 | 死ね = 죽어 | 来るな = 오지 마 | 泣くな/泣かないで = 울지 마 | 見るな/見ないで = 보지 마 | 触るな = 만지지 마 | 嫌だ/いやだ/やだ = 싫어
大丈夫/だいじょうぶ = 괜찮아 | 大丈夫です = 괜찮습니다 | 違う/ちがう = 아니야 | 違います = 아닙니다 | いいえ = 아니요 | 嘘だ/うそだ = 거짓말이야 | まさか = 설마 | もしかして = 혹시
やっぱり/やはり = 역시 | たぶん/多分 = 아마 | よかった/良かった = 다행이다 | すごい/すげえ/すげー/すごーい = 대단해 | かわいい/可愛い = 귀여워 | おいしい/美味しい = 맛있어 | 痛い/いたい = 아파
痛っ/いたっ/いてっ = 아야 | 怖い/こわい = 무서워 | 眠い/ねむい = 졸려 | 寒い/さむい = 추워 | お腹すいた/お腹空いた/おなかすいた/腹減った = 배고파 | 信じられない = 믿을 수가 없어
冗談だよ = 농담이야 | バカ/馬鹿/ばか = 바보 | どうした/どうしたの/どうしたんだ = 왜 그래? | どうしました/どうしましたか/どうしたんですか = 왜 그러세요? | 大丈夫か = 괜찮아?
大丈夫ですか = 괜찮으세요? | 誰だ = 누구야? | 誰ですか = 누구세요? | 何だと/なんだと/何だって/なんだって = 뭐라고? | なんで/何で/なぜ/どうして = 왜? | どこ = 어디? | いつ = 언제?
何してるの/なにしてるの = 뭐 해? | 何してんだ/何してるんだ/何をしている = 뭐 하는 거야? | 何の話 = 무슨 얘기야? | どういうこと/どういうことだ = 무슨 소리야? | それなら = 그렇다면
でも/だけど = 하지만 | それで = 그래서 | そして = 그리고 | ところで = 그런데 | とにかく = 아무튼 | とりあえず = 일단 | つまり = 즉 | 例えば/たとえば = 예를 들면
気のせいか = 기분 탓인가 | あれっ = 어라 | うわっ = 으악 | へえ/へぇ/へー = 호오 | えっ/え = 어 | あっ = 앗 | きゃあ/きゃー/キャー/キャア/きゃっ = 꺄악 | ふふ/ふふっ/フフ/フフッ = 후후
うふふ = 우후후 | あはは/アハハ = 아하하 | えへへ/エヘヘ = 에헤헤 | しーっ/シーッ/しっ = 쉿 | 乾杯/かんぱい = 건배 | 翌日/次の日 = 다음 날 | 翌朝 = 다음 날 아침 | 数日後 = 며칠 후
数年後 = 몇 년 후 | 一週間後 = 일주일 후 | その夜 = 그날 밤 | その頃/その頃… = 그 무렵 | 放課後 = 방과 후 | 昼休み = 점심시간 | つづく = 계속 | のりかえ/乗り換え = 환승
まもなく = 잠시 후 | いい気味/いい気味だ = 쌤통이다
"""
# The same words in their own meaning: what has to be in the text, and what must not be. Where a
# sentence could be either, it is left as it is.
_NEEDED = {"目がない": "に[はも]?目がな[いく]"}
_EXCLUDED = {
    "水に流す": "(の|い|る|(?<!ま)た)水に流|水に流され|トイレ|便|灰|骨|死体|血|毒|薬|ゴミ|紙|花|灯",
    "水を差す": "鍋|釜|瓶|やかん|急須|コップ|茹|沸|墨|植木", "油を売る": "店|商|円|国|高く|安く",
    "水臭い": "酒|ビール|味|スープ|魚|飲", "図に乗る": "[のな]図に",
    "目がない": "人形|(顔|頭|絵|壁|ここ|そこ|こいつ|そいつ|あいつ)に[はも]?目がな|のっぺら|化け|死体|骸骨", "目をつける": "人形|(顔|頭|絵|ぬいぐるみ)に目を|ボタン",
    "目に浮かぶ": "涙", "目が高い": "目が高い(位置|所|ところ|場所)",
    "頭にくる": "頭にき[つずれ]", "頭に来る": "頭に来た?[弾球]", "頭が切れる": "頭が切れ[たてそ]|血|傷",
    "頭が上がらない": "痛|重|熱|首|起き", "顔に泥を塗る": "泥パック|迷彩|遊|美容|肌|体", "肩を持つ": "肩を持(って|ち上)",
    "手のひらを返す": "見せ|手相|[上下](に|へ|を)", "手も足も出ない": "袖|箱|布団|毛布|袋|縛|こたつ",
    "歯が立たない": "硬|固|堅|かた[いく]|噛|肉|せんべい|煎餅|パン", "尻尾を出す": "猫|ネコ|犬|狐|キツネ|狸|タヌキ|耳|穴|スカート|ズボン|ふさふさ",
    "猫をかぶる": "帽子|着ぐるみ|フード", "猫を被る": "帽子|着ぐるみ|フード",
    "馬鹿を見る": "[のなた]馬鹿を|馬鹿を見(ろ|て|せ|かけ|つけ|よ|る(目|よう|な))", "隅に置けない": "の隅に|荷物|家具|棚|机",
}

_KANJI = "一-龯々"
# The last letter of a verb before what follows it: ない, ます, the plain form, ば, よう and て.
_ROWS = {
    "く": "かきくけこい", "ぐ": "がぎぐげごい", "す": "さしすせそし", "つ": "たちつてとっ", "ぬ": "なにぬねのん",
    "ぶ": "ばびぶべぼん", "む": "まみむめもん", "う": "わいうえおっ", "る": "らりるれろっ",
}
_ICHIDAN = ("持たせる", "立てる", "かける", "つける", "出る", "を見る", "目で見る", "切れる")
_TE = re.compile("て|た(?![いくが])|ち(ゃ|ま)|と(く|い)|だ|で|じゃ")
_NOUN_AFTER = re.compile(f"[おご]?[{_KANJI}ァ-ヺ]|[のん]|こと|もの|やつ|ところ|とこ|わけ|はず|よう")
_MARKS = r"[\s。、，,．.…・！？!?〜～「」『』()（）♪♡♥]*"
_LINE = re.compile(f"({_MARKS})(.+?)({_MARKS})", re.S)
_SAME_MARKS = str.maketrans({"！": "!", "？": "?", "…": "...", "．": ".", "・": ".", "。": ".", "〜": "~", "～": "~"})


def _pairs(table: str) -> dict[str, str]:
    return {key.strip(): value.strip() for line in table.strip().splitlines() for part in line.split("|")
            for keys, value in [part.split("=")] for key in keys.split("/")}


_PLAIN, _KOREAN, _ANSWERS = _pairs(_PHRASES), _pairs(_WORDS), _pairs(_LINES)


def _verb_pattern(phrase: str) -> re.Pattern[str]:
    """The phrase in any conjugated form, up to the letter that changes."""
    stem, last = phrase[:-1], phrase[-1]
    if phrase.endswith("する"):
        stem, letters = phrase[:-2], "しすさせ"
    elif phrase.endswith("くる"):
        stem, letters = phrase[:-2], "くきこ"
    elif phrase.endswith("来る") or phrase.endswith(_ICHIDAN):
        letters = "たてなまらりれるよろずちとさそ"
    elif last == "い":
        letters = "いくけかさす"
    else:
        letters = _ROWS[last]
    before = "(?<![ァ-ヺー])" if re.match("[ァ-ヺ]", phrase) else f"(?<![{_KANJI}])(?<!抜け)"
    return re.compile(f"{before}{re.escape(stem)}[{letters}]")


def _word_pattern(word: str) -> re.Pattern[str]:
    before = f"(?<![{_KANJI}])" if re.match(f"[{_KANJI}]", word) else ""
    after = f"(?![{_KANJI}])" if re.search(f"[{_KANJI}]$", word) else ""
    return re.compile(before + re.escape(word) + after)


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[str, re.Pattern[str]]]:
    return [(key, _verb_pattern(key)) for key in _PLAIN if key[0] not in "にの" and not key.endswith("忙しい")] + [
        (key, _word_pattern(key)) for key in _KOREAN]


def _found(text: str) -> list[tuple[int, int, str]]:
    """Where the entries stand, the last one first. The longest wins where two overlap."""
    hits = []
    for key, pattern in _patterns():
        for match in pattern.finditer(text):
            if (key in _NEEDED and not re.search(_NEEDED[key], text)
                    or key in _EXCLUDED and re.search(_EXCLUDED[key], text)
                    # 人気が多い, いい気が
                    or key[0] == "気" and re.search("[るいっ]$", text[:match.start()])):
                continue
            hits.append((match.start(), match.end(), key))
    kept: list[tuple[int, int, str]] = []
    for start, end, key in sorted(hits, key=lambda hit: hit[0] - hit[1]):
        if all(end <= other_start or start >= other_end for other_start, other_end, _ in kept):
            kept.append((start, end, key))
    return sorted(kept, reverse=True)


def _form(phrase: str, rest: str) -> tuple[str, str] | None:
    """Which form the phrase is in, and what follows it. ``rest`` starts with the letter that changes."""
    last, letter, after = phrase[-1], rest[0], rest[1:]
    if last == "い":
        return ("plain", after) if letter == "い" else ("adjective", rest)
    if phrase.endswith("する"):
        if letter == "す":
            return ("ba", after[1:]) if after.startswith("れ") else ("plain", after[1:])
        if letter == "さ" or after.startswith(("な", "ず")):
            return "nai", after
        if after.startswith("ろ"):
            return "command", after[1:]
        if after.startswith("よう"):
            return "volition", after[1:]
        return "te" if _TE.match(after) else "masu", after
    if phrase.endswith(("くる", "来る")):
        rest = after if phrase.endswith("くる") else rest
        if rest.startswith("る"):
            return "plain", rest[1:]
        if rest.startswith("れば"):
            return "ba", rest[1:]
        if rest.startswith(("な", "ず")):
            return "nai", rest
        return "te" if _TE.match(rest) else "masu", rest
    if phrase.endswith(_ICHIDAN):
        if letter == "る":
            return "plain", after
        if rest.startswith("れば"):
            return "ba", after
        if rest.startswith(("ない", "なか", "なき", "なく", "ず")):
            return "nai", rest
        if rest.startswith(("られ", "させ")):
            return "nai", after
        if rest.startswith("よう"):
            return "volition", after
        if letter == "ろ":
            return "command", after
        return "te" if _TE.match(rest) else "masu", rest
    row = _ROWS[last]
    if letter == row[5] and _TE.match(after):
        return "te", {"で": "て", "だ": "た", "じ": "ち"}.get(after[0], after[0]) + after[1:]
    form = ("nai", "masu", "plain", "ba", "volition")[row.index(letter)]
    if form == "ba" and not after.startswith("ば"):
        form = "can" if re.match("る|な[いかく]|た|て|ま", after) else "command"
    return form, after


def _conjugated(entry: str, form: str, after: str) -> str | None:
    """The plain words in that form, or None where there is no such form."""
    words, kind = entry[:-1], entry[-1]
    stem, last = words[:-1], words[-1]
    if kind == "n":
        if form == "plain":
            ending = "な" if _NOUN_AFTER.match(after) else "" if re.match("み|で|だ|ら|か[？?]?$", after) else "だ"
            return words + ending + after
        for old, new in (("くて", "で"), ("かった", "だった"), ("くない", "じゃくない")):
            if after.startswith(old):
                return words + new + after[len(old):]
        return None
    if kind == "i":
        return {"adjective": stem, "plain": words}[form] + after if form in ("adjective", "plain") else None
    if form == "adjective":
        if not after.startswith("かった"):
            return None
        form, after = "te", "た" + after[3:]
    if kind == "1":
        link = {"れ": "ら", "せ": "さ"}.get(after[:1], "") if form == "nai" else {
            "masu": "", "te": "", "plain": "る", "ba": "れ", "volition": "よ", "can": "られ", "command": "ろ"}[form]
        return stem + link + after
    if kind == "3":
        link = ("さ" if after[:1] in ("れ", "せ") else "し") if form == "nai" else {
            "masu": "し", "te": "し", "plain": "する", "ba": "すれ", "volition": "しよ", "can": "でき", "command": "しろ"}[form]
        return words[:-2] + link + after
    if form == "nai" and words.endswith("ある") and after.startswith("な"):
        return stem[:-1] + after
    if form == "te" and last in "ぐぬぶむ" and after:
        after = {"て": "で", "た": "だ", "ち": "じ"}.get(after[0], after[0]) + after[1:]
    return stem + _ROWS[last][("nai", "masu", "plain", "ba", "volition", "te").index(
        {"can": "ba", "command": "ba"}.get(form, form))] + after


def _word(key: str, before: str, after: str) -> str:
    if key == "始発":
        # Of a line, not a train: 始発から終点まで.
        if after.startswith(("から", "駅")):
            return before + key + after
        if after.startswith("の電車"):
            return before + _KOREAN[key] + after[3:]
        if after.startswith("の"):
            return f"{before}最初{after}"
    if key == "いい気味":
        after = re.sub("^(だ|です)", "", after)
    if key == "身の程知らず" and after[:1] in ("に", "な"):
        return before + ("思い上がり" if after[0] == "に" else "分不相応") + after
    return before + _KOREAN[key] + after


def _phrase(key: str, before: str, text: str, end: int) -> str:
    """``before`` the phrase, and ``text`` with the ``end`` of its first changed letter."""
    original, after = text, text[end:]
    if key == "気が散る" and "集中" in after or key == "羽目を外す" and "飲" in after:
        return original
    if key == "口が滑る" and after.startswith("ても"):
        return f"{before}何があっても{after[2:]}"
    name = key
    if key == "猫の手も借りたい":
        if busy := re.match("(ほど|くらい|ぐらい)忙し", after):
            name, end = "猫の手も借りたいほど忙しい", end + busy.end() + 1
        before = before.removesuffix("忙しくて")
    if key == "目が高い":
        before = before.removesuffix("お")
    for particle in ("には", "に", "の"):
        if before.endswith(particle) and particle + key in _PLAIN:
            name, before = particle + key, before.removesuffix(particle)
            break
    if key in ("鯖を読む", "サバを読む"):
        # Without the age a number is taken for it: "at ten".
        before = re.sub("(年|歳|とし)[をの]$", "年齢を", before)
        before = re.sub(f"(?<![{_KANJI}0-9０-９])(年|歳|とし)を", "年齢を", before)
        if "年齢" not in before:
            before = re.sub("の$", "を", before) if re.search("(体重|身長|数|人数)[のを]$", before) else before + "年齢を"
    form = _form(key if name == key or name[0] in "にの" else name, text[end - 1:])
    plain = form and _conjugated(_PLAIN[name], *form)
    if not plain:
        return original
    if plain.startswith("呆れて"):
        before = before.removesuffix("呆れて")
    if key == "合わせる顔がない" and re.search("(私|俺|僕|わたし|オレ|ボク|あたし)には$", before):
        before = before.removesuffix("には") + "は"
    return before + plain


def in_plain_words(text: str, names: Sequence[str] = ()) -> str:
    """The sentence to ask the model about. ``names`` of the work are never taken apart."""
    asked = re.sub("の肩も持[たち]", "の味方もし", text)
    for start, end, key in _found(asked):
        asked = _phrase(key, asked[:start], asked, end) if key in _PLAIN else _word(key, asked[:start], asked[end:])
    return text if any(asked.count(name) != text.count(name) for name in names if name) else asked


def answer(text: str) -> str | None:
    """The Korean of a balloon that is nothing but a set line, with the marks of the original."""
    match = _LINE.fullmatch(text.strip())
    if not match:
        return None
    before, line, after = match.groups()
    line = re.sub(r"\s+", "", line)
    korean = _ANSWERS.get(line)
    if korean is None and len(line) > 4:
        korean = _ANSWERS.get(re.sub("[ー〜～っッ]+$", "", line)) or _ANSWERS.get(re.sub("(?<=ま)[ーあぁ〜～]+(?=す$)", "", line))
    if korean is None:
        return None
    after = re.sub("[、，,]", "", after).translate(_SAME_MARKS)
    if korean.endswith("?"):
        korean = korean[:-1]
        if "?" not in after:
            after = after + "?" if "!" in after or "." in after else "?"
    before = re.sub("[、，,]", "", before).translate(_SAME_MARKS).strip()
    # Korean balloons have no full stop.
    return before + korean + re.sub(r"(?<!\.)\.(?!\.)", "", after).strip()


def _applies(items: Sequence[TranslationItem], source: str, target: str) -> bool:
    return target == "ko" and (source == "ja" or source == "auto" and any(re.search("[ぁ-ヺ]", item.text) for item in items))


def known_lines(items: Sequence[TranslationItem], source: str, target: str) -> dict[str, str]:
    """Translations by id that need no model. A line with a name of the work is left to it."""
    if not _applies(items, source, target):
        return {}
    return {item.id: korean for item in items
            if not any(name in item.text for name in item.glossary) and (korean := answer(item.text))}


def plain_items(items: list[TranslationItem], source: str, target: str) -> list[TranslationItem]:
    if not _applies(items, source, target):
        return items
    return [item.model_copy(update={"text": in_plain_words(item.text, list(item.glossary))}) for item in items]
