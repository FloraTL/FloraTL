"""Sound effects and gestures with a fixed translation: ``チラッ``, ``ドキドキ``, ``もぐもぐ``.

Small models spell them out or guess, and every question costs time, so they are
looked up first. What is not listed goes to the translator as before. Left out are
words that people also say or that are names (パン, ニコ, もも, はい).
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from app.core.kana import hiragana
from app.models.schemas import TranslationItem, TranslationResult

# The kana as they are drawn at least: ``にこっ`` is not found for にこ, but ``ちら`` is found for
# チラッ and チラー as well. With ^ the bare word is a sound only in katakana: コト, but not こと. Then Korean, English and Chinese; after a slash when it is repeated,
# and "-" where the single word means something else.
_TABLE = """
どき どきっ どきん | 두근/두근두근 | ba-dump/ba-dump ba-dump | 扑通/扑通扑通
どく どくん どっくん | 두근/두근두근 | thump/thump thump | 怦/怦怦
ばく | -/쿵쾅쿵쾅 | -/thump thump | -/怦怦
とくん | 콩닥/콩닥콩닥 | ba-dump/ba-dump ba-dump | 扑通/扑通扑通
きゅん | 심쿵/심쿵심쿵 | heart flutter/flutter flutter | 心动/心动不已
ずきっ ずきん | 욱신/욱신욱신 | throb/throb throb | 刺痛/阵阵刺痛
ちくっ ちくり | 따끔/따끔따끔 | prick/prickle prickle | 刺痛/阵阵刺痛
ひりっ | 화끈/화끈화끈 | sting/sting sting | 火辣/火辣辣
ちら ちらり | 힐끔/힐끔힐끔 | glance/glance glance | 瞥/偷瞄
じぃ じっ | 빤히 | stare | 盯
じろ じろり | 찌릿/힐끔힐끔 | glare/stare stare | 瞪/上下打量
ぎろ ぎろり | 찌릿/찌릿찌릿 | glare/glare glare | 怒瞪/怒瞪
きょろ | 두리번/두리번두리번 | look around/looking around | 张望/东张西望
ぱちっ ぱちり | 번쩍/짝짝짝 | blink/clap clap | 睁眼/啪啪
ぱちくり | 끔뻑/끔뻑끔뻑 | blink/blink blink | 眨眼/眨眼眨眼
にこっ にこり にっこり | 방긋/싱글벙글 | smile/smiling | 微笑/笑眯眯
にや にやり にやっ | 씨익/히죽히죽 | grin/grinning | 坏笑/坏笑
にぃ にっ にかっ | 씨익 | grin | 咧嘴笑
にまっ にまにま | 히죽/히죽히죽 | smirk/smirk smirk | 偷笑/偷笑
くす くすっ くすり | 쿡/키득키득 | giggle/giggle giggle | 噗嗤/嘻嘻
けらけら げらげら | 깔깔 | cackle | 哈哈大笑
ふふ ふふっ うふふ | 후후 | heh heh | 呵呵
はは あはは | 하하하 | ha ha ha | 哈哈哈
へへ えへへ | 헤헤 | heh heh | 嘿嘿
くくっ くくく | 크크크 | heh heh | 咯咯
ひひ いひひ | 히히 | hee hee | 嘻嘻
ぷっ | 풉 | pfft | 噗
ぷぷ | 푸푸 | pfft | 噗噗
ぶっ ぶふっ | 풉 | pfft | 噗
ぶは ぶはっ ぷは ぷはっ | 푸하 | pwah | 噗哈
くわっ かっ | 번쩍 | flash | 瞪大眼
はっ | 헉 | gasp | 惊
はぁ | 하아/헉헉 | sigh/pant pant | 唉/呼呼
ふぅ | 후우/후우후우 | phew/whew whew | 呼/呼呼
ほっ | 휴우 | phew | 松口气
ぜぇ ぜぇはぁ ぜぇぜぇはぁはぁ | 헉헉/헉헉 | pant/pant pant | 喘/呼哧呼哧
すぅ すぅはぁ | 스읍/새근새근 | inhale/zzz | 吸气/呼呼
ぐぅ ぐぅぅ | 꼬르륵/쿨쿨 | growl/snore snore | 咕噜/呼噜呼噜
くぅ | 꼬르륵/새근새근 | growl/zzz | 咕噜/呼呼
すや すやぁ | 쿨/새근새근 | zzz/zzz | 呼/呼呼
うとっ こくり | 꾸벅/꾸벅꾸벅 | nod/nodding off | 点头/打瞌睡
うと | -/꾸벅꾸벅 | -/dozing off | -/打瞌睡
こく こくっ こくん こっくり | 끄덕/끄덕끄덕 | nod/nod nod | 点头/连连点头
ぶん | 붕/붕붕 | swing/swing swing | 呼/呼呼
ぷい ぷいっ | 흥 | hmph | 哼
ぺこ ぺこり | 꾸벅/굽신굽신 | bow/bow bow | 鞠躬/点头哈腰
ごくん ごっくん ごくっ ごくり | 꿀꺽/꿀꺽꿀꺽 | gulp/gulp gulp | 咕咚/咕咚咕咚
ごく | -/꿀꺽꿀꺽 | -/gulp gulp | -/咕咚咕咚
もごっ | 우웁/우물우물 | mmph/mumble mumble | 唔/唔唔
もぐ もぐっ | 우물/우물우물 | munch/munch munch | 嚼/嚼嚼
ぱくっ ぱくり ぱく | 덥석/덥석덥석 | chomp/chomp chomp | 啊呜/大口大口
がつ がつっ | 퍽/허겁지겁 | thud/gobble gobble | 砰/狼吞虎咽
むしゃ | 우적/우적우적 | munch/munch munch | 嚼/大嚼特嚼
ずず ずずっ ずぞぞ | 후루룩 | slurp | 吸溜
ずる ずるっ ずるり | 주르륵/질질 | slip/drag drag | 滑/拖拖拉拉
ちゅう | -/쪽쪽 | -/smooch smooch | -/啾啾
ちゅ ちゅっ | 쪽/쪽쪽 | kiss/kiss kiss | 啾/啾啾
ぺろ ぺろっ ぺろり | 날름/할짝할짝 | lick/lick lick | 舔/舔舔
じゅる じゅるり | 츄릅/후루룩 | slurp/slurp slurp | 吸溜/吸溜吸溜
くん くんっ | -/킁킁 | -/sniff sniff | -/嗅嗅
すん すんっ | 훌쩍/훌쩍훌쩍 | sniff/sniff sniff | 吸鼻子/抽噎
ぐす ぐすっ ぐすん | 훌쩍/훌쩍훌쩍 | sniffle/sniffle sniffle | 抽泣/抽抽搭搭
ひっく | 히끅/히끅히끅 | hic/hic hic | 嗝/抽抽搭搭
しくしく めそめそ | 훌쩍훌쩍 | sob sob | 呜呜
ぽろ ぽろっ ぽろり | 또륵/뚝뚝 | drip/drip drip | 掉落/扑簌簌
うる うるっ | 글썽/글썽글썽 | teary/teary eyes | 泪汪汪/泪汪汪
げほ げほっ ごほ ごほっ ごほん けほ けほっ | 콜록/콜록콜록 | cough/cough cough | 咳/咳咳
はくしょん へくしょん はっくしょん くしゅん くしゅ | 에취 | achoo | 阿嚏
びく びくっ びくん | 움찔/움찔움찔 | flinch/tremble tremble | 一颤/战战兢兢
ぎくっ ぎくり ぎく | 뜨끔 | urk | 心虚
ぞくっ ぞくり ぞわ ぞわっ | 오싹/오싹오싹 | shiver/shiver shiver | 发毛/毛骨悚然
ぞく | -/오싹오싹 | -/shiver shiver | -/毛骨悚然
ぶる ぶるっ | 부르르/부들부들 | shiver/tremble tremble | 哆嗦/瑟瑟发抖
がくがく がたがたぶるぶる | 부들부들 | tremble tremble | 瑟瑟发抖
がくっ がくり がっくり | 털썩 | slump | 垂头丧气
ぷる ぷるっ | 부르르/부들부들 | quiver/quiver quiver | 微颤/颤抖
わな | -/부들부들 | -/tremble tremble | -/颤抖
ぴくっ ぴくり ぴく | 움찔/움찔움찔 | twitch/twitch twitch | 一抖/抽动
ひくっ ^ひく | 움찔/실룩실룩 | twitch/twitch twitch | 抽搐/抽搐
もじ | -/꼼지락꼼지락 | -/fidget fidget | -/扭扭捏捏
そわ そわっ | 안절부절 | fidget fidget | 坐立不安
おろ | -/허둥지둥 | -/fluster fluster | -/不知所措
おどおど | 쭈뼛쭈뼛 | nervous | 战战兢兢
あわあわ あたふた わたわた | 허둥지둥 | panic panic | 手忙脚乱
どぎまぎ | 두근두근 | flustered | 心慌意乱
わく | -/두근두근 | -/excited | -/兴奋不已
うきうき るんるん | 룰루랄라 | la la la | 兴高采烈
いらっ | 짜증/부글부글 | annoyed/irritated | 烦躁/烦躁
むかっ | 욱/부글부글 | grr/seething | 火大/火大
むすっ むっ | 뾰로통 | hmph | 不爽
ぷんすか | 씩씩 | hmph | 气呼呼
ぷん ぷんっ | 흥/씩씩 | hmph/fuming | 哼/气呼呼
ぷくっ ぷくぅ | 뿌우 | pout | 鼓脸
しゅん しゅんっ | 시무룩 | dejected | 沮丧
しょぼん しょぼ | 시무룩 | dejected | 沮丧
どよん | 침울 | gloom | 阴沉
ずぅん | 쿠웅 | gloom | 消沉
がぁん がぁぁん | 쿠궁 | shock | 晴天霹雳
がびん | 쿠궁 | shock | 晴天霹雳
しぃん | 조용 | silence | 鸦雀无声
ぽつん | 덩그러니 | all alone | 孤零零
ぽかん | 멍 | blank | 目瞪口呆
ぼぅ ぼぅっ ぽぅ ぽぅっ | 멍 | daze | 发呆
ぼっ | 화르륵 | fwoosh | 腾
かぁ かぁぁ かぁっ | 화악 | blush | 脸红
ぽっ | 발그레 | blush | 脸红
きっ | 찌릿 | glare | 瞪
きり きりっ | 척/욱신욱신 | sharp/sharp pain | 严肃/绞痛
てへ てへっ てへぺろ | 데헷 | tee-hee | 嘿嘿
きらっ きらり きらん | 반짝/반짝반짝 | sparkle/sparkle sparkle | 闪/闪闪发光
ぴか ぴかっ | 번쩍/번쩍번쩍 | flash/flash flash | 闪光/闪闪发亮
ちかっ | 반짝/깜빡깜빡 | flicker/flicker flicker | 闪/一闪一闪
ぎら ぎらっ ぎらり | 번뜩/번뜩번뜩 | gleam/glare | 寒光/刺眼
ぱぁ ぱぁっ ぱぁぁ | 화아 | beam | 喜笑颜开
ぎゅ ぎゅっ ぎゅぅ ぎゅうっ | 꼬옥/꾹꾹 | squeeze/squeeze squeeze | 紧抱/紧紧
きゅ きゅっ | 꼬옥/뽀득뽀득 | squeeze/squeak squeak | 握紧/吱吱
ぐっ | 꾹 | clench | 握紧
ぐい ぐいっ | 휙/쭉쭉 | yank/tug tug | 拽/硬拉
^くい くいっ | 까딱/쭉쭉 | tug/tug tug | 轻拽/轻拽
がし がしっ | 덥석/벅벅 | grab/scrub scrub | 抓住/使劲挠
がっ がっし | 덥석 | grab | 抓住
ぽん ぽんっ | 톡/토닥토닥 | pat/pat pat | 拍/轻拍
なで | -/쓰담쓰담 | -/pat pat | -/摸摸
よしよし | 옳지 옳지 | there, there | 乖乖
つん つんっ | 콕/콕콕 | poke/poke poke | 戳/戳戳
ぺた ぺたっ ぺたり ぴた ぴたっ | 착/찰싹찰싹 | stick/pat pat | 贴/啪嗒啪嗒
ぴたり | 멈칫 | freeze | 停住
ぴとっ ぴと | 찰싹 | press | 贴紧
こしょこしょ こちょこちょ | 간질간질 | tickle tickle | 挠痒痒
ごし ごしっ | 쓱/쓱쓱 | rub/rub rub | 擦/擦擦
ぽり ぼり | -/긁적긁적 | -/scratch scratch | -/挠挠
かりかり | 사각사각 | scribble scribble | 沙沙
さらっ | 스윽/찰랑찰랑 | swish/swish swish | 轻拂/飘逸
さらさら | 사각사각 | rustle rustle | 沙沙
ひそ ひそっ | 소곤/소곤소곤 | whisper/whisper whisper | 低语/窃窃私语
こそ こそっ | 슬쩍/살금살금 | sneak/sneak sneak | 偷偷/偷偷摸摸
ぼそ ぼそっ ぼそり | 중얼/중얼중얼 | mutter/mutter mutter | 嘀咕/嘀嘀咕咕
ぶつ | -/중얼중얼 | -/mutter mutter | -/嘀嘀咕咕
ざわ ざわっ | 웅성/웅성웅성 | murmur/murmur murmur | 骚动/议论纷纷
がやがや わいわい わいわいがやがや | 왁자지껄 | chatter chatter | 吵吵嚷嚷
ぺちゃくちゃ | 재잘재잘 | chatter chatter | 叽叽喳喳
ぞろ ぞろっ ぞろぞろ | 우르르/우르르 | crowd/crowding in | 成群/成群结队
すた すたっ | 탁/성큼성큼 | tap/stride stride | 落地/快步走
た | -/타닥타닥 | -/tap tap | -/哒哒哒
さくさく | 바삭바삭 | crunch crunch | 咔嚓咔嚓
ぱっ | 확 | pop | 忽地
ちょこ | -/쪼르르 | -/scurry scurry | -/小步跑
すたすた つかつか | 성큼성큼 | stride stride | 快步走
てく とことこ とてとて | 터벅/총총 | walk/trot trot | 走/小步走
とぼとぼ | 터덜터덜 | trudge trudge | 无精打采
たた たたっ だだ だだっ だっ | 다다닥 | dash | 哒哒哒
ばたばた どたどた どたばた | 우당탕 | scramble | 乒乒乓乓
ばた ばたっ ばたん ばたり | 털썩/우당탕 | thud/flap flap | 砰/慌慌张张
ばっ | 확 | whip | 猛地
さっ さささ さささっ | 휙 | swish | 唰
すっ すぃ | 스윽 | swish | 轻轻
すすす | 스스슥 | slide | 悄悄
そろ | -/살금살금 | -/tiptoe tiptoe | -/蹑手蹑脚
そろり | 살금/살금살금 | tiptoe/tiptoe tiptoe | 悄悄/蹑手蹑脚
ひょい ひょいっ | 휙/휙휙 | hop/hop hop | 轻松/轻快
ひょこ ひょこっ ひょっこり | 빼꼼/깡충깡충 | peek/hop hop | 探头/一蹦一跳
ぴょこ ぴょこっ | 뿅/깡충깡충 | pop/hop hop | 冒出/一蹦一跳
ぴょん ぴょんっ | 폴짝/깡충깡충 | hop/hop hop | 蹦/蹦蹦跳跳
くるっ くるり くるん くるんっ | 빙글/빙글빙글 | turn/spin spin | 转身/转圈圈
くる ぐる | -/빙글빙글 | -/spin spin | -/转圈圈
ぐるっ ぐるり | 빙글 | turn | 转一圈
ふら ふらっ ふらり | 휘청/비틀비틀 | stagger/stagger stagger | 摇晃/摇摇晃晃
よろ よろっ | 휘청/비틀비틀 | stagger/stagger stagger | 踉跄/踉踉跄跄
ふわ ふわっ ふわり | 두둥실/폭신폭신 | float/fluffy | 轻飘/软绵绵
ゆらっ ゆらり | 흔들/흔들흔들 | sway/sway sway | 摇曳/摇摇晃晃
ひらひら ひらり ひらっ | 팔랑/팔랑팔랑 | flutter/flutter flutter | 飘/飘飘
もふ もふっ | 폭신/폭신폭신 | fluff/fluffy | 毛茸茸/毛茸茸
ごろん ごろっ ごろり | 뒹굴/데굴데굴 | flop/roll roll | 躺倒/滚来滚去
ごろごろ | 데굴데굴 | roll roll | 滚来滚去
ころっ ころん | 데구루루 | roll | 滚
ころころ | 데굴데굴 | roll roll | 滚滚
どさ どさっ どさり | 털썩 | thud | 扑通
とさっ とすっ | 풀썩 | thump | 轻落
ぼふ ぼふっ ぽふ ぽふっ | 푹신 | poof | 噗
へなへな へたっ | 털썩 | slump | 瘫软
ずこっ ずこぉ | 꽈당 | wham | 绊倒
こけっ | 꽈당 | trip | 绊倒
ばん ばんっ | 쾅/쾅쾅 | bang/bang bang | 砰/砰砰
ばぁん | 쾅 | bang | 砰
ぱんっ ぱぁん | 탕 | bang | 啪
ぱんぱん | 짝짝 | clap clap | 啪啪
どん どんっ どぉん | 쿵/쿵쿵 | boom/bam bam | 咚/咚咚
どかっ どか どかん どっかん | 쾅/쾅쾅 | kaboom/boom boom | 轰/轰轰
どごっ どご どごん どごぉん ずどん ずどぉん | 콰앙 | kaboom | 轰
どどっ どどど | 두두두 | rumble | 轰隆隆
ごごご ごごごご | 고오오 | rumble | 轰隆隆
ごぉ ごぉぉ | 고오오 | whoosh | 呼呼
ずしん ずしっ ずん | 쿵/쿵쿵 | thud/thud thud | 咚/咚咚
がん がんっ | 깡/쾅쾅 | clang/bang bang | 铛/铛铛
ごん ごんっ | 콩/쿵쿵 | bonk/bonk bonk | 咚/咚咚
ごつん ごつっ こつん | 콩 | bonk | 咚
こつ かつ かつっ | -/또각또각 | -/click clack | -/哒哒
こんこん とんとん | 똑똑 | knock knock | 叩叩
^とん とんっ | 톡 | tap | 咚
ばし ばしっ べし べしっ ぺし ぺしっ ぺち ぺちっ | 찰싹/찰싹찰싹 | smack/smack smack | 啪/啪啪
ぱしっ ぱし | 탁 | catch | 啪
ばちん ぱちん | 찰싹 | slap | 啪
ばちっ ^ばち | 파직/파직파직 | zap/crackle crackle | 噼啪/噼里啪啦
ばきっ ばき ぼきっ ぼき べきっ | 뚝/우두둑 | crack/crack crack | 咔嚓/咔咔
ぼこっ ぼこ | 퍽/퍽퍽 | pow/pow pow | 砰/砰砰
ぽか ぽかっ | 콩/토닥토닥 | bonk/bonk bonk | 咚/咚咚
どすっ どす | 푹 | thunk | 噗
ぐさっ ぐさ ぐさり ざくっ | 푹 | stab | 扎心
がしゃん がしゃぁん がっしゃん | 와장창 | crash | 哐当
ぱりん ぱりぃん | 쨍그랑 | shatter | 哗啦
がちゃ がちゃっ がちゃり かちゃ かちゃっ | 달칵/달그락달그락 | click/clatter clatter | 咔嚓/叮叮当当
がちゃん | 철컹 | clank | 哐当
^かち かちっ かちり | 딸깍/딱딱 | click/click click | 咔哒/咔哒咔哒
かちこち かちんこちん | 뻣뻣 | stiff | 僵硬
かしゃ かしゃっ ぱしゃ ぱしゃっ | 찰칵/찰칵찰칵 | click/click click | 咔嚓/咔嚓咔嚓
^がら がらっ がらり | 드르륵/와르르 | slide/rattle rattle | 哗啦/哗啦哗啦
がた がたっ がたん | 덜컹/덜컹덜컹 | clatter/rattle rattle | 哐当/哐当哐当
がたんごとん | 덜컹덜컹 | clackety-clack | 哐当哐当
^かた かたっ かたん | 달각/달각달각 | clack/clack clack | 咔哒/咔哒咔哒
ことっ ことん ^こと | 탁/보글보글 | clunk/simmer simmer | 咚/咕嘟咕嘟
^ごと ごとっ ごとん | 덜컥/덜컹덜컹 | clunk/clunk clunk | 哐/哐哐
ぎぃ ぎぃぃ ぎし ぎしっ きぃ | 끼익/삐걱삐걱 | creak/creak creak | 嘎吱/嘎吱嘎吱
ききっ きききっ ききぃ | 끼이익 | screech | 吱
ぱたん ぱたっ ぱたむ | 탁 | shut | 啪嗒
ぱたぱた | 파닥파닥 | patter patter | 啪嗒啪嗒
ぴしゃっ ぴしゃり ぴしゃん | 탁 | slam | 啪
ぴしっ ぴし | 쩌적 | crack | 啪
がさ がさっ ごそ ごそっ ^かさ かさっ | 부스럭/부스럭부스럭 | rustle/rustle rustle | 窸窣/窸窸窣窣
ぱら ぱらっ ぺら ぺらっ ぺらり | 팔락/팔락팔락 | flip/flip flip | 翻页/哗哗
びりっ びりり | 찌릿/찌릿찌릿 | zap/zap zap | 触电/麻麻
びり | -/찌릿찌릿 | -/zap zap | -/麻麻
ばさ ばさっ ばさり | 펄럭/펄럭펄럭 | flap/flap flap | 哗/哗啦哗啦
ひゅっ ひゅん ひゅぅ びゅん びゅぅ ぴゅん ぴゅぅ | 휘익/휙휙 | whoosh/whoosh whoosh | 嗖/嗖嗖
しゅっ しゅ しゅば しゅばっ しゅたっ | 슉/슉슉 | swish/swish swish | 嗖/嗖嗖
ざっ ざざっ | 척 | step | 沙
ざぁ ざぁぁ ざぁっ | 쏴아 | whoosh | 哗哗
ざざぁ ざばぁ | 촤아 | splash | 哗啦
ざば ざばっ ざぶん ざぱぁん どぼん | 첨벙 | splash | 扑通
ばしゃ ばしゃっ ぱちゃ ぱちゃっ ちゃぷ ちゃぷん | 첨벙/첨벙첨벙 | splash/splash splash | 哗啦/哗啦哗啦
じゃぁ じゃぁぁ | 촤아 | splash | 哗哗
じゅぅ じゅぅぅ | 치이익 | sizzle | 滋滋
ぽた ぽたっ ぽたり ぽつ ぽつっ ぽちゃん ぴちゃ ぴちゃん | 똑/뚝뚝 | drip/drip drip | 滴答/滴答滴答
しとしと | 부슬부슬 | drizzle | 淅淅沥沥
ぐつぐつ | 보글보글 | bubble bubble | 咕嘟咕嘟
ぶく | -/보글보글 | -/bubble bubble | -/咕嘟咕嘟
^ほか ほかっ | 따끈/따끈따끈 | steamy/steaming | 热乎/热乎乎
もくもく | 뭉게뭉게 | billow | 滚滚
めらめら | 활활 | blaze | 熊熊
ぴんぽん ぴんぽぉん | 딩동 | ding-dong | 叮咚
ぴろん ぴろりん ぴこん ぴこっ ぽこん | 띠링 | ding | 叮
ぴっ ぴぴっ | 삑 | beep | 哔
ぴぴぴ ぴぴぴぴ | 삐삐삐 | beep beep | 哔哔哔
ぴぽぱ | 삑삑삑 | beep boop | 哔哔哔
じりりり じりりりり りりりり | 따르릉 | ring | 丁零零
きぃんこぉんかぁんこぉん きんこんかんこん | 딩동댕동 | ding-dong ding-dong | 叮咚当咚
ちりん ちりぃん ちりんちりん | 딸랑 | jingle | 叮铃
ちん | 띵 | ding | 叮
ぶぶ ぶぶっ ぶぅぶぅ ゔゔ ゔゔゔ | 부르르 | buzz | 嗡嗡
ぶぅん ぶろろ ぶろろろ ぶおん | 부릉 | vroom | 嗡
ぷしゅ ぷしゅぅ ぷしゅっ | 푸쉭 | psst | 噗呲
ぷるる ぷるるる とぅるるる | 따르릉 | ring | 嘟嘟
つぅ つぅつぅ | 주륵/뚜뚜 | trickle/beep beep | 流下/嘟嘟
ちゅん | 짹/짹짹 | tweet/tweet tweet | 啾/啾啾
みぃんみんみん みんみん | 맴맴 | chirr chirr | 知了知了
ぽちっ | 꾹/톡톡 | click/tap tap | 按/嗒嗒
ぴら ぴらっ | 팔락 | flip | 翻开
じゃん じゃぁん じゃじゃぁん じゃじゃん | 짜잔 | ta-da | 锵锵
ばばん ^でん どどん | 두둥 | ta-da | 锵锵
どやっ どや どやぁ | 우쭐 | smug | 得意
ぐるる ぐるるる がるる がるるる | 으르렁 | growl | 低吼
ぐぎゅぅ ぐぎゅるる ぐぅきゅるる きゅるる | 꼬르륵 | growl | 咕噜噜
ちょこん | 오도카니 | sits neatly | 乖乖坐
ちょん ちょんっ | 콕/콕콕 | poke/poke poke | 轻点/轻点
とぷん ちゃぽん | 퐁당 | plop | 扑通
すぽっ すぽん | 쏙 | pop | 噗
ぽい ぽいっ | 휙 | toss | 丢
ぶぉ ぶわ ぶわっ | 화악 | whoosh | 呼
もわっ もわ むわっ | 후끈 | steam | 热气腾腾
ひやっ ひやり | 오싹 | chill | 一凉
だら だらっ | 주르륵/뻘뻘 | drip/drip drip | 冷汗/冷汗直流
だらだら | 뻘뻘 | sweat sweat | 冷汗直流
たらっ たらり たらぁ | 삐질 | sweat drop | 冷汗
あせ | -/삐질삐질 | -/sweat sweat | -/冷汗直流
ぐだ ぐでっ ぐでぇ ぐったり | 축 | exhausted | 瘫软
ぐぐっ ぐぐ ぐぐぐ ぎぎ ぎぎぎ | 꾸욱 | strain | 使劲
ぬっ ぬぅ | 불쑥 | loom | 冒出
にゅっ | 쑥 | pop | 冒出
むくっ むくり | 벌떡 | rise | 起身
がばっ がば | 벌떡 | jump up | 猛然起身
きょとん | 어리둥절 | blank | 愣住
しれっ | 태연 | nonchalant | 若无其事
げっそり | 홀쭉 | drained | 憔悴
じわ じわっ じわぁ | 찡/서서히 | well up/slowly | 渗出/渐渐
じぃん | 찡 | touched | 感动
ぐらっ ぐらり ^ぐら | 휘청/흔들흔들 | wobble/wobble wobble | 摇晃/摇摇晃晃
ひゅおお ひゅおぉ びゅおお びゅおぉ ひゅるる ごおお ^おお ^おぉ | 휘이잉 | whoosh | 呼呼
どっきん どっきぃん | 두근/두근두근 | ba-dump/ba-dump ba-dump | 扑通/扑通扑通
がくん がくんっ | 덜컥 | lurch | 咯噔
^ぶち ぶちっ | 뚝/뚝뚝 | snap/snap snap | 啪/啪啪
ちっ | 쳇 | tch | 啧
^がや | 웅성/왁자지껄 | chatter/chatter chatter | 吵闹/吵吵闹闹
^ふる ふるっ | -/부들부들 | -/tremble tremble | -/微微发抖
ほわ ほわっ ほわぁ | 몽글/몽글몽글 | fluff/fluffy | 软绵绵/软绵绵
きぃん | 찌잉 | ringing | 嗡
ざしゅ ざしゅっ ずばっ ^ずば | 서걱 | slash | 唰
みし みしっ | 삐걱/삐걱삐걱 | creak/creak creak | 吱嘎/吱嘎吱嘎
ぷるん ぷるんっ ぽよん | 탱글/탱글탱글 | jiggle/jiggle jiggle | 弹弹/弹弹
がりっ ^がり | 으득/으득으득 | crunch/crunch crunch | 咔嚓/咔嚓咔嚓
ぐしゃ ぐしゃっ | 와그작 | crush | 咔嚓
ぎゅるる | 꼬르륵 | growl | 咕噜
^ぱち | 번쩍/짝짝짝 | blink/clap clap | 睁眼/啪啪
たっ | 탁 | tap | 嗒
どっ | 쿵/두근두근 | thud/thump thump | 咚/怦怦
がしゃ がしゃっ じゃき じゃきっ じゃきん | 철컥/철컥철컥 | clank/clank clank | 咔/咔咔
じゃら じゃらっ ちゃり ちゃりん | 짤랑/짤랑짤랑 | jingle/jingle jingle | 叮当/叮叮当当
ずざっ ずざぁ ずざざ | 촤악 | skid | 唰啦
^どろ どろっ どろり | 질척/질척질척 | goop/gooey | 黏糊/黏糊糊
^ねば ねばっ べた べたっ べとっ | 끈적/끈적끈적 | sticky/sticky sticky | 黏/黏黏
ぬる ぬるっ つるっ つるん | 미끌/미끌미끌 | slip/slippery | 滑/滑溜溜
ばりっ ^ばり | 와작/와작와작 | crunch/crunch crunch | 咔嚓/咔嚓咔嚓
ぽき ぽきっ めき めきっ | 우드득/우드득우드득 | crack/crack crack | 咔吧/咔吧咔吧
ごぼ ごぼっ | 부글/부글부글 | glug/glug glug | 咕嘟/咕嘟咕嘟
しゃき しゃきん しゃきぃん がきん がきぃん ^きん | 챙/챙챙 | clang/clang clang | 锵/锵锵
^かん かんっ | 깡/깡깡 | clang/clang clang | 当/当当
ぶしゅ ぶしゅっ ぶしゃ ぶしゃぁ | 푸슉 | spurt | 噗嗤
どばっ どばぁ | 콰르르 | gush | 哗啦
のそ のそっ のそり | 느릿/느릿느릿 | plod/plod plod | 慢吞吞/慢吞吞
ゆさ ゆさっ ^ぶら ぶらり | 흔들/흔들흔들 | sway/sway sway | 摇晃/摇摇晃晃
うろ | -/어슬렁어슬렁 | -/wander wander | -/晃来晃去
にょき にょきっ | 쑥/쑥쑥 | sprout/sprout sprout | 冒出/冒出来
ぷに ぷにっ むに むにっ むにゅ むにゅっ | 말랑/말랑말랑 | squish/squish squish | 软软/软软
^すり すりっ | -/비비적비비적 | -/rub rub | -/蹭蹭
いちゃ | -/꽁냥꽁냥 | -/lovey-dovey | -/卿卿我我
どよ どよっ | 술렁/술렁술렁 | stir/murmur murmur | 骚动/骚动
"""
_TARGETS = ("ko", "en", "zh")
# The simplified characters of the table.
_TRADITIONAL = str.maketrans(
    "松扑动阵张东睁坏惊气噜点头连呜落泪颤战虚发丧脚乱兴奋烦脸阴雳鸦无声腾红严肃绞闪颜开紧轻劲挠贴痒飘语窃骚议论纷叽结队哒猛蹑转"
    "摇跄软绵滚来轰瘫绊铛噼咔当哗页触电沥热哔铃锵丢凉渗渐弹闹啧",
    "鬆撲動陣張東睜壞驚氣嚕點頭連嗚落淚顫戰虛發喪腳亂興奮煩臉陰靂鴉無聲騰紅嚴肅絞閃顏開緊輕勁撓貼癢飄語竊騷議論紛嘰結隊噠猛躡轉"
    "搖蹌軟綿滾來轟癱絆鐺劈喀當嘩頁觸電瀝熱嗶鈴鏘丟涼滲漸彈鬧嘖")

_NOT_KANA = re.compile(r"[^ぁ-ゖー]+")
_SMALL = {small: vowel for vowel, row in {
    "ぁ": "あかがさざただなはばぱまやらわゃぁ", "ぃ": "いきぎしじちぢにひびぴみりぃ", "ぅ": "うくぐすずつづぬふぶぷむゆるゅぅゔ",
    "ぇ": "えけげせぜてでねへべぺめれぇ", "ぉ": "おこごそぞとどのほぼぽもよろをょぉ"}.items() for small in row}
# A question or another word is said by somebody.
_OTHER = re.compile(r"[?？\d]|[^\Wぁ-ゖァ-ヺー]")
_MARKS = re.compile(r"[…‥・.！!♡♥♪☆★]+")
_BEFORE, _AFTER = re.compile(r"^[…‥・.]*"), re.compile(r"[…‥・.！!♡♥♪☆★]*$")


def _written(text: str) -> str:
    """Only the kana, as hiragana, with one way to write a long vowel: ジーッ and じぃっ are ``じぃっ``."""
    letters: list[str] = []
    for letter in _NOT_KANA.sub("", hiragana(text)):
        if letter == "ー":
            letter = next((_SMALL[before] for before in reversed(letters) if before in _SMALL), "")
        if letter and not (letters and letter == letters[-1] and letter in "ぁぃぅぇぉっ"):
            letters.append(letter)
    # However long: ゴゴゴゴ.
    return re.sub(r"(.)\1{2,}", r"\1\1", "".join(letters))


def _short(word: str) -> str:
    return re.sub("[ぁぃぅぇぉ]", "", word)


@lru_cache(maxsize=1)
def _table() -> dict[str, dict[str, tuple[str, str]]]:
    table: dict[str, dict[str, tuple[str, str]]] = {}
    for line in filter(None, _TABLE.splitlines()):
        words, *columns = (part.strip() for part in line.split("|"))
        texts = {}
        for target, column in zip(_TARGETS, columns, strict=True):
            single, _, repeated = column.partition("/")
            texts[target] = (single if single != "-" else "", repeated)
        texts["zh-TW"] = tuple(text.translate(_TRADITIONAL) for text in texts["zh"])
        for word in words.split():
            table["^" * word.startswith("^") + _written(word)] = texts
    return table


def _repeated(word: str) -> str | None:
    """The part that is said again and again: ``どき`` of どきどきどき, ``はぁ`` of はぁはぁ."""
    return next((word[:size] for size in range(1, len(word) // 2 + 1)
                 if re.fullmatch(f"(?:{word[:size]}っ?){{2,}}", word)), None)


def _find(word: str, target: str, in_katakana: bool) -> str:
    table = _table()

    def listed(*forms: str) -> tuple[str, str]:
        for form in forms:
            texts = table.get(form) or (table.get("^" + form) if in_katakana or form != word else None)
            if texts and target in texts:
                return texts[target]
        return "", ""

    # As it is written, as something repeated, and then without its emphasis: チラーッ is ちら.
    if single := listed(word, word.removesuffix("っ"))[0]:
        return single
    if part := _repeated(word):
        single, repeated = listed(part, part + "っ", _short(part))
        if repeated or single:
            return repeated or single
    return listed(_short(word), _short(word).removesuffix("っ"))[0]


def _in_a_row(text: str, target: str) -> str:
    """Different sounds that were read as one: ``スッガタッ``. Each but the last ends in ッ.

    The last one has three letters at least, as スッキリ is a word of its own.
    """
    parts = re.findall("[ァ-ヺー]+?(?:ッ+|$)", text) if re.fullmatch("[ァ-ヺー]+", text) else []
    found = [_find(_written(part), target, True) if len(part) > 1 else "" for part in parts]
    return " ".join(found) if len(found) > 1 and all(found) and len(parts[-1]) > 2 else ""


def is_listed(text: str) -> bool:
    """Whether a text is one sound of the table."""
    word = "" if _OTHER.search(text) else _written(unicodedata.normalize("NFC", text).strip())
    return bool(word and _find(word, "en", not re.search("[ぁ-ゖ]", text)))


def sound(text: str, target: str) -> str | None:
    """The translation of a text that is nothing but listed sounds."""
    text = unicodedata.normalize("NFC", text).strip()
    word = "" if _OTHER.search(text) else _written(text)
    found = (_find(word, target, not re.search("[ぁ-ゖ]", text)) or _in_a_row(_MARKS.sub("", text), target)) if word else ""
    if not found:
        return None
    after = _AFTER.search(text)[0].replace("・", "").replace(".", "")
    if not target.startswith("zh"):
        after = after.replace("！", "!")
    # English is written like the sentences beside it.
    return _BEFORE.search(text)[0] + found[0].upper() + found[1:] + after


def known_sounds(items: list[TranslationItem], source: str, target: str) -> dict[str, TranslationResult]:
    """What needs no translator, like a cached text. A word that is a name in this work is left to it."""
    if source not in ("ja", "auto"):
        return {}
    found = {}
    for item in items:
        if any(name in item.text for name in item.glossary):
            continue
        if text := sound(item.text, target):
            found[item.id] = TranslationResult(id=item.id, source_text=item.text, translated_text=text, cached=True)
    return found
