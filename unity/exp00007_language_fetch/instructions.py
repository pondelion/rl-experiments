"""exp00007 の指示の文と、エピソードの中身(目標の物・台、見た目)の決め方。

指示は英語の文。目標の物は「色 × 形」、目標の台は色で言う。
- 学習の指示: 文の型 3 つ、学習で目標にする「色 × 形」9 通り
- test(初めての組み合わせ): 学習で目標にしなかった「色 × 形」3 通り(物としては学習でも目標でない物として出る)
- test(言い換え): 学習で使っていない文の型と類義語

単語の番号: VOCAB の並びの番号 + 1(0 は文の後ろを埋める空き)。Unity には番号の列で送る。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

COLORS = ["red", "green", "blue", "yellow"]
SHAPES = ["cube", "sphere", "cylinder"]
# 学習で目標にしない「色 × 形」(色・形とも、それぞれ 1 回ずつだけ外れるように選ぶ)
HELD_OUT_PAIRS = {("red", "sphere"), ("green", "cylinder"), ("blue", "cube")}
TRAIN_PAIRS = [(c, s) for c in COLORS for s in SHAPES if (c, s) not in HELD_OUT_PAIRS]

TRAIN_TEMPLATES = [
    "put the {color} {shape} on the {pad} pad",
    "place the {color} {shape} on the {pad} pad",
    "put the {color} {shape} onto the {pad} pad",
]
PARAPHRASE_TEMPLATES = [
    "bring the {color} {shape} to the {pad} pad",
    "move the {color} {shape} over to the {pad} pad",
    "carry the {color} {shape} to the {pad} square",
]
# 言い換えの類義語(学習では使わない単語)
COLOR_SYNONYMS = {"red": ["crimson", "scarlet"], "green": ["emerald", "lime"], "blue": ["azure", "navy"],
                  "yellow": ["golden", "lemon"]}
SHAPE_SYNONYMS = {"cube": ["block", "box"], "sphere": ["ball", "orb"], "cylinder": ["can", "tube"]}

MAX_TOKENS = 12  # Unity の FetchAgent.MaxTokens と同じ

# ---- 学習の指示の文の増強(--text-aug)----
# 学習の文を、多くの文の型と類義語から毎回選んで作る。test(言い換え)の文の型の動詞(bring・move・carry)、
# 「over」「square」、test の類義語は使わない(test は「学習で一度も見ていない言い方」のまま)。
# 文の型の {mat} は台の呼び方(pad か類義語)。
_PUT_VERBS = ["put", "place", "set", "drop", "leave", "position", "lay", "rest", "deposit", "stack"]
_ON = ["on", "onto", "at", "upon"]
_TAKE_VERBS = ["take", "deliver", "transport", "transfer", "relocate", "shift", "haul", "send", "ferry", "return"]
_PREFIXES = ["", "please", "now", "go and", "could you", "i want you to", "your job is to"]
_OBJECTS = ["the {color} {shape}", "the {shape} that is {color}", "that {color} {shape}", "the {color} colored {shape}"]


def _augmented_templates() -> list[str]:
    phrases = []  # 「物を台へ」の動詞の句
    for obj in _OBJECTS:
        phrases += [f"{v} {obj} {on} the {{pad}} {{mat}}" for v in _PUT_VERBS for on in _ON]
        phrases += [f"{v} {obj} to the {{pad}} {{mat}}" for v in _TAKE_VERBS]
        phrases += [f"pick up {obj} and {v} it {on} the {{pad}} {{mat}}" for v in ["put", "place", "drop", "set"]
                    for on in ["on", "onto"]]
        phrases += [f"grab {obj} and take it to the {{pad}} {{mat}}", f"find {obj} and put it on the {{pad}} {{mat}}",
                    f"get {obj} onto the {{pad}} {{mat}}", f"go get {obj} and leave it at the {{pad}} {{mat}}"]
    templates = [f"{p} {phrase}".strip() for p in _PREFIXES for phrase in phrases]
    # 台が先に来る型・動詞のない短い型・物の説明が後ろに来る型
    templates += [f"the {{pad}} {{mat}} needs {obj}" for obj in _OBJECTS]
    templates += [f"on the {{pad}} {{mat}} {v} {obj}" for v in ["put", "place", "set", "leave"] for obj in _OBJECTS]
    templates += ["{color} {shape} to the {pad} {mat}", "{color} {shape} on {pad} {mat}",
                  "{color} {shape} goes on the {pad} {mat}", "the {color} {shape} belongs on the {pad} {mat}",
                  "{pad} {mat} gets the {color} {shape}", "i want the {color} {shape} on the {pad} {mat}"]
    # 単語の番号の数の上限(MAX_TOKENS)を超えない型だけ
    return sorted({t for t in templates if len(t.split()) <= MAX_TOKENS})


AUG_TEMPLATES = _augmented_templates()
AUG_COLOR_SYNONYMS = {"red": ["ruby", "cherry"], "green": ["jade", "olive"], "blue": ["cobalt", "sapphire"],
                      "yellow": ["amber", "mustard"]}
AUG_SHAPE_SYNONYMS = {"cube": ["brick", "dice"], "sphere": ["globe", "marble"], "cylinder": ["pipe", "barrel"]}
AUG_MATS = ["pad", "mat", "spot", "tile", "plate"]


def _all_words() -> list[str]:
    words = set()
    for template in TRAIN_TEMPLATES + PARAPHRASE_TEMPLATES + AUG_TEMPLATES:
        words.update(w for w in template.split() if not w.startswith("{"))
    words.update(COLORS)
    words.update(SHAPES)
    words.update(AUG_MATS)
    for synonyms in (list(COLOR_SYNONYMS.values()) + list(SHAPE_SYNONYMS.values())
                     + list(AUG_COLOR_SYNONYMS.values()) + list(AUG_SHAPE_SYNONYMS.values())):
        words.update(synonyms)
    return sorted(words)


VOCAB = _all_words()
WORD_ID = {w: i + 1 for i, w in enumerate(VOCAB)}
# 学習の指示に出てくる単語(単語の埋め込みを学習する方策は、これ以外の単語を「知らない単語」として扱う)
TRAIN_WORDS = sorted({w for t in TRAIN_TEMPLATES for w in t.split() if not w.startswith("{")} | set(COLORS) | set(SHAPES))
# 増強した学習の文に出てくる単語
AUG_TRAIN_WORDS = sorted(
    {w for t in TRAIN_TEMPLATES + AUG_TEMPLATES for w in t.split() if not w.startswith("{")} | set(COLORS) | set(SHAPES)
    | set(AUG_MATS) | {w for s in list(AUG_COLOR_SYNONYMS.values()) + list(AUG_SHAPE_SYNONYMS.values()) for w in s})
# デモでユーザーが打った、VOCAB にない単語の番号(Unity のデモの単語分けも同じ番号を使う)
UNKNOWN_ID = len(VOCAB) + 1


def token_map(known_words: list[str]) -> list[int]:
    """単語の番号 → 単語の埋め込みを学習する方策の埋め込みの番号(0 = 空き、1 = 知らない単語、2〜 = known_words)。"""
    return [0] + [known_words.index(w) + 2 if w in known_words else 1 for w in VOCAB] + [1]


def tokenize(text: str) -> list[int]:
    """文を単語の番号の列(長さ MAX_TOKENS、後ろは 0)にする。"""
    ids = [WORD_ID[w] for w in text.split()]
    if len(ids) > MAX_TOKENS:
        raise ValueError(f"too long: {text}")
    return ids + [0] * (MAX_TOKENS - len(ids))


def detokenize(ids) -> str:
    """単語の番号の列を文に戻す。"""
    return " ".join(VOCAB[int(i) - 1] for i in ids if int(i) > 0)


# 見た目: Unity の FetchEpisode.Look と同じ番号
LOOK_DEFAULT, LOOK_TRAIN, LOOK_HELD_OUT = 0, 1, 2

# 集まりごとの配置の番号の始まり(各 200 エピソード)
SPLITS = {
    "val": 1_000_000,
    "test": 2_000_000,
    "test_new_pair": 3_000_000,
    "test_paraphrase": 4_000_000,
    "test_new_look": 5_000_000,
}
EVAL_EPISODES = 200
TRAIN_SEEDS = 1_000_000


@dataclass
class EpisodeSpec:
    """1 エピソードの中身(Unity の FetchEpisode と同じもの + 文)。"""

    seed: int
    color: str
    shape: str
    pad: str
    look: int
    text: str
    reach: int = 0  # カリキュラムの距離の上限(cm)。0 なら本来の配置(val・test はいつも 0)

    def message(self) -> list[int]:
        """Unity に送る int の列(配置の番号、目標の色・形、台の色、見た目、距離の上限、単語の番号 × MAX_TOKENS)。"""
        return [self.seed, COLORS.index(self.color), SHAPES.index(self.shape), COLORS.index(self.pad), self.look,
                self.reach, *tokenize(self.text)]


def make_episode(split: str, seed: int, random_look: bool = True, text_aug: bool = False) -> EpisodeSpec:
    """集まり split の配置の番号 seed のエピソードを作る(同じ seed なら同じもの)。

    Args:
        split: "train" か SPLITS のどれか。
        seed: 配置の番号。
        random_look: 学習のとき、見た目を毎回変えるか(False なら既定の見た目だけ)。
        text_aug: 学習のとき、指示の文を増強した文の型・類義語から作るか(False なら TRAIN_TEMPLATES と元の単語だけ)。
    """
    if split == "train" and text_aug:
        spec = make_episode(split, seed, random_look)
        # 物・台・見た目は増強しないときと同じにし、文だけ作り直す(別の乱数の列で)
        rng = random.Random(seed * 11 + 5)
        pick = lambda word, synonyms: rng.choice(synonyms[word]) if rng.random() < 0.5 else word
        text = rng.choice(AUG_TEMPLATES).format(
            color=pick(spec.color, AUG_COLOR_SYNONYMS), shape=pick(spec.shape, AUG_SHAPE_SYNONYMS),
            pad=pick(spec.pad, AUG_COLOR_SYNONYMS), mat=rng.choice(AUG_MATS))
        return EpisodeSpec(spec.seed, spec.color, spec.shape, spec.pad, spec.look, text)
    rng = random.Random(seed * 7 + 3)
    pairs = sorted(HELD_OUT_PAIRS) if split == "test_new_pair" else TRAIN_PAIRS
    color, shape = rng.choice(pairs)
    pad = rng.choice(COLORS)
    templates = PARAPHRASE_TEMPLATES if split == "test_paraphrase" else TRAIN_TEMPLATES
    template = rng.choice(templates)
    color_word, shape_word, pad_word = color, shape, pad
    if split == "test_paraphrase":
        # 類義語は、物の色・形・台の色のそれぞれで半分の確率で使う(元の単語のままのこともある)
        color_word = rng.choice(COLOR_SYNONYMS[color]) if rng.random() < 0.5 else color
        shape_word = rng.choice(SHAPE_SYNONYMS[shape]) if rng.random() < 0.5 else shape
        pad_word = rng.choice(COLOR_SYNONYMS[pad]) if rng.random() < 0.5 else pad
    text = template.format(color=color_word, shape=shape_word, pad=pad_word)
    if split == "train":
        look = LOOK_TRAIN if random_look else LOOK_DEFAULT
    else:
        look = LOOK_HELD_OUT if split == "test_new_look" else LOOK_DEFAULT
    return EpisodeSpec(seed, color, shape, pad, look, text)
