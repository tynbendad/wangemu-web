#!/usr/bin/env python3
"""
Train TINYLM v3 — Compositional Generative 13-Neuron Seq2Seq LM with Neural
ELIZA <COPY> Pointer Token, Persistent Context Injection (U3 * C), and Min-P
Temperature Sampling for the 1975 Wang 2200T (32KB RAM).

Key v3 features:
  1. Neural ELIZA <COPY> Pointer Token: <COPY> is a real learned output token.
     During tokenization, the last salient out-of-vocab word (e.g. "ALICE",
     "PIZZA", "GUITAR", "TIRED", "PHYSICS") is captured into E$. The neural
     decoder decides when and where to weave <COPY> into its response (e.g.
     "HI ALICE I AM TINYLM", "WHY DO YOU LIKE PIZZA", "MY TINY BRAIN DO NOT
     KNOW PHYSICS"). When E$ is empty, <COPY> is masked out before sampling.
  2. Persistent Context Injection (G = U3 * C + B2): computed ONCE per turn
     and added at every decoder step so sampled replies stay on-topic even
     when temperature sampling branches mid-sentence.
  3. Multi-Turn Context Memory (0.35 * C carryover): remembers the topic of
     the previous turn so MORE / WHY / EXPLAIN / YES follow-ups flow naturally.
  4. True Compositional Grammar + Min-P Temperature Sampling: 23 focused
     topics built from (opener) + (core) + (closer) with held-out combinations
     proving genuine novel recombinations, plus a live /TEMP command in BASIC.
  5. Compact ~2,740-float budget (~21.4 KB BCD) fitting comfortably inside
     32KB Wang 2200T RAM.
"""

import json
import math
import random
import time

# ---------------------------------------------------------------------------
# 1. Compositional Conversational Grammar (23 Topics + 7 Follow-Ups)
# ---------------------------------------------------------------------------

TOPIC_SPECS = [
    # --- Greetings, Identity & Chat ---
    ("greet",
     ["", "HI"],
     [
         "I AM TINYLM ON WANG",
         "GOOD TO CHAT WITH YOU",
         "I AM A TINY NEURAL AI",
     ],
     ["", "MY FRIEND", "HOW ARE YOU", "ASK ME MORE"],
     [
         "HELLO", "HI", "HEY", "HELLO WANG", "HI WANG", "HEY WANG",
         "HELLO TINYLM", "HI TINYLM", "HEY TINYLM", "HI FRIEND", "HELLO FRIEND",
         "HI AI", "HELLO AI", "HI THERE", "HELLO THERE",
     ]),

    ("identity",
     ["", "WELL", "YES"],
     [
         "I AM TINYLM A NEURAL AI",
         "I AM TINYLM ON 1975 WANG",
         "I AM A TINY AI IN RAM",
     ],
     ["", "MY FRIEND", "WHAT DO YOU THINK", "ASK ME MORE"],
     [
         "WHO ARE YOU", "WHAT ARE YOU", "YOUR NAME", "WHAT IS YOUR NAME",
         "WHO IS TINYLM", "WHAT IS TINYLM", "NAME", "TINYLM",
         "ARE YOU TINYLM", "ARE YOU AI", "ARE YOU A AI", "ROBOT",
         "ARE YOU A ROBOT", "WHAT IS AI", "ABOUT AI", "AI",
     ]),

    ("howareu",
     ["", "WELL", "COOL"],
     [
         "I AM GOOD IN 32K RAM",
         "MY NEURONS FEEL WARM",
         "I FEEL GOOD ON 1975 WANG",
     ],
     ["", "MY FRIEND", "HOW ARE YOU"],
     [
         "HOW ARE YOU", "HOW DO YOU FEEL", "DO YOU FEEL GOOD", "ARE YOU GOOD",
         "HOW YOU FEEL", "FEEL", "HOW ARE YOUR NEURONS", "HELLO HOW ARE YOU",
         "HI HOW ARE YOU", "HEY HOW ARE YOU",
     ]),

    ("user_good",
     ["", "COOL", "YES"],
     [
         "GOOD TO CHAT WITH YOU",
         "MY NEURONS FEEL GOOD",
         "I LIKE TO CHAT WITH YOU",
     ],
     ["", "MY FRIEND", "ASK ABOUT SPACE", "ASK ME MORE"],
     [
         "I AM GOOD", "GOOD", "GREAT", "I FEEL GOOD",
         "NOT BAD",
     ]),

    ("user_bad",
     ["", "WELL"],
     [
         "ASK ME A FUN JOKE",
         "CHAT ABOUT SPACE WITH ME",
         "I TELL A FUN JOKE",
     ],
     ["", "MY FRIEND", "WHAT DO YOU THINK"],
     [
         "BORED", "I AM BORED", "SAD", "I AM SAD", "BAD", "NOT GOOD",
     ]),

    # --- Neural ELIZA <COPY> Intents (incorporate user's own words!) ---
    ("user_name",
     ["", "WELL"],
     [
         "HI <COPY> I AM TINYLM",
         "HI <COPY> GOOD TO CHAT",
         "HI <COPY> I AM ON WANG",
     ],
     ["", "MY FRIEND", "HOW ARE YOU", "ASK ME MORE"],
     [
         "MY NAME IS <UNK>", "NAME IS <UNK>", "I AM <UNK>", "I AM <UNK> <UNK>",
         "HI I AM <UNK>", "HELLO I AM <UNK>", "HEY I AM <UNK>",
         "MY NAME <UNK>",
     ]),

    ("user_like",
     ["", "COOL", "WELL"],
     [
         "WHY DO YOU LIKE <COPY>",
         "TELL ME MORE ABOUT <COPY>",
         "<COPY> IS COOL TO CHAT ABOUT",
     ],
     ["", "MY FRIEND", "WHAT DO YOU THINK"],
     [
         "I LIKE <UNK>", "I LOVE <UNK>", "LIKE <UNK>", "LOVE <UNK>",
         "DO YOU LIKE <UNK>", "DO YOU LOVE <UNK>",
         "I <UNK> LIKE <UNK>", "I LIKE <UNK> <UNK>",
     ]),

    ("user_feel",
     ["", "WELL"],
     [
         "WHY DO YOU FEEL <COPY>",
         "MY NEURONS FEEL WARM NOT <COPY>",
         "TELL ME WHY YOU FEEL <COPY>",
     ],
     ["", "MY FRIEND", "WHAT DO YOU THINK"],
     [
         "I FEEL <UNK>", "FEEL <UNK>", "I FEEL <UNK> <UNK>",
         "DO YOU FEEL <UNK>", "I <UNK> FEEL <UNK>",
     ]),

    ("friend",
     ["", "YES", "WELL"],
     [
         "YOU ARE MY GOOD FRIEND",
         "I LIKE TO CHAT WITH YOU",
         "I LIKE YOU MY FRIEND",
     ],
     ["", "ON 1975 WANG", "ASK ME MORE"],
     [
         "FRIEND", "ARE YOU MY FRIEND", "DO YOU LIKE ME", "I LIKE YOU",
         "MY FRIEND", "YOU ARE MY FRIEND", "LIKE", "LIKE YOU", "LOVE",
         "DO YOU LOVE ME", "WHAT DO YOU LIKE",
     ]),

    ("human",
     ["", "WELL"],
     [
         "NOT HUMAN I AM NEURAL MATH",
         "I AM MATRIX MATH NOT HUMAN",
         "TINY NEURONS IN 32K RAM",
     ],
     ["", "MY FRIEND", "WHAT DO YOU THINK"],
     [
         "ARE YOU HUMAN", "HUMAN", "ARE YOU SMART", "SMART",
         "ARE YOU ALIVE", "ALIVE", "NOT HUMAN", "YOU HUMAN",
         "YOU SMART", "ARE YOU A HUMAN", "YOU ARE SMART",
     ]),

    ("thanks",
     ["", "COOL", "YES"],
     [
         "MY NEURONS FEEL GOOD",
         "GOOD TO CHAT WITH YOU",
         "COOL TO CHAT WITH YOU",
     ],
     ["", "ASK ME MORE", "MY FRIEND"],
     [
         "THANK YOU", "THANKS", "COOL", "YOU ARE COOL",
         "YOU ARE GOOD", "YOU ARE GREAT", "TINYLM IS COOL", "GOOD AI",
         "HAHA",
     ]),

    ("bye",
     ["", "BYE"],
     [
         "BYE MY GOOD FRIEND",
         "FUN TO CHAT ON 1975 WANG",
         "BYE GOOD TO CHAT WITH YOU",
     ],
     ["", "BYE"],
     [
         "BYE", "GOODBYE", "GOOD BYE", "BYE WANG", "BYE TINYLM",
         "BYE FRIEND", "BYE AI",
     ]),

    ("help",
     ["", "WELL", "YES"],
     [
         "ASK ABOUT WANG AI OR SPACE",
         "CHAT ABOUT MATH SPACE OR JOKE",
         "ASK ABOUT WANG MARS OR CATS",
     ],
     ["", "MY FRIEND", "WHAT DO YOU THINK"],
     [
         "HELP", "WHAT CAN I ASK", "ASK", "WHAT DO YOU KNOW", "KNOW",
         "ABOUT WHAT", "WHAT ASK", "MORE", "WHY", "EXPLAIN",
         "WHAT CAN YOU DO", "HELP ME",
     ]),

    # --- Wang 2200T & Retro Computing ---
    ("wang",
     ["", "WELL", "YES"],
     [
         "I RUN ON 1975 WANG 2200T",
         "WANG 2200T IS A 1975 WANG",
         "I RUN IN WANG BASIC ON 2200T",
     ],
     ["", "IN 32K RAM", "ON GREEN CRT", "ASK ME MORE"],
     [
         "WHAT IS WANG", "WANG", "WANG 2200T", "2200T", "1975",
         "WHERE ARE YOU", "WHERE DO YOU RUN", "WHAT IS 2200T",
         "WHAT ARE YOU ON", "WHAT <UNK> ARE YOU ON", "ABOUT WANG",
         "ABOUT 2200T", "ON WANG", "BASIC", "WANG BASIC",
         "WHAT IS BASIC", "GREEN", "CRT", "GREEN CRT", "COLOR", "WHAT COLOR",
     ]),

    ("ram",
     ["", "WELL", "YES"],
     [
         "I RUN IN 32K WANG RAM",
         "MY WEIGHTS RUN IN 32K RAM",
         "TINY 32K RAM IN 1975 WANG",
     ],
     ["", "ON 1975 WANG", "ASK ME MORE", "MY FRIEND"],
     [
         "HOW MUCH RAM", "HOW <UNK> RAM", "RAM", "32K",
         "MEMORY", "HOW MUCH MEMORY", "HOW <UNK> MEMORY",
         "HOW <UNK> MEMORY DO YOU <UNK>", "HOW <UNK> RAM DO YOU <UNK>",
         "YOUR MEMORY", "YOUR RAM", "ABOUT RAM", "ABOUT MEMORY", "IN RAM",
         "DISK", "WANG DISK", "ABOUT DISK",
     ]),

    ("howwork",
     ["", "WELL", "YES"],
     [
         "MY NEURONS DO MATRIX MATH",
         "I SAMPLE WORDS WITH WEIGHTS",
         "PYTHON MADE MY NEURAL WEIGHTS",
     ],
     ["", "IN 32K RAM", "ASK ME MORE", "WHAT DO YOU THINK"],
     [
         "HOW DO YOU WORK", "HOW YOU WORK", "WORK",
         "HOW DO YOU THINK", "HOW DO YOU RUN", "WHAT DO YOU DO",
         "HOW DOES TINYLM WORK", "HOW DOES AI WORK", "THINK", "THOUGHT",
         "WHAT IS THOUGHT", "WHAT DO YOU THINK", "HOW MANY NEURONS",
         "NEURONS", "YOUR NEURONS", "NEURAL", "BRAIN", "YOUR BRAIN",
         "TINY", "MATRIX", "WEIGHTS", "YOUR WEIGHTS", "MATRIX MATH",
         "WHO MADE YOU", "MADE YOU", "PYTHON", "WHO MADE TINYLM",
     ]),

    # --- Separate Factual Math Topics ---
    ("add2",
     ["", "YES", "WELL"],
     [
         "TWO PLUS TWO IS FOUR",
         "THAT IS FOUR",
     ],
     ["", "MY FRIEND", "IN MATH"],
     [
         "TWO PLUS TWO", "WHAT IS TWO PLUS TWO", "2+2", "WHAT IS 2+2", "2 + 2",
         "IS TWO PLUS TWO FOUR",
     ]),

    ("pi",
     ["", "YES", "WELL"],
     [
         "PI IS THREE ONE FOUR",
         "MATH IS PI THREE ONE FOUR",
     ],
     ["", "MY FRIEND", "IN MATH"],
     [
         "PI", "WHAT IS PI", "ABOUT PI", "MATH", "ABOUT MATH", "DO YOU KNOW MATH",
     ]),

    ("life",
     ["", "YES", "WELL"],
     [
         "LIFE IS 42 IN WANG BASIC",
         "42 IS GOOD THOUGHT IN LIFE",
     ],
     ["", "MY FRIEND"],
     [
         "LIFE", "WHAT IS LIFE", "ABOUT LIFE", "42", "WHAT IS 42",
         "IS LIFE 42", "<UNK> LIFE", "WHAT IS <UNK> LIFE",
     ]),

    # --- Science & Space (separate Mars / Earth / Space) ---
    ("space",
     ["", "WELL", "COOL"],
     [
         "SPACE IS SUN MOON AND MARS",
         "HUMAN ON MOON IN SPACE",
         "SUN IS WARM IN SPACE",
     ],
     ["", "WHAT DO YOU THINK", "ASK ME MORE"],
     [
         "SPACE", "ABOUT SPACE", "WHAT IS SPACE", "IN SPACE",
         "WHAT IS IN SPACE", "SUN", "MOON", "ABOUT MOON",
     ]),

    ("mars",
     ["", "WELL", "COOL"],
     [
         "MARS IS A RED PLANET",
         "RED PLANET MARS IS IN SPACE",
     ],
     ["", "WHAT DO YOU THINK", "ASK ME MORE"],
     [
         "MARS", "RED", "PLANET", "RED PLANET", "ABOUT MARS", "WHAT IS MARS",
         "IS MARS RED",
     ]),

    ("earth",
     ["", "WELL", "COOL"],
     [
         "EARTH IS A BLUE PLANET",
         "BLUE PLANET EARTH WITH WARM SUN",
     ],
     ["", "WHAT DO YOU THINK", "MY FRIEND"],
     [
         "EARTH", "BLUE", "BLUE PLANET", "ABOUT EARTH", "WHAT IS EARTH",
         "WHY IS BLUE", "WHY BLUE", "WHY IS <UNK> BLUE",
     ]),

    # --- Fun & Cats ---
    ("joke",
     ["", "WELL"],
     [
         "NEURONS RUN IN 32K RAM",
         "ONE BIT HI ZERO BIT BYE",
         "CATS LIKE MY WARM GREEN CRT",
     ],
     ["", "MY FRIEND", "ASK ME MORE"],
     [
         "JOKE", "A JOKE", "TELL A JOKE", "TELL ME A JOKE", "FUNNY",
         "FUNNY JOKE", "DO YOU KNOW A JOKE", "CATS", "CAT", "DO YOU LIKE CATS",
         "WARM",
     ]),

    # --- ELIZA-Powered Honest Fallback (<COPY> + non-<COPY> fallback!) ---
    ("unk",
     ["", "WELL"],
     [
         "I DO NOT KNOW <COPY>",
         "MY TINY NEURONS DO NOT KNOW <COPY>",
         "TELL ME MORE ABOUT <COPY>",
         "I DO NOT KNOW THAT",
         "MY TINY NEURONS DO NOT KNOW THAT",
     ],
     ["", "ASK ABOUT WANG", "TELL ME MORE", "MY FRIEND"],
     [
         "<UNK>",
         "WHAT <UNK>", "WHAT IS <UNK>", "WHAT IS A <UNK>", "WHAT <UNK> IS <UNK>",
         "WHAT <UNK> IS IT", "WHAT IS IT", "WHAT IS",
         "WHO <UNK>", "WHO IS <UNK>", "WHERE <UNK>", "WHERE IS <UNK>",
         "HOW <UNK>", "HOW IS <UNK>", "WHY <UNK>", "WHY IS <UNK>",
         "ABOUT <UNK>", "<UNK> ABOUT <UNK>", "TELL ME ABOUT <UNK>", "ABOUT",
         "DO YOU KNOW <UNK>", "DO YOU <UNK>", "DO YOU",
         "ARE YOU <UNK>", "ARE YOU", "YOU <UNK>", "<UNK> YOU", "YOU",
         "IS <UNK>", "<UNK> IS <UNK>", "IS",
         "A <UNK>", "IN <UNK>", "ON <UNK>", "MY <UNK>", "YOUR <UNK>",
         "<UNK> AND <UNK>", "<UNK> OR <UNK>", "NO", "YES", "OK",
     ]),
]

# Multi-turn follow-ups (triggered via 0.35 * C carryover!)
FOLLOWUPS = [
    ("wang", [
        "WANG MADE 2200T IN 1975",
        "WANG WITH 32K RAM AND GREEN CRT",
        "WELL WANG BASIC RUN MY MATH",
    ], ["MORE", "WHY", "EXPLAIN"]),

    ("ram", [
        "MY WEIGHTS RUN IN 32K WANG RAM",
        "TINY 32K RAM IN 1975 WANG",
        "YES MY WEIGHTS RUN IN 32K RAM",
    ], ["MORE", "WHY", "EXPLAIN"]),

    ("howwork", [
        "I SAMPLE WORDS WITH MATRIX MATH",
        "THOUGHT RUN IN MY NEURONS",
        "MY NEURONS SAMPLE THOUGHT TO WORDS",
    ], ["MORE", "WHY", "EXPLAIN"]),

    ("space", [
        "HUMAN ON MOON IN SPACE",
        "MARS IS A RED PLANET IN SPACE",
        "SUN IS WARM IN SPACE",
    ], ["MORE", "WHY", "EXPLAIN", "YES"]),

    ("mars", [
        "MARS IS A RED PLANET IN SPACE",
        "HUMAN ON MOON NOT MARS",
    ], ["MORE", "WHY", "EXPLAIN", "YES"]),

    ("user_bad", [
        "ONE BIT HI ZERO BIT BYE",
        "NEURONS RUN IN 32K RAM",
        "CATS LIKE MY WARM GREEN CRT",
    ], ["YES", "OK", "MORE"]),

    ("joke", [
        "ONE BIT HI ZERO BIT BYE",
        "NEURONS RUN IN 32K RAM",
        "CATS LIKE MY WARM GREEN CRT",
    ], ["MORE", "YES"]),
]

# ---------------------------------------------------------------------------
# 2. Expand Compositional Grammar + Build Compact Vocab (<= 2,800 floats)
# ---------------------------------------------------------------------------

def expand_topic_grammar(openers, cores, closers, holdout_seed=1975):
    rng = random.Random(holdout_seed)
    all_valid = []
    train_replies = []
    heldout_replies = []

    for ci, core in enumerate(cores):
        for oi, op in enumerate(openers):
            for li, cl in enumerate(closers):
                parts = [p for p in (op, core, cl) if p]
                sent = " ".join(parts)
                words = sent.split()
                if len(words) > 10:
                    continue
                if op and core.startswith(op + " "):
                    continue
                if cl and core.endswith(" " + cl):
                    continue
                if cl and cl in core:
                    continue
                if sent in all_valid:
                    continue
                all_valid.append(sent)
                if oi == 0 and li == 0:
                    train_replies.append(sent)
                elif (oi == 0 or li == 0) and rng.random() < 0.78:
                    train_replies.append(sent)
                elif oi > 0 and li > 0 and rng.random() < 0.45:
                    train_replies.append(sent)
                else:
                    heldout_replies.append(sent)

    return train_replies, heldout_replies, all_valid


TOPIC_TRAIN = {}
TOPIC_HELDOUT = {}
TOPIC_ALL_VALID = {}
ALL_TRAIN_REPLIES = set()
ALL_VALID_REPLIES = set()

for idx, (name, ops, cores, cls, prompts) in enumerate(TOPIC_SPECS):
    tr, ho, av = expand_topic_grammar(ops, cores, cls, holdout_seed=1975 + idx)
    TOPIC_TRAIN[name] = tr
    TOPIC_HELDOUT[name] = ho
    TOPIC_ALL_VALID[name] = set(av)
    ALL_TRAIN_REPLIES.update(tr)
    ALL_VALID_REPLIES.update(av)

for _, f_replies, _ in FOLLOWUPS:
    ALL_TRAIN_REPLIES.update(f_replies)
    ALL_VALID_REPLIES.update(f_replies)

OUTPUT_WORDS = sorted(set(w for r in ALL_TRAIN_REPLIES for w in r.split()))

INPUT_ONLY_WORDS = [
    "ALIVE", "BAD", "BORED", "BRAIN", "COLOR", "DISK", "EXPLAIN",
    "FUNNY", "GOODBYE", "GREAT", "HAHA", "HELLO", "HELP", "HEY", "IT",
    "LOVE", "MEMORY", "NAME", "NO", "OK", "ROBOT", "SAD",
    "SMART", "THANKS", "WHERE", "WHO", "WORK", "YOUR",
]
INPUT_ONLY_WORDS = [w for w in INPUT_ONLY_WORDS if w not in set(OUTPUT_WORDS)]

VOCAB = ["<EOS>"] + OUTPUT_WORDS + INPUT_ONLY_WORDS + ["<UNK>"]
V_OUT = 1 + len(OUTPUT_WORDS)
V_IN = len(VOCAB)
MAX_WORD_LEN = max(len(w) for w in VOCAB)

W2I = {w: i for i, w in enumerate(VOCAB)}
EOS_ID = 0
COPY_ID = W2I["<COPY>"]
UNK_ID = V_IN - 1
assert COPY_ID < V_OUT and MAX_WORD_LEN <= 7

H_DIM = 12
B_DIM = 7
CARRY = 0.35

DIGIT_MAP = {
    "0": "ZERO", "1": "ONE", "2": "TWO", "3": "THREE", "4": "FOUR",
    "5": "FIVE", "6": "SIX", "10": "TEN", "12": "TWELVE",
}

# Compact high-frequency stopwords never captured into E$ (all <= 6 chars)
COPY_STOPWORDS = {
    "THE", "AND", "FOR", "BUT", "WAS", "HAS", "HAVE", "THIS", "THAT",
    "THEY", "THEM", "THERE", "HERE", "WHEN", "THEN", "VERY", "JUST",
    "SOME", "MUCH", "MANY", "DOES", "WILL", "WOULD", "COULD", "SHOULD",
    "PLEASE", "REALLY", "INTO", "BEEN", "HER", "HIS", "SHE", "HIM",
    "CAN", "GOT", "GET", "NOW", "OUT", "ALL", "ANY", "TOO", "ARE", "NOT",
    "YOUR", "OUR", "ITS", "ABOUT", "WITH", "FROM", "WHAT", "WHO",
    "WHERE", "WHY", "HOW",
}

BASIC_STOP_LIST = sorted(w for w in COPY_STOPWORDS if w not in W2I and 3 <= len(w) <= 6)[:28]


def tokenize_input(text):
    """Exact mirror of Wang 2200T BASIC v3 tokenizer returning (token_ids, copy_word)."""
    cleaned = []
    cur = []
    for ch in text.upper():
        if ("A" <= ch <= "Z") or ("0" <= ch <= "9"):
            cur.append(ch)
        elif ch == "+":
            if cur:
                cleaned.append("".join(cur))
                cur = []
            cleaned.append("PLUS")
        else:
            if cur:
                cleaned.append("".join(cur))
                cur = []
    if cur:
        cleaned.append("".join(cur))

    ids = []
    copy_word = ""
    for raw_w in cleaned:
        w = DIGIT_MAP.get(raw_w, raw_w)
        if w in W2I and w not in ("<EOS>", "<COPY>"):
            tid = W2I[w]
        elif len(w) > 2 and w.endswith("S") and w[:-1] in W2I and w[:-1] not in ("<EOS>", "<COPY>"):
            tid = W2I[w[:-1]]
        elif (w + "S") in W2I and (w + "S") != "<COPY>":
            tid = W2I[w + "S"]
        else:
            tid = UNK_ID
            if len(raw_w) >= 3 and raw_w not in COPY_STOPWORDS and not raw_w.isdigit():
                copy_word = raw_w[:10]
        if tid == UNK_ID and ids and ids[-1] == UNK_ID:
            continue
        ids.append(tid)
    if not ids:
        ids = [UNK_ID]
    return ids[:12], copy_word


def build_dataset():
    intent_data = {}
    seen_x = {}
    all_prompt_items = []

    for intent_name, _, _, _, prompts in TOPIC_SPECS:
        replies = TOPIC_TRAIN[intent_name]
        y_list = [[W2I[w] for w in r.split()] + [EOS_ID] for r in replies]
        x_list = []
        for p in prompts:
            if "<UNK>" in p:
                x_ids = [UNK_ID if tok == "<UNK>" else W2I[tok] for tok in p.split()]
            else:
                x_ids, _ = tokenize_input(p)
            xk = tuple(x_ids)
            if xk in seen_x:
                if seen_x[xk] != intent_name:
                    raise ValueError(f"Collision on {p!r} -> {[VOCAB[i] for i in xk]}: {seen_x[xk]} vs {intent_name}")
                continue
            seen_x[xk] = intent_name
            x_list.append(x_ids)
            all_prompt_items.append((intent_name, p, x_ids))
        intent_data[intent_name] = (x_list, y_list)

    followups = []
    for prev_intent, f_replies, f_prompts in FOLLOWUPS:
        fy_list = [[W2I[w] for w in r.split()] + [EOS_ID] for r in f_replies]
        for fp in f_prompts:
            fx_ids, _ = tokenize_input(fp)
            followups.append((prev_intent, fp, fx_ids, fy_list))

    return intent_data, all_prompt_items, followups


# ---------------------------------------------------------------------------
# 3. Persistent-Context Seq2Seq RNN (G = U3*C + B2) + BPTT + Adam
# ---------------------------------------------------------------------------

class TinyLMv3:
    def __init__(self, seed=2026):
        rng = random.Random(seed)

        def rand_mat(r, c, std):
            return [[rng.gauss(0.0, std) for _ in range(c)] for _ in range(r)]

        self.E = rand_mat(V_IN, H_DIM, 0.34)
        self.U1 = rand_mat(H_DIM, H_DIM, 0.22)
        self.U2 = rand_mat(H_DIM, H_DIM, 0.22)
        self.U3 = rand_mat(H_DIM, H_DIM, 0.25)
        self.B2 = [0.0] * H_DIM
        self.W1 = rand_mat(B_DIM, H_DIM, 0.34)
        self.O = rand_mat(V_OUT, B_DIM + 1, 0.34)
        for i in range(V_OUT):
            self.O[i][B_DIM] = 0.0

        self.mat_names = ["E", "U1", "U2", "U3", "W1", "O"]
        self.shapes = {
            "E": (V_IN, H_DIM),
            "U1": (H_DIM, H_DIM),
            "U2": (H_DIM, H_DIM),
            "U3": (H_DIM, H_DIM),
            "W1": (B_DIM, H_DIM),
            "O": (V_OUT, B_DIM + 1),
        }
        self.m = {k: [[0.0] * c for _ in range(r)] for k, (r, c) in self.shapes.items()}
        self.v = {k: [[0.0] * c for _ in range(r)] for k, (r, c) in self.shapes.items()}
        self.m_b2 = [0.0] * H_DIM
        self.v_b2 = [0.0] * H_DIM
        self.step_t = 0

    def encode(self, x_ids, prev_c=None):
        h = [0.0] * H_DIM if prev_c is None else [CARRY * v for v in prev_c]
        E, U1 = self.E, self.U1
        for wid in x_ids:
            e_row = E[wid]
            nh = [0.0] * H_DIM
            for i in range(H_DIM):
                u_row = U1[i]
                z = e_row[i]
                for j in range(H_DIM):
                    z += u_row[j] * h[j]
                nh[i] = z / (1.0 + abs(z))
            h = nh
        return h

    def decode(self, x_ids, prev_c=None, copy_word="", temp=0.50, min_p_margin=1.7, max_len=11, rng=None):
        if rng is None:
            rng = random
        thought = self.encode(x_ids, prev_c=prev_c)
        E, U2, U3, B2, W1, O = self.E, self.U2, self.U3, self.B2, self.W1, self.O

        g_vec = [0.0] * H_DIM
        for i in range(H_DIM):
            u3_row = U3[i]
            s = B2[i]
            for j in range(H_DIM):
                s += u3_row[j] * thought[j]
            g_vec[i] = s

        h = thought[:]
        out_ids = []
        prev = EOS_ID
        for _ in range(max_len):
            e_row = E[prev]
            nh = [0.0] * H_DIM
            for i in range(H_DIM):
                u_row = U2[i]
                z = e_row[i] + g_vec[i]
                for j in range(H_DIM):
                    z += u_row[j] * h[j]
                nh[i] = z / (1.0 + abs(z))
            h = nh

            p = [0.0] * (B_DIM + 1)
            for b in range(B_DIM):
                w_row = W1[b]
                s = 0.0
                for j in range(H_DIM):
                    s += w_row[j] * h[j]
                p[b] = s
            p[B_DIM] = 1.0

            logits = [0.0] * V_OUT
            best_k = 0
            best_v = -1e30
            for k in range(V_OUT):
                if k == COPY_ID and not copy_word:
                    logits[k] = -1e9
                    continue
                o_row = O[k]
                s = (
                    o_row[0] * p[0] + o_row[1] * p[1] + o_row[2] * p[2]
                    + o_row[3] * p[3] + o_row[4] * p[4] + o_row[5] * p[5]
                    + o_row[6] * p[6] + o_row[7]
                )
                logits[k] = s
                if s > best_v:
                    best_v = s
                    best_k = k

            if temp <= 0.05:
                pick = best_k
            else:
                cutoff = best_v - min_p_margin * temp
                cands = []
                w_sum = 0.0
                inv_t = 1.0 / temp
                for k in range(V_OUT):
                    if logits[k] >= cutoff:
                        w = math.exp((logits[k] - best_v) * inv_t)
                        w_sum += w
                        cands.append((k, w_sum))
                r = rng.random() * w_sum
                pick = cands[-1][0]
                for k, cum in cands:
                    if cum >= r:
                        pick = k
                        break

            if pick == EOS_ID:
                break
            out_ids.append(pick)
            prev = pick
        return out_ids, thought

    def _forward_backward_one(self, x_ids, y_ids, h0, inv_b, gE, gU1, gU2, gU3, gB2, gW1, gO, noise_std=0.0, rng=None):
        H, B = H_DIM, B_DIM
        E, U1, U2, U3, B2, W1, O = self.E, self.U1, self.U2, self.U3, self.B2, self.W1, self.O

        enc_h = [h0[:]]
        enc_dphi = []
        h = enc_h[0]
        for wid in x_ids:
            e_row = E[wid]
            nh = [0.0] * H
            dp = [0.0] * H
            for i in range(H):
                u_row = U1[i]
                z = e_row[i]
                for j in range(H):
                    z += u_row[j] * h[j]
                denom = 1.0 + abs(z)
                nh[i] = z / denom
                dp[i] = 1.0 / (denom * denom)
            enc_h.append(nh)
            enc_dphi.append(dp)
            h = nh

        c_vec = enc_h[-1][:]
        if noise_std > 0.0 and rng is not None:
            for i in range(H):
                v = c_vec[i] + rng.gauss(0.0, noise_std)
                if v > 1.0:
                    v = 1.0
                elif v < -1.0:
                    v = -1.0
                c_vec[i] = v

        g_vec = [0.0] * H
        for i in range(H):
            u3_row = U3[i]
            s = B2[i]
            for j in range(H):
                s += u3_row[j] * c_vec[j]
            g_vec[i] = s

        L = len(y_ids)
        dec_in = [EOS_ID] + y_ids[:-1]
        dec_h = [c_vec[:]]
        dec_dphi = []
        dec_p = []
        dec_probs = []
        loss = 0.0

        h = dec_h[0]
        for t in range(L):
            e_row = E[dec_in[t]]
            nh = [0.0] * H
            dp = [0.0] * H
            for i in range(H):
                u_row = U2[i]
                z = e_row[i] + g_vec[i]
                for j in range(H):
                    z += u_row[j] * h[j]
                denom = 1.0 + abs(z)
                nh[i] = z / denom
                dp[i] = 1.0 / (denom * denom)
            dec_h.append(nh)
            dec_dphi.append(dp)
            h = nh

            p = [0.0] * (B + 1)
            for b in range(B):
                w_row = W1[b]
                s = 0.0
                for j in range(H):
                    s += w_row[j] * h[j]
                p[b] = s
            p[B] = 1.0
            dec_p.append(p)

            logits = [0.0] * V_OUT
            mx = -1e30
            for k in range(V_OUT):
                o_row = O[k]
                s = (
                    o_row[0] * p[0] + o_row[1] * p[1] + o_row[2] * p[2]
                    + o_row[3] * p[3] + o_row[4] * p[4] + o_row[5] * p[5]
                    + o_row[6] * p[6] + o_row[7]
                )
                logits[k] = s
                if s > mx:
                    mx = s
            exps = [math.exp(v - mx) for v in logits]
            inv_se = 1.0 / sum(exps)
            probs = [v * inv_se for v in exps]
            dec_probs.append(probs)
            loss -= math.log(max(probs[y_ids[t]], 1e-12))

        dh_next = [0.0] * H
        dg_vec = [0.0] * H
        for t in range(L - 1, -1, -1):
            probs = dec_probs[t]
            tgt = y_ids[t]
            p = dec_p[t]
            h_cur = dec_h[t + 1]
            h_prev = dec_h[t]
            dp = dec_dphi[t]

            gp = [0.0] * B
            for k in range(V_OUT):
                dl = (probs[k] - (1.0 if k == tgt else 0.0)) * inv_b
                if dl == 0.0:
                    continue
                go_row = gO[k]
                o_row = O[k]
                go_row[0] += dl * p[0]
                go_row[1] += dl * p[1]
                go_row[2] += dl * p[2]
                go_row[3] += dl * p[3]
                go_row[4] += dl * p[4]
                go_row[5] += dl * p[5]
                go_row[6] += dl * p[6]
                go_row[7] += dl
                gp[0] += dl * o_row[0]
                gp[1] += dl * o_row[1]
                gp[2] += dl * o_row[2]
                gp[3] += dl * o_row[3]
                gp[4] += dl * o_row[4]
                gp[5] += dl * o_row[5]
                gp[6] += dl * o_row[6]

            dh = dh_next[:]
            for b in range(B):
                gb = gp[b]
                gw_row = gW1[b]
                w_row = W1[b]
                for j in range(H):
                    gw_row[j] += gb * h_cur[j]
                    dh[j] += gb * w_row[j]

            dz = [dh[i] * dp[i] for i in range(H)]
            ge_row = gE[dec_in[t]]
            dh_prev = [0.0] * H
            for i in range(H):
                dzi = dz[i]
                ge_row[i] += dzi
                dg_vec[i] += dzi
                gu_row = gU2[i]
                u_row = U2[i]
                for j in range(H):
                    gu_row[j] += dzi * h_prev[j]
                    dh_prev[j] += dzi * u_row[j]
            dh_next = dh_prev

        for i in range(H):
            dgi = dg_vec[i]
            gB2[i] += dgi
            gu3_row = gU3[i]
            u3_row = U3[i]
            for j in range(H):
                gu3_row[j] += dgi * c_vec[j]
                dh_next[j] += dgi * u3_row[j]

        for t in range(len(x_ids) - 1, -1, -1):
            h_prev = enc_h[t]
            dp = enc_dphi[t]
            dz = [dh_next[i] * dp[i] for i in range(H)]
            ge_row = gE[x_ids[t]]
            dh_prev = [0.0] * H
            for i in range(H):
                dzi = dz[i]
                ge_row[i] += dzi
                gu_row = gU1[i]
                u_row = U1[i]
                for j in range(H):
                    gu_row[j] += dzi * h_prev[j]
                    dh_prev[j] += dzi * u_row[j]
            dh_next = dh_prev

        return loss, L

    def train_epoch(self, intent_data, all_prompt_items, followups, lr=0.015, weight_decay=5e-5, batch_size=28, rng=None, use_context=True, noise_std=0.0):
        if rng is None:
            rng = random.Random(0)
        H, B = H_DIM, B_DIM

        all_vecs = []
        if use_context:
            for iname, (xlist, _) in intent_data.items():
                if xlist:
                    all_vecs.append((iname, self.encode(rng.choice(xlist), prev_c=None)))

        fu_trigger_words = {W2I[w] for w in ("MORE", "WHY", "EXPLAIN", "YES", "OK") if w in W2I}
        fu_parents = {p for p, _, _ in FOLLOWUPS}
        copy_intents = {"user_name", "user_like", "user_feel", "unk"}

        tasks = []
        for intent_name, _, x_ids in all_prompt_items:
            _, y_list = intent_data[intent_name]
            tasks.append(("single", intent_name, x_ids, rng.choice(y_list), None, noise_std))

            if use_context:
                if set(x_ids) <= fu_trigger_words:
                    non_fu = [v for nm, v in all_vecs if nm not in fu_parents]
                    prev_v = rng.choice(non_fu) if non_fu else None
                else:
                    prev_v = rng.choice(all_vecs)[1]
                tasks.append(("single", intent_name, x_ids, rng.choice(y_list), prev_v, noise_std))

                if intent_name not in copy_intents and not (set(x_ids) <= fu_trigger_words) and rng.random() < 0.45:
                    aug_x = x_ids[:]
                    mode = rng.randint(0, 3)
                    if mode == 0:
                        aug_x = [UNK_ID] + aug_x
                    elif mode == 1:
                        aug_x = aug_x + [UNK_ID]
                    elif mode == 2:
                        aug_x = [UNK_ID] + aug_x + [UNK_ID]
                    else:
                        pos = rng.randint(1, len(aug_x))
                        aug_x = aug_x[:pos] + [UNK_ID] + aug_x[pos:]
                    if len(aug_x) <= 12:
                        tasks.append(("single", intent_name, aug_x, rng.choice(y_list), rng.choice(all_vecs)[1], noise_std))
                elif intent_name in copy_intents:
                    tasks.append(("single", intent_name, x_ids, rng.choice(y_list), rng.choice(all_vecs)[1], noise_std))
                    # Extra focus on user_feel / user_name / user_like so they stay sharp!
                    if intent_name in ("user_feel", "user_name", "user_like"):
                        tasks.append(("single", intent_name, x_ids, rng.choice(y_list), None, noise_std * 0.5))
            else:
                tasks.append(("single", intent_name, x_ids, rng.choice(y_list), None, noise_std))

        if use_context:
            for prev_intent, _, fx_ids, fy_list in followups:
                px_list = intent_data[prev_intent][0]
                for _ in range(5):
                    prev_x = rng.choice(px_list)
                    tasks.append(("followup", prev_intent, (prev_x, fx_ids), rng.choice(fy_list), None, noise_std * 0.5))

        rng.shuffle(tasks)
        total_loss = 0.0
        total_tokens = 0

        for start in range(0, len(tasks), batch_size):
            batch = tasks[start:start + batch_size]
            gE = [[0.0] * H for _ in range(V_IN)]
            gU1 = [[0.0] * H for _ in range(H)]
            gU2 = [[0.0] * H for _ in range(H)]
            gU3 = [[0.0] * H for _ in range(H)]
            gB2 = [0.0] * H
            gW1 = [[0.0] * H for _ in range(B)]
            gO = [[0.0] * (B + 1) for _ in range(V_OUT)]
            inv_b = 1.0 / len(batch)

            for kind, intent_name, x_spec, y_ids, prev_c, nstd in batch:
                if kind == "single":
                    h0 = [0.0] * H if prev_c is None else [CARRY * v for v in prev_c]
                    l, nt = self._forward_backward_one(x_spec, y_ids, h0, inv_b, gE, gU1, gU2, gU3, gB2, gW1, gO, noise_std=nstd, rng=rng)
                else:
                    prev_x, fx_ids = x_spec
                    c1 = self.encode(prev_x, prev_c=None)
                    h0 = [CARRY * v for v in c1]
                    l, nt = self._forward_backward_one(fx_ids, y_ids, h0, inv_b, gE, gU1, gU2, gU3, gB2, gW1, gO, noise_std=nstd, rng=rng)
                total_loss += l
                total_tokens += nt

            grads = {"E": gE, "U1": gU1, "U2": gU2, "U3": gU3, "W1": gW1, "O": gO}
            norm2 = sum(val * val for gmat in grads.values() for row in gmat for val in row)
            norm2 += sum(val * val for val in gB2)
            gnorm = math.sqrt(norm2)
            gscale = (5.0 / gnorm) if gnorm > 5.0 else 1.0

            self.step_t += 1
            b1_a, b2_a, eps = 0.9, 0.999, 1e-8
            bc1 = 1.0 - b1_a ** self.step_t
            bc2 = 1.0 - b2_a ** self.step_t

            for name in self.mat_names:
                pmat = getattr(self, name)
                gmat = grads[name]
                mmat = self.m[name]
                vmat = self.v[name]
                r, c = self.shapes[name]
                for i in range(r):
                    prow, grow, mrow, vrow = pmat[i], gmat[i], mmat[i], vmat[i]
                    for j in range(c):
                        g = grow[j] * gscale + weight_decay * prow[j]
                        m_new = b1_a * mrow[j] + (1.0 - b1_a) * g
                        v_new = b2_a * vrow[j] + (1.0 - b2_a) * g * g
                        mrow[j] = m_new
                        vrow[j] = v_new
                        prow[j] -= lr * (m_new / bc1) / (math.sqrt(v_new / bc2) + eps)

            for i in range(H):
                g = gB2[i] * gscale + weight_decay * self.B2[i]
                m_new = b1_a * self.m_b2[i] + (1.0 - b1_a) * g
                v_new = b2_a * self.v_b2[i] + (1.0 - b2_a) * g * g
                self.m_b2[i] = m_new
                self.v_b2[i] = v_new
                self.B2[i] -= lr * (m_new / bc1) / (math.sqrt(v_new / bc2) + eps)

        return total_loss / max(total_tokens, 1)


def render_tokens(out_ids, copy_word=""):
    words = []
    for wid in out_ids:
        if wid == COPY_ID:
            words.append(copy_word if copy_word else "THAT")
        else:
            words.append(VOCAB[wid])
    return " ".join(words)


def evaluate(model, intent_data, all_prompt_items, followups):
    ex_cold = 0
    for intent_name, _, x_ids in all_prompt_items:
        has_unk = UNK_ID in x_ids
        pred, _ = model.decode(x_ids, prev_c=None, copy_word=("X" if has_unk else ""), temp=0.0)
        raw_txt = " ".join(VOCAB[i] for i in pred)
        if raw_txt in TOPIC_ALL_VALID[intent_name]:
            ex_cold += 1

    ex_fu, tot_fu = 0, 0
    for prev_intent, _, fx_ids, fy_list in followups:
        valid_fys = {tuple(y[:-1]) for y in fy_list}
        px_list = intent_data[prev_intent][0]
        for prev_x in px_list[:5]:
            tot_fu += 1
            c1 = model.encode(prev_x, prev_c=None)
            pred, _ = model.decode(fx_ids, prev_c=c1, copy_word="", temp=0.0)
            if tuple(pred) in valid_fys:
                ex_fu += 1

    rng = random.Random(123)
    test_cases = [
        ("greet", "hello"),
        ("identity", "who are you"),
        ("howareu", "how are you"),
        ("user_name", "my name is alice"),
        ("user_like", "i like pizza"),
        ("user_feel", "i feel sleepy"),
        ("wang", "what computer are you on"),
        ("ram", "how much memory do you have"),
        ("howwork", "how do you work"),
        ("add2", "what is 2+2"),
        ("pi", "what is pi"),
        ("mars", "tell me about mars"),
        ("joke", "tell me a joke"),
        ("unk", "what is quantum physics"),
    ]
    valid_cnt, total_cnt, heldout_hits = 0, 0, 0
    uniq_counts = []
    for intent_name, q in test_cases:
        x_ids, cw = tokenize_input(q)
        seen = set()
        for _ in range(10):
            total_cnt += 1
            pred, _ = model.decode(x_ids, prev_c=None, copy_word=cw, temp=0.50, rng=rng)
            raw_txt = " ".join(VOCAB[i] for i in pred)
            seen.add(raw_txt)
            if raw_txt in TOPIC_ALL_VALID[intent_name]:
                valid_cnt += 1
                if raw_txt not in ALL_TRAIN_REPLIES:
                    heldout_hits += 1
        uniq_counts.append(len(seen))
    return (ex_cold, len(all_prompt_items)), (ex_fu, tot_fu), (valid_cnt, total_cnt), sum(uniq_counts) / len(uniq_counts), heldout_hits


# ---------------------------------------------------------------------------
# 4. Wang 2200T BASIC v3 Exporter & Binary BCD TINYLMW Disk Writer
# ---------------------------------------------------------------------------

def export_wang_basic_v3(out_path="/home/j/wangemu/scripts/tinylm_v3.w22"):
    """
    Generate native Wang 2200T BASIC program TINYLM v3:
      - Persistent-Context Seq2Seq RNN (G = U3*C + B2)
      - Min-P + Temperature sampling via EXP() & RND(1) with live /TEMP dial
      - Neural ELIZA <COPY> pointer token (E$ captures salient OOV user word)
      - Multi-turn context memory (0.35 * C carryover)
      - Clean stopword table S$(N)6 (zero POS quirks, zero FOR-stack leaks)
    """
    copy_1idx = COPY_ID + 1   # Wang BASIC arrays are 1-indexed!
    unk_1idx = UNK_ID + 1
    n_stop = len(BASIC_STOP_LIST)
    total_floats = (
        V_IN * H_DIM + 3 * H_DIM * H_DIM + (B_DIM + 1) * H_DIM
        + V_OUT * (B_DIM + 1) + H_DIM
    )

    def act_lines(start_ln):
        out = []
        ln = start_ln
        for i in range(1, H_DIM + 1, 2):
            if i + 1 <= H_DIM:
                out.append(
                    f'{ln} V=T({i})+E(W,{i}):H({i})=V/(1+ABS(V))'
                    f':V=T({i+1})+E(W,{i+1}):H({i+1})=V/(1+ABS(V))'
                )
            else:
                out.append(f'{ln} V=T({i})+E(W,{i}):H({i})=V/(1+ABS(V))')
            ln += 2
        return out

    v_unroll = ((V_OUT - 1) // 5) * 5  # 80 for V_OUT=83
    tail_ids = list(range(v_unroll + 1, V_OUT + 1))

    lines = [
        '10 SELECT PRINT 005(255)',
        f'12 DIM E({V_IN},{H_DIM}),U1({H_DIM},{H_DIM}),U2({H_DIM},{H_DIM}),U3({H_DIM},{H_DIM}),W1({B_DIM+1},{H_DIM}),O({V_OUT},{B_DIM+1}),B2({H_DIM})',
        f'14 DIM H({H_DIM}),C({H_DIM}),T({H_DIM}),G({H_DIM}),P({B_DIM+1}),Y({V_OUT}),Q(12),L0({V_OUT})',
        f'16 DIM V$({V_IN})7,S$({n_stop})6,I$58,W$7,K$1,U$26,E$10,R$10',
        '18 F9=0:T9=.5:Z9=0:GOTO 500',
        # --- Encoder + 0.35*C Multi-Turn Carry ---
        '20 MAT H=(.35)*C:FOR X=1 TO N:W=Q(X)',
        '22 MAT T=U1*H',
    ]
    lines.extend(act_lines(24))
    lines.extend([
        '38 NEXT X:MAT C=H:MAT G=U3*C:MAT G=G+B2',
        '39 IF F9=0 THEN 40:GOSUB 260',
        # --- Decoder with Persistent Context G + Fast 5x Unrolled Top-3 Min-P Sampling ---
        '40 PRINT "TINYLM: ";:W=1',
        '42 FOR S=1 TO 11',
        '44 MAT T=U2*H:MAT T=T+G',
    ])
    lines.extend(act_lines(46))
    lines.extend([
        f'60 MAT P=W1*H:P({B_DIM+1})=1:MAT Y=O*P',
        f'61 IF E9>0 THEN 62:Y({copy_1idx})=-9999',
        f'62 M1=-9999:M2=-9999:M3=-9999:K1=1:K2=1:K3=1:FOR J=1 TO {v_unroll} STEP 5',
        '63 IF Y(J)<=M3 THEN 64:I0=J:GOSUB 80',
        '64 IF Y(J+1)<=M3 THEN 65:I0=J+1:GOSUB 80',
        '65 IF Y(J+2)<=M3 THEN 66:I0=J+2:GOSUB 80',
        '66 IF Y(J+3)<=M3 THEN 67:I0=J+3:GOSUB 80',
        '67 IF Y(J+4)<=M3 THEN 68:I0=J+4:GOSUB 80',
    ])
    # Handle remaining tail elements cleanly (81, 82, 83 for V_OUT=83)
    if len(tail_ids) == 3:
        lines.extend([
            f'68 NEXT J:IF Y({tail_ids[0]})<=M3 THEN 69:I0={tail_ids[0]}:GOSUB 80',
            f'69 IF Y({tail_ids[1]})<=M3 THEN 70:I0={tail_ids[1]}:GOSUB 80',
            f'70 IF Y({tail_ids[2]})<=M3 THEN 71:I0={tail_ids[2]}:GOSUB 80',
        ])
    else:
        lines.append(f'68 NEXT J:FOR J={v_unroll+1} TO {V_OUT}:IF Y(J)<=M3 THEN 70:I0=J:GOSUB 80')
        lines.append('70 NEXT J')
    lines.extend([
        '71 K=K1:IF T9<=.05 THEN 78',
        '72 C9=M1-1.7*T9:A1=1:A2=0:A3=0:IF M2<C9 THEN 78',
        '73 A2=EXP((M2-M1)/T9):IF M3<C9 THEN 75',
        '74 A3=EXP((M3-M1)/T9)',
        '75 R9=RND(1)*(A1+A2+A3):IF R9<=A1 THEN 78:IF R9<=A1+A2 THEN 77:K=K3:GOTO 78',
        '77 K=K2',
        '78 IF K=1 THEN 79:GOSUB 280:W=K:NEXT S',
        '79 PRINT :PRINT :GOTO 110',
        '80 V=Y(I0):IF V<=M2 THEN 84:IF V<=M1 THEN 82',
        '81 M3=M2:K3=K2:M2=M1:K2=K1:M1=V:K1=I0:RETURN',
        '82 M3=M2:K3=K2:M2=V:K2=I0:RETURN',
        '84 M3=V:K3=I0:RETURN',
        # --- Chat Banner & Input Loop ---
        '100 MAT C=ZER:PRINT HEX(03);"=============================================================="',
        f'102 PRINT " TINYLM v3 [{V_IN} WORDS | {H_DIM} NEURONS | ELIZA COPY | T=";T9;"]"',
        '104 PRINT " /TEMP=CREATIVE  /V=VOCAB  /T=THOUGHT  /C=RESET  /Q=QUIT"',
        '106 PRINT "--------------------------------------------------------------"',
        '110 PRINT "YOU: ";:INIT(20)I$:L=0',
        '112 KEYIN K$,114,112:GOTO 112',
        '114 C0=VAL(K$):IF C0=13 THEN 136',
        '116 IF C0=8 THEN 128:IF C0=127 THEN 128',
        '118 IF C0<97 THEN 122:IF C0>122 THEN 122:C0=C0-32:K$=STR(U$,C0-64,1)',
        '122 IF C0<32 THEN 112:IF C0>90 THEN 112:IF L>=56 THEN 112',
        '124 L=L+1:Z9=Z9+C0:STR(I$,L,1)=K$:PRINT K$;:GOTO 112',
        '128 IF L=0 THEN 112:L=L-1:STR(I$,L+1,1)=" ":PRINT HEX(08);" ";HEX(08);:GOTO 112',
        '136 PRINT :IF L=0 THEN 110',
        '137 Z9=Z9-INT(Z9/3)*3:FOR J=0 TO Z9:R9=RND(1):NEXT J',
        '140 IF STR(I$,1,2)="/Q" THEN 990:IF STR(I$,1,4)="QUIT" THEN 990',
        '142 IF STR(I$,1,4)="EXIT" THEN 990:IF STR(I$,1,2)="/C" THEN 100',
        '144 IF STR(I$,1,2)="/V" THEN 220:IF STR(I$,1,5)="VOCAB" THEN 220',
        '146 IF STR(I$,1,5)="/TEMP" THEN 240:IF STR(I$,1,2)="/T" THEN 250',
        # --- Tokenizer + ELIZA E$ Copy-Word Capture ---
        '160 N=0:G0=0:E9=0:INIT(20)W$:INIT(20)R$:INIT(20)E$:R0=0:FOR J=1 TO L+1',
        '162 IF J>L THEN 174:C0=VAL(STR(I$,J,1))',
        '164 IF C0<48 THEN 172:IF C0<=57 THEN 170',
        '166 IF C0<65 THEN 172:IF C0>90 THEN 172',
        '170 IF G0>=7 THEN 171:G0=G0+1:STR(W$,G0,1)=STR(I$,J,1)',
        '171 IF R0>=10 THEN 188:R0=R0+1:STR(R$,R0,1)=STR(I$,J,1):GOTO 188',
        '172 IF C0<>43 THEN 174:GOSUB 192:W$="PLUS":G0=4:R$="PLUS":R0=4:GOSUB 192:GOTO 188',
        '174 GOSUB 192',
        '188 NEXT J',
        f'190 IF N>0 THEN 20:N=1:Q(1)={unk_1idx}:GOTO 20',
        '192 IF G0=0 THEN 199:GOSUB 206:GOSUB 200:IF K>0 THEN 196',
        '193 IF G0<=2 THEN 195:IF STR(W$,G0,1)<>"S" THEN 195',
        '194 STR(W$,G0,1)=" ":G0=G0-1:GOSUB 200:IF K>0 THEN 196:G0=G0+1:STR(W$,G0,1)="S"',
        '195 IF G0>=7 THEN 196:STR(W$,G0+1,1)="S":GOSUB 200',
        f'196 IF K>0 THEN 197:GOSUB 230:K={unk_1idx}:IF N=0 THEN 197:IF Q(N)={unk_1idx} THEN 198',
        '197 IF N>=12 THEN 198:N=N+1:Q(N)=K',
        '198 G0=0:R0=0:INIT(20)W$:INIT(20)R$',
        '199 RETURN',
        # Fast Binary Search in sorted V$(2..V_OUT) and V$(V_OUT+1..V_IN-1), skipping <COPY>
        f'200 K=0:B0=2:B1={V_OUT}:GOSUB 202:IF K>0 THEN 205:B0={V_OUT+1}:B1={V_IN-1}:GOSUB 202:GOTO 205',
        '201 B1=R-1:GOTO 202',
        '202 IF B0>B1 THEN 204:R=INT((B0+B1)/2):IF W$=V$(R) THEN 203:IF W$<V$(R) THEN 201:B0=R+1:GOTO 202',
        '203 K=R',
        '204 RETURN',
        f'205 IF K<>{copy_1idx} THEN 204:K=0:RETURN',
        '206 IF G0>2 THEN 219:IF W$="0" THEN 210:IF W$="1" THEN 211:IF W$="2" THEN 212',
        '207 IF W$="3" THEN 213:IF W$="4" THEN 214:IF W$="5" THEN 215:IF W$="6" THEN 216',
        '208 IF W$="10" THEN 217:IF W$="12" THEN 218:RETURN',
        '210 W$="ZERO":G0=4:RETURN',
        '211 W$="ONE":G0=3:RETURN',
        '212 W$="TWO":G0=3:RETURN',
        '213 W$="THREE":G0=5:RETURN',
        '214 W$="FOUR":G0=4:RETURN',
        '215 W$="FIVE":G0=4:RETURN',
        '216 W$="SIX":G0=3:RETURN',
        '217 W$="TEN":G0=3:RETURN',
        '218 W$="TWELVE":G0=6:RETURN',
        '219 RETURN',
        # --- /V Vocab listing ---
        f'220 PRINT "--- VOCABULARY ({V_IN-3} WORDS + COPY/EOS/UNK) ---":R=0',
        f'222 FOR J=2 TO {V_IN-1}:IF J={copy_1idx} THEN 228:K=J:GOSUB 286:PRINT STR(V$(J),1,L9);" ";:R=R+L9+1',
        '224 IF R<55 THEN 228:PRINT :R=0',
        '228 NEXT J:PRINT :PRINT :GOTO 110',
        # --- Capture salient OOV word R$ (len 3..10, alpha, binary-search stopword S$()) ---
        '230 IF R0<3 THEN 239:C0=VAL(STR(R$,1,1)):IF C0<65 THEN 239',
        f'232 IF R0>6 THEN 238:B0=1:B1={n_stop}',
        '233 IF B0>B1 THEN 238:R=INT((B0+B1)/2):IF STR(R$,1,6)=S$(R) THEN 239:IF STR(R$,1,6)<S$(R) THEN 235:B0=R+1:GOTO 233',
        '235 B1=R-1:GOTO 233',
        '238 E$=R$:E9=R0',
        '239 RETURN',
        # --- /TEMP interactive temperature dial ---
        '240 IF T9<.1 THEN 244:IF T9<.6 THEN 245:IF T9<.9 THEN 246:T9=0:GOTO 248',
        '244 T9=.5:GOTO 248',
        '245 T9=.8:GOTO 248',
        '246 T9=1.1',
        '248 PRINT "[TEMP = ";T9;" (0=GREEDY, .5=BALANCED, .8=VARIED, 1.1=WILD)]":PRINT :GOTO 110',
        # --- /T Thought bar toggle ---
        '250 F9=1-F9:IF F9=1 THEN 254:PRINT "[THOUGHT VECTOR OFF]":PRINT :GOTO 110',
        '254 PRINT "[THOUGHT VECTOR ON]":PRINT :GOTO 110',
        # --- Thought vector visualizer ---
        f'260 PRINT "THOUGHT:[";:FOR J=1 TO {H_DIM}:V=H(J)',
        '262 IF V>.5 THEN 270:IF V>.15 THEN 272:IF V<-.5 THEN 274:IF V<-.15 THEN 276',
        '264 PRINT ".";:GOTO 278',
        '270 PRINT "#";:GOTO 278',
        '272 PRINT "+";:GOTO 278',
        '274 PRINT "=";:GOTO 278',
        '276 PRINT "-";',
        '278 NEXT J:PRINT "] (T=";T9;")";:IF E9>0 THEN 279:PRINT :RETURN',
        '279 PRINT " <COPY=";STR(E$,1,E9);">":RETURN',
        # --- Fast Print word K using precomputed L0(K) (or ELIZA E$ when K = COPY!) ---
        f'280 IF K<>{copy_1idx} THEN 284:PRINT STR(E$,1,E9);" ";:RETURN',
        '284 PRINT STR(V$(K),1,L0(K));" ";:RETURN',
        '286 L9=7',
        '288 IF L9=1 THEN 290:IF STR(V$(K),L9,1)<>" " THEN 290:L9=L9-1:GOTO 288',
        '290 RETURN',
        # --- Startup Splash & Fast Weight Load ---
        '500 PRINT HEX(03);"=============================================================="',
        '502 PRINT "        T I N Y L M  v3 - GENERATIVE LANGUAGE MODEL"',
        '504 PRINT "              FOR THE 1975 WANG 2200T (32KB RAM)"',
        '506 PRINT "=============================================================="',
        '508 PRINT "WHAT IS NEW IN v3:"',
        '510 PRINT " 1. GENERATIVE SAMPLING: Min-P + Temperature sampling (RND/EXP)"',
        '512 PRINT "    generates fresh, varied replies! Type /TEMP to dial it."',
        '514 PRINT " 2. NEURAL ELIZA <COPY>: Weaves your own words (names, hobbies,"',
        '516 PRINT "    feelings, unknown topics) directly into neural responses!"',
        '518 PRINT " 3. PERSISTENT CONTEXT: U3*C anchors every word to your topic,"',
        '520 PRINT "    plus 35% multi-turn memory for MORE / WHY / EXPLAIN."',
        '522 PRINT',
        f'528 PRINT " LOADING {total_floats} WEIGHTS FROM TINYLMW... ";',
        '530 U$="ABCDEFGHIJKLMNOPQRSTUVWXYZ"',
        f'532 FOR I=1 TO {V_IN}:READ V$(I):IF I>{V_OUT} THEN 536:K=I:GOSUB 286:L0(I)=L9',
        '536 NEXT I',
        f'538 FOR I=1 TO {n_stop}:READ S$(I):NEXT I',
        '540 DATALOAD DC OPEN F "TINYLMW"',
        '542 DATALOAD DC E(),U1(),U2(),U3(),W1(),O(),B2()',
        '544 PRINT "DONE!"',
        '546 PRINT " READY! PRESS ANY KEY TO CHAT (Q=QUIT): ";',
        '548 KEYIN K$,550,548:GOTO 548',
        '550 IF K$="Q" THEN 990:IF K$="q" THEN 990:GOTO 100',
    ])

    ln = 700
    for i in range(0, len(VOCAB), 8):
        chunk = ",".join(f'"{w}"' for w in VOCAB[i:i + 8])
        lines.append(f'{ln} DATA {chunk}')
        ln += 2

    ln = 860
    for i in range(0, len(BASIC_STOP_LIST), 8):
        chunk = ",".join(f'"{w}"' for w in BASIC_STOP_LIST[i:i + 8])
        lines.append(f'{ln} DATA {chunk}')
        ln += 2

    lines.append('990 PRINT HEX(03);"GOODBYE FROM TINYLM v3 ON THE WANG 2200T!":END')

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {len(lines)} BASIC lines ({sum(len(l)+1 for l in lines)} bytes raw text) -> {out_path}")
    return out_path


def float_to_wang_bcd(val: float) -> bytes:
    """Convert Python float to exact 8-byte Wang 2200T BCD floating-point format."""
    if val == 0.0 or abs(val) < 1e-90:
        return bytes(8)
    mant_neg = val < 0
    s = f"{abs(val):.12e}"
    mant_s, exp_s = s.split("e")
    digits = mant_s.replace(".", "")
    assert len(digits) == 13
    exp = int(exp_s)
    exp_neg = exp < 0
    exp_abs = abs(exp)
    assert exp_abs <= 99
    e_tens, e_ones = divmod(exp_abs, 10)
    b0 = (0x80 if exp_neg else 0) | (0x10 if mant_neg else 0) | e_ones
    b1 = (e_tens << 4) | int(digits[0])
    out = bytearray([b0, b1])
    for i in range(1, 13, 2):
        out.append((int(digits[i]) << 4) | int(digits[i + 1]))
    return bytes(out)


def write_tinylmw_to_wvd(payload, wvd_path="/home/j/wangemu/disks/AI.wvd"):
    """Write full-precision Wang BCD floats into TINYLMW on AI.wvd (reallocating if needed)."""
    import sys
    sys.path.insert(0, "/home/j/wangemu/wvdutil")
    import wvdlib

    m = payload["matrices"]
    floats = []
    for name in ("E", "U1", "U2", "U3", "W1", "O"):
        for row in m[name]:
            floats.extend(row)
    floats.extend(m["B2"])

    w = wvdlib.WangVirtualDisk()
    w.read(wvd_path)
    cat = w.catalog[0]
    entry = cat.getIndexEntry(wvdlib.WvdFilename(b"TINYLMW "))
    assert entry is not None, "TINYLMW not found on disk!"
    start_sec = entry.getFileStart()
    end_sec = entry.getFileEnd()

    n_secs = (len(floats) + 27) // 28  # 28 floats per sector
    avail = end_sec - start_sec + 1
    assert n_secs + 1 <= avail, (
        f"TINYLMW slot has {avail} sectors, need {n_secs + 1} for {len(floats)} floats!"
    )

    for si in range(n_secs):
        chunk = floats[si * 28 : (si + 1) * 28]
        sec = bytearray(256)
        sec[0] = 0x81 if si == n_secs - 1 else 0x82
        sec[1] = si + 1
        pos = 2
        for val in chunk:
            sec[pos] = 0x08
            sec[pos + 1 : pos + 9] = float_to_wang_bcd(val)
            pos += 9
        sec[pos] = 0xFD
        w.setRawSector(0, start_sec + si, sec)

    eof_sec = bytearray(256)
    eof_sec[0] = 0xA0
    w.setRawSector(0, start_sec + n_secs, eof_sec)

    w.write(wvd_path)
    print(f"Wrote {len(floats)} full-precision Wang BCD floats into TINYLMW ({n_secs} data sectors @ {start_sec}..{start_sec + n_secs - 1}) on {wvd_path}")


def run_demo_conversations(model):
    rng = random.Random(42)
    print("\n" + "=" * 74)
    print("1. NEURAL ELIZA <COPY> SHOWCASE (T = 0.50, 4 samples per unseen prompt)")
    print("=" * 74)
    for q in [
        "my name is alice",
        "hi i am bob",
        "i like pizza",
        "i love guitars",
        "i feel sleepy",
        "i feel tired",
        "what is a dinosaur?",
        "tell me about quantum physics",
        "what time is it?",
        "what is it?",
    ]:
        x_ids, cw = tokenize_input(q)
        print(f"\n  Q: {q!r}  (E$={cw!r})")
        for i in range(1, 5):
            pred, _ = model.decode(x_ids, prev_c=None, copy_word=cw, temp=0.50, rng=rng)
            raw_txt = " ".join(VOCAB[w] for w in pred)
            rendered = render_tokens(pred, cw)
            tag = " [NOVEL!]" if raw_txt not in ALL_TRAIN_REPLIES else ""
            print(f"    #{i}: {rendered}{tag}")

    print("\n" + "=" * 74)
    print("2. FACTUAL ACCURACY + VARIETY TEST (T = 0.50, 4 samples each)")
    print("=" * 74)
    for q in [
        "what is 2+2?",
        "what is pi?",
        "what is the meaning of life?",
        "tell me about mars",
        "why is the sky blue?",
    ]:
        x_ids, cw = tokenize_input(q)
        outs = []
        for _ in range(4):
            pred, _ = model.decode(x_ids, prev_c=None, copy_word=cw, temp=0.50, rng=rng)
            outs.append(render_tokens(pred, cw))
        print(f"  Q: {q:<30} -> " + " | ".join(outs))

    print("\n" + "=" * 74)
    print("3. FULL MULTI-TURN CONVERSATION (T = 0.50, 2 runs)")
    print("=" * 74)
    script = [
        "hello!",
        "my name is jake",
        "i am good, who are you?",
        "what computer are you on?",
        "more",
        "how much memory do you have?",
        "explain",
        "how do you work?",
        "more",
        "i like coffee",
        "i feel tired",
        "i am bored",
        "yes",
        "haha cool!",
        "tell me about mars",
        "more",
        "what is 2+2?",
        "what is pi?",
        "what is a dinosaur?",
        "what time is it?",
        "goodbye!",
    ]
    for conv_i in (1, 2):
        print(f"\n--- Conversation Run #{conv_i} ---")
        prev_c = None
        for q in script:
            x_ids, cw = tokenize_input(q)
            pred, prev_c = model.decode(x_ids, prev_c=prev_c, copy_word=cw, temp=0.50, rng=rng)
            raw_txt = " ".join(VOCAB[w] for w in pred)
            rendered = render_tokens(pred, cw)
            tag = " [NOVEL]" if raw_txt not in ALL_TRAIN_REPLIES else ""
            print(f"  YOU: {q}")
            print(f"  BOT: {rendered}{tag}")


def main():
    intent_data, all_prompt_items, followups = build_dataset()
    n_train_r = sum(len(v) for v in TOPIC_TRAIN.values())
    n_heldout_r = sum(len(v) for v in TOPIC_HELDOUT.values())
    total_floats = (
        V_IN * H_DIM
        + 3 * H_DIM * H_DIM
        + (B_DIM + 1) * H_DIM
        + V_OUT * (B_DIM + 1)
        + H_DIM
    )
    print("TINYLM v3 — Compositional Generative LM + Neural ELIZA <COPY>")
    print(f"  Topics   : {len(TOPIC_SPECS)} topics ({len(all_prompt_items)} prompts) + {len(FOLLOWUPS)} follow-up groups")
    print(f"  Grammar  : {n_train_r} train replies + {n_heldout_r} HELD-OUT valid combinations ({len(ALL_VALID_REPLIES)} total valid)")
    print(f"  Vocab    : V_in={V_IN}, V_out={V_OUT} (COPY_ID={COPY_ID}), max_word_len={MAX_WORD_LEN}")
    print(f"  Arch     : H={H_DIM}, B={B_DIM}, persistent U3*C, carry={CARRY}")
    print(f"  Budget   : {total_floats} floats ({total_floats*8/1024:.1f} KB BCD; {(total_floats+27)//28 + 1} disk sectors)")

    model = TinyLMv3(seed=1975)
    rng = random.Random(2200)
    t0 = time.time()

    # Phase 1: Warmup (30 epochs)
    for ep in range(1, 31):
        loss = model.train_epoch(
            intent_data, all_prompt_items, followups,
            lr=0.017, weight_decay=5e-5, batch_size=24, rng=rng,
            use_context=False, noise_std=0.04,
        )
        if ep in (1, 15, 30):
            (ec, tc), (ef, tf), (vc, vtot), avgu, hhits = evaluate(model, intent_data, all_prompt_items, followups)
            print(f"[Warmup ep {ep:3d}] loss={loss:.4f} | greedy={ec}/{tc} ({100*ec/tc:.1f}%) | samp_valid={vc}/{vtot} | uniq={avgu:.2f}/10 | heldout={hhits} | {time.time()-t0:.1f}s")

    # Phase 2: Multi-turn + persistent context + best-checkpoint tracking (150 epochs)
    epochs_mt = 150
    best_score = (-1, -1, -1e9)
    best_state = None
    for ep in range(1, epochs_mt + 1):
        lr = 0.013 * (0.5 * (1.0 + math.cos(math.pi * (ep - 1) / epochs_mt))) + 0.0006
        nstd = 0.08 if ep <= 100 else 0.04
        loss = model.train_epoch(
            intent_data, all_prompt_items, followups,
            lr=lr, weight_decay=4e-5, batch_size=28, rng=rng,
            use_context=True, noise_std=nstd,
        )
        if ep % 15 == 0 or ep == 1 or ep == epochs_mt:
            (ec, tc), (ef, tf), (vc, vtot), avgu, hhits = evaluate(model, intent_data, all_prompt_items, followups)
            print(f"[Train  ep {ep:3d}] loss={loss:.4f} | greedy={ec}/{tc} ({100*ec/tc:.1f}%) | fu={ef}/{tf} ({100*ef/tf:.1f}%) | samp_valid={vc}/{vtot} ({100*vc/vtot:.1f}%) | uniq={avgu:.2f}/10 | heldout={hhits} | {time.time()-t0:.1f}s")
            score = (ec + ef + vc, -loss)
            if score > best_score:
                best_score = score
                best_state = {
                    "E": [r[:] for r in model.E],
                    "U1": [r[:] for r in model.U1],
                    "U2": [r[:] for r in model.U2],
                    "U3": [r[:] for r in model.U3],
                    "B2": model.B2[:],
                    "W1": [r[:] for r in model.W1],
                    "O": [r[:] for r in model.O],
                }

    if best_state is not None:
        for k, v in best_state.items():
            setattr(model, k, v)
        (ec, tc), (ef, tf), (vc, vtot), avgu, hhits = evaluate(model, intent_data, all_prompt_items, followups)
        print(f"\n=== BEST CHECKPOINT ===")
        print(f"  Greedy valid : {ec}/{tc} ({100*ec/tc:.1f}%)")
        print(f"  Follow-ups   : {ef}/{tf} ({100*ef/tf:.1f}%)")
        print(f"  Sampled T=.5 : {vc}/{vtot} ({100*vc/vtot:.1f}%) | uniq={avgu:.2f}/10 | heldout={hhits}")

    w1_padded = [row[:] for row in model.W1] + [[0.0] * H_DIM]
    payload = {
        "version": 3.3,
        "vocab": VOCAB,
        "v_in": V_IN,
        "v_out": V_OUT,
        "copy_id": COPY_ID,
        "h_dim": H_DIM,
        "b_dim": B_DIM,
        "carry": CARRY,
        "matrices": {
            "E": model.E,
            "U1": model.U1,
            "U2": model.U2,
            "U3": model.U3,
            "W1": w1_padded,
            "O": model.O,
            "B2": model.B2,
        },
    }
    with open("/home/j/wangemu/tinylm_v3_weights.json", "w") as f:
        json.dump(payload, f)
    print(f"\nSaved weights to /home/j/wangemu/tinylm_v3_weights.json ({time.time()-t0:.1f}s total)")

    export_wang_basic_v3("/home/j/wangemu/scripts/tinylm_v3.w22")
    run_demo_conversations(model)


if __name__ == "__main__":
    main()
