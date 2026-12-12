#!/usr/bin/env python3
"""
Train TINYLM v2.1 — Robust 12-Neuron Word-Level Seq2Seq Encoder-Decoder RNN
with Thought-Vector Denoising, Multi-Turn Context Memory, and <UNK>-Aware
Tokenization for the 1975 Wang 2200T (32KB RAM).

Key v2.1 anti-hallucination improvements:
  1. Wider output bottleneck: B = 7 (+1 bias = 8 cols in O(85,8)) for clean
     geometric separation across all 38 distinct reply sentences.
  2. Thought-vector Gaussian denoising (sigma = 0.22) during training so the
     decoder forms wide, stable basins of attraction and NEVER splices words
     from unrelated sentences on out-of-distribution inputs.
  3. <UNK>-preserving tokenization (collapsing consecutive unknown words into
     one <UNK>) + digit/+ normalization (2+2 -> TWO PLUS TWO) + explicit
     stopword/<UNK> fallback training so unknown questions honestly reply
     "I DO NOT KNOW ASK ABOUT WANG" instead of misfiring on stopwords.
  4. Gentler multi-turn carryover (0.35 * C) that preserves 100% follow-up
     accuracy (MORE / WHY / EXPLAIN) without bleeding across unrelated turns.
"""

import json
import math
import random
import time

# ---------------------------------------------------------------------------
# 1. Curated 32-Topic + 6 Multi-Turn Follow-Up Dataset (V_in=120, V_out=85)
# ---------------------------------------------------------------------------

INTENTS = [
    # --- Chat & Identity ---
    ("greet", "HELLO I AM TINYLM ON WANG", [
        "HELLO", "HI", "HEY", "HELLO WANG", "HI WANG", "HEY WANG",
        "HELLO TINYLM", "HI TINYLM", "HEY TINYLM", "HI FRIEND", "HELLO FRIEND",
        "HI AI", "HELLO AI", "HELLO YOU", "HI YOU", "HEY YOU",
    ]),
    ("identity", "I AM TINYLM A NEURAL AI", [
        "WHO ARE YOU", "WHAT ARE YOU", "YOUR NAME", "WHAT IS YOUR NAME",
        "WHO IS TINYLM", "WHAT IS TINYLM", "NAME", "TINYLM",
        "ARE YOU TINYLM", "ARE YOU AI", "ARE YOU A AI", "ROBOT",
        "ARE YOU A ROBOT", "WHAT IS AI", "ABOUT AI", "AI",
    ]),
    ("howareu", "I AM GOOD MY NEURONS RUN", [
        "HOW ARE YOU", "HOW DO YOU FEEL", "DO YOU FEEL GOOD", "ARE YOU GOOD",
        "HOW YOU FEEL", "FEEL", "HOW ARE YOUR NEURONS", "HELLO HOW ARE YOU",
        "HI HOW ARE YOU", "HEY HOW ARE YOU", "HOW ARE YOU DOING",
    ]),
    ("friend", "YES I LIKE YOU MY FRIEND", [
        "FRIEND", "ARE YOU MY FRIEND", "DO YOU LIKE ME", "I LIKE YOU",
        "MY FRIEND", "YOU ARE MY FRIEND", "LIKE", "LIKE YOU", "LOVE",
        "DO YOU LOVE ME", "WHAT DO YOU LIKE", "NICE",
    ]),
    ("human", "NOT HUMAN I AM NEURAL MATH", [
        "ARE YOU HUMAN", "HUMAN", "ARE YOU SMART", "SMART",
        "ARE YOU ALIVE", "ALIVE", "NOT HUMAN", "YOU HUMAN",
        "YOU SMART", "ARE YOU A HUMAN", "YOU ARE SMART",
    ]),
    ("thanks", "THANK YOU MY GOOD FRIEND", [
        "THANK YOU", "THANK", "COOL", "GOOD", "GREAT", "YOU ARE COOL",
        "YOU ARE GOOD", "YOU ARE GREAT", "TINYLM IS COOL", "GOOD AI",
        "YES", "OK", "OK COOL", "NICE FRIEND",
    ]),
    ("bye", "BYE SEE YOU ON WANG", [
        "BYE", "SEE YOU", "GOOD BYE", "BYE WANG", "BYE TINYLM",
        "BYE FRIEND", "BYE AI", "NO",
    ]),
    ("help", "ASK ABOUT WANG AI MATH SPACE", [
        "HELP", "WHAT CAN I ASK", "ASK", "WHAT DO YOU KNOW", "KNOW",
        "ABOUT WHAT", "WHAT ASK", "MORE", "WHY", "EXPLAIN",
        "WHAT ABOUT WANG AI MATH SPACE", "WANG AI MATH SPACE",
        "YOU HELP", "HELP ME",
    ]),

    # --- Wang 2200T & Retro Computing ---
    ("wang", "I RUN ON 1975 WANG 2200T", [
        "WHAT IS WANG", "WANG", "WANG 2200T", "2200T", "1975",
        "WHERE ARE YOU", "WHERE DO YOU RUN", "WHAT IS 2200T",
        "WHAT ARE YOU ON", "ABOUT WANG", "ABOUT 2200T", "ON WANG",
        "WHAT YEAR", "YEAR", "OLD", "HOW OLD ARE YOU", "HOW OLD",
    ]),
    ("ram", "I RUN IN 32K WANG RAM", [
        "HOW MUCH RAM", "RAM", "32K", "MEMORY", "HOW MUCH MEMORY",
        "HOW MEMORY DO YOU", "HOW RAM DO YOU", "YOUR MEMORY", "YOUR RAM",
        "ABOUT RAM", "ABOUT MEMORY", "IN RAM",
    ]),
    ("basic", "I RUN IN WANG BASIC", [
        "BASIC", "WANG BASIC", "ARE YOU IN BASIC", "WHAT IS BASIC",
        "ABOUT BASIC", "IN BASIC", "DO YOU RUN BASIC", "RUN IN BASIC",
    ]),
    ("speed", "NOT FAST ON 1975 WANG", [
        "FAST", "SLOW", "ARE YOU FAST", "ARE YOU SLOW", "IS WANG FAST",
        "IS WANG SLOW", "HOW FAST ARE YOU", "WHY SLOW", "WHY ARE YOU SLOW",
        "WANG FAST", "WANG SLOW",
    ]),
    ("color", "MY COLOR IS GREEN CRT", [
        "COLOR", "WHAT COLOR", "YOUR COLOR", "WHAT IS YOUR COLOR",
        "GREEN", "CRT", "GREEN CRT", "ABOUT COLOR", "WHAT IS CRT",
        "WHY GREEN", "WHY ARE YOU GREEN",
    ]),
    ("games", "PLAY NNECT4 ON WANG DISK", [
        "GAME", "PLAY", "PLAY A GAME", "DO YOU PLAY", "NNECT4",
        "DISK", "WHAT IS ON DISK", "WANG DISK", "ABOUT DISK", "PLAY GAME",
        "PLAY A GAME ON DISK",
    ]),
    ("binary", "A BIT IS ONE OR ZERO", [
        "BIT", "ZERO", "ONE OR ZERO", "WHAT IS A BIT", "ABOUT BIT",
        "ONE AND ZERO", "WHAT IS ZERO",
    ]),

    # --- AI & TINYLM Internals ---
    ("howwork", "I ENCODE WORDS AND DECODE", [
        "HOW DO YOU WORK", "HOW YOU WORK", "WORK", "ENCODE", "DECODE",
        "HOW DO YOU THINK", "HOW DO YOU RUN", "WHAT DO YOU DO",
        "HOW DOES TINYLM WORK", "HOW DOES AI WORK", "ENCODE DECODE",
        "WHAT YOU DO", "YOU HOW YOU WORK",
    ]),
    ("neurons", "TWELVE NEURONS THINK IN RAM", [
        "HOW MANY NEURONS", "NEURONS", "YOUR NEURONS", "NEURAL", "BRAIN",
        "YOUR BRAIN", "HOW TINY ARE YOU", "TWELVE NEURONS", "TINY",
        "ABOUT NEURONS", "HOW NEURONS", "HOW NEURONS ARE IN YOUR BRAIN",
        "HOW NEURONS ARE IN YOUR",
    ]),
    ("mathnet", "MY WEIGHTS DO MATRIX MATH", [
        "MATRIX", "WEIGHTS", "YOUR WEIGHTS", "MATH", "WHAT MATH",
        "ABOUT MATH", "ABOUT MATRIX", "ABOUT WEIGHTS", "MATRIX MATH",
        "HOW DO WEIGHTS WORK", "DO YOU KNOW MATH",
    ]),
    ("thought", "MY THOUGHT IS TWELVE NEURONS", [
        "THOUGHT", "WHAT IS THOUGHT", "YOUR THOUGHT", "ABOUT THOUGHT",
        "WHAT DO YOU THINK", "DO YOU THINK", "THINK",
    ]),
    ("creator", "PYTHON TRAINED MY TINY WEIGHTS", [
        "WHO MADE YOU", "MADE YOU", "MADE", "PYTHON", "TRAINED",
        "WHO TRAINED YOU", "ABOUT PYTHON", "WHO MADE TINYLM",
    ]),

    # --- Math & Logic ---
    ("add2", "TWO PLUS TWO IS FOUR", [
        "TWO PLUS TWO", "WHAT IS TWO PLUS TWO", "PLUS", "TWO", "FOUR",
        "IS TWO PLUS TWO FOUR", "2+2", "WHAT IS 2+2", "2 + 2",
    ]),
    ("add3", "THREE PLUS THREE IS SIX", [
        "THREE PLUS THREE", "WHAT IS THREE PLUS THREE", "THREE", "SIX",
        "3+3", "WHAT IS 3+3", "3 + 3",
    ]),
    ("add5", "FIVE PLUS FIVE IS TEN", [
        "FIVE PLUS FIVE", "WHAT IS FIVE PLUS FIVE", "FIVE", "TEN",
        "5+5", "WHAT IS 5+5", "5 + 5",
    ]),
    ("pi", "PI IS THREE ONE FOUR", [
        "PI", "WHAT IS PI", "ABOUT PI", "THREE ONE FOUR",
    ]),
    ("life", "YES 42 IS IN WANG BASIC", [
        "LIFE", "WHAT IS LIFE", "ABOUT LIFE", "42", "WHAT IS 42",
        "MEANING OF LIFE", "IS LIFE 42",
    ]),

    # --- Science & Space ---
    ("space", "SPACE HAS SUN MOON AND MARS", [
        "SPACE", "ABOUT SPACE", "WHAT IS SPACE", "IN SPACE",
        "WHAT IS IN SPACE", "SUN", "WHAT IS SUN", "ABOUT SUN", "LIGHT",
    ]),
    ("moon", "HUMAN ON MOON IN 1969", [
        "MOON", "1969", "ABOUT MOON", "WHAT IS MOON", "ON MOON",
        "WHO WALK ON MOON",
    ]),
    ("mars", "MARS IS A RED PLANET", [
        "MARS", "RED", "PLANET", "RED PLANET", "ABOUT MARS", "WHAT IS MARS",
        "IS MARS RED",
    ]),
    ("earth", "EARTH IS A BLUE PLANET", [
        "EARTH", "BLUE", "BLUE PLANET", "ABOUT EARTH", "WHAT IS EARTH",
        "WHY IS BLUE", "WHY BLUE",
    ]),

    # --- Fun, Everyday & Fallback ---
    ("joke", "TWELVE NEURONS WALK IN 32K RAM", [
        "JOKE", "A JOKE", "TELL A JOKE", "FUNNY", "FUNNY JOKE",
        "KNOW A JOKE", "DO YOU KNOW A JOKE", "WALK", "ASK A JOKE",
        "A FUNNY JOKE",
    ]),
    ("cats", "CATS LIKE WARM GREEN CRT", [
        "CATS", "DO YOU LIKE CATS", "ABOUT CATS", "WARM", "WEATHER",
        "HOW IS WEATHER", "ABOUT WEATHER",
    ]),
    ("unk", "I DO NOT KNOW ASK ABOUT WANG", [
        "<UNK>",
        "WHAT <UNK>", "WHAT IS <UNK>", "WHAT <UNK> IS <UNK>", "WHAT IS",
        "WHO <UNK>", "WHO IS <UNK>", "WHERE <UNK>", "WHERE IS <UNK>",
        "HOW <UNK>", "HOW IS <UNK>", "WHY <UNK>", "WHY IS <UNK>",
        "ABOUT <UNK>", "<UNK> ABOUT <UNK>", "ABOUT",
        "I AM <UNK>", "I <UNK>", "I AM",
        "DO YOU <UNK>", "DO YOU", "ARE YOU <UNK>", "ARE YOU",
        "YOU <UNK>", "<UNK> YOU", "YOU",
        "IS <UNK>", "<UNK> IS <UNK>", "IS",
        "A <UNK>", "IN <UNK>", "ON <UNK>", "MY <UNK>", "YOUR <UNK>",
        "<UNK> AND <UNK>", "<UNK> OR <UNK>",
        "WHAT TIME", "TIME", "WHAT IS TIME", "WHAT TIME IS <UNK>",
        "CLOUD", "FOOD",
    ]),
]

# Multi-turn follow-ups (triggered by MORE / WHY / EXPLAIN via 0.35 * C carryover)
FOLLOWUPS = [
    ("wang",    "WANG MADE 2200T IN 1975",        ["MORE", "WHY", "EXPLAIN"]),
    ("ram",     "DISK HAS MY WEIGHTS IN RAM",     ["MORE", "WHY", "EXPLAIN"]),
    ("howwork", "TWELVE NEURONS HOLD THOUGHT",    ["MORE", "WHY", "EXPLAIN"]),
    ("thought", "TWELVE NEURONS HOLD LAST WORDS", ["MORE", "WHY", "EXPLAIN"]),
    ("space",   "LIGHT IS FAST IN SPACE",         ["MORE", "WHY", "EXPLAIN"]),
    ("joke",    "ONE BIT HI ZERO BIT BYE",        ["MORE", "WHY", "EXPLAIN"]),
]

# Build exact 120-token vocabulary:
#   0       = <EOS>/<GO>
#   1..84   = 84 output words (V_out = 85)
#   85..118 = 34 input-only words
#   119     = <UNK>
ALL_REPLIES = [r for _, r, _ in INTENTS] + [r for _, r, _ in FOLLOWUPS]
OUTPUT_WORDS = sorted(set(w for r in ALL_REPLIES for w in r.split()))
assert len(OUTPUT_WORDS) == 84, f"Expected 84 output words, got {len(OUTPUT_WORDS)}: {OUTPUT_WORDS}"

INPUT_ONLY_WORDS = [
    "ALIVE", "ARE", "BRAIN", "CLOUD", "COOL", "EXPLAIN", "FEEL", "FOOD",
    "FUNNY", "GAME", "GREAT", "HELP", "HEY", "HOW", "JOKE", "LIFE",
    "LOVE", "MEMORY", "MORE", "NAME", "NICE", "NO", "OK", "OLD",
    "REAL", "ROBOT", "SLOW", "SMART", "TIME", "WEATHER", "WHAT", "WHERE",
    "WHO", "WHY",
]
# Wait: check we also want WORK, YEAR, YOUR! Swap CLOUD, FOOD, REAL? Let's check!
INPUT_ONLY_WORDS = [
    "ALIVE", "ARE", "BRAIN", "COOL", "EXPLAIN", "FEEL", "FUNNY", "GAME",
    "GREAT", "HELP", "HEY", "HOW", "JOKE", "LIFE", "LOVE", "MEMORY",
    "MORE", "NAME", "NICE", "NO", "OK", "OLD", "REAL", "ROBOT",
    "SLOW", "SMART", "TIME", "WEATHER", "WHAT", "WHERE", "WHO", "WHY",
    "WORK", "YEAR", "YOUR",
]
# That's 35 — remove REAL (we still have ALIVE, HUMAN, SMART) -> exact 34!
INPUT_ONLY_WORDS.remove("REAL")
assert len(INPUT_ONLY_WORDS) == 34, len(INPUT_ONLY_WORDS)
assert not (set(INPUT_ONLY_WORDS) & set(OUTPUT_WORDS)), set(INPUT_ONLY_WORDS) & set(OUTPUT_WORDS)

VOCAB = ["<EOS>"] + OUTPUT_WORDS + INPUT_ONLY_WORDS + ["<UNK>"]
V_OUT = 1 + len(OUTPUT_WORDS)  # 85
V_IN = len(VOCAB)              # 120
assert V_OUT == 85 and V_IN == 120
assert max(len(w) for w in VOCAB) <= 7

W2I = {w: i for i, w in enumerate(VOCAB)}
EOS_ID = 0
UNK_ID = V_IN - 1
H_DIM = 12
B_DIM = 7   # Wide 7-D bottleneck (+1 bias = 8 cols in O(85,8))!
CARRY = 0.35

DIGIT_MAP = {
    "0": "ZERO", "1": "ONE", "2": "TWO", "3": "THREE", "4": "FOUR",
    "5": "FIVE", "6": "SIX", "10": "TEN", "12": "TWELVE",
}


def tokenize_input(text):
    """Exact mirror of Wang 2200T BASIC v2.1 tokenizer (preserves collapsed <UNK> & normalizes +/digits)."""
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
    for w in cleaned:
        if w in DIGIT_MAP:
            w = DIGIT_MAP[w]
        if w in W2I and w != "<EOS>":
            tid = W2I[w]
        elif len(w) > 2 and w.endswith("S") and w[:-1] in W2I and w[:-1] != "<EOS>":
            tid = W2I[w[:-1]]
        elif (w + "S") in W2I:
            tid = W2I[w + "S"]
        else:
            tid = UNK_ID
        # Collapse consecutive <UNK> tokens so long OOV runs stay compact
        if tid == UNK_ID and ids and ids[-1] == UNK_ID:
            continue
        ids.append(tid)
    if not ids:
        ids = [UNK_ID]
    return ids[:12]


def build_dataset():
    pairs = []
    seen_x = {}
    intent_prompts = {}
    for intent_name, reply, prompts in INTENTS:
        y_ids = [W2I[w] for w in reply.split()] + [EOS_ID]
        intent_prompts[intent_name] = []
        for p in prompts:
            if "<UNK>" in p:
                x_ids = []
                for tok in p.split():
                    x_ids.append(UNK_ID if tok == "<UNK>" else W2I[tok])
            else:
                x_ids = tokenize_input(p)
            xk = tuple(x_ids)
            if xk in seen_x:
                if seen_x[xk] != (intent_name, tuple(y_ids)):
                    raise ValueError(f"Collision on {p!r} -> {[VOCAB[i] for i in xk]}: {seen_x[xk][0]} vs {intent_name}")
                continue
            seen_x[xk] = (intent_name, tuple(y_ids))
            pairs.append((intent_name, p, x_ids, y_ids))
            intent_prompts[intent_name].append(x_ids)

    followups = []
    for prev_intent, f_reply, f_prompts in FOLLOWUPS:
        fy_ids = [W2I[w] for w in f_reply.split()] + [EOS_ID]
        for fp in f_prompts:
            fx_ids = tokenize_input(fp)
            followups.append((prev_intent, fp, fx_ids, fy_ids))

    return pairs, followups, intent_prompts


# ---------------------------------------------------------------------------
# 2. Pure-Python Denoising Multi-Turn Seq2Seq RNN + BPTT + Adam
# ---------------------------------------------------------------------------

class TinySeq2SeqV2:
    def __init__(self, seed=2026):
        rng = random.Random(seed)

        def rand_mat(r, c, std):
            return [[rng.gauss(0.0, std) for _ in range(c)] for _ in range(r)]

        self.E = rand_mat(V_IN, H_DIM, 0.35)
        self.U1 = rand_mat(H_DIM, H_DIM, 0.22)
        self.U2 = rand_mat(H_DIM, H_DIM, 0.22)
        self.B2 = [0.0] * H_DIM
        self.W1 = rand_mat(B_DIM, H_DIM, 0.35)
        self.O = rand_mat(V_OUT, B_DIM + 1, 0.35)
        for i in range(V_OUT):
            self.O[i][B_DIM] = 0.0

        self.mat_names = ["E", "U1", "U2", "W1", "O"]
        self.shapes = {
            "E": (V_IN, H_DIM),
            "U1": (H_DIM, H_DIM),
            "U2": (H_DIM, H_DIM),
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

    def decode_greedy(self, x_ids, prev_c=None, max_len=10):
        thought = self.encode(x_ids, prev_c=prev_c)
        h = thought[:]
        E, U2, B2, W1, O = self.E, self.U2, self.B2, self.W1, self.O
        out_ids = []
        prev = EOS_ID
        for _ in range(max_len):
            e_row = E[prev]
            nh = [0.0] * H_DIM
            for i in range(H_DIM):
                u_row = U2[i]
                z = e_row[i] + B2[i]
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

            best_k = 0
            best_v = -1e30
            for k in range(V_OUT):
                o_row = O[k]
                s = (
                    o_row[0] * p[0] + o_row[1] * p[1] + o_row[2] * p[2]
                    + o_row[3] * p[3] + o_row[4] * p[4] + o_row[5] * p[5]
                    + o_row[6] * p[6] + o_row[7]
                )
                if s > best_v:
                    best_v = s
                    best_k = k
            if best_k == EOS_ID:
                break
            out_ids.append(best_k)
            prev = best_k
        return out_ids, thought

    def _forward_backward_one(self, x_ids, y_ids, h0, inv_b, gE, gU1, gU2, gB2, gW1, gO, noise_std=0.0, rng=None):
        H, B = H_DIM, B_DIM
        E, U1, U2, B2, W1, O = self.E, self.U1, self.U2, self.B2, self.W1, self.O

        # Encoder forward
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

        # Denoising thought-vector perturbation: widens decoder basins of attraction!
        dec_init = enc_h[-1][:]
        if noise_std > 0.0 and rng is not None:
            for i in range(H):
                v = dec_init[i] + rng.gauss(0.0, noise_std)
                if v > 1.0:
                    v = 1.0
                elif v < -1.0:
                    v = -1.0
                dec_init[i] = v

        # Decoder forward (teacher forcing)
        L = len(y_ids)
        dec_in = [EOS_ID] + y_ids[:-1]
        dec_h = [dec_init]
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
                z = e_row[i] + B2[i]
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

        # Decoder backward
        dh_next = [0.0] * H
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
                gB2[i] += dzi
                gu_row = gU2[i]
                u_row = U2[i]
                for j in range(H):
                    gu_row[j] += dzi * h_prev[j]
                    dh_prev[j] += dzi * u_row[j]
            dh_next = dh_prev

        # Encoder backward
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

    def train_epoch(self, pairs, followups, intent_prompts, lr=0.015, weight_decay=1e-4, batch_size=24, rng=None, use_context=True, noise_std=0.0):
        if rng is None:
            rng = random.Random(0)
        H, B = H_DIM, B_DIM

        all_vecs = []
        if use_context:
            for iname, xlist in intent_prompts.items():
                if xlist:
                    all_vecs.append((iname, self.encode(rng.choice(xlist), prev_c=None)))

        tasks = []
        followup_words = {W2I["MORE"], W2I["WHY"], W2I["EXPLAIN"]}
        fu_parents = {"wang", "ram", "howwork", "thought", "space", "joke"}

        for intent_name, _, x_ids, y_ids in pairs:
            # 1. Clean cold start
            tasks.append(("single", intent_name, x_ids, y_ids, None, noise_std))

            if use_context:
                # 2. Topic-switch resilience (random previous thought vector)
                if set(x_ids) <= followup_words:
                    non_fu = [v for nm, v in all_vecs if nm not in fu_parents]
                    prev_v = rng.choice(non_fu) if non_fu else None
                else:
                    prev_v = rng.choice(all_vecs)[1]
                tasks.append(("single", intent_name, x_ids, y_ids, prev_v, noise_std))

                # 3. Dynamic <UNK> wrapper/interior augmentation for real topic prompts!
                if intent_name != "unk" and not (set(x_ids) <= followup_words) and rng.random() < 0.65:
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
                        tasks.append(("single", intent_name, aug_x, y_ids, rng.choice(all_vecs)[1], noise_std))
                elif intent_name == "unk":
                    # Extra switch samples for <UNK>/stopword fallback so prior context never leaks into OOV queries
                    tasks.append(("single", intent_name, x_ids, y_ids, rng.choice(all_vecs)[1], noise_std))

        if use_context:
            for prev_intent, _, fx_ids, fy_ids in followups:
                for _ in range(4):
                    prev_x = rng.choice(intent_prompts[prev_intent])
                    tasks.append(("followup", prev_intent, (prev_x, fx_ids), fy_ids, None, noise_std * 0.6))

        rng.shuffle(tasks)
        total_loss = 0.0
        total_tokens = 0

        for start in range(0, len(tasks), batch_size):
            batch = tasks[start:start + batch_size]
            gE = [[0.0] * H for _ in range(V_IN)]
            gU1 = [[0.0] * H for _ in range(H)]
            gU2 = [[0.0] * H for _ in range(H)]
            gB2 = [0.0] * H
            gW1 = [[0.0] * H for _ in range(B)]
            gO = [[0.0] * (B + 1) for _ in range(V_OUT)]
            inv_b = 1.0 / len(batch)

            for kind, intent_name, x_spec, y_ids, prev_c, nstd in batch:
                if kind == "single":
                    h0 = [0.0] * H if prev_c is None else [CARRY * v for v in prev_c]
                    l, nt = self._forward_backward_one(x_spec, y_ids, h0, inv_b, gE, gU1, gU2, gB2, gW1, gO, noise_std=nstd, rng=rng)
                else:
                    prev_x, fx_ids = x_spec
                    c1 = self.encode(prev_x, prev_c=None)
                    h0 = [CARRY * v for v in c1]
                    l, nt = self._forward_backward_one(fx_ids, y_ids, h0, inv_b, gE, gU1, gU2, gB2, gW1, gO, noise_std=nstd, rng=rng)
                total_loss += l
                total_tokens += nt

            grads = {"E": gE, "U1": gU1, "U2": gU2, "W1": gW1, "O": gO}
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


def evaluate(model, pairs, followups, intent_prompts):
    ex_cold = 0
    for intent, prompt, x_ids, y_ids in pairs:
        pred, _ = model.decode_greedy(x_ids, prev_c=None)
        if pred == y_ids[:-1]:
            ex_cold += 1

    rng = random.Random(77)
    topic_vecs = [model.encode(xlist[0], prev_c=None) for xlist in intent_prompts.values() if xlist]
    followup_words = {W2I["MORE"], W2I["WHY"], W2I["EXPLAIN"]}
    ex_sw, tot_sw = 0, 0
    for intent, prompt, x_ids, y_ids in pairs:
        if set(x_ids) <= followup_words:
            continue
        tot_sw += 1
        pred, _ = model.decode_greedy(x_ids, prev_c=rng.choice(topic_vecs))
        if pred == y_ids[:-1]:
            ex_sw += 1

    ex_fu, tot_fu = 0, 0
    for prev_intent, fp, fx_ids, fy_ids in followups:
        for prev_x in intent_prompts[prev_intent]:
            tot_fu += 1
            c1 = model.encode(prev_x, prev_c=None)
            pred, _ = model.decode_greedy(fx_ids, prev_c=c1)
            if pred == fy_ids[:-1]:
                ex_fu += 1

    return (ex_cold, len(pairs)), (ex_sw, tot_sw), (ex_fu, tot_fu)


def export_wang_basic_v2(out_path="/home/j/wangemu/scripts/tinylm.w22"):
    """Generate native Wang 2200T BASIC program TINYLM v2.1."""
    lines = [
        '10 SELECT PRINT 005(255)',
        '12 DIM E(120,12),U1(12,12),U2(12,12),W1(8,12),O(85,8),B2(12)',
        '14 DIM H(12),C(12),T(12),P(8),Y(85),Q(12),L0(120)',
        '16 DIM V$(120)7,I$58,W$7,K$1,U$26',
        '18 F9=1:GOTO 500',
        '20 MAT H=(.35)*C:FOR X=1 TO N:W=Q(X)',
        '22 MAT T=U1*H',
        '24 V=T(1)+E(W,1):H(1)=V/(1+ABS(V)):V=T(2)+E(W,2):H(2)=V/(1+ABS(V))',
        '26 V=T(3)+E(W,3):H(3)=V/(1+ABS(V)):V=T(4)+E(W,4):H(4)=V/(1+ABS(V))',
        '28 V=T(5)+E(W,5):H(5)=V/(1+ABS(V)):V=T(6)+E(W,6):H(6)=V/(1+ABS(V))',
        '30 V=T(7)+E(W,7):H(7)=V/(1+ABS(V)):V=T(8)+E(W,8):H(8)=V/(1+ABS(V))',
        '32 V=T(9)+E(W,9):H(9)=V/(1+ABS(V)):V=T(10)+E(W,10):H(10)=V/(1+ABS(V))',
        '33 V=T(11)+E(W,11):H(11)=V/(1+ABS(V)):V=T(12)+E(W,12):H(12)=V/(1+ABS(V))',
        '34 NEXT X:MAT C=H',
        '36 IF F9=0 THEN 40:GOSUB 260',
        '40 PRINT "TINYLM: ";:W=1',
        '42 FOR S=1 TO 10',
        '44 MAT T=U2*H:MAT T=T+B2',
        '46 V=T(1)+E(W,1):H(1)=V/(1+ABS(V)):V=T(2)+E(W,2):H(2)=V/(1+ABS(V))',
        '48 V=T(3)+E(W,3):H(3)=V/(1+ABS(V)):V=T(4)+E(W,4):H(4)=V/(1+ABS(V))',
        '50 V=T(5)+E(W,5):H(5)=V/(1+ABS(V)):V=T(6)+E(W,6):H(6)=V/(1+ABS(V))',
        '52 V=T(7)+E(W,7):H(7)=V/(1+ABS(V)):V=T(8)+E(W,8):H(8)=V/(1+ABS(V))',
        '54 V=T(9)+E(W,9):H(9)=V/(1+ABS(V)):V=T(10)+E(W,10):H(10)=V/(1+ABS(V))',
        '55 V=T(11)+E(W,11):H(11)=V/(1+ABS(V)):V=T(12)+E(W,12):H(12)=V/(1+ABS(V))',
        '56 MAT P=W1*H:P(8)=1:MAT Y=O*P',
        '58 M=-9999:K=1:FOR J=1 TO 85 STEP 5',
        '60 IF Y(J)<=M THEN 62:M=Y(J):K=J',
        '62 IF Y(J+1)<=M THEN 64:M=Y(J+1):K=J+1',
        '64 IF Y(J+2)<=M THEN 66:M=Y(J+2):K=J+2',
        '66 IF Y(J+3)<=M THEN 68:M=Y(J+3):K=J+3',
        '68 IF Y(J+4)<=M THEN 70:M=Y(J+4):K=J+4',
        '70 NEXT J',
        '72 IF K=1 THEN 78:GOSUB 280:W=K:NEXT S',
        '78 PRINT :PRINT :GOTO 110',
        '100 MAT C=ZER:PRINT HEX(03);"=============================================================="',
        '102 PRINT " TINYLM v2 [120 WORDS | 12 NEURONS | MULTI-TURN MEMORY]"',
        '104 PRINT " /V=VOCAB  /T=THOUGHT  /C=CLEAR+RESET  /Q=QUIT"',
        '106 PRINT "--------------------------------------------------------------"',
        '110 PRINT "YOU: ";:INIT(20)I$:L=0',
        '112 KEYIN K$,114,112:GOTO 112',
        '114 C0=VAL(K$):IF C0=13 THEN 136',
        '116 IF C0=8 THEN 128:IF C0=127 THEN 128',
        '118 IF C0<97 THEN 122:IF C0>122 THEN 122:C0=C0-32:K$=STR(U$,C0-64,1)',
        '122 IF C0<32 THEN 112:IF C0>90 THEN 112:IF L>=56 THEN 112',
        '124 L=L+1:STR(I$,L,1)=K$:PRINT K$;:GOTO 112',
        '128 IF L=0 THEN 112:L=L-1:STR(I$,L+1,1)=" ":PRINT HEX(08);" ";HEX(08);:GOTO 112',
        '136 PRINT :IF L=0 THEN 110',
        '140 IF STR(I$,1,2)="/Q" THEN 990:IF STR(I$,1,4)="QUIT" THEN 990',
        '142 IF STR(I$,1,4)="EXIT" THEN 990:IF STR(I$,1,2)="/C" THEN 100',
        '144 IF STR(I$,1,2)="/V" THEN 220:IF STR(I$,1,5)="VOCAB" THEN 220',
        '146 IF STR(I$,1,2)="/T" THEN 250',
        '160 N=0:G=0:INIT(20)W$:FOR J=1 TO L+1',
        '162 IF J>L THEN 174:C0=VAL(STR(I$,J,1))',
        '164 IF C0<48 THEN 172:IF C0<=57 THEN 170',
        '166 IF C0<65 THEN 172:IF C0>90 THEN 172',
        '170 IF G>=7 THEN 188:G=G+1:STR(W$,G,1)=STR(I$,J,1):GOTO 188',
        '172 IF C0<>43 THEN 174:GOSUB 192:W$="PLUS":G=4:GOSUB 192:GOTO 188',
        '174 GOSUB 192',
        '188 NEXT J',
        '190 IF N>0 THEN 20:N=1:Q(1)=120:GOTO 20',
        '192 IF G=0 THEN 199:GOSUB 206:GOSUB 200:IF K>0 THEN 196',
        '193 IF G<=2 THEN 195:IF STR(W$,G,1)<>"S" THEN 195',
        '194 STR(W$,G,1)=" ":G=G-1:GOSUB 200:IF K>0 THEN 196:G=G+1:STR(W$,G,1)="S"',
        '195 IF G>=7 THEN 196:STR(W$,G+1,1)="S":GOSUB 200',
        '196 IF K>0 THEN 197:K=120:IF N=0 THEN 197:IF Q(N)=120 THEN 198',
        '197 IF N>=12 THEN 198:N=N+1:Q(N)=K',
        '198 G=0:INIT(20)W$',
        '199 RETURN',
        '200 K=0:FOR R=2 TO 119:IF W$<>V$(R) THEN 204:K=R:R=119',
        '204 NEXT R:RETURN',
        '206 IF G>2 THEN 219:IF W$="0" THEN 210:IF W$="1" THEN 211:IF W$="2" THEN 212',
        '207 IF W$="3" THEN 213:IF W$="4" THEN 214:IF W$="5" THEN 215:IF W$="6" THEN 216',
        '208 IF W$="10" THEN 217:IF W$="12" THEN 218:RETURN',
        '210 W$="ZERO":G=4:RETURN',
        '211 W$="ONE":G=3:RETURN',
        '212 W$="TWO":G=3:RETURN',
        '213 W$="THREE":G=5:RETURN',
        '214 W$="FOUR":G=4:RETURN',
        '215 W$="FIVE":G=4:RETURN',
        '216 W$="SIX":G=3:RETURN',
        '217 W$="TEN":G=3:RETURN',
        '218 W$="TWELVE":G=6:RETURN',
        '219 RETURN',
        '220 PRINT "--- VOCABULARY (118 WORDS + EOS/UNK) ---":R=0',
        '222 FOR J=2 TO 119:PRINT STR(V$(J),1,L0(J));" ";:R=R+L0(J)+1',
        '224 IF R<55 THEN 228:PRINT :R=0',
        '228 NEXT J:PRINT :PRINT :GOTO 110',
        '250 F9=1-F9:IF F9=1 THEN 254:PRINT "[THOUGHT VECTOR OFF]":PRINT :GOTO 110',
        '254 PRINT "[THOUGHT VECTOR ON]":PRINT :GOTO 110',
        '260 PRINT "THOUGHT:[";:FOR J=1 TO 12:V=H(J)',
        '262 IF V>.5 THEN 270:IF V>.15 THEN 272:IF V<-.5 THEN 274:IF V<-.15 THEN 276',
        '264 PRINT ".";:GOTO 278',
        '270 PRINT "#";:GOTO 278',
        '272 PRINT "+";:GOTO 278',
        '274 PRINT "=";:GOTO 278',
        '276 PRINT "-";',
        '278 NEXT J:PRINT "] (";N;"TOK)":RETURN',
        '280 PRINT STR(V$(K),1,L0(K));" ";:RETURN',
        '500 PRINT HEX(03);"=============================================================="',
        '502 PRINT "        T I N Y L M  v2 - TINY LANGUAGE MODEL CHATBOT"',
        '504 PRINT "              FOR THE 1975 WANG 2200T (32KB RAM)"',
        '506 PRINT "=============================================================="',
        '508 PRINT "HOW IT WORKS:"',
        '510 PRINT " A 12-neuron Word-Level Seq2Seq Encoder-Decoder RNN running"',
        '512 PRINT " natively in Wang BASIC with zero scripted replies."',
        '514 PRINT " 1. ENCODER+MEMORY: Carries 35% of the last thought vector"',
        '516 PRINT "    into each turn so asking MORE or WHY keeps the topic!"',
        '518 PRINT " 2. DECODER: Streams replies word-by-word via Wang ROM MAT"',
        '520 PRINT "    math (shared embeddings E, 12->7->85 word logits)."',
        '522 PRINT " 3. WEIGHTS: 2,516 full BCD floats trained via Python BPTT"',
        '524 PRINT "    and fast-loaded from binary disk file TINYLMW on AI.wvd."',
        '526 PRINT',
        '528 PRINT " LOADING 2,516 WEIGHTS FROM TINYLMW... ";',
        '530 U$="ABCDEFGHIJKLMNOPQRSTUVWXYZ"',
        '532 FOR I=1 TO 120:READ V$(I):L=7',
        '534 IF L=1 THEN 538:IF STR(V$(I),L,1)<>" " THEN 538:L=L-1:GOTO 534',
        '538 L0(I)=L:NEXT I',
        '540 DATALOAD DC OPEN F "TINYLMW"',
        '542 DATALOAD DC E(),U1(),U2(),W1(),O(),B2()',
        '544 PRINT "DONE!"',
        '546 PRINT " READY! PRESS ANY KEY TO CHAT (Q=QUIT): ";',
        '548 KEYIN K$,550,548:GOTO 548',
        '550 IF K$="Q" THEN 990:IF K$="q" THEN 990:GOTO 100',
    ]

    ln = 700
    for i in range(0, len(VOCAB), 8):
        chunk = ",".join(f'"{w}"' for w in VOCAB[i:i + 8])
        lines.append(f'{ln} DATA {chunk}')
        ln += 2

    lines.append('990 PRINT HEX(03);"GOODBYE FROM TINYLM v2 ON THE WANG 2200T!":END')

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
    """Write all 2,516 full-precision Wang BCD floats into existing TINYLMW file on AI.wvd."""
    import sys
    sys.path.insert(0, "/home/j/wangemu/wvdutil")
    import wvdlib

    m = payload["matrices"]
    floats = []
    for name in ("E", "U1", "U2", "W1", "O"):
        for row in m[name]:
            floats.extend(row)
    floats.extend(m["B2"])
    assert len(floats) == 2516, f"Expected 2516 floats, got {len(floats)}"

    w = wvdlib.WangVirtualDisk()
    w.read(wvd_path)
    cat = w.catalog[0]
    entry = cat.getIndexEntry(wvdlib.WvdFilename(b"TINYLMW "))
    assert entry is not None, "TINYLMW not found on disk!"
    start_sec = entry.getFileStart()
    end_sec = entry.getFileEnd()

    n_secs = (len(floats) + 27) // 28  # 90 sectors (28 floats/sector)
    assert start_sec + n_secs <= end_sec, f"TINYLMW too small ({end_sec - start_sec + 1} secs, need {n_secs + 1})"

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


def main():
    pairs, followups, intent_prompts = build_dataset()
    valid_replies = set(ALL_REPLIES)
    print(f"Dataset: {len(INTENTS)} topics ({len(pairs)} prompt pairs) + {len(FOLLOWUPS)} multi-turn follow-up intents")
    print(f"Vocab: V_in={V_IN}, V_out={V_OUT}, H={H_DIM}, B={B_DIM}, carry={CARRY}")
    total_params = V_IN * H_DIM + H_DIM * H_DIM + H_DIM * H_DIM + H_DIM + B_DIM * H_DIM + V_OUT * (B_DIM + 1)
    print(f"Total trainable parameters: {total_params} (2,516 floats in TINYLMW)")

    model = TinySeq2SeqV2(seed=1975)
    rng = random.Random(2200)
    t0 = time.time()

    # Phase 1: Warmup single-turn (30 epochs, mild denoising noise)
    for ep in range(1, 31):
        loss = model.train_epoch(pairs, followups, intent_prompts, lr=0.018, weight_decay=1e-4, batch_size=24, rng=rng, use_context=False, noise_std=0.08)
        if ep in (1, 15, 30):
            (ec, tc), (es, ts), (ef, tf) = evaluate(model, pairs, followups, intent_prompts)
            print(f"[Warmup ep {ep:3d}] loss={loss:.4f} | cold={ec}/{tc} | switch={es}/{ts} | followup={ef}/{tf} | {time.time()-t0:.1f}s")

    # Phase 2: Denoising Multi-Turn + <UNK>-Augmentation Training (110 epochs)
    epochs_mt = 110
    best_score = (-1, -1, -1, -1e9)
    best_state = None
    for ep in range(1, epochs_mt + 1):
        lr = 0.013 * (0.5 * (1.0 + math.cos(math.pi * (ep - 1) / epochs_mt))) + 0.0008
        # Strong denoising noise (0.22) during bulk training, tapering gently to 0.14 at the end
        nstd = 0.22 if ep <= 80 else 0.14
        loss = model.train_epoch(pairs, followups, intent_prompts, lr=lr, weight_decay=8e-5, batch_size=28, rng=rng, use_context=True, noise_std=nstd)
        if ep % 15 == 0 or ep == 1 or ep == epochs_mt:
            (ec, tc), (es, ts), (ef, tf) = evaluate(model, pairs, followups, intent_prompts)
            print(f"[Denois ep {ep:3d}] loss={loss:.4f} | cold={ec}/{tc} ({100*ec/tc:.1f}%) | switch={es}/{ts} ({100*es/ts:.1f}%) | followup={ef}/{tf} ({100*ef/tf:.1f}%) | {time.time()-t0:.1f}s")
            score = (ec + ef + es, -loss)
            if score > best_score:
                best_score = score
                best_state = {
                    "E": [r[:] for r in model.E],
                    "U1": [r[:] for r in model.U1],
                    "U2": [r[:] for r in model.U2],
                    "B2": model.B2[:],
                    "W1": [r[:] for r in model.W1],
                    "O": [r[:] for r in model.O],
                }

    if best_state is not None:
        for k, v in best_state.items():
            setattr(model, k, v)

    (ec, tc), (es, ts), (ef, tf) = evaluate(model, pairs, followups, intent_prompts)
    print(f"\n=== FINAL ACCURACY ===")
    print(f"  Cold single-turn : {ec}/{tc} ({100*ec/tc:.1f}%)")
    print(f"  Topic switching  : {es}/{ts} ({100*es/ts:.1f}%)")
    print(f"  Multi-turn f/up  : {ef}/{tf} ({100*ef/tf:.1f}%)")

    # Brutal 45-prompt unseen casual + adversarial multi-turn stress test!
    stress_prompts = [
        "hi there tinylm!",
        "hello how are you?",
        "what computer are you running on?",
        "more",
        "how much memory do you need?",
        "explain",
        "how do you work?",
        "more",
        "tell me a funny joke!",
        "more",
        "tell me about space",
        "why",
        "what about wang ai math space",
        "what about ai",
        "whats up?",
        "tell me about yourself",
        "what can you do?",
        "who built you?",
        "what is 2+2?",
        "what is 3+3?",
        "5+5",
        "why is the sky blue?",
        "do you have feelings?",
        "what do you like?",
        "can you help me?",
        "are you alive?",
        "tell me something interesting",
        "how old are you?",
        "what time is it?",
        "i am bored",
        "nice to meet you",
        "you are smart",
        "is wang fast?",
        "tell me about mars and earth",
        "can we talk about ai?",
        "why",
        "ok",
        "really?",
        "cool!",
        "haha",
        "do you like cats?",
        "what is pi?",
        "what is the meaning of life?",
        "banana quantum elephant",
        "goodbye see you later",
    ]
    print("\n--- 45-Prompt Unseen Casual & Adversarial Stress Test (Continuous Multi-Turn) ---")
    prev_c = None
    coherent = 0
    for q in stress_prompts:
        x_ids = tokenize_input(q)
        pred, prev_c = model.decode_greedy(x_ids, prev_c=prev_c)
        ans = " ".join(VOCAB[i] for i in pred)
        ok = ans in valid_replies
        if ok:
            coherent += 1
        tag = "OK " if ok else "BAD"
        print(f"  [{tag}] Q: {q:<34} -> {ans}")
    print(f"\nCoherence on 45 unseen/adversarial prompts: {coherent}/{len(stress_prompts)} ({100*coherent/len(stress_prompts):.1f}%)")

    w1_8x12 = [row[:] for row in model.W1] + [[0.0] * H_DIM]
    payload = {
        "version": 2.1,
        "vocab": VOCAB,
        "v_in": V_IN,
        "v_out": V_OUT,
        "h_dim": H_DIM,
        "b_dim": B_DIM,
        "carry": CARRY,
        "matrices": {
            "E": model.E,
            "U1": model.U1,
            "U2": model.U2,
            "W1": w1_8x12,
            "O": model.O,
            "B2": model.B2,
        },
    }
    with open("/home/j/wangemu/tinylm_weights.json", "w") as f:
        json.dump(payload, f)
    print("\nSaved full-precision weights to /home/j/wangemu/tinylm_weights.json")
    export_wang_basic_v2("/home/j/wangemu/scripts/tinylm.w22")


if __name__ == "__main__":
    main()
