#!/usr/bin/env python3
"""
Train a tiny neural network to play Connect 4 for the Wang 2200T (NNECT4).

Architecture:
  Shared-weight 2-layer MLP evaluated across all legal columns in one MAT batch:
    Input X:  (7, 13)  - 12 incremental 4-window & positional features + 1 bias
    Hidden H: (7, 6)   - ReLU(X * W1)
    Output Y: (7, 1)   - H * W2  (higher score = better column)

  Total parameters: 13 * 6 + 6 * 1 = 84 weights (fits effortlessly in 32KB RAM
  and executes rapidly on a real 1x 1975 Wang 2200T!).

Training pipeline:
  1. Generate diverse board positions via teacher self-play, random playouts,
     and tactical situations.
  2. Label every legal move with a fast bitboard Alpha-Beta Minimax teacher
     (depth 5, with exact terminal win/loss detection + window heuristic).
  3. Train with Adam + listwise softmax cross-entropy + margin loss.
  4. Run DAgger (Dataset Aggregation): play the trained NN against the teacher
     and against heuristic opponents, harvest mistakes, relabel with teacher,
     and fine-tune!
  5. Quantize weights to 2 decimal places, verify playing strength, and export
     Wang 2200T DATA statements + JSON weights.
"""

import json
import math
import random
import time

# ---------------------------------------------------------------------------
# Connect 4 geometry: 6 rows (1..6, 1=top, 6=bottom), 7 cols (1..7)
# Cell index k = (r - 1) * 7 + c   (1..42, 1-indexed to match Wang 2200T BASIC)
# ---------------------------------------------------------------------------

ROWS = 6
COLS = 7

def build_windows():
    """Build the 69 four-cell winning windows (1-indexed cells 1..42)."""
    windows = []
    # Horizontal (24)
    for r in range(1, 7):
        for c in range(1, 5):
            windows.append([(r - 1) * 7 + (c + d) for d in range(4)])
    # Vertical (21)
    for r in range(1, 4):
        for c in range(1, 8):
            windows.append([(r - 1 + d) * 7 + c for d in range(4)])
    # Diagonal down-right \ (12)
    for r in range(1, 4):
        for c in range(1, 5):
            windows.append([(r - 1 + d) * 7 + (c + d) for d in range(4)])
    # Diagonal down-left / (12)
    for r in range(1, 4):
        for c in range(4, 8):
            windows.append([(r - 1 + d) * 7 + (c - d) for d in range(4)])
    assert len(windows) == 69

    # cell_to_wins[k] for k in 1..42: list of 0-based window indices 0..68
    cell_to_wins = [[] for _ in range(43)]
    for wi, cells in enumerate(windows):
        for k in cells:
            cell_to_wins[k].append(wi)
    return windows, cell_to_wins

WINDOWS, CELL_TO_WINS = build_windows()

# Bitboard layout for super-fast Alpha-Beta teacher:
# Standard 7-bit-per-column layout (bit index = col * 7 + bottom_row_0_to_5)
# where col in 0..6, bottom_row 0 = bottom (r=6), 5 = top (r=1), bit 6 = sentinel 0.
def has_won_bb(bb):
    # Horizontal (stride 7)
    m = bb & (bb >> 7)
    if m & (m >> 14):
        return True
    # Vertical (stride 1)
    m = bb & (bb >> 1)
    if m & (m >> 2):
        return True
    # Diagonal / (stride 8)
    m = bb & (bb >> 8)
    if m & (m >> 16):
        return True
    # Diagonal \ (stride 6)
    m = bb & (bb >> 6)
    if m & (m >> 12):
        return True
    return False

# Precompute bitboard masks for all 69 windows
WIN_MASKS = []
for cells in WINDOWS:
    mask = 0
    for k in cells:
        r = (k - 1) // 7 + 1  # 1..6 (1=top, 6=bottom)
        c = (k - 1) % 7       # 0..6
        br = 6 - r            # 0=bottom, 5=top
        mask |= 1 << (c * 7 + br)
    WIN_MASKS.append(mask)

CENTER_MASK = 0
for br in range(6):
    CENTER_MASK |= 1 << (3 * 7 + br)

NEAR_CENTER_MASK = 0
for c in (2, 4):
    for br in range(6):
        NEAR_CENTER_MASK |= 1 << (c * 7 + br)


class Board:
    """Connect 4 board supporting both window-count features and bitboard search."""
    __slots__ = ("heights", "m_cnt", "o_cnt", "bb_p1", "bb_p2", "moves")

    def __init__(self):
        # heights[c] for c in 1..7: next landing row (6=bottom down to 1=top, 0=full)
        self.heights = [0, 6, 6, 6, 6, 6, 6, 6]
        # Window counts from Player +1 and Player -1 perspectives
        self.m_cnt = [0] * 69  # Player +1 count in each window
        self.o_cnt = [0] * 69  # Player -1 count in each window
        self.bb_p1 = 0
        self.bb_p2 = 0
        self.moves = 0

    def clone(self):
        b = Board()
        b.heights = self.heights[:]
        b.m_cnt = self.m_cnt[:]
        b.o_cnt = self.o_cnt[:]
        b.bb_p1 = self.bb_p1
        b.bb_p2 = self.bb_p2
        b.moves = self.moves
        return b

    def legal_cols(self):
        return [c for c in range(1, 8) if self.heights[c] >= 1]

    def drop(self, col, player):
        """Drop a piece for player (+1 or -1) in col (1..7). Returns True if this wins."""
        r = self.heights[col]
        assert r >= 1
        self.heights[col] = r - 1
        k = (r - 1) * 7 + col
        won = False
        if player == 1:
            for w in CELL_TO_WINS[k]:
                nv = self.m_cnt[w] + 1
                self.m_cnt[w] = nv
                if nv == 4:
                    won = True
            self.bb_p1 |= 1 << ((col - 1) * 7 + (6 - r))
        else:
            for w in CELL_TO_WINS[k]:
                nv = self.o_cnt[w] + 1
                self.o_cnt[w] = nv
                if nv == 4:
                    won = True
            self.bb_p2 |= 1 << ((col - 1) * 7 + (6 - r))
        self.moves += 1
        return won

    def undo(self, col, player):
        r = self.heights[col] + 1
        self.heights[col] = r
        k = (r - 1) * 7 + col
        if player == 1:
            for w in CELL_TO_WINS[k]:
                self.m_cnt[w] -= 1
            self.bb_p1 ^= 1 << ((col - 1) * 7 + (6 - r))
        else:
            for w in CELL_TO_WINS[k]:
                self.o_cnt[w] -= 1
            self.bb_p2 ^= 1 << ((col - 1) * 7 + (6 - r))
        self.moves -= 1

    def extract_features(self, player):
        """
        Extract the EXACT (7, 13) feature matrix for `player` (+1 or -1) to move,
        matching Wang 2200T's incremental X(7, 13) table bit-for-bit!
          0..3:  live AI 3, 2, 1, 0-stone windows through (r, c)
          4..6:  live Opp 3, 2, 1-stone windows through (r, c)
          7..8:  live Opp 3-stone / AI 3-stone windows through (r-1, c)
          9..11: col_dist, row_norm, row_parity
          12:    bias (1.0)
        """
        me = self.m_cnt if player == 1 else self.o_cnt
        opp = self.o_cnt if player == 1 else self.m_cnt

        X = [[0.0] * 13 for _ in range(7)]
        for c in range(1, 8):
            r = self.heights[c]
            if r < 1:
                continue
            row = X[c - 1]
            k = (r - 1) * 7 + c
            row[9] = abs(c - 4) / 3.0
            row[10] = (6 - r) / 5.0
            row[11] = float(r % 2)
            row[12] = 1.0

            for w in CELL_TO_WINS[k]:
                mw = me[w]
                ow = opp[w]
                if ow == 0:
                    row[3 - mw] += 1.0
                elif mw == 0:
                    row[7 - ow] += 1.0

            if r >= 2:
                k_up = k - 7
                for w in CELL_TO_WINS[k_up]:
                    mw = me[w]
                    ow = opp[w]
                    if ow == 0 and mw == 3:
                        row[8] += 1.0
                    elif mw == 0 and ow == 3:
                        row[7] += 1.0

        return X


# ---------------------------------------------------------------------------
# Fast Bitboard Alpha-Beta Minimax Teacher
# ---------------------------------------------------------------------------

COL_ORDER = (3, 2, 4, 1, 5, 0, 6)  # 0-based columns, center first

def eval_bb(my_bb, opp_bb):
    """Fast Connect 4 heuristic evaluation from my_bb's perspective."""
    score = (my_bb & CENTER_MASK).bit_count() * 4 - (opp_bb & CENTER_MASK).bit_count() * 4
    score += (my_bb & NEAR_CENTER_MASK).bit_count() * 2 - (opp_bb & NEAR_CENTER_MASK).bit_count() * 2
    for mask in WIN_MASKS:
        m = my_bb & mask
        o = opp_bb & mask
        if o == 0 and m != 0:
            c = m.bit_count()
            if c == 3:
                score += 18
            elif c == 2:
                score += 4
        elif m == 0 and o != 0:
            c = o.bit_count()
            if c == 3:
                score -= 20
            elif c == 2:
                score -= 4
    return score

def alphabeta(my_bb, opp_bb, heights0, depth, alpha, beta, moves_left):
    """Negamax with alpha-beta pruning. heights0[c] is 0..6 (# pieces in col c)."""
    if moves_left == 0:
        return 0
    # Immediate winning move check
    for c in COL_ORDER:
        h = heights0[c]
        if h < 6:
            nb = my_bb | (1 << (c * 7 + h))
            if has_won_bb(nb):
                return 10000 + depth * 100
    if depth == 0:
        return eval_bb(my_bb, opp_bb)

    best = -100000
    for c in COL_ORDER:
        h = heights0[c]
        if h < 6:
            heights0[c] = h + 1
            nb = my_bb | (1 << (c * 7 + h))
            val = -alphabeta(opp_bb, nb, heights0, depth - 1, -beta, -alpha, moves_left - 1)
            heights0[c] = h
            if val > best:
                best = val
            if val > alpha:
                alpha = val
                if alpha >= beta:
                    break
    return best

def teacher_score_moves(board, player, depth=4):
    """Return dict {col_1_to_7: score} for all legal columns using alpha-beta."""
    my_bb = board.bb_p1 if player == 1 else board.bb_p2
    opp_bb = board.bb_p2 if player == 1 else board.bb_p1
    heights0 = [6 - board.heights[c] for c in range(1, 8)]
    moves_left = 42 - board.moves
    scores = {}
    for c in range(7):
        h = heights0[c]
        if h >= 6:
            continue
        nb = my_bb | (1 << (c * 7 + h))
        if has_won_bb(nb):
            scores[c + 1] = 10000 + (depth + 1) * 100
        elif moves_left == 1:
            scores[c + 1] = 0
        else:
            heights0[c] = h + 1
            val = -alphabeta(opp_bb, nb, heights0, depth - 1, -100000, 100000, moves_left - 1)
            heights0[c] = h
            scores[c + 1] = val
    return scores


# ---------------------------------------------------------------------------
# Tiny 2-Layer MLP: 15 -> H -> 1 (pure Python with Adam optimizer)
# ---------------------------------------------------------------------------

class TinyConnect4NN:
    def __init__(self, in_dim=15, hidden_dim=12, seed=42):
        rng = random.Random(seed)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        s1 = math.sqrt(2.0 / in_dim)
        s2 = math.sqrt(2.0 / hidden_dim)
        self.W1 = [[rng.gauss(0, s1) for _ in range(hidden_dim)] for _ in range(in_dim)]
        self.W2 = [rng.gauss(0, s2) for _ in range(hidden_dim)]

        # Adam state
        self.mW1 = [[0.0] * hidden_dim for _ in range(in_dim)]
        self.vW1 = [[0.0] * hidden_dim for _ in range(in_dim)]
        self.mW2 = [0.0] * hidden_dim
        self.vW2 = [0.0] * hidden_dim
        self.t = 0

    def forward_batch(self, X, legal_cols):
        """Forward pass on legal columns. Returns (scores_list, hidden_list)."""
        W1 = self.W1
        W2 = self.W2
        H = self.hidden_dim
        D = self.in_dim
        scores = []
        hiddens = []
        for c in legal_cols:
            row = X[c - 1]
            h = [0.0] * H
            for j in range(H):
                acc = 0.0
                for i in range(D):
                    v = row[i]
                    if v != 0.0:
                        acc += v * W1[i][j]
                h[j] = acc if acc > 0.0 else 0.0
            y = 0.0
            for j in range(H):
                y += h[j] * W2[j]
            scores.append(y)
            hiddens.append(h)
        return scores, hiddens

    def choose_move(self, board, player, deterministic=True):
        legal = board.legal_cols()
        X = board.extract_features(player)
        scores, _ = self.forward_batch(X, legal)
        best_i = 0
        best_s = scores[0]
        for i in range(1, len(legal)):
            if scores[i] > best_s:
                best_s = scores[i]
                best_i = i
        return legal[best_i], scores

    def quantize_copy(self, decimals=2):
        q = TinyConnect4NN(self.in_dim, self.hidden_dim)
        q.W1 = [[round(v, decimals) for v in row] for row in self.W1]
        q.W2 = [round(v, decimals) for v in self.W2]
        return q

    def train_epoch(self, dataset, lr=0.005, batch_size=32, l2=1e-4, rng=None):
        if rng is None:
            rng = random.Random(0)
        order = list(range(len(dataset)))
        rng.shuffle(order)

        H = self.hidden_dim
        D = self.in_dim
        total_loss = 0.0
        correct = 0
        total = 0

        for start in range(0, len(order), batch_size):
            batch_idx = order[start:start + batch_size]
            gW1 = [[0.0] * H for _ in range(D)]
            gW2 = [0.0] * H
            bs = len(batch_idx)

            for idx in batch_idx:
                X, legal, target_probs, best_set, teacher_vals = dataset[idx]
                scores, hiddens = self.forward_batch(X, legal)

                # Softmax over legal moves
                m = max(scores)
                exps = [math.exp(s - m) for s in scores]
                se = sum(exps)
                probs = [e / se for e in exps]

                # Accuracy: did argmax pick one of the optimal teacher moves?
                pred_i = max(range(len(legal)), key=lambda i: scores[i])
                if legal[pred_i] in best_set:
                    correct += 1
                total += 1

                # Cross-entropy loss with soft teacher distribution
                for i in range(len(legal)):
                    if target_probs[i] > 1e-9:
                        total_loss -= target_probs[i] * math.log(max(probs[i], 1e-12))

                # Gradient of CE wrt scores: (probs[i] - target_probs[i])
                # Plus tiered pairwise margin penalty for tactical hierarchy:
                #   immediate win (v>=9000) > safe/block (|v|<5000) > forced loss (v<=-5000)
                dscores = [probs[i] - target_probs[i] for i in range(len(legal))]
                max_tv = max(teacher_vals)
                best_idx = max(range(len(legal)), key=lambda i: teacher_vals[i])
                for i in range(len(legal)):
                    gap = max_tv - teacher_vals[i]
                    if max_tv >= 9000 and teacher_vals[i] < 9000:
                        # Must prefer immediate win over everything (even blocking!)
                        margin = 4.0
                        diff = margin - (scores[best_idx] - scores[i])
                        if diff > 0:
                            total_loss += 1.2 * diff
                            dscores[best_idx] -= 1.2
                            dscores[i] += 1.2
                    elif gap >= 4000:
                        # Must prefer non-losing move (e.g. block / safe) over forced loss
                        margin = 4.0
                        diff = margin - (scores[best_idx] - scores[i])
                        if diff > 0:
                            total_loss += 1.0 * diff
                            dscores[best_idx] -= 1.0
                            dscores[i] += 1.0
                    elif gap >= 15:
                        # Clearly stronger strategic/fork move
                        margin = 1.0
                        diff = margin - (scores[best_idx] - scores[i])
                        if diff > 0:
                            total_loss += 0.25 * diff
                            dscores[best_idx] -= 0.25
                            dscores[i] += 0.25

                # Backprop through W2 and ReLU and W1
                for i, c in enumerate(legal):
                    ds = dscores[i]
                    if ds == 0.0:
                        continue
                    h = hiddens[i]
                    row = X[c - 1]
                    for j in range(H):
                        hj = h[j]
                        if hj > 0.0:
                            gW2[j] += ds * hj
                            dh = ds * self.W2[j]
                            for f in range(D):
                                vf = row[f]
                                if vf != 0.0:
                                    gW1[f][j] += dh * vf

            # Adam update
            self.t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            bc1 = 1.0 - b1 ** self.t
            bc2 = 1.0 - b2 ** self.t
            inv_bs = 1.0 / bs

            for j in range(H):
                g = gW2[j] * inv_bs + l2 * self.W2[j]
                self.mW2[j] = b1 * self.mW2[j] + (1 - b1) * g
                self.vW2[j] = b2 * self.vW2[j] + (1 - b2) * g * g
                mh = self.mW2[j] / bc1
                vh = self.vW2[j] / bc2
                self.W2[j] -= lr * mh / (math.sqrt(vh) + eps)

            for f in range(D):
                for j in range(H):
                    g = gW1[f][j] * inv_bs + l2 * self.W1[f][j]
                    self.mW1[f][j] = b1 * self.mW1[f][j] + (1 - b1) * g
                    self.vW1[f][j] = b2 * self.vW1[f][j] + (1 - b2) * g * g
                    mh = self.mW1[f][j] / bc1
                    vh = self.vW1[f][j] / bc2
                    self.W1[f][j] -= lr * mh / (math.sqrt(vh) + eps)

        return total_loss / max(total, 1), correct / max(total, 1)


# ---------------------------------------------------------------------------
# Dataset Generation & Evaluation
# ---------------------------------------------------------------------------

def make_sample(board, player, depth=4):
    legal = board.legal_cols()
    if len(legal) <= 1:
        return None
    scores_dict = teacher_score_moves(board, player, depth=depth)
    vals = [scores_dict[c] for c in legal]
    max_v = max(vals)

    # Tolerance for near-optimal moves in accuracy metric
    tol = 3 if abs(max_v) < 5000 else 0
    best_set = {c for c, v in zip(legal, vals) if v >= max_v - tol}

    # Soft target distribution over legal moves
    # Scale tactical win/loss scores strongly, positional scores sharply
    scaled = []
    for v in vals:
        if v >= 5000:
            scaled.append(16.0 + (v - 10000) * 0.002)
        elif v <= -5000:
            scaled.append(-16.0 + (v + 10000) * 0.002)
        else:
            scaled.append(v / 5.0)
    ms = max(scaled)
    exps = [math.exp(max(s - ms, -30.0)) for s in scaled]
    se = sum(exps)
    probs = [e / se for e in exps]

    X = board.extract_features(player)
    return (X, legal, probs, best_set, vals)


def heuristic_1ply_move(board, player, rng):
    """Simple tactical opponent: takes wins, blocks losses, else random."""
    legal = board.legal_cols()
    # Win check
    for c in legal:
        won = board.drop(c, player)
        board.undo(c, player)
        if won:
            return c
    # Block check
    for c in legal:
        won = board.drop(c, -player)
        board.undo(c, -player)
        if won:
            return c
    return rng.choice(legal)


def generate_positions(num_games, rng, nn=None, teacher_depth=4):
    """Generate diverse board positions and label with Alpha-Beta teacher."""
    samples = []
    seen = set()

    for g in range(num_games):
        b = Board()
        player = 1
        # Mix game styles:
        # 0: noisy teacher vs noisy teacher
        # 1: random opening + teacher
        # 2: NN (if provided) vs noisy teacher (DAgger!)
        # 3: NN (if provided) vs 1-ply tactical
        if nn is not None and g % 3 != 0:
            mode = 2 if (g % 2 == 0) else 3
        else:
            mode = g % 2

        rand_plies = rng.randint(0, 6) if mode == 1 else rng.randint(0, 2)

        for ply in range(42):
            legal = b.legal_cols()
            if not legal:
                break

            # Record position if not seen before
            key = (b.bb_p1, b.bb_p2, player)
            if len(legal) > 1 and key not in seen:
                # Sample almost all positions in DAgger mode, ~75% in initial games
                if nn is not None or rng.random() < 0.75:
                    seen.add(key)
                    s = make_sample(b, player, depth=teacher_depth)
                    if s is not None:
                        samples.append(s)

            # Pick move to advance game
            if ply < rand_plies:
                col = rng.choice(legal)
            elif mode == 2:
                if (player == 1 and g % 2 == 0) or (player == -1 and g % 2 == 1):
                    if rng.random() < 0.12:
                        col = rng.choice(legal)
                    else:
                        col, _ = nn.choose_move(b, player)
                else:
                    sc = teacher_score_moves(b, player, depth=3)
                    best_v = max(sc.values())
                    cands = [c for c, v in sc.items() if v >= best_v - 6]
                    col = rng.choice(cands)
            elif mode == 3:
                if player == 1:
                    col, _ = nn.choose_move(b, player)
                else:
                    col = heuristic_1ply_move(b, player, rng)
            else:
                if rng.random() < 0.25:
                    col = rng.choice(legal)
                else:
                    sc = teacher_score_moves(b, player, depth=2)
                    best_v = max(sc.values())
                    cands = [c for c, v in sc.items() if v >= best_v - 8]
                    col = rng.choice(cands)

            won = b.drop(col, player)
            if won:
                break
            player = -player

    return samples


def play_match(nn, opponent_fn, num_games=40, seed=123):
    """Play num_games (half as P1, half as P2). Returns (wins, draws, losses)."""
    rng = random.Random(seed)
    w = d = l = 0
    for g in range(num_games):
        b = Board()
        nn_side = 1 if g % 2 == 0 else -1
        player = 1
        winner = 0
        for _ in range(42):
            legal = b.legal_cols()
            if not legal:
                break
            if player == nn_side:
                col, _ = nn.choose_move(b, player)
            else:
                col = opponent_fn(b, player, rng)
            if b.drop(col, player):
                winner = player
                break
            player = -player
        if winner == nn_side:
            w += 1
        elif winner == 0:
            d += 1
        else:
            l += 1
    return w, d, l


def make_ab_opponent(depth):
    def opp(board, player, rng):
        sc = teacher_score_moves(board, player, depth=depth)
        best_v = max(sc.values())
        cands = [c for c, v in sc.items() if v >= best_v - 2]
        return rng.choice(cands)
    return opp


def generate_tactical_edge_cases(rng, count=200):
    """Synthesize critical tactical positions (simultaneous win+block, forks, etc.)."""
    samples = []
    attempts = 0
    while len(samples) < count and attempts < count * 40:
        attempts += 1
        b = Board()
        player = 1
        # Play random moves until someone has a 3-in-a-row threat or both do
        n_plies = rng.randint(6, 22)
        ended = False
        for _ in range(n_plies):
            legal = b.legal_cols()
            if not legal:
                ended = True
                break
            c = rng.choice(legal)
            if b.drop(c, player):
                b.undo(c, player)
                # Try picking a non-winning move so threat stays live!
                non_win = []
                for c2 in legal:
                    if not b.drop(c2, player):
                        non_win.append(c2)
                    b.undo(c2, player)
                if not non_win:
                    ended = True
                    break
                b.drop(rng.choice(non_win), player)
            player = -player
        if ended or len(b.legal_cols()) < 2:
            continue
        X = b.extract_features(player)
        legal = b.legal_cols()
        has_win = any(X[c - 1][0] > 0 for c in legal)
        has_blk = any(X[c - 1][4] > 0 for c in legal)
        has_blunder = any(X[c - 1][7] > 0 for c in legal)
        # Keep especially informative tactical conflicts
        if (has_win and has_blk) or (has_blk and has_blunder) or (has_win and has_blunder):
            s = make_sample(b, player, depth=4)
            if s is not None:
                samples.append(s)
    return samples


def main():
    t0 = time.time()
    rng = random.Random(2026)

    print("=== Generating initial Connect 4 training positions (Alpha-Beta depth 4) ===")
    train_data = generate_positions(num_games=180, rng=rng, nn=None, teacher_depth=4)
    tact_data = generate_tactical_edge_cases(rng, count=250)
    train_data.extend(tact_data)
    val_data = generate_positions(num_games=30, rng=random.Random(999), nn=None, teacher_depth=4)
    print(f"Initial dataset: {len(train_data)} train ({len(tact_data)} tactical), {len(val_data)} val ({time.time()-t0:.1f}s)")

    nn = TinyConnect4NN(in_dim=13, hidden_dim=6, seed=42)

    print("\n=== Phase 1: Initial Training (40 epochs) ===")
    for ep in range(1, 41):
        lr = 0.015 if ep <= 15 else (0.006 if ep <= 28 else 0.002)
        loss, acc = nn.train_epoch(train_data, lr=lr, batch_size=32, l2=1e-4, rng=rng)
        if ep in (1, 10, 25, 40):
            vc = sum(
                1 for X, legal, _, best_set, _ in val_data
                if legal[max(range(len(legal)), key=lambda i: nn.forward_batch(X, legal)[0][i])] in best_set
            )
            print(f"  Epoch {ep:2d}: loss={loss:.4f}  train_acc={acc*100:.1f}%  val_acc={vc/len(val_data)*100:.1f}%")

    # DAgger Round 1: harvest positions from NN games and label with depth-5 teacher!
    print("\n=== Phase 2: DAgger Round 1 (depth 5 teacher) ===")
    dagger1 = generate_positions(num_games=130, rng=rng, nn=nn, teacher_depth=5)
    train_data.extend(dagger1)
    print(f"Total train samples: {len(train_data)} ({time.time()-t0:.1f}s)")
    for ep in range(1, 36):
        lr = 0.008 if ep <= 14 else (0.003 if ep <= 26 else 0.001)
        loss, acc = nn.train_epoch(train_data, lr=lr, batch_size=32, l2=1e-4, rng=rng)
        if ep in (1, 15, 35):
            vc = sum(
                1 for X, legal, _, best_set, _ in val_data
                if legal[max(range(len(legal)), key=lambda i: nn.forward_batch(X, legal)[0][i])] in best_set
            )
            print(f"  DAgger1 Ep {ep:2d}: loss={loss:.4f}  train_acc={acc*100:.1f}%  val_acc={vc/len(val_data)*100:.1f}%")

    # DAgger Round 2: harvest positions from stronger NN games
    print("\n=== Phase 3: DAgger Round 2 (depth 5 teacher) ===")
    dagger2 = generate_positions(num_games=90, rng=rng, nn=nn, teacher_depth=5)
    train_data.extend(dagger2)
    print(f"Total train samples: {len(train_data)} ({time.time()-t0:.1f}s)")
    for ep in range(1, 31):
        lr = 0.004 if ep <= 12 else (0.0015 if ep <= 22 else 0.0005)
        loss, acc = nn.train_epoch(train_data, lr=lr, batch_size=32, l2=1e-4, rng=rng)
        if ep in (1, 15, 30):
            vc = sum(
                1 for X, legal, _, best_set, _ in val_data
                if legal[max(range(len(legal)), key=lambda i: nn.forward_batch(X, legal)[0][i])] in best_set
            )
            print(f"  DAgger2 Ep {ep:2d}: loss={loss:.4f}  train_acc={acc*100:.1f}%  val_acc={vc/len(val_data)*100:.1f}%")

    # Quantize to 2 decimal places for compact Wang 2200T DATA statements
    qnn = nn.quantize_copy(decimals=2)

    print("\n=== Evaluation (Quantized 2-decimal weights!) ===")
    for name, opp, ng in [
        ("Random", lambda b, p, r: r.choice(b.legal_cols()), 50),
        ("1-Ply Tactical", heuristic_1ply_move, 50),
        ("2-Ply Minimax", make_ab_opponent(2), 40),
        ("3-Ply Minimax", make_ab_opponent(3), 30),
        ("4-Ply Minimax", make_ab_opponent(4), 20),
    ]:
        w, d, l = play_match(qnn, opp, num_games=ng)
        print(f"  vs {name:15s}: W={w:2d}  D={d:2d}  L={l:2d}  ({(w + 0.5*d)/ng*100:5.1f}%)")

    # Tactical sanity checks: immediate win, immediate block, win vs block, avoid blunder-above
    print("\n=== Tactical Sanity Checks ===")
    b = Board()
    for _ in range(3):
        b.drop(4, 1); b.drop(2, -1)
    col, sc = qnn.choose_move(b, 1)
    print(f"  Win(4) vs Block(2) -> NN picked col {col} (scores={[round(x,2) for x in sc]})")

    b = Board()
    b.drop(2, -1); b.drop(7, 1)
    b.drop(3, -1); b.drop(7, 1)
    b.drop(4, -1)
    col, sc = qnn.choose_move(b, 1)
    print(f"  Horizontal block in col 1 or 5 -> NN picked col {col} (scores={[round(x,2) for x in sc]})")

    b = Board()
    b.drop(1, -1); b.drop(2, 1); b.drop(3, -1); b.drop(5, 1)
    b.drop(1, -1); b.drop(2, -1); b.drop(3, -1)
    col, sc = qnn.choose_move(b, 1)
    print(f"  Avoid blunder col 4 -> NN picked col {col} (scores={[round(x,2) for x in sc]})")

    b = Board()
    col, sc = qnn.choose_move(b, 1)
    print(f"  Empty board opening -> NN picked col {col} (scores={[round(x,2) for x in sc]})")

    # Save weights JSON
    out = {
        "in_dim": qnn.in_dim,
        "hidden_dim": qnn.hidden_dim,
        "W1": qnn.W1,
        "W2": qnn.W2,
    }
    with open("/home/j/wangemu/nnect4_weights.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved quantized weights to /home/j/wangemu/nnect4_weights.json (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
