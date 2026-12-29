// RustChess - a small UCI chess engine.
//
// Board: bitboards + mailbox, copy-make (Board is Copy, no undo stack).
// Sliders: classical ray attacks (first blocker via trailing/leading zeros).
// Search: iterative deepening, aspiration windows, PVS, transposition table,
//         null move, reverse futility, LMR, killers, history, quiescence.
// Eval:   tapered material + PST, mobility, bishop pair, pawn structure.

use std::io::{self, BufRead};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;
#[cfg(not(target_arch="wasm32"))]
use std::time::Instant;

type BB = u64;

const WHITE: usize = 0;
const BLACK: usize = 1;

const PAWN: usize = 0;
const KNIGHT: usize = 1;
const BISHOP: usize = 2;
const ROOK: usize = 3;
const QUEEN: usize = 4;
const KING: usize = 5;

const EMPTY: u8 = 12;
const NO_SQ: u8 = 64;

const INF: i32 = 32000;
const MATE: i32 = 31000;
const MATE_BOUND: i32 = 30000;
const MAX_PLY: usize = 128;

const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[inline]
fn pop(b: &mut BB) -> usize {
    let s = b.trailing_zeros() as usize;
    *b &= *b - 1;
    s
}

// ============================================================
//  MOVE
// ============================================================
const F_CAP: u8 = 1;
const F_EP: u8 = 2;
const F_CASTLE: u8 = 4;
const F_DOUBLE: u8 = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct Move {
    from: u8,
    to: u8,
    promo: u8, // 0 = none, otherwise KNIGHT..QUEEN
    flags: u8,
}

impl Move {
    const NULL: Move = Move { from: 0, to: 0, promo: 0, flags: 0 };

    fn new(from: usize, to: usize, promo: usize, flags: u8) -> Move {
        Move { from: from as u8, to: to as u8, promo: promo as u8, flags }
    }
    fn is_null(self) -> bool { self.from == self.to }
    fn is_cap(self) -> bool { self.flags & F_CAP != 0 }
    fn is_quiet(self) -> bool { self.flags & F_CAP == 0 && self.promo == 0 }

    fn uci(self) -> String {
        if self.is_null() { return "0000".to_string(); }
        let mut s = sq_name(self.from as usize);
        s.push_str(&sq_name(self.to as usize));
        if self.promo != 0 { s.push(b" nbrq"[self.promo as usize] as char); }
        s
    }
}

fn sq_name(sq: usize) -> String {
    format!("{}{}", (b'a' + (sq % 8) as u8) as char, (b'1' + (sq / 8) as u8) as char)
}

fn parse_sq(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) { return None; }
    Some(((b[1] - b'1') * 8 + (b[0] - b'a')) as usize)
}

// ============================================================
//  ATTACK TABLES (compile time)
// ============================================================
const fn leaper_table(d: [(i32, i32); 8]) -> [BB; 64] {
    let mut t = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq % 8) as i32;
        let r = (sq / 8) as i32;
        let mut i = 0;
        while i < 8 {
            let nf = f + d[i].0;
            let nr = r + d[i].1;
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 { t[sq] |= 1u64 << (nr * 8 + nf); }
            i += 1;
        }
        sq += 1;
    }
    t
}

static KNIGHT_ATT: [BB; 64] =
    leaper_table([(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]);
static KING_ATT: [BB; 64] =
    leaper_table([(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]);

const fn pawn_table() -> [[BB; 64]; 2] {
    let mut t = [[0u64; 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        let f = sq % 8;
        let r = sq / 8;
        if r < 7 {
            if f > 0 { t[WHITE][sq] |= 1u64 << (sq + 7); }
            if f < 7 { t[WHITE][sq] |= 1u64 << (sq + 9); }
        }
        if r > 0 {
            if f > 0 { t[BLACK][sq] |= 1u64 << (sq - 9); }
            if f < 7 { t[BLACK][sq] |= 1u64 << (sq - 7); }
        }
        sq += 1;
    }
    t
}
static PAWN_ATT: [[BB; 64]; 2] = pawn_table();

// Directions 0..3 increase the square index (blocker = lowest bit),
// directions 4..7 decrease it (blocker = highest bit).
// 0:N 1:NE 2:E 3:NW 4:S 5:SW 6:W 7:SE
const DIRS: [(i32, i32); 8] = [(0, 1), (1, 1), (1, 0), (-1, 1), (0, -1), (-1, -1), (-1, 0), (1, -1)];

const fn ray_table() -> [[BB; 64]; 8] {
    let mut t = [[0u64; 64]; 8];
    let mut d = 0;
    while d < 8 {
        let mut sq = 0;
        while sq < 64 {
            let mut f = (sq % 8) as i32 + DIRS[d].0;
            let mut r = (sq / 8) as i32 + DIRS[d].1;
            while f >= 0 && f < 8 && r >= 0 && r < 8 {
                t[d][sq] |= 1u64 << (r * 8 + f);
                f += DIRS[d].0;
                r += DIRS[d].1;
            }
            sq += 1;
        }
        d += 1;
    }
    t
}
static RAYS: [[BB; 64]; 8] = ray_table();

#[inline]
fn ray(d: usize, sq: usize, occ: BB) -> BB {
    let r = RAYS[d][sq];
    let blockers = r & occ;
    if blockers == 0 { return r; }
    let b = if d < 4 { blockers.trailing_zeros() } else { 63 - blockers.leading_zeros() } as usize;
    r ^ RAYS[d][b]
}

#[inline]
fn rook_att(sq: usize, occ: BB) -> BB { ray(0, sq, occ) | ray(2, sq, occ) | ray(4, sq, occ) | ray(6, sq, occ) }
#[inline]
fn bishop_att(sq: usize, occ: BB) -> BB { ray(1, sq, occ) | ray(3, sq, occ) | ray(5, sq, occ) | ray(7, sq, occ) }

const FILE_A: BB = 0x0101_0101_0101_0101;

const fn passed_table() -> [[BB; 64]; 2] {
    let mut t = [[0u64; 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq % 8) as i32;
        let r = (sq / 8) as i32;
        let mut df = -1;
        while df <= 1 {
            let nf = f + df;
            if nf >= 0 && nf < 8 {
                let mut nr = r + 1;
                while nr < 8 { t[WHITE][sq] |= 1u64 << (nr * 8 + nf); nr += 1; }
                let mut nr = r - 1;
                while nr >= 0 { t[BLACK][sq] |= 1u64 << (nr * 8 + nf); nr -= 1; }
            }
            df += 1;
        }
        sq += 1;
    }
    t
}
static PASSED_MASK: [[BB; 64]; 2] = passed_table();

// Castling rights: bit0 = K, bit1 = Q, bit2 = k, bit3 = q
const fn castle_mask() -> [u8; 64] {
    let mut t = [0xFu8; 64];
    t[0] = !2 & 0xF;
    t[7] = !1 & 0xF;
    t[4] = !3 & 0xF;
    t[56] = !8 & 0xF;
    t[63] = !4 & 0xF;
    t[60] = !12 & 0xF;
    t
}
static CASTLE_MASK: [u8; 64] = castle_mask();

// ============================================================
//  ZOBRIST (compile time, splitmix64)
// ============================================================
struct Zobrist {
    piece: [[u64; 64]; 12],
    castle: [u64; 16],
    ep: [u64; 8],
    side: u64,
}

const fn splitmix(state: u64) -> (u64, u64) {
    let s = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (s, z ^ (z >> 31))
}

const fn make_zobrist() -> Zobrist {
    let mut z = Zobrist { piece: [[0; 64]; 12], castle: [0; 16], ep: [0; 8], side: 0 };
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    let mut p = 0;
    while p < 12 {
        let mut sq = 0;
        while sq < 64 {
            let (ns, v) = splitmix(s);
            s = ns;
            z.piece[p][sq] = v;
            sq += 1;
        }
        p += 1;
    }
    let mut i = 0;
    while i < 16 { let (ns, v) = splitmix(s); s = ns; z.castle[i] = v; i += 1; }
    let mut i = 0;
    while i < 8 { let (ns, v) = splitmix(s); s = ns; z.ep[i] = v; i += 1; }
    let (_, v) = splitmix(s);
    z.side = v;
    z
}
static ZOB: Zobrist = make_zobrist();

// ============================================================
//  BOARD
// ============================================================
#[derive(Clone, Copy)]
struct Board {
    bb: [[BB; 6]; 2],
    occ: [BB; 2],
    mail: [u8; 64], // color * 6 + piece, or EMPTY
    stm: usize,
    cr: u8,
    ep: u8,
    hmc: u16,
    fmn: u16,
    hash: u64,
}

impl Board {
    fn empty() -> Board {
        Board { bb: [[0; 6]; 2], occ: [0; 2], mail: [EMPTY; 64], stm: WHITE, cr: 0, ep: NO_SQ, hmc: 0, fmn: 1, hash: 0 }
    }

    fn startpos() -> Board { Board::from_fen(START_FEN).unwrap() }

    #[inline]
    fn put(&mut self, c: usize, p: usize, sq: usize) {
        let m = 1u64 << sq;
        self.bb[c][p] |= m;
        self.occ[c] |= m;
        self.mail[sq] = (c * 6 + p) as u8;
        self.hash ^= ZOB.piece[c * 6 + p][sq];
    }

    #[inline]
    fn remove(&mut self, c: usize, p: usize, sq: usize) {
        let m = 1u64 << sq;
        self.bb[c][p] &= !m;
        self.occ[c] &= !m;
        self.mail[sq] = EMPTY;
        self.hash ^= ZOB.piece[c * 6 + p][sq];
    }

    #[inline]
    fn all(&self) -> BB { self.occ[0] | self.occ[1] }

    #[inline]
    fn king_sq(&self, c: usize) -> usize { self.bb[c][KING].trailing_zeros() as usize }

    fn from_fen(fen: &str) -> Option<Board> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 { return None; }
        let mut b = Board::empty();

        let (mut rank, mut file) = (7i32, 0i32);
        for ch in parts[0].chars() {
            match ch {
                '/' => { rank -= 1; file = 0; }
                '1'..='8' => file += ch as i32 - '0' as i32,
                _ => {
                    let p = match ch.to_ascii_lowercase() {
                        'p' => PAWN, 'n' => KNIGHT, 'b' => BISHOP,
                        'r' => ROOK, 'q' => QUEEN, 'k' => KING,
                        _ => return None,
                    };
                    let c = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                    if !(0..8).contains(&file) || !(0..8).contains(&rank) { return None; }
                    b.put(c, p, (rank * 8 + file) as usize);
                    file += 1;
                }
            }
        }
        if b.bb[WHITE][KING].count_ones() != 1 || b.bb[BLACK][KING].count_ones() != 1 { return None; }

        b.stm = if parts[1] == "b" { BLACK } else { WHITE };
        for ch in parts[2].chars() {
            match ch { 'K' => b.cr |= 1, 'Q' => b.cr |= 2, 'k' => b.cr |= 4, 'q' => b.cr |= 8, _ => {} }
        }
        // Only keep rights whose king and rook are actually in place.
        if b.mail[4] != KING as u8 { b.cr &= !3; }
        if b.mail[7] != ROOK as u8 { b.cr &= !1; }
        if b.mail[0] != ROOK as u8 { b.cr &= !2; }
        if b.mail[60] != (6 + KING) as u8 { b.cr &= !12; }
        if b.mail[63] != (6 + ROOK) as u8 { b.cr &= !4; }
        if b.mail[56] != (6 + ROOK) as u8 { b.cr &= !8; }

        if let Some(ep) = parse_sq(parts[3]) {
            // Same rule as make_move: only an en-passant square that can be taken counts.
            if PAWN_ATT[b.stm ^ 1][ep] & b.bb[b.stm][PAWN] != 0 {
                b.ep = ep as u8;
                b.hash ^= ZOB.ep[ep % 8];
            }
        }
        b.hmc = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        b.fmn = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        b.hash ^= ZOB.castle[b.cr as usize];
        if b.stm == BLACK { b.hash ^= ZOB.side; }
        Some(b)
    }

    fn to_fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut e = 0u8;
            for f in 0..8 {
                let v = self.mail[r * 8 + f];
                if v == EMPTY { e += 1; continue; }
                if e > 0 { s.push((b'0' + e) as char); e = 0; }
                s.push(b"PNBRQKpnbrqk"[v as usize] as char);
            }
            if e > 0 { s.push((b'0' + e) as char); }
            if r > 0 { s.push('/'); }
        }
        s.push_str(if self.stm == WHITE { " w " } else { " b " });
        if self.cr == 0 { s.push('-'); }
        for (bit, ch) in [(1, 'K'), (2, 'Q'), (4, 'k'), (8, 'q')] {
            if self.cr & bit != 0 { s.push(ch); }
        }
        s.push(' ');
        if self.ep == NO_SQ { s.push('-'); } else { s.push_str(&sq_name(self.ep as usize)); }
        format!("{} {} {}", s, self.hmc, self.fmn)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn compute_hash(&self) -> u64 {
        let mut h = 0;
        for sq in 0..64 {
            if self.mail[sq] != EMPTY { h ^= ZOB.piece[self.mail[sq] as usize][sq]; }
        }
        h ^= ZOB.castle[self.cr as usize];
        if self.ep != NO_SQ { h ^= ZOB.ep[(self.ep % 8) as usize]; }
        if self.stm == BLACK { h ^= ZOB.side; }
        h
    }

    fn attacked(&self, sq: usize, by: usize) -> bool {
        let b = &self.bb[by];
        let all = self.all();
        PAWN_ATT[by ^ 1][sq] & b[PAWN] != 0
            || KNIGHT_ATT[sq] & b[KNIGHT] != 0
            || KING_ATT[sq] & b[KING] != 0
            || bishop_att(sq, all) & (b[BISHOP] | b[QUEEN]) != 0
            || rook_att(sq, all) & (b[ROOK] | b[QUEEN]) != 0
    }

    #[inline]
    fn in_check(&self, c: usize) -> bool { self.attacked(self.king_sq(c), c ^ 1) }

    /// Pseudo-legal moves. With `caps_only`, only captures and queen promotions.
    fn gen_moves(&self, mv: &mut Vec<Move>, caps_only: bool) {
        let us = self.stm;
        let them = us ^ 1;
        let own = self.occ[us];
        let opp = self.occ[them];
        let all = own | opp;
        let targets = if caps_only { opp } else { !own };

        // Pawns
        let (promo_rank, start_rank) = if us == WHITE { (7, 1) } else { (0, 6) };
        let mut pawns = self.bb[us][PAWN];
        while pawns != 0 {
            let from = pop(&mut pawns);
            let fwd = if us == WHITE { from + 8 } else { from - 8 };
            if self.mail[fwd] == EMPTY {
                if fwd / 8 == promo_rank {
                    push_promos(mv, from, fwd, 0, caps_only);
                } else if !caps_only {
                    mv.push(Move::new(from, fwd, 0, 0));
                    if from / 8 == start_rank {
                        let f2 = if us == WHITE { from + 16 } else { from - 16 };
                        if self.mail[f2] == EMPTY { mv.push(Move::new(from, f2, 0, F_DOUBLE)); }
                    }
                }
            }
            let mut caps = PAWN_ATT[us][from] & opp;
            while caps != 0 {
                let to = pop(&mut caps);
                if to / 8 == promo_rank { push_promos(mv, from, to, F_CAP, caps_only); }
                else { mv.push(Move::new(from, to, 0, F_CAP)); }
            }
            if self.ep != NO_SQ && PAWN_ATT[us][from] & (1u64 << self.ep) != 0 {
                mv.push(Move::new(from, self.ep as usize, 0, F_CAP | F_EP));
            }
        }

        // Pieces
        for p in KNIGHT..=KING {
            let mut pcs = self.bb[us][p];
            while pcs != 0 {
                let from = pop(&mut pcs);
                let att = match p {
                    KNIGHT => KNIGHT_ATT[from],
                    BISHOP => bishop_att(from, all),
                    ROOK => rook_att(from, all),
                    QUEEN => bishop_att(from, all) | rook_att(from, all),
                    _ => KING_ATT[from],
                };
                let mut t = att & targets;
                while t != 0 {
                    let to = pop(&mut t);
                    let flags = if opp & (1u64 << to) != 0 { F_CAP } else { 0 };
                    mv.push(Move::new(from, to, 0, flags));
                }
            }
        }

        // Castling (the destination square is also re-checked by make_move)
        if !caps_only {
            let (k_right, q_right, base) = if us == WHITE { (1u8, 2u8, 0) } else { (4u8, 8u8, 56) };
            let k_empty = 0x60u64 << base; // f, g
            let q_empty = 0x0Eu64 << base; // b, c, d
            if self.cr & k_right != 0 && all & k_empty == 0
                && !self.attacked(base + 4, them) && !self.attacked(base + 5, them)
            {
                mv.push(Move::new(base + 4, base + 6, 0, F_CASTLE));
            }
            if self.cr & q_right != 0 && all & q_empty == 0
                && !self.attacked(base + 4, them) && !self.attacked(base + 3, them)
            {
                mv.push(Move::new(base + 4, base + 2, 0, F_CASTLE));
            }
        }
    }

    fn gen_legal(&self) -> Vec<Move> {
        let mut mv = Vec::with_capacity(64);
        self.gen_moves(&mut mv, false);
        mv.retain(|&m| { let mut b = *self; b.make_move(m) });
        mv
    }

    /// Plays a pseudo-legal move. Returns false if it leaves the mover's king in check
    /// (the board is then garbage and must be thrown away).
    fn make_move(&mut self, m: Move) -> bool {
        let us = self.stm;
        let them = us ^ 1;
        let from = m.from as usize;
        let to = m.to as usize;
        let p = (self.mail[from] % 6) as usize;

        if self.ep != NO_SQ { self.hash ^= ZOB.ep[(self.ep % 8) as usize]; }
        self.hash ^= ZOB.castle[self.cr as usize];
        self.hmc += 1;

        if m.flags & F_EP != 0 {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            self.remove(them, PAWN, cap_sq);
        } else if self.mail[to] != EMPTY {
            let cp = (self.mail[to] % 6) as usize;
            self.remove(them, cp, to);
            self.hmc = 0;
        }

        self.remove(us, p, from);
        self.put(us, if m.promo != 0 { m.promo as usize } else { p }, to);
        if p == PAWN { self.hmc = 0; }

        if m.flags & F_CASTLE != 0 {
            let (rf, rt) = if to > from { (from + 3, from + 1) } else { (from - 4, from - 1) };
            self.remove(us, ROOK, rf);
            self.put(us, ROOK, rt);
        }

        self.ep = NO_SQ;
        if m.flags & F_DOUBLE != 0 {
            let ep = (from + to) / 2;
            if PAWN_ATT[us][ep] & self.bb[them][PAWN] != 0 {
                self.ep = ep as u8;
                self.hash ^= ZOB.ep[ep % 8];
            }
        }

        self.cr &= CASTLE_MASK[from] & CASTLE_MASK[to];
        self.hash ^= ZOB.castle[self.cr as usize];

        if us == BLACK { self.fmn += 1; }
        self.stm = them;
        self.hash ^= ZOB.side;

        !self.in_check(us)
    }

    fn make_null(&mut self) {
        if self.ep != NO_SQ { self.hash ^= ZOB.ep[(self.ep % 8) as usize]; }
        self.ep = NO_SQ;
        self.stm ^= 1;
        self.hash ^= ZOB.side;
        self.hmc = 0; // repetition scan must not reach across a null move
    }

    fn parse_uci(&self, s: &str) -> Option<Move> {
        self.gen_legal().into_iter().find(|m| m.uci() == s)
    }

    fn has_non_pawn(&self, c: usize) -> bool {
        self.bb[c][KNIGHT] | self.bb[c][BISHOP] | self.bb[c][ROOK] | self.bb[c][QUEEN] != 0
    }

    fn insufficient_material(&self) -> bool {
        for c in 0..2 {
            if self.bb[c][PAWN] | self.bb[c][ROOK] | self.bb[c][QUEEN] != 0 { return false; }
        }
        let minors = |c: usize| (self.bb[c][KNIGHT] | self.bb[c][BISHOP]).count_ones();
        if minors(WHITE) + minors(BLACK) <= 1 { return true; }
        if self.bb[WHITE][KNIGHT] | self.bb[BLACK][KNIGHT] != 0 { return false; }
        let bishops = self.bb[WHITE][BISHOP] | self.bb[BLACK][BISHOP];
        let dark: u64 = 0xaa55aa55aa55aa55;
        bishops & dark == 0 || bishops & !dark == 0
    }
}

fn push_promos(mv: &mut Vec<Move>, from: usize, to: usize, flags: u8, queen_only: bool) {
    mv.push(Move::new(from, to, QUEEN, flags));
    if !queen_only {
        for p in [KNIGHT, ROOK, BISHOP] { mv.push(Move::new(from, to, p, flags)); }
    }
}

// ============================================================
//  EVALUATION
// ============================================================
const VAL: [i32; 6] = [100, 320, 330, 500, 900, 0];
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
const MOB_MG: [i32; 6] = [0, 4, 4, 2, 1, 0];
const MOB_EG: [i32; 6] = [0, 4, 4, 4, 2, 0];
const PASSED_MG: [i32; 8] = [0, 5, 10, 15, 25, 40, 60, 0];
const PASSED_EG: [i32; 8] = [0, 10, 20, 35, 60, 100, 150, 0];

// Tables are written from White's view with a8 first (as you would draw the board).
// White piece on square sq uses index sq ^ 56, black piece uses sq.
#[rustfmt::skip]
const PST: [[i32; 64]; 6] = [
    [ 0,  0,  0,  0,  0,  0,  0,  0,
     50, 50, 50, 50, 50, 50, 50, 50,
     10, 10, 20, 30, 30, 20, 10, 10,
      5,  5, 10, 25, 25, 10,  5,  5,
      0,  0,  0, 20, 20,  0,  0,  0,
      5, -5,-10,  0,  0,-10, -5,  5,
      5, 10, 10,-20,-20, 10, 10,  5,
      0,  0,  0,  0,  0,  0,  0,  0],
    [-50,-40,-30,-30,-30,-30,-40,-50,
     -40,-20,  0,  0,  0,  0,-20,-40,
     -30,  0, 10, 15, 15, 10,  0,-30,
     -30,  5, 15, 20, 20, 15,  5,-30,
     -30,  0, 15, 20, 20, 15,  0,-30,
     -30,  5, 10, 15, 15, 10,  5,-30,
     -40,-20,  0,  5,  5,  0,-20,-40,
     -50,-40,-30,-30,-30,-30,-40,-50],
    [-20,-10,-10,-10,-10,-10,-10,-20,
     -10,  0,  0,  0,  0,  0,  0,-10,
     -10,  0,  5, 10, 10,  5,  0,-10,
     -10,  5,  5, 10, 10,  5,  5,-10,
     -10,  0, 10, 10, 10, 10,  0,-10,
     -10, 10, 10, 10, 10, 10, 10,-10,
     -10,  5,  0,  0,  0,  0,  5,-10,
     -20,-10,-10,-10,-10,-10,-10,-20],
    [ 0,  0,  0,  0,  0,  0,  0,  0,
      5, 10, 10, 10, 10, 10, 10,  5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      0,  0,  0,  5,  5,  0,  0,  0],
    [-20,-10,-10, -5, -5,-10,-10,-20,
     -10,  0,  0,  0,  0,  0,  0,-10,
     -10,  0,  5,  5,  5,  5,  0,-10,
      -5,  0,  5,  5,  5,  5,  0, -5,
       0,  0,  5,  5,  5,  5,  0, -5,
     -10,  5,  5,  5,  5,  5,  0,-10,
     -10,  0,  5,  0,  0,  0,  0,-10,
     -20,-10,-10, -5, -5,-10,-10,-20],
    // King, middlegame
    [-30,-40,-40,-50,-50,-40,-40,-30,
     -30,-40,-40,-50,-50,-40,-40,-30,
     -30,-40,-40,-50,-50,-40,-40,-30,
     -30,-40,-40,-50,-50,-40,-40,-30,
     -20,-30,-30,-40,-40,-30,-30,-20,
     -10,-20,-20,-20,-20,-20,-20,-10,
      20, 20,  0,  0,  0,  0, 20, 20,
      20, 30, 10,  0,  0, 10, 30, 20],
];

#[rustfmt::skip]
const KING_EG: [i32; 64] = [
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50,
];

/// Static evaluation in centipawns from the side to move's point of view.
fn evaluate(b: &Board) -> i32 {
    let mut mg = [0i32; 2];
    let mut eg = [0i32; 2];
    let mut phase = 0;
    let all = b.all();

    for c in 0..2 {
        for p in 0..6 {
            let mut pcs = b.bb[c][p];
            while pcs != 0 {
                let sq = pop(&mut pcs);
                let idx = if c == WHITE { sq ^ 56 } else { sq };
                mg[c] += VAL[p] + PST[p][idx];
                eg[c] += VAL[p] + if p == KING { KING_EG[idx] } else { PST[p][idx] };
                phase += PHASE[p];

                let att = match p {
                    KNIGHT => KNIGHT_ATT[sq],
                    BISHOP => bishop_att(sq, all),
                    ROOK => rook_att(sq, all),
                    QUEEN => bishop_att(sq, all) | rook_att(sq, all),
                    _ => 0,
                };
                let mob = (att & !b.occ[c]).count_ones() as i32;
                mg[c] += mob * MOB_MG[p];
                eg[c] += mob * MOB_EG[p];
            }
        }

        if b.bb[c][BISHOP].count_ones() >= 2 { mg[c] += 30; eg[c] += 50; }

        // Pawn structure
        let own = b.bb[c][PAWN];
        let opp = b.bb[c ^ 1][PAWN];
        for f in 0..8 {
            let file = FILE_A << f;
            let n = (own & file).count_ones() as i32;
            if n == 0 { continue; }
            if n > 1 { mg[c] -= 10 * (n - 1); eg[c] -= 20 * (n - 1); }
            let adj = (if f > 0 { file >> 1 } else { 0 }) | (if f < 7 { file << 1 } else { 0 });
            if own & adj == 0 { mg[c] -= 15 * n; eg[c] -= 15 * n; }
        }
        let mut pw = own;
        while pw != 0 {
            let sq = pop(&mut pw);
            if PASSED_MASK[c][sq] & opp == 0 {
                let rel = if c == WHITE { sq / 8 } else { 7 - sq / 8 };
                mg[c] += PASSED_MG[rel];
                eg[c] += PASSED_EG[rel];
            }
        }
    }

    let phase = phase.min(24);
    let score = ((mg[0] - mg[1]) * phase + (eg[0] - eg[1]) * (24 - phase)) / 24;
    if b.stm == WHITE { score } else { -score }
}

// ============================================================
//  SEARCH
// ============================================================
const TT_EXACT: u8 = 0;
const TT_LOWER: u8 = 1;
const TT_UPPER: u8 = 2;

#[derive(Clone, Copy, Default)]
struct TTEntry {
    key: u64,
    mv: Move,
    score: i32,
    depth: i8,
    flag: u8,
}

#[derive(Default, Clone, Copy)]
struct Limits {
    wtime: Option<u64>,
    btime: Option<u64>,
    winc: u64,
    binc: u64,
    movestogo: Option<u64>,
    movetime: Option<u64>,
    depth: Option<i32>,
    nodes: Option<u64>,
    infinite: bool,
}

struct Searcher {
    tt: Vec<TTEntry>,
    killers: [[Move; 2]; MAX_PLY],
    history: [[[i32; 64]; 64]; 2],
    pv: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    lmr: [[i32; 64]; 64],
    hist: Vec<u64>, // hashes of all positions so far, current one last
    nodes: u64,
    start: Instant,
    hard_ms: u64,
    node_limit: u64,
    stop: Arc<AtomicBool>,
    stopped: bool,
}

fn score_to_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND { s + ply as i32 } else if s <= -MATE_BOUND { s - ply as i32 } else { s }
}
fn score_from_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND { s - ply as i32 } else if s <= -MATE_BOUND { s + ply as i32 } else { s }
}

fn pick_next(moves: &mut [Move], scores: &mut [i32], i: usize) {
    let mut best = i;
    for j in i + 1..moves.len() {
        if scores[j] > scores[best] { best = j; }
    }
    moves.swap(i, best);
    scores.swap(i, best);
}

impl Searcher {
    fn new(hash_mb: usize, stop: Arc<AtomicBool>) -> Box<Searcher> {
        let mut lmr = [[0i32; 64]; 64];
        for (d, row) in lmr.iter_mut().enumerate().skip(1) {
            for (m, v) in row.iter_mut().enumerate().skip(1) {
                *v = (0.75 + (d as f64).ln() * (m as f64).ln() / 2.25) as i32;
            }
        }
        let mut s = Box::new(Searcher {
            tt: Vec::new(),
            killers: [[Move::NULL; 2]; MAX_PLY],
            history: [[[0; 64]; 64]; 2],
            pv: [[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            lmr,
            hist: Vec::new(),
            nodes: 0,
            start: Instant::now(),
            hard_ms: u64::MAX,
            node_limit: u64::MAX,
            stop,
            stopped: false,
        });
        s.resize_tt(hash_mb);
        s
    }

    fn resize_tt(&mut self, mb: usize) {
        let want = mb.max(1) * 1024 * 1024 / std::mem::size_of::<TTEntry>();
        let mut n = 1usize;
        while n * 2 <= want { n *= 2; }
        self.tt = vec![TTEntry::default(); n];
    }

    fn clear(&mut self) {
        self.tt.iter_mut().for_each(|e| *e = TTEntry::default());
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.history = [[[0; 64]; 64]; 2];
    }

    fn probe(&self, key: u64) -> Option<TTEntry> {
        let e = self.tt[key as usize & (self.tt.len() - 1)];
        if e.key == key { Some(e) } else { None }
    }

    fn store(&mut self, key: u64, mv: Move, score: i32, depth: i32, flag: u8) {
        let idx = key as usize & (self.tt.len() - 1);
        let e = &mut self.tt[idx];
        if e.key != key || depth >= e.depth as i32 || flag == TT_EXACT {
            let mv = if mv.is_null() && e.key == key { e.mv } else { mv };
            *e = TTEntry { key, mv, score, depth: depth.clamp(-1, 127) as i8, flag };
        }
    }

    fn elapsed_ms(&self) -> u64 { self.start.elapsed().as_millis() as u64 }

    fn check_stop(&mut self) {
        if self.nodes & 2047 == 0
            && (self.stop.load(Ordering::Relaxed) || self.elapsed_ms() >= self.hard_ms || self.nodes >= self.node_limit)
        {
            self.stopped = true;
        }
    }

    fn is_repetition(&self, b: &Board) -> bool {
        let n = self.hist.len();
        let lim = (b.hmc as usize).min(n.saturating_sub(1));
        let mut i = 4; // a repetition needs at least 4 plies
        while i <= lim {
            if self.hist[n - 1 - i] == b.hash { return true; }
            i += 2;
        }
        false
    }

    fn score_move(&self, b: &Board, m: Move, tt_move: Move, ply: usize) -> i32 {
        if m == tt_move { return 2_000_000; }
        if m.is_cap() {
            let victim = if m.flags & F_EP != 0 { PAWN } else { (b.mail[m.to as usize] % 6) as usize };
            let attacker = (b.mail[m.from as usize] % 6) as usize;
            return 1_000_000 + VAL[victim] * 10 - VAL[attacker] / 10 + if m.promo == QUEEN as u8 { 9000 } else { 0 };
        }
        if m.promo == QUEEN as u8 { return 950_000; }
        if m == self.killers[ply][0] { return 900_000; }
        if m == self.killers[ply][1] { return 800_000; }
        self.history[b.stm][m.from as usize][m.to as usize]
    }

    fn update_pv(&mut self, ply: usize, m: Move) {
        self.pv[ply][ply] = m;
        let child_len = self.pv_len[ply + 1];
        for k in ply + 1..child_len {
            self.pv[ply][k] = self.pv[ply + 1][k];
        }
        self.pv_len[ply] = child_len.max(ply + 1);
    }

    fn negamax(&mut self, b: &Board, mut depth: i32, mut alpha: i32, mut beta: i32, ply: usize, do_null: bool) -> i32 {
        self.pv_len[ply] = ply;
        self.check_stop();
        if self.stopped { return 0; }

        let in_check = b.in_check(b.stm);
        if ply > 0 {
            if b.hmc >= 100 || b.insufficient_material() || self.is_repetition(b) { return 0; }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta { return alpha; }
        }
        if ply >= MAX_PLY - 1 { return evaluate(b); }
        if in_check { depth += 1; }
        if depth <= 0 { return self.qsearch(b, alpha, beta, ply); }

        self.nodes += 1;
        let pv_node = beta - alpha > 1;

        let mut tt_move = Move::NULL;
        if let Some(e) = self.probe(b.hash) {
            tt_move = e.mv;
            if !pv_node && e.depth as i32 >= depth {
                let s = score_from_tt(e.score, ply);
                match e.flag {
                    TT_EXACT => return s,
                    TT_LOWER if s >= beta => return s,
                    TT_UPPER if s <= alpha => return s,
                    _ => {}
                }
            }
        }

        let static_eval = if in_check { -INF } else { evaluate(b) };

        if !pv_node && !in_check && beta.abs() < MATE_BOUND {
            // Reverse futility pruning
            if depth <= 6 && static_eval - 80 * depth >= beta { return static_eval; }

            // Null move pruning
            if do_null && depth >= 3 && static_eval >= beta && b.has_non_pawn(b.stm) {
                let mut nb = *b;
                nb.make_null();
                self.hist.push(nb.hash);
                let r = 3 + depth / 6;
                let s = -self.negamax(&nb, depth - 1 - r, -beta, -beta + 1, ply + 1, false);
                self.hist.pop();
                if self.stopped { return 0; }
                if s >= beta { return if s >= MATE_BOUND { beta } else { s }; }
            }
        }

        let mut moves = Vec::with_capacity(64);
        b.gen_moves(&mut moves, false);
        let mut scores: Vec<i32> = moves.iter().map(|&m| self.score_move(b, m, tt_move, ply)).collect();

        let orig_alpha = alpha;
        let mut best = -INF;
        let mut best_move = Move::NULL;
        let mut legal = 0;

        for i in 0..moves.len() {
            pick_next(&mut moves, &mut scores, i);
            let m = moves[i];
            let mut nb = *b;
            if !nb.make_move(m) { continue; }
            legal += 1;

            self.hist.push(nb.hash);
            let mut s;
            if legal == 1 {
                s = -self.negamax(&nb, depth - 1, -beta, -alpha, ply + 1, true);
            } else {
                let mut r = 0;
                if depth >= 3 && legal > 3 && m.is_quiet() && !in_check {
                    r = self.lmr[(depth as usize).min(63)][legal.min(63)];
                    if pv_node { r -= 1; }
                    if nb.in_check(nb.stm) { r -= 1; }
                    r = r.clamp(0, depth - 2);
                }
                s = -self.negamax(&nb, depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
                if s > alpha && r > 0 {
                    s = -self.negamax(&nb, depth - 1, -alpha - 1, -alpha, ply + 1, true);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(&nb, depth - 1, -beta, -alpha, ply + 1, true);
                }
            }
            self.hist.pop();
            if self.stopped { return 0; }

            if s > best {
                best = s;
                best_move = m;
                if s > alpha {
                    alpha = s;
                    self.update_pv(ply, m);
                    if s >= beta {
                        if m.is_quiet() {
                            if self.killers[ply][0] != m {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = m;
                            }
                            let h = &mut self.history[b.stm][m.from as usize][m.to as usize];
                            *h += depth * depth;
                            if *h > 400_000 {
                                for side in self.history.iter_mut() {
                                    for row in side.iter_mut() { for v in row.iter_mut() { *v /= 2; } }
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }

        if legal == 0 { return if in_check { -MATE + ply as i32 } else { 0 }; }

        let flag = if best >= beta { TT_LOWER } else if alpha > orig_alpha { TT_EXACT } else { TT_UPPER };
        self.store(b.hash, best_move, score_to_tt(best, ply), depth, flag);
        best
    }

    fn qsearch(&mut self, b: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.pv_len[ply] = ply;
        self.nodes += 1;
        self.check_stop();
        if self.stopped { return 0; }
        if ply >= MAX_PLY - 1 { return evaluate(b); }

        // In check: search all evasions (no stand pat), so mates are seen.
        let in_check = b.in_check(b.stm);
        let mut best = -INF;
        if !in_check {
            let stand_pat = evaluate(b);
            if stand_pat >= beta { return stand_pat; }
            if stand_pat > alpha { alpha = stand_pat; }
            best = stand_pat;
        }

        let mut moves = Vec::with_capacity(32);
        b.gen_moves(&mut moves, !in_check);
        let mut scores: Vec<i32> = moves.iter().map(|&m| self.score_move(b, m, Move::NULL, ply)).collect();
        let mut legal = 0;

        for i in 0..moves.len() {
            pick_next(&mut moves, &mut scores, i);
            let m = moves[i];

            // Delta pruning: even winning this piece cannot raise alpha.
            if !in_check && m.promo == 0 && m.flags & F_EP == 0 {
                let victim = (b.mail[m.to as usize] % 6) as usize;
                if best + VAL[victim] + 200 < alpha { continue; }
            }

            let mut nb = *b;
            if !nb.make_move(m) { continue; }
            legal += 1;
            let s = -self.qsearch(&nb, -beta, -alpha, ply + 1);
            if self.stopped { return 0; }
            if s > best {
                best = s;
                if s > alpha {
                    alpha = s;
                    self.update_pv(ply, m);
                    if s >= beta { break; }
                }
            }
        }

        if in_check && legal == 0 { return -MATE + ply as i32; }
        best
    }

    /// Runs a full search and prints `info` lines and `bestmove`.
    fn go(&mut self, root: &Board, lim: Limits) -> Move {
        self.start = Instant::now();
        self.nodes = 0;
        self.stopped = false;
        self.node_limit = lim.nodes.unwrap_or(u64::MAX);

        let (my_time, my_inc) = if root.stm == WHITE { (lim.wtime, lim.winc) } else { (lim.btime, lim.binc) };
        let (soft_ms, hard_ms) = if let Some(mt) = lim.movetime {
            (mt, mt)
        } else if let (Some(t), false) = (my_time, lim.infinite) {
            let mtg = lim.movestogo.unwrap_or(30).clamp(1, 50);
            let base = t / mtg + my_inc * 3 / 4;
            let hard = (base * 3).min(t / 2).max(10).min(t.saturating_sub(30).max(1));
            (base.min(hard), hard)
        } else {
            (u64::MAX, u64::MAX)
        };
        self.hard_ms = hard_ms;
        let max_depth = lim.depth.unwrap_or(MAX_PLY as i32 - 1).clamp(1, MAX_PLY as i32 - 1);

        let legal = root.gen_legal();
        let mut best_move = legal.first().copied().unwrap_or(Move::NULL);
        let mut prev_score = 0;

        if legal.len() > 1 {
            for depth in 1..=max_depth {
                let mut delta = 25;
                let (mut alpha, mut beta) = if depth >= 5 { (prev_score - delta, prev_score + delta) } else { (-INF, INF) };
                let score = loop {
                    let s = self.negamax(root, depth, alpha, beta, 0, true);
                    if self.stopped { break s; }
                    if s <= alpha { alpha = (s - delta).max(-INF); }
                    else if s >= beta { beta = (s + delta).min(INF); }
                    else { break s; }
                    delta *= 2;
                };
                if self.stopped { break; }

                prev_score = score;
                if !self.pv[0][0].is_null() { best_move = self.pv[0][0]; }

                let ms = self.elapsed_ms();
                let score_str = if score.abs() >= MATE_BOUND {
                    let n = (MATE - score.abs() + 1) / 2;
                    format!("mate {}", if score > 0 { n } else { -n })
                } else {
                    format!("cp {}", score)
                };
                let pv: Vec<String> = self.pv[0][..self.pv_len[0]].iter().map(|m| m.uci()).collect();
                println!(
                    "info depth {} score {} nodes {} nps {} time {} pv {}",
                    depth, score_str, self.nodes, self.nodes * 1000 / ms.max(1), ms, pv.join(" ")
                );

                if soft_ms != u64::MAX && ms >= soft_ms / 2 { break; }
                // A forced mate is proven once the search is a bit deeper than the mate distance.
                if score.abs() >= MATE_BOUND && depth > MATE - score.abs() + 2 { break; }
            }
        }

        // "go infinite" must not answer before "stop".
        if lim.infinite {
            while !self.stop.load(Ordering::Relaxed) { thread::sleep(Duration::from_millis(5)); }
        }
        println!("bestmove {}", best_move.uci());
        best_move
    }
}

// ============================================================
//  PERFT
// ============================================================
fn perft(b: &Board, depth: u32) -> u64 {
    if depth == 0 { return 1; }
    let mut moves = Vec::with_capacity(64);
    b.gen_moves(&mut moves, false);
    let mut n = 0;
    for m in moves {
        let mut nb = *b;
        if nb.make_move(m) {
            n += if depth == 1 { 1 } else { perft(&nb, depth - 1) };
        }
    }
    n
}

fn perft_divide(b: &Board, depth: u32) {
    let start = Instant::now();
    let mut total = 0;
    for m in b.gen_legal() {
        let mut nb = *b;
        nb.make_move(m);
        let n = if depth <= 1 { 1 } else { perft(&nb, depth - 1) };
        println!("{}: {}", m.uci(), n);
        total += n;
    }
    let ms = start.elapsed().as_millis().max(1) as u64;
    println!("\nNodes: {}  Time: {} ms  NPS: {}", total, ms, total * 1000 / ms);
}

// ============================================================
//  UCI
// ============================================================
struct Engine {
    board: Board,
    game_hist: Vec<u64>,
    searcher: Option<Box<Searcher>>,
    handle: Option<JoinHandle<Box<Searcher>>>,
    stop: Arc<AtomicBool>,
}

impl Engine {
    fn new() -> Engine {
        let stop = Arc::new(AtomicBool::new(false));
        let board = Board::startpos();
        Engine {
            board,
            game_hist: vec![board.hash],
            searcher: Some(Searcher::new(32, stop.clone())),
            handle: None,
            stop,
        }
    }

    /// Stops a running search and waits for its thread to hand the searcher back.
    fn halt(&mut self) {
        if let Some(h) = self.handle.take() {
            self.stop.store(true, Ordering::Relaxed);
            self.searcher = Some(h.join().expect("search thread panicked"));
        }
    }

    fn searcher(&mut self) -> &mut Searcher {
        self.halt();
        self.searcher.as_mut().unwrap()
    }

    fn position(&mut self, parts: &[&str]) {
        let moves_at = parts.iter().position(|&x| x == "moves");
        let board = match parts.get(1) {
            Some(&"startpos") => Some(Board::startpos()),
            Some(&"fen") => Board::from_fen(&parts[2..moves_at.unwrap_or(parts.len())].join(" ")),
            _ => None,
        };
        let Some(mut board) = board else {
            println!("info string invalid position");
            return;
        };
        let mut hist = vec![board.hash];
        if let Some(i) = moves_at {
            for s in &parts[i + 1..] {
                match board.parse_uci(s) {
                    Some(m) => { board.make_move(m); hist.push(board.hash); }
                    None => { println!("info string illegal move {}", s); break; }
                }
            }
        }
        self.board = board;
        self.game_hist = hist;
    }

    fn go(&mut self, parts: &[&str]) {
        let mut lim = Limits::default();
        let num = |i: usize| parts.get(i + 1).and_then(|s| s.parse::<i64>().ok()).map(|v| v.max(0) as u64);
        let mut i = 1;
        while i < parts.len() {
            match parts[i] {
                "wtime" => lim.wtime = num(i),
                "btime" => lim.btime = num(i),
                "winc" => lim.winc = num(i).unwrap_or(0),
                "binc" => lim.binc = num(i).unwrap_or(0),
                "movestogo" => lim.movestogo = num(i),
                "movetime" => lim.movetime = num(i),
                "depth" => lim.depth = num(i).map(|d| d as i32),
                "nodes" => lim.nodes = num(i),
                "infinite" => lim.infinite = true,
                "perft" => {
                    let d = num(i).unwrap_or(1) as u32;
                    self.halt();
                    perft_divide(&self.board, d);
                    return;
                }
                _ => {}
            }
            i += 1;
        }

        self.halt();
        self.stop.store(false, Ordering::Relaxed);
        let mut s = self.searcher.take().unwrap();
        s.hist = self.game_hist.clone();
        let board = self.board;
        let h = thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(move || { s.go(&board, lim); s })
            .expect("failed to spawn search thread");
        self.handle = Some(h);
    }

    fn run(&mut self) {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else { break };
            let parts: Vec<&str> = line.split_whitespace().collect();
            let Some(&cmd) = parts.first() else { continue };
            match cmd {
                "uci" => {
                    println!("id name RustChess {}", env!("CARGO_PKG_VERSION"));
                    println!("id author Claude");
                    println!("option name Hash type spin default 32 min 1 max 4096");
                    println!("uciok");
                }
                "isready" => println!("readyok"),
                "ucinewgame" => {
                    self.searcher().clear();
                    self.board = Board::startpos();
                    self.game_hist = vec![self.board.hash];
                }
                "setoption" => {
                    // setoption name Hash value N
                    if let (Some(n), Some(v)) = (parts.get(2), parts.get(4)) {
                        if n.eq_ignore_ascii_case("hash") {
                            if let Ok(mb) = v.parse::<usize>() { self.searcher().resize_tt(mb.clamp(1, 4096)); }
                        }
                    }
                }
                "position" => { self.halt(); self.position(&parts); }
                "go" => self.go(&parts),
                "stop" => self.halt(),
                "d" => {
                    println!("{}", self.board.to_fen());
                    println!("Eval (side to move): {}", evaluate(&self.board));
                    let moves: Vec<String> = self.board.gen_legal().iter().map(|m| m.uci()).collect();
                    println!("Legal moves ({}): {}", moves.len(), moves.join(" "));
                }
                "perft" => {
                    let d = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
                    self.halt();
                    perft_divide(&self.board, d);
                }
                "quit" => break,
                _ => println!("info string unknown command {}", cmd),
            }
        }
        self.halt();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("perft") {
        // rust-chess perft <depth> [fen...]
        let depth = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
        let board = if args.len() > 3 {
            Board::from_fen(&args[3..].join(" ")).expect("invalid FEN")
        } else {
            Board::startpos()
        };
        perft_divide(&board, depth);
        return;
    }
    Engine::new().run();
}

// ============================================================
//  TESTS
// ============================================================
#[cfg(test)]
mod tests {
    use super::*;

    fn check(fen: &str, depth: u32, expected: u64) {
        let b = Board::from_fen(fen).unwrap();
        assert_eq!(perft(&b, depth), expected, "perft({}) of {}", depth, fen);
    }

    #[test]
    fn perft_startpos() { check(START_FEN, 5, 4_865_609); }

    #[test]
    fn perft_kiwipete() {
        check("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4_085_603);
    }

    #[test]
    fn perft_endgame() { check("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674_624); }

    #[test]
    fn perft_promotions() {
        check("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422_333);
    }

    #[test]
    fn perft_pos5() { check("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487); }

    #[test]
    fn incremental_hash_matches_full_hash() {
        fn walk(b: &Board, depth: u32) {
            assert_eq!(b.hash, b.compute_hash(), "hash mismatch at {}", b.to_fen());
            if depth == 0 { return; }
            for m in b.gen_legal() { let mut nb = *b; nb.make_move(m); walk(&nb, depth - 1); }
        }
        walk(&Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap(), 3);
    }

    #[test]
    fn fen_roundtrip() {
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        assert_eq!(Board::from_fen(fen).unwrap().to_fen(), fen);
    }

    #[test]
    fn two_knights_on_opposite_sides_can_still_mate() {
        let board = Board::from_fen("8/8/8/8/8/1N6/n1K5/k7 b - - 0 1").unwrap();
        assert!(!board.insufficient_material());
        assert!(board.in_check(BLACK) && board.gen_legal().is_empty());
    }

    #[test]
    fn finds_mate_in_one() {
        let b = Board::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
        let mut s = Searcher::new(8, Arc::new(AtomicBool::new(false)));
        s.hist = vec![b.hash];
        let score = s.negamax(&b, 3, -INF, INF, 0, true);
        assert_eq!(s.pv[0][0].uci(), "a1a8");
        assert!(score >= MATE_BOUND);
    }
}
