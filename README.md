# Rust Chess

A small UCI engine for chess GUIs and command-line experiments. It uses bitboards, iterative deepening, principal variation search and a transposition table. The engine is written in Rust with no external crates.

## Build and check

Install a current stable Rust toolchain with Cargo, then run these commands from the repository root.

```sh
cargo test --release --locked
cargo build --release --locked
cargo run --release --locked -- perft 4
```

The last command counts legal move sequences from the initial position. The total should be **197281**. The test suite also covers castling, promotions, endgames, position hashes and a mate in one.

## Play

Select `target/release/rust-chess` (on Windows `rust-chess.exe`) as a UCI engine in your chess GUI. To use the protocol directly, start `cargo run --release --locked` and enter one line at a time.

```text
uci
isready
position startpos moves e2e4 e7e5
go depth 5
```

Wait for `bestmove` before sending `quit`. Use `stop` to interrupt a search. The `d` command shows the current position, evaluation and legal moves. Supply standard legal positions when using `position fen`.

This is an engine with a text interface. The board and clocks come from your GUI. The original implementation was generated with Claude.
