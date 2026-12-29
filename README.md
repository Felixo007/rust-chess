# Rust Chess

A small UCI engine for chess GUIs and command-line experiments. It uses bitboards, iterative deepening, principal variation search and a transposition table. The engine is written in Rust with no external crates.

## Play in a browser

Download [Rust-Chess.html](https://github.com/Felixo007/rust-chess/raw/refs/heads/main/Rust-Chess.html) and open the saved file in a modern browser. All graphics and the compiled WebAssembly engine run offline. The interface is in German. Click a piece and its destination or drag it, use **Tipp** for a suggestion and **Zurück** to undo a turn. **Neue Partie** lets you choose a side. Threefold repetitions and the 50-move limit are scored automatically as draws.

To rebuild the standalone HTML from the same Rust search code, install Python 3 and run the following commands at the repository root.

```sh
rustup target add wasm32-unknown-unknown
python web/build.py
```

## Build and check the native engine

Install a current stable Rust toolchain with Cargo, then run these commands from the repository root.

```sh
cargo test --release --locked
cargo build --release --locked
cargo run --release --locked -- perft 4
```

The last command counts legal move sequences from the initial position. The total should be **197281**. The test suite also covers castling, promotions, endgames, position hashes and a mate in one.

## Use a UCI client

Select `target/release/rust-chess` (on Windows `rust-chess.exe`) as a UCI engine in your chess GUI. To use the protocol directly, start `cargo run --release --locked` and enter one line at a time.

```text
uci
isready
position startpos moves e2e4 e7e5
go depth 5
```

Wait for `bestmove` before sending `quit`. Use `stop` to interrupt a search. The `d` command shows the current position, evaluation and legal moves. Supply standard legal positions when using `position fen`.

The original engine implementation was generated with Claude. The browser edition uses a dedicated worker to keep the board responsive while the engine searches.
