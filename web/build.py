"""Build one offline HTML file from the Rust engine and the UI."""
from pathlib import Path
import base64, subprocess, sys
folder = Path(__file__).resolve().parent
wasm = folder / 'chess.wasm'
subprocess.run(['rustc', '--edition=2021', '--crate-type=cdylib',
                '--target=wasm32-unknown-unknown', '-C', 'opt-level=3',
                '-C', 'strip=symbols', '-C', 'link-arg=-zstack-size=8388608',
                 str(folder/'engine.rs'), '-o', str(wasm)],
                check=True, env={**__import__('os').environ,'CARGO_PKG_VERSION':'0.1.0'})
if '--compile-only' not in sys.argv:
    html = (folder/'board.html').read_text(encoding='utf-8')
    content = html.replace('__ENGINE__',base64.b64encode(wasm.read_bytes()).decode('ascii'))
    (folder.parent/'Rust-Chess.html').write_text(content, encoding='utf-8',newline='\n')
