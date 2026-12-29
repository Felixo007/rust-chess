#![allow(dead_code)]
// Build this entry point as a cdylib. The web worker owns one isolated engine.
include!("../src/main.rs");
use std::cell::RefCell;

#[link(wasm_import_module = "env")]
extern "C" { fn now_ms() -> f64; }
struct Instant(f64);
impl Instant {
    fn now() -> Self { Self(unsafe { now_ms() }) }
    fn elapsed(&self) -> Duration {
        Duration::from_secs_f64(((Self::now().0 - self.0) / 1000.).max(0.))
    }
}
thread_local! {
    static INPUT: RefCell<[u8; 65536]> = const { RefCell::new([0; 65536]) };
    static OUTPUT: RefCell<String> = const { RefCell::new(String::new()) };
}
#[no_mangle]
pub extern "C" fn input() -> *mut u8 { INPUT.with(|i| i.borrow_mut().as_mut_ptr()) }
#[no_mangle]
pub extern "C" fn output() -> *const u8 { OUTPUT.with(|o| o.borrow().as_ptr()) }

fn respond(moves: &str, level: usize) -> Option<String> {
    let mut b = Board::startpos();
    let mut hist = vec![b.hash];
    for token in moves.split_whitespace() {
        let m = b.parse_uci(token)?;
        b.make_move(m);
        hist.push(b.hash);
    }
    let legal = b.gen_legal();
    let check = b.in_check(b.stm);
    let status = if legal.is_empty() {
        if check { "mate" } else { "stalemate" }
    } else if b.insufficient_material() { "material" }
    else if b.hmc >= 100 { "fifty" }
    else if hist.iter().filter(|&&h| h == b.hash).count() >= 3 { "repetition" }
    else if check { "check" } else { "play" };
    let mut best = String::new();
    if level > 0 && (status == "play" || status == "check") {
        let mut s = Searcher::new(8, Arc::new(AtomicBool::new(false)));
        s.hist = hist;
        let (depth, time) = match level { 1 => (1, 150), 2 => (4, 420), _ => (12, 1500) };
        let m = s.go(&b, Limits { depth: Some(depth), movetime: Some(time), ..Default::default() });
        if legal.contains(&m) { best = m.uci(); } else { best = legal[0].uci(); }
    }
    let list = legal.iter().map(|m| m.uci()).collect::<Vec<_>>().join(" ");
    Some(format!("{}\n{}\n{}\n{}", b.to_fen(), status, list, best))
}

#[no_mangle]
pub extern "C" fn analyze(length: usize, level: usize) -> usize {
    let value = INPUT.with(|i| {
        let bytes = i.borrow();
        respond(std::str::from_utf8(bytes.get(..length)?).ok()?, level)
    }).unwrap_or_default();
    OUTPUT.with(|o| { let n = value.len(); *o.borrow_mut() = value; n })
}
