"use strict";
const { Chess, DEFAULT_POSITION, SQUARES } = ChessRules;
const $ = (id) => document.getElementById(id);
const names = {
  p: "Pawn",
  n: "Knight",
  b: "Bishop",
  r: "Rook",
  q: "Queen",
  k: "King",
};
const color = (turn) => (turn === "w" ? "White" : "Black");
const key = (board) => board.fen().split(" ").slice(0, 4).join(" ");
const uci = (m) => m.from + m.to + (m.promotion || "");
const asMove = (str) => ({
  from: str.slice(0, 2),
  to: str.slice(2, 4),
  promotion: str[4],
});
const text = (id, str) => {
  $(id).textContent = str;
};
const sheet = $("sheet");
function modal(title, html) {
  text("title", title);
  $("content").innerHTML = html;
  if (!sheet.open) sheet.showModal();
}
function button(label, click, cls = "") {
  const b = document.createElement("button");
  b.textContent = label;
  b.className = cls;
  b.onclick = click;
  $("content").append(b);
  return b;
}
const fresh = () => ({
  start: DEFAULT_POSITION,
  moves: [],
  index: 0,
  flip: false,
  game: "",
});
let state = fresh(),
  board = new Chess(),
  selected = null,
  suggested = null;
let camera = null;
function replay(s) {
  const result = new Chess(s.start);
  for (let i = 0; i < s.index; i++) result.move(asMove(s.moves[i]));
  return result;
}
try {
  const saved = JSON.parse(localStorage.getItem("astra-study-v1"));
  if (saved && saved.index >= 0 && saved.index <= saved.moves.length) {
    board = replay(saved);
    state = saved;
  }
} catch {
  /* Storage can be unavailable in private viewers. */
}
function draw() {
  const squares = document.createDocumentFragment();
  const legal = selected
    ? board.moves({ square: selected, verbose: true })
    : [];
  const last = state.moves[state.index - 1];
  const order = state.flip ? [...SQUARES].reverse() : SQUARES;
  for (const [i, sq] of order.entries()) {
    const cell = document.createElement("button"),
      piece = board.get(sq);
    cell.className = "square";
    cell.dataset.square = sq;
    if ((i + Math.floor(i / 8)) % 2) cell.classList.add("dark");
    if (last && [last.slice(0, 2), last.slice(2, 4)].includes(sq))
      cell.classList.add("last");
    if (sq === selected) cell.classList.add("selected");
    if (legal.some((m) => m.to === sq)) cell.classList.add("target");
    if (!selected && suggested && [suggested.from, suggested.to].includes(sq))
      cell.classList.add("here");
    let label = sq;
    if (piece) {
      cell.classList.add("occupied");
      label += " " + color(piece.color) + " " + names[piece.type];
      if (piece.type === "k" && board.turn() === piece.color && board.isCheck())
        cell.classList.add("check");
      const id = piece.color === "w" ? piece.type.toUpperCase() : piece.type;
      cell.innerHTML =
        '<svg viewBox="0 0 45 45" aria-hidden="true">' +
        LESSONS.pieces[id] +
        "</svg>";
    }
    if (i % 8 === 0)
      cell.insertAdjacentHTML("beforeend", "<i>" + sq[1] + "</i>");
    if (i >= 56) cell.insertAdjacentHTML("beforeend", "<b>" + sq[0] + "</b>");
    cell.setAttribute("aria-label", label);
    cell.onclick = () => tap(sq);
    squares.append(cell);
  }
  $("board").replaceChildren(squares);
}
function tap(sq) {
  if (board.isGameOver() || camera?.active) return;
  const valid = selected
    ? board
        .moves({ square: selected, verbose: true })
        .filter((m) => m.to === sq)
    : [];
  if (valid.length > 1) return promotion(valid, play);
  if (valid.length) return play(valid[0]);
  selected =
    selected !== sq && board.get(sq)?.color === board.turn() ? sq : null;
  draw();
}
function promotion(moves, commit) {
  modal("Promote pawn", "<p>Choose the piece on the board.</p>");
  for (const m of moves)
    button(names[m.promotion], () => {
      sheet.close();
      commit(m);
    });
}
function play(move) {
  const played = board.move({
    from: move.from,
    to: move.to,
    promotion: move.promotion,
  });
  if (uci(played) !== state.moves[state.index]) {
    state.game = "";
    state.moves.splice(state.index, Infinity, uci(played));
  }
  state.index++;
  update();
}
function save() {
  try {
    localStorage.setItem("astra-study-v1", JSON.stringify(state));
  } catch {}
}
function jump(index) {
  state.index = index;
  board = replay(state);
  update();
}
function load(next) {
  camera?.stop();
  const game = replay(next);
  sheet.close();
  state = next;
  board = game;
  update();
}
function parsePosition(input) {
  const s = input.trim();
  if (s.includes("/")) {
    const parsed = new Chess(s);
    const pieces = parsed.board().flat().filter(Boolean);
    const turn = parsed.turn(),
      other = turn === "w" ? "b" : "w";
    const king = pieces.find((p) => p.color === other && p.type === "k");
    if (!king || parsed.isAttacked(king.square, turn))
      throw Error("Check the kings and the side to move.");
    for (const side of ["w", "b"]) {
      const own = pieces.filter((p) => p.color === side);
      if (own.length > 16 || own.filter((p) => p.type === "p").length > 8)
        throw Error("Too many pieces.");
      const rank = side === "w" ? 1 : 8,
        rights = parsed.getCastlingRights(side);
      for (const type of ["k", "q"]) {
        if (!rights[type]) continue;
        const rook = parsed.get((type === "k" ? "h" : "a") + rank),
          k = parsed.get("e" + rank);
        if (
          rook?.type !== "r" ||
          rook.color !== side ||
          k?.type !== "k" ||
          k.color !== side
        )
          throw Error("Check castling rights.");
      }
    }
    const ep = s.split(/\s+/)[3];
    if (ep && ep !== "-") {
      const pawn = parsed.get(ep[0] + (turn === "w" ? "5" : "4"));
      if (pawn?.type !== "p" || pawn.color !== other || parsed.get(ep))
        throw Error("Check the en passant square.");
    }
    return { ...fresh(), start: parsed.fen() };
  }
  return appendMoves(fresh(), s);
}
function appendMoves(base, s) {
  const b = replay(base),
    moves = base.moves.slice(0, base.index);
  for (const token of s
    .replace(/\d+\.{1,3}/g, " ")
    .split(/\s+/)
    .filter(Boolean)) {
    if (b.isGameOver() || token === "--") throw Error("Invalid move sequence.");
    moves.push(uci(b.move(token)));
  }
  return { ...base, game: "", moves, index: moves.length };
}
$("position").onclick = () => {
  modal(
    "Set position",
    '<p>Enter moves such as e4 c5 Nf3 or paste a FEN. The board will show the side to move.</p><textarea id="input" autocapitalize="none" spellcheck="false" aria-label="Moves or FEN"></textarea><p id="error" role="alert"></p>',
  );
  $("input").value =
    state.start === DEFAULT_POSITION ? board.history().join(" ") : board.fen();
  button(
    "Analyze position",
    () => {
      try {
        load({ ...parsePosition($("input").value), flip: state.flip });
      } catch (e) {
        text("error", e.message);
      }
    },
    "primary",
  );
};
$("reset").onclick = () => {
  modal(
    "Start a new game?",
    "<p>The current position will be cleared. Saved games stay available.</p>",
  );
  button("Reset board", () => load(fresh()), "primary");
};
$("prev").onclick = () => jump(state.index - 1);
$("next").onclick = () => jump(state.index + 1);
$("flip").onclick = () => {
  state.flip = !state.flip;
  save();
  draw();
};
$("apply").onclick = () => {
  if (suggested && !camera?.active) play(suggested);
};
$("library").onclick = () => {
  modal(
    "Saved games",
    "<p>Replay each win using the arrows. You can also try the final move yourself.</p>",
  );
  for (const g of LESSONS.games) {
    const b = button(
      g.title,
      () =>
        load({
          ...fresh(),
          moves: g.moves.slice(),
          game: g.title,
          start: g.start,
        }),
      "game",
    );
    const note = document.createElement("small");
    note.textContent = Math.ceil(g.moves.length / 2) + " moves";
    b.append(note);
    if (g.mate)
      button("Find mate against " + g.opponent, () =>
        load({
          ...fresh(),
          start: g.start,
          moves: g.moves.slice(),
          game: g.title,
          index: g.moves.length - 1,
        }),
      );
  }
};
$("status").onclick = () => {
  modal(
    "On this device",
    "<p>Astra uses Stockfish 17.1 Lite and " +
      Object.keys(LESSONS.book).length +
      " positions from " +
      LESSONS.games.length +
      " saved games. The engine checks your position before favoring a familiar move.</p><p>The green outline shows the suggested move. Tap a piece to see legal targets. The arrows step through the current game.</p><p>Use for practice where engine assistance is allowed. Moves stay on your device.</p>",
  );
  if (failed)
    button("Retry engine", () => {
      sheet.close();
      startEngine();
      update();
    });
  button("Open source licenses", () => {
    modal(
      "Licenses",
      '<pre id="licenses" style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px"></pre>',
    );
    text("licenses", LESSONS.licenses);
  });
};

function explain(m, after) {
  if (after.isCheckmate()) {
    const defender = after.attackers(m.to, m.color)[0];
    return defender
      ? "Checkmate. The " +
          names[after.get(defender).type].toLowerCase() +
          " on " +
          defender +
          " guards " +
          m.to +
          "."
      : "Checkmate. The king has no escape.";
  }
  if (m.isKingsideCastle() || m.isQueensideCastle())
    return (
      "Castles and brings the rook to " +
      (m.isKingsideCastle() ? "f" : "d") +
      m.to[1] +
      "."
    );
  if (m.promotion)
    return "Promotes the pawn to a " + names[m.promotion].toLowerCase() + ".";
  if (m.captured)
    return (
      "Captures the " +
      names[m.captured].toLowerCase() +
      (m.isEnPassant() ? " en passant" : "") +
      (after.isCheck() ? " with check." : ".")
    );
  for (const kind of ["q", "r", "b", "n"]) {
    for (const p of after.board().flat()) {
      if (!p || p.color === m.color || p.type !== kind) continue;
      const attackers = after.attackers(p.square, m.color);
      if (attackers.includes(m.to))
        return (
          "Attacks the " +
          names[kind].toLowerCase() +
          " on " +
          p.square +
          (after.isCheck() ? " with check." : ".")
        );
      if (
        after.isCheck() &&
        attackers.some((a) => !board.attackers(p.square, m.color).includes(a))
      )
        return (
          "Checks and uncovers an attack on the " +
          names[kind].toLowerCase() +
          " on " +
          p.square +
          "."
        );
    }
  }
  if (after.isCheck()) return "Gives check. The opponent must respond.";
  const center = ["d4", "e4", "d5", "e5"].filter((s) =>
    after.attackers(s, m.color).includes(m.to),
  );
  if (center.length)
    return "Controls " + center.join(" and ") + " in the center.";
  if (board.isCheck()) return "Gets the king out of check.";
  return "";
}
function pick(lines, examples) {
  const [a, c] = lines;
  if (!c || examples[a.pv[0]] || !examples[c.pv[0]] || c.depth !== a.depth)
    return a;
  if (a.unit === "mate" || c.unit === "mate")
    return a.unit === c.unit && a.value === c.value && a.value > 0 ? c : a;
  if (c.value < 0 || a.value - c.value > 10) return a;
  const test = replay(state);
  test.move(asMove(c.pv[0]));
  if (
    test.isGameOver() ||
    test.moves().some((s) => {
      test.move(s);
      const draw = test.isDraw();
      test.undo();
      return draw;
    })
  )
    return a;
  return c;
}
function showAdvice(info, bookOnly = false) {
  const after = new Chess(board.fen()),
    m = after.move(asMove(info.pv[0]));
  suggested = m;
  text("san", m.san);
  text("description", names[m.piece] + "   " + m.from + " → " + m.to);
  text("heading", bookOnly ? "Recorded move" : "Suggested move");
  if (info.unit === "mate" && info.value > 0)
    text("score", "Mate in " + info.value);
  text("reason", explain(m, after));
  const line = [m.san];
  for (const next of info.pv.slice(1, 3))
    line.push(after.move(asMove(next)).san);
  text("line", line.length > 1 ? "Possible line   " + line.join("  ") : "");
  const examples = LESSONS.book[key(board)] || {};
  const played = examples[uci(m)];
  const earlier = Object.keys(examples)[0];
  if (played) text("history", "Played against " + played.join(", ") + ".");
  else if (earlier)
    text(
      "history",
      "In the win over " +
        examples[earlier][0] +
        ", the move was " +
        new Chess(board.fen()).move(asMove(earlier)).san +
        ".",
    );
  $("apply").disabled = !!camera?.active;
  text(
    "apply",
    camera?.active ? "Move on the physical board" : "Play " + m.san,
  );
  draw();
}
let worker,
  ready = false,
  failed = false,
  active = null,
  pending = null,
  serial = 0,
  watchdog;
function engineFailure() {
  clearTimeout(watchdog);
  worker?.terminate();
  ready = false;
  failed = true;
  active = null;
  pending = null;
  text("status", "Engine unavailable");
  $("status").classList.remove("ready");
  fallback();
}
function fallback() {
  if (board.isGameOver()) return;
  const old = Object.keys(LESSONS.book[key(board)] || {})[0];
  if (old) showAdvice({ pv: [old] }, true);
  else {
    text("san", "—");
    text(
      "reason",
      "Tap Engine unavailable to retry. You can still play or review a saved game.",
    );
  }
}
function begin() {
  if (!ready || active || !pending) return;
  active = pending;
  pending = null;
  worker.postMessage(
    "setoption name MultiPV value " +
      (Object.keys(active.examples).length ? 2 : 1),
  );
  worker.postMessage(
    "position fen " +
      state.start +
      (state.index
        ? " moves " + state.moves.slice(0, state.index).join(" ")
        : ""),
  );
  worker.postMessage("go movetime 850");
  watchdog = setTimeout(engineFailure, 15000);
}
function startEngine() {
  failed = false;
  ready = false;
  try {
    worker = new Worker(
      typeof offlineWorker === "function"
        ? offlineWorker()
        : "vendor/stockfish.js",
    );
    worker.onerror = engineFailure;
    watchdog = setTimeout(engineFailure, 20000);
    worker.onmessage = ({ data }) => {
      const s = String(data).trim();
      if (s === "uciok") {
        worker.postMessage("setoption name Hash value 16");
        worker.postMessage("isready");
        return;
      }
      if (s === "readyok") {
        clearTimeout(watchdog);
        ready = true;
        if (typeof offlineWorker === "function") offlineReady();
        begin();
        return;
      }
      if (!active) return;
      if (s.startsWith("info depth ") && s.includes(" pv ")) {
        const hit = s.match(
          /depth (\d+) .*multipv (\d+) score (cp|mate) (-?\d+) .* pv (.+)/,
        );
        if (hit)
          active.lines[+hit[2] - 1] = {
            depth: +hit[1],
            unit: hit[3],
            value: +hit[4],
            pv: hit[5].split(" "),
          };
      }
      if (!s.startsWith("bestmove ")) return;
      clearTimeout(watchdog);
      const done = active;
      active = null;
      if (done.id === serial) {
        const best = s.split(" ")[1];
        try {
          const info =
            done.lines[0]?.pv[0] === best
              ? pick(done.lines, done.examples)
              : { pv: [best] };
          showAdvice(info);
        } catch {
          engineFailure();
          return;
        }
      }
      begin();
    };
    worker.postMessage("uci");
  } catch {
    engineFailure();
  }
}
function update() {
  serial++;
  selected = null;
  suggested = null;
  pending = null;
  if (active) worker.postMessage("stop");
  save();
  draw();
  const locked = !!camera?.active;
  $("prev").disabled = locked || !state.index;
  $("next").disabled = locked || state.index === state.moves.length;
  $("apply").disabled = true;
  text("apply", locked ? "Move on the physical board" : "Play suggestion");
  const label = state.game
    ? state.game + " · " + state.index + "/" + state.moves.length
    : state.index
      ? board.history().slice(-4).join("  ")
      : state.start === DEFAULT_POSITION
        ? "Enter moves or FEN"
        : "Edit position";
  $("position").replaceChildren(document.createElement("span"));
  $("position").firstChild.textContent = label;
  text(
    "turn",
    color(board.turn()) + " to move" + (board.isCheck() ? " · Check" : ""),
  );
  for (const id of ["reason", "description", "score", "history", "line"])
    text(id, "");
  if (board.isGameOver()) {
    text("turn", "Game over");
    text("heading", "Result");
    text("san", board.isCheckmate() ? "Checkmate" : "Draw");
    text(
      "description",
      board.isCheckmate()
        ? color(board.turn() === "w" ? "b" : "w") + " wins"
        : board.isStalemate()
          ? "Stalemate"
          : "",
    );
    text("apply", "Game over");
    return;
  }
  text("heading", "Suggested move");
  text("san", "...");
  text("description", "Analyzing");
  if (failed) {
    fallback();
    return;
  }
  pending = { id: serial, examples: LESSONS.book[key(board)] || {}, lines: [] };
  begin();
}
function offlineReady() {
  if (failed) return;
  text("status", "Offline ready");
  $("status").classList.add("ready");
}
if (
  typeof offlineWorker !== "function" &&
  "serviceWorker" in navigator &&
  isSecureContext
) {
  navigator.serviceWorker
    .register("./sw.js")
    .then(() => navigator.serviceWorker.ready)
    .then(offlineReady)
    .catch(() => text("status", "Cache unavailable"));
} else if (typeof offlineWorker !== "function") text("status", "Local session");
startEngine();
update();
