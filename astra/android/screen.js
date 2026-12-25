// Runs in the foreground service's own local page. The visible card and
// the study page use the same rules, saved examples, tracker and worker.
window.createCoach = (config) => {
  const card = document.createElement("section");
  document.querySelector("main").hidden = true;
  card.innerHTML =
    '<small id="liveTurn"></small><strong id="liveMove"></strong><span id="liveDetail"></span>';
  document.body.append(card);
  const css = document.createElement("style");
  css.textContent = `
    body { padding: 0; overflow: hidden; background: #101c1c; }
    section { padding: 3px 10px; }
    #liveTurn,#liveMove,#liveDetail { display:block; overflow:hidden; }
    #liveTurn { font-size:12px; color:#b1c6bf; line-height:17px; white-space:nowrap; }
    #liveMove { font-size:19px; line-height:26px; color:#76edbe; white-space:nowrap; }
    #liveDetail { font-size:13px; line-height:17px; }
  `;
  document.head.append(css);
  state = {
    ...fresh(),
    start: config.start,
    moves: config.moves,
    index: config.moves.length,
  };
  board = replay(state);
  update();
  let reference,
    previous,
    latest,
    candidate,
    count = 0,
    since = null;
  const map = SQUARES.map((_, index) =>
    Array.from(
      { length: 484 },
      (_, i) => 4 * ((config.reverse ? 63 - index : index) * 484 + i),
    ),
  );
  const pixels = new Uint8Array(64 * 484 * 4);
  function unpack(encoded) {
    const data = atob(encoded);
    for (let i = 0; i < data.length; i++) {
      const j = 4 * i;
      pixels[j] = pixels[j + 1] = pixels[j + 2] = data.charCodeAt(i);
    }
    return describe(pixels, map);
  }
  function render(title, detail) {
    const moves = board.history();
    const last = moves[moves.length - 1];
    const lines = {
      liveTurn:
        (board.isGameOver() ? "Game over" : color(board.turn()) + " to move") +
        (last ? "  ·  Last " + last : ""),
      liveMove: title,
      liveDetail: detail,
    };
    for (const [id, value] of Object.entries(lines))
      if ($(id).textContent !== value) text(id, value);
  }
  function advice() {
    since = null;
    if (board.isGameOver())
      return render($("san").textContent, $("description").textContent);
    if (config.side !== board.turn())
      return render(
        "Waiting for " + color(board.turn()),
        "Watching for the next move.",
      );
    if (failed && !suggested)
      return render("Engine unavailable", "Stop and reopen Screen coach.");
    if (!suggested) return render("Analyzing...", "Keep the board visible.");
    const line = $("line").textContent.replace(/^Possible line\s+/, "");
    render(
      suggested.san + "   " + suggested.from + " → " + suggested.to,
      [names[suggested.piece], $("score").textContent, line]
        .filter(Boolean)
        .join(" · "),
    );
  }
  function checking() {
    if (since === null) since = performance.now();
    if (performance.now() - since > 1500)
      render(
        "Check board",
        "Tap Fix to enter missed moves or sync the position.",
      );
    else render("Checking...", "Waiting for the pieces to settle.");
  }
  function matchesPosition(frame) {
    const empty = frame
      .filter((_, i) => !board.get(SQUARES[i]))
      .map((x) => x.energy)
      .sort((a, b) => a - b);
    const cutoff = Math.max(4, empty[Math.floor(empty.length / 2)] + 3);
    return frame.every((tile, i) =>
      board.get(SQUARES[i])
        ? tile.energy >= cutoff
        : tile.energy < Math.max(11, cutoff * 2),
    );
  }
  function frame(encoded) {
    // An unchanged virtual display may produce no more buffers. Count a
    // settled position on subsequent ticks, never after a lost grid.
    if (encoded !== undefined) latest = encoded ? unpack(encoded) : null;
    if (!latest) {
      previous = null;
      count = 0;
      return render(
        "Looking for board",
        "Show all 64 squares. Drag Astra clear of the board.",
      );
    }
    const moving =
      !previous || latest.some((tile, i) => delta(previous[i], tile) > 8);
    previous = latest;
    if (moving) {
      count = 0;
      return checking();
    }
    if (!reference) {
      if (!matchesPosition(latest)) {
        count = 0;
        return render(
          "Check position",
          "Match the starting board and orientation. Tap Fix for moves.",
        );
      }
      if (++count < 2) return checking();
      count = 0;
      reference = latest;
      return advice();
    }
    const moves = recognize(board, reference, latest);
    if (!moves?.length) {
      count = 0;
      if (moves) return advice();
      return checking();
    }
    if (moves.length > 1) {
      count = 0;
      return render(
        "Promotion",
        "Tap Fix and enter the move, e.g. " +
          moves[0].from +
          moves[0].to +
          "q.",
      );
    }
    const move = moves[0],
      id = uci(move);
    count = candidate === id ? count + 1 : 1;
    candidate = id;
    if (count < 2) return checking();
    reference = latest;
    count = 0;
    play(move);
    advice();
  }
  function fix(value) {
    const input = value.trim();
    let next = state;
    try {
      if (input === "undo") {
        if (!state.index) return false;
        next = { ...state, index: state.index - 1 };
      } else if (input !== "sync") {
        next = input.includes("/")
          ? parsePosition(input)
          : appendMoves(state, input);
        if (!input.includes("/") && next.index === state.index) return false;
      }
      board = replay(next);
      state = next;
    } catch {
      return false;
    }
    count = 0;
    since = reference = previous = null;
    update();
    checking();
    return true;
  }
  render(
    "Open your board",
    "Drag Astra away from the squares, then tap Start.",
  );
  return { frame, fix };
};
