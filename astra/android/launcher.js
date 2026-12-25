(() => {
  if ($("screenCoach")) return;
  const entry = document.createElement("button");
  entry.id = "screenCoach";
  entry.textContent = "Screen coach";
  entry.style.cssText = "color:var(--mint);font-size:13px;padding:0 9px;min-height:36px;white-space:nowrap";
  $("flip").before(entry);
  const style = document.createElement("style");
  style.textContent = `
    .title {gap:5px}
    .title h2 {font-size:15px}
    dialog select {background:var(--soft);padding:7px;border:1px solid #708983;border-radius:8px;font-size:14px}
    dialog label:has(select) {display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:14px}
  `;
  document.head.append(style);
  entry.onclick = () => {
    if (camera.active) camera.stop();
    update();
    modal(
      "Screen coach",
      `
      <p>Get a floating suggestion on your turn while practicing against a bot. Use only where engine help is allowed.</p>
      <p>Allow Astra to display over other apps. Share just the chess app when available. Frames stay in memory and are never saved.</p>
      <label>Start from <select id="startFrom"><option value="new">New game</option><option value="current">Current Astra position</option></select></label>
      <label>I play <select id="side"><option value="w">White</option><option value="b">Black</option></select></label>
      <label>Bottom of board <select id="bottom"><option value="w">White</option><option value="b">Black</option></select></label>
      <p>Switch to the board, drag the panel clear of the squares and tap Start before the next move.</p>
      <p id="error" role="alert"></p>`,
    );
    $("side").onchange = () => {
      $("bottom").value = $("side").value;
    };
    button(
      "Share screen",
      () => {
        const current = $("startFrom").value === "current";
        if (current && board.isGameOver()) {
          text("error", "Choose a new game or enter a playable position.");
          return;
        }
        const base = current ? state : fresh();
        const config = {
          start: base.start,
          moves: base.moves.slice(0, base.index),
          side: $("side").value,
          reverse: $("bottom").value === "b",
        };
        sheet.close();
        AstraAndroid.begin(JSON.stringify(config));
      },
      "primary",
    );
  };
})();
