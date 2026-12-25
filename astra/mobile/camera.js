"use strict";
// Map the four visible corners to a square without sending the video off device.
function projector(corners) {
  const [[x, y], [u, v], [p, q], [s, t]] = corners;
  for (let i = 0; i < 4; i++) {
    const [ax, ay] = corners[i],
      [bx, by] = corners[(i + 1) % 4],
      [cx, cy] = corners[(i + 2) % 4];
    if ((bx - ax) * (cy - by) - (by - ay) * (cx - bx) < 11000) return null;
  }
  const a = u - p,
    b = s - p,
    c = v - q,
    d = t - q,
    k = x - u + p - s,
    l = y - v + q - t;
  const g = (k * d - b * l) / (a * d - b * c),
    h = (a * l - k * c) / (a * d - b * c);
  return (i, j) => {
    const z = 1 + g * i + h * j;
    return [
      (x + ((1 + g) * u - x) * i + ((1 + h) * s - x) * j) / z,
      (y + ((1 + g) * v - y) * i + ((1 + h) * t - y) * j) / z,
    ];
  };
}
function sampleMap(width, height, project, reverse) {
  const size = 22;
  return SQUARES.map((_, sq) => {
    const pixels = [];
    const pos = reverse ? 63 - sq : sq;
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        const [x, y] = project(
          ((pos % 8) + 0.09 + (0.82 * col) / (size - 1)) / 8,
          (Math.floor(pos / 8) + 0.09 + (0.82 * row) / (size - 1)) / 8,
        );
        pixels.push(
          (Math.min(height - 1, Math.round(y)) * width +
            Math.min(width - 1, Math.round(x))) *
            4,
        );
      }
    }
    return pixels;
  });
}
function describe(data, map) {
  return map.map((indices) => {
    const pixels = indices.map(
      (i) => (data[i] + 2 * data[i + 1] + data[i + 2]) / 4,
    );
    const features = [];
    let energy = 0,
      total = 0;
    for (let i = 23; i < 461; i++) {
      if (i % 22 === 0 || i % 22 === 21) continue;
      const gradient = Math.min(
        140,
        Math.abs(pixels[i + 1] - pixels[i - 1]) +
          Math.abs(pixels[i + 22] - pixels[i - 22]),
      );
      energy += gradient;
      total += pixels[i];
      features.push(gradient, pixels[i]);
    }
    const mean = total / 400;
    for (let i = 1; i < features.length; i += 2) features[i] -= mean;
    return { features, energy: energy / 400 };
  });
}
// Compare outlines and signed contrast separately. Highlights can change
// the brightness around a piece without changing its shape.
function similarity(a, b, channel) {
  let dot = 0,
    aa = 0,
    bb = 0;
  for (let i = channel; i < a.features.length; i += 2) {
    const x = a.features[i],
      y = b.features[i];
    dot += x * y;
    aa += x * x;
    bb += y * y;
  }
  return dot / (Math.sqrt(aa * bb) || 1);
}
function delta(old, current) {
  const a = old.features,
    b = current.features;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff += Math.abs(a[i] - b[i]);
  diff /= a.length;
  if (diff < 5) return diff;
  const edges = similarity(old, current, 0),
    contrast = similarity(old, current, 1);
  if ((edges > 0.91 && contrast > 0.65) || (edges > 0.74 && contrast > 0.91))
    return 0;
  return diff;
}
function footprint(m) {
  const touched = [m.from, m.to];
  if (m.isEnPassant()) touched.push(m.to[0] + m.from[1]);
  if (m.isKingsideCastle()) touched.push("h" + m.from[1], "f" + m.from[1]);
  if (m.isQueensideCastle()) touched.push("a" + m.from[1], "d" + m.from[1]);
  return touched;
}
function landed(reference, frame, from, to, promoting = false) {
  const src = SQUARES.indexOf(from),
    dst = SQUARES.indexOf(to);
  const before = reference[src],
    after = frame[dst];
  if (frame[src].energy > before.energy * 0.8 + 2 || after.energy < 4)
    return false;
  if (promoting) return true;
  // Opposite-colored pawns have nearly identical outlines. A pawn held
  // over its target can leave the captured pawn's contrast visible.
  const contrast = similarity(before, after, 1);
  const edges = similarity(before, after, 0);
  return contrast > 0 && (edges >= 0.72 || (edges >= 0.35 && contrast >= 0.62));
}
function recognize(game, reference, frame) {
  const diffs = frame.map((x, i) => delta(reference[i], x));
  const sorted = diffs.slice().sort((a, b) => b - a);
  const threshold = Math.max(7, sorted[32] * 3);
  if (sorted[0] < threshold) return [];
  if (sorted[1] < threshold) return null;
  const moves = game.moves({ verbose: true }).filter((m) => {
    const area = footprint(m),
      n = area.length;
    if (
      sorted[n - 1] < threshold ||
      sorted[n] >= Math.max(threshold, 0.7 * sorted[n - 1])
    )
      return false;
    if (!area.every((s) => diffs[SQUARES.indexOf(s)] >= sorted[n - 1]))
      return false;
    if (
      m.isEnPassant() &&
      frame[SQUARES.indexOf(area[2])].energy >
        reference[SQUARES.indexOf(area[2])].energy * 0.8 + 2
    )
      return false;
    return (
      landed(reference, frame, m.from, m.to, !!m.promotion) &&
      (n !== 4 || landed(reference, frame, area[2], area[3]))
    );
  });
  return moves.length &&
    moves.every((m) => m.from === moves[0].from && m.to === moves[0].to)
    ? moves
    : null;
}

camera = (() => {
  let stream,
    video,
    canvas,
    ctx,
    timer,
    active = false,
    points = [],
    map,
    reference,
    previous;
  let reverse = false,
    signature = "",
    count = 0,
    session = 0,
    checkingSince = null,
    unavailableSince = null,
    frozen = false;
  function stop() {
    restore();
    unavailableSince = null;
    session++;
    clearInterval(timer);
    stream?.getTracks().forEach((t) => t.stop());
    if (video) video.srcObject = null;
    stream = null;
    video = null;
    active = false;
    points = [];
    frozen = false;
    map = reference = previous = null;
    signature = "";
    count = 0;
    $("camera").classList.remove("on");
    text("camera", "Camera");
    text("hint", "Tap a piece, then a highlighted square.");
  }
  function cancel() {
    stop();
    update();
  }
  function grab() {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return ctx.getImageData(0, 0, canvas.width, canvas.height);
  }
  function scan() {
    if (!active || sheet.open || !video) return;
    if (video.readyState < 2) {
      count = 0;
      checking();
      unavailableSince ??= performance.now();
      if (performance.now() - unavailableSince > 3000) {
        cancel();
        text("hint", "Camera paused. Tap Camera to restart tracking.");
      }
      return;
    }
    unavailableSince = null;
    const current = describe(grab().data, map);
    const movement = Math.max(...current.map((x, i) => delta(previous[i], x)));
    previous = current;
    const matches = movement > 8 ? null : recognize(board, reference, current);
    if (!matches?.length) {
      signature = "";
      count = 0;
      if (!matches) checking();
      else if (checkingSince !== null) restore();
      return;
    }
    checking();
    const id = uci(matches[0]);
    count = signature === id ? count + 1 : 1;
    signature = id;
    if (count < 3) return;
    const commit = (m) => {
      reference = current;
      count = 0;
      signature = "";
      restore();
      play(m);
      text("hint", "Detected " + m.san + ". Watching for the next move.");
      if (board.isGameOver()) cancel();
    };
    if (matches.length > 1) promotion(matches, commit);
    else commit(matches[0]);
  }
  function checking() {
    const now = performance.now();
    if (checkingSince === null) {
      checkingSince = now;
      $("board").classList.add("checking");
      $("advice").hidden = true;
      text("trackingTitle", "Checking board...");
      text("trackingHelp", "Keep the board still and move your hand away.");
      text("hint", "");
      $("tracking").hidden = false;
    }
    if (now - checkingSince >= 1500 && $("correct").hidden) {
      text("trackingTitle", "Check board");
      text(
        "trackingHelp",
        "Compare the board with Astra. Add any missed moves, or restart Camera if the phone moved.",
      );
      $("correct").hidden = false;
    }
  }
  function restore() {
    checkingSince = null;
    $("board").classList.remove("checking");
    $("tracking").hidden = $("correct").hidden = true;
    $("advice").hidden = false;
    if (active) text("hint", "Watching the board. Tap Stop camera to exit.");
  }
  function aligned(game, frame) {
    const avg = (occupied) => {
      const values = frame.filter(
        (_, i) => !!game.get(SQUARES[i]) === occupied,
      );
      return (
        values.reduce((a, b) => a + b.energy, 0) / Math.max(values.length, 1)
      );
    };
    return avg(true) >= avg(false) + 3;
  }
  $("correct").onclick = () => {
    if (!active) return;
    modal(
      "Correct position",
      '<p id="lastSeen"></p><p>Enter only the missed moves in order, such as e5 Nf3. Leave blank if the boards already match. Keep the camera steady and the board clear.</p><textarea id="missed" autocapitalize="none" spellcheck="false" aria-label="Missed moves"></textarea><p id="error" role="alert"></p>',
    );
    const last = board.history().slice(-1)[0];
    text(
      "lastSeen",
      (last ? "Last move " + last + ". " : "") +
        color(board.turn()) +
        " to move.",
    );
    button(
      "Resume tracking",
      () => {
        if (!active || video.readyState < 2) {
          text(
            "error",
            "Camera unavailable. Close this window and restart Camera.",
          );
          return;
        }
        const input = $("missed").value.trim();
        let next;
        try {
          next = input ? appendMoves(state, input) : state;
          if (input && next.index === state.index) throw Error();
        } catch {
          text(
            "error",
            "Check the moves and the side to move. No changes were made.",
          );
          return;
        }
        const fixed = replay(next);
        const current = describe(grab().data, map);
        // Reject clear contradictions before replacing the camera reference.
        const mismatch = SQUARES.find((s, i) => {
          const was = !!board.get(s),
            now = !!fixed.get(s);
          if (was !== now && delta(reference[i], current[i]) < 5) return true;
          return (
            was && now && reference[i].energy >= 10 && current[i].energy < 3
          );
        });
        if (mismatch || !aligned(fixed, current)) {
          text(
            "error",
            mismatch
              ? "Check square " + mismatch + " and the missed moves."
              : "Clear the board or restart Camera to mark the corners again.",
          );
          return;
        }
        state = next;
        board = fixed;
        reference = previous = current;
        signature = "";
        count = 0;
        sheet.close();
        restore();
        if (board.isGameOver()) cancel();
        else update();
      },
      "primary",
    );
  };
  async function open() {
    if (active) {
      cancel();
      return;
    }
    if (board.isGameOver()) {
      text("hint", "Reset the board before starting the camera.");
      return;
    }
    const id = ++session;
    modal(
      "Camera setup",
      '<p id="guide">Point the rear camera at the same position as Astra. Keep it steady. Tap the four outer corners clockwise from the top left.</p><canvas id="cam" hidden></canvas><label><input id="reverse" type="checkbox"> Black at the bottom of the camera image</label><p id="error"></p>',
    );
    $("reverse").checked = state.flip;
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw Error();
      const source = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } },
        audio: false,
      });
      if (id !== session || !sheet.open) {
        source.getTracks().forEach((t) => t.stop());
        return;
      }
      stream = source;
      video = document.createElement("video");
      video.muted = true;
      video.playsInline = true;
      video.srcObject = source;
      await video.play();
      if (id !== session || !sheet.open) return;
      canvas = $("cam");
      canvas.hidden = false;
      const ratio = Math.min(
        1,
        900 / Math.max(video.videoWidth, video.videoHeight),
      );
      canvas.width = Math.round(video.videoWidth * ratio);
      canvas.height = Math.round(video.videoHeight * ratio);
      ctx = canvas.getContext("2d", { willReadFrequently: true });
      const start = button(
        "Start tracking",
        () => {
          reverse = $("reverse").checked;
          map = sampleMap(
            canvas.width,
            canvas.height,
            projector(points),
            reverse,
          );
          reference = previous = describe(frozen.data, map);
          if (!aligned(board, reference)) {
            text("error", "Check the corners, lighting and starting position.");
            return;
          }
          clearInterval(timer);
          active = true;
          restore();
          sheet.close();
          text("camera", "Stop camera");
          $("camera").classList.add("on");
          update();
          timer = setInterval(scan, 155);
        },
        "primary",
      );
      start.disabled = true;
      button("Retake corners", () => {
        points = [];
        frozen = false;
        start.disabled = true;
        text("error", "");
        text(
          "guide",
          "Tap the top left corner first, then continue clockwise.",
        );
      });
      canvas.onclick = (e) => {
        if (points.length === 4) return;
        if (!frozen) frozen = grab();
        const r = canvas.getBoundingClientRect();
        const pt = [
          ((e.clientX - r.left) * canvas.width) / r.width,
          ((e.clientY - r.top) * canvas.height) / r.height,
        ];
        points.push(pt);
        ctx.lineWidth = 4;
        ctx.strokeStyle = ctx.fillStyle = "#76edbe";
        ctx.beginPath();
        ctx.arc(...pt, 7, 0, Math.PI * 2);
        ctx.fill();
        if (points.length > 1) {
          ctx.beginPath();
          ctx.moveTo(...points[points.length - 2]);
          ctx.lineTo(...pt);
          ctx.stroke();
        }
        if (points.length < 4) {
          text(
            "guide",
            "Now tap the " +
              ["", "top right", "bottom right", "bottom left"][points.length] +
              " corner.",
          );
          return;
        }
        const project = projector(points);
        if (!project) {
          text("error", "Retake the corners clockwise on a larger board.");
          return;
        }
        ctx.lineWidth = 1.5;
        for (let j = 0; j <= 8; j++) {
          ctx.beginPath();
          ctx.moveTo(...project(0, j / 8));
          ctx.lineTo(...project(1, j / 8));
          ctx.moveTo(...project(j / 8, 0));
          ctx.lineTo(...project(j / 8, 1));
          ctx.stroke();
        }
        text(
          "guide",
          "Check that all 64 squares line up. Start before the next move.",
        );
        start.disabled = false;
      };
      grab();
      timer = setInterval(() => {
        if (!frozen) grab();
      }, 100);
      stream.getVideoTracks()[0].onended = () => {
        cancel();
        sheet.close();
        text("hint", "Camera disconnected.");
      };
    } catch {
      if (id !== session) return;
      stop();
      if ($("error"))
        text(
          "error",
          "Camera access is unavailable in this viewer. You can still tap moves or enter a position.",
        );
    }
  }
  sheet.addEventListener("close", () => {
    if (!active && !sheet.open) stop();
  });
  window.stopAstraCamera = () => {
    if (stream) {
      sheet.close();
      cancel();
    }
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) window.stopAstraCamera();
  });
  window.addEventListener("pagehide", window.stopAstraCamera);
  $("camera").onclick = open;
  return {
    get active() {
      return active;
    },
    stop,
  };
})();
