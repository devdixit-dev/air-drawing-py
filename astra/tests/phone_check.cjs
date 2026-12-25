// Run after build_mobile.py with Playwright's Chromium and WebKit installed.
const { chromium, webkit } = require("playwright");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
const assert = require("node:assert/strict");
const file = pathToFileURL(
  path.resolve(__dirname, "../phone/AstraChess.html"),
).href;
async function check(browserType) {
  const chromiumPath = browserType === chromium && process.env.CHROME_BIN;
  const browser = await browserType.launch(
    chromiumPath ? { executablePath: chromiumPath } : {},
  );
  try {
    const ctx = await browser.newContext({
      offline: true,
      isMobile: true,
      hasTouch: true,
      viewport: { width: 390, height: 844 },
    });
    const p = await ctx.newPage(),
      errors = [];
    p.setDefaultTimeout(10000);
    p.on("pageerror", (e) => errors.push(String(e)));
    p.on("request", (r) => {
      if (/^https?:/.test(r.url())) errors.push(r.url());
    });
    await p.goto(file);
    const click = (s) => p.locator(s).tap();
    const select = async (s) => {
      await click("[data-square=" + s + "]");
    };
    const engine = async () =>
      p.waitForFunction(() => !document.querySelector("#apply").disabled);
    const input = async (value) => {
      await click("#position");
      await p.fill("#input", value);
      await click("#content .primary");
    };
    const read = (id) => p.locator("#" + id).innerText();
    await engine();
    assert.equal(await read("status"), "Offline ready");
    assert.equal(await p.locator(".square").count(), 64);
    assert.equal(await p.evaluate(() => Object.keys(LESSONS.book).length), 91);
    assert.equal(await p.evaluate(() => LESSONS.games.length), 3);
    assert.ok(
      await p.evaluate(() =>
        LESSONS.games.every((g) => {
          const a = new Chess(g.start);
          for (const m of g.moves) {
            if (
              a.turn() === "w" &&
              !LESSONS.book[key(a)]?.[m]?.includes(g.opponent)
            )
              return false;
            a.move(asMove(m));
          }
          return a.isCheckmate();
        }),
      ),
    );
    assert.ok(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    await select("e2");
    await select("e4");
    assert.equal(await read("turn"), "Black to move");
    await select("c7");
    await select("c5");
    await engine();
    assert.equal(await read("turn"), "White to move");
    assert.match(await read("history"), /Maximum|Vishy/);
    await click("#prev");
    assert.equal(await read("turn"), "Black to move");
    await click("#next");
    await click("#flip");
    assert.equal(
      await p.locator(".square").first().getAttribute("data-square"),
      "h1",
    );
    await input("e4 e4");
    assert.ok(await read("error"));
    await click(".close");
    await input("e4 Nf6");
    await engine();
    assert.match(await read("history"), /Martin/);
    await click("#apply");
    assert.equal(await read("turn"), "Black to move");
    await input("4k3/3p2Q1/4pB2/p6p/Pp6/1P6/3K1P1P/8 w - - 0 35");
    await engine();
    assert.equal(await read("score"), "Mate in 1");
    await click("#apply");
    assert.equal(await read("san"), "Checkmate");
    for (const bot of ["Martin", "Maximum", "Vishy"]) {
      await click("#library");
      await p.getByText("Find mate against " + bot, { exact: true }).tap();
      await engine();
      assert.equal(await read("score"), "Mate in 1");
      await click("#next");
      assert.equal(await read("san"), "Checkmate");
    }
    await click("#library");
    await p.locator(".game").first().tap();
    await click("#next");
    await click("#next");
    await p.reload();
    await engine();
    assert.equal(await read("status"), "Offline ready");
    assert.equal(await p.evaluate(() => state.index), 2);
    await input("7k/P7/8/8/8/8/7K/8 w - - 0 1");
    await select("a7");
    await select("a8");
    await p.getByRole("button", { name: "Knight", exact: true }).tap();
    assert.equal(await read("san"), "Draw");
    await click("#reset");
    await click("#content .primary");
    await engine();
    assert.equal(await read("turn"), "White to move");
    assert.equal(await p.evaluate(() => board.history().length), 0);
    // Simulate calibration and legal transitions using independent board pixels.
    const tracking = await p.evaluate(() => {
      const sq = 60,
        w = sq * 8,
        canvas = document.createElement("canvas");
      canvas.width = canvas.height = w;
      const ctx = canvas.getContext("2d");
      const map = sampleMap(
        w,
        w,
        projector([
          [0, 0],
          [w, 0],
          [w, w],
          [0, w],
        ]),
        false,
      );
      function render(game, offsetSquare, highlight) {
        SQUARES.forEach((s, i) => {
          const x = (i % 8) * sq,
            y = Math.floor(i / 8) * sq,
            p = game.get(s);
          ctx.fillStyle = (i + Math.floor(i / 8)) % 2 ? "#888" : "#aaa";
          if (s === highlight) ctx.fillStyle = "#555";
          ctx.fillRect(x, y, sq, sq);
          if (p) {
            ctx.fillStyle = p.color === "w" ? "#fff" : "#000";
            ctx.beginPath();
            ctx.arc(
              x + 30 + (s === offsetSquare ? 14 : 0),
              y + 30,
              17,
              0,
              Math.PI * 2,
            );
            ctx.fill();
          }
        });
        return describe(ctx.getImageData(0, 0, w, w).data, map);
      }
      const b = new Chess(),
        result = [];
      for (const move of ["e4", "d5", "exd5", "Qxd5"]) {
        const before = render(b),
          next = new Chess(b.fen());
        next.move(move);
        result.push(recognize(b, before, render(next))?.[0]?.san);
        b.move(move);
      }
      const sequence =
        "e4 g6 d4 Bg7 Nc3 d6 Be3 a6 Nf3 b5 h4 Nf6 e5 Ng4 Ng5 O-O Qf3 Nxe3 Qxe3 h6 O-O-O hxg5 hxg5 b4".split(
          " ",
        );
      const game = new Chess();
      for (const [i, san] of sequence.entries()) {
        const next = new Chess(game.fen());
        next.move(san);
        const before = render(game);
        if (
          i === 7 &&
          recognize(game, before, render(game, null, "e3"))?.length !== 0
        )
          throw Error("A changed highlight should not hide advice");
        const offset = { 15: "f8", 20: "d1", 22: "g5" }[i];
        if (offset && recognize(game, before, render(next, offset)) !== null)
          throw Error(
            "Premature move while a piece is still moving on " + offset,
          );
        const match = recognize(
          game,
          before,
          render(next, null, i === 7 ? "e3" : null),
        );
        if (match?.[0]?.san !== san)
          throw Error("Missed move " + san + " at ply " + (i + 1));
        game.move(match[0]);
      }
      const ep = new Chess();
      for (const move of ["e4", "a6", "e5", "d5"]) ep.move(move);
      const captured = new Chess(ep.fen());
      captured.move("exd6");
      result.push(recognize(ep, render(ep), render(captured))?.[0]?.san);
      const promoting = new Chess("7k/P7/8/8/8/8/7K/8 w - - 0 1");
      const promoted = new Chess(promoting.fen());
      promoted.move("a8=Q");
      return {
        result,
        fen: game.fen(),
        promotions: recognize(promoting, render(promoting), render(promoted))
          ?.length,
      };
    });
    assert.deepEqual(tracking.result, ["e4", "d5", "exd5", "Qxd5", "exd6"]);
    assert.equal(
      tracking.fen,
      "rnbq1rk1/2p1ppb1/p2p2p1/4P1P1/1p1P4/2N1Q3/PPP2PP1/2KR1B1R w - - 0 13",
    );
    assert.equal(tracking.promotions, 4);
    if (browserType === chromium) {
      await p.evaluate(() => {
        const c = document.createElement("canvas");
        c.width = c.height = 480;
        const ctx = c.getContext("2d");
        window.drawFake = (game) => {
          SQUARES.forEach((s, i) => {
            const x = (i % 8) * 60,
              y = Math.floor(i / 8) * 60,
              piece = game.get(s);
            ctx.fillStyle = (i + Math.floor(i / 8)) % 2 ? "#888" : "#aaa";
            ctx.fillRect(x, y, 60, 60);
            if (piece) {
              ctx.fillStyle = piece.color === "w" ? "#fff" : "#000";
              ctx.beginPath();
              ctx.arc(x + 30, y + 30, 17, 0, Math.PI * 2);
              ctx.fill();
            }
          });
        };
        window.fakeStream = c.captureStream(12);
        window.fakeGame = new Chess();
        window.drawFake(fakeGame);
        Object.defineProperty(navigator, "mediaDevices", {
          configurable: true,
          value: {
            getUserMedia: async () => {
              setTimeout(() => drawFake(fakeGame), 100);
              return window.fakeStream;
            },
          },
        });
      });
      await click("#camera");
      await p.waitForFunction(
        () => document.getElementById("cam")?.width === 480,
      );
      const rect = await p.locator("#cam").boundingBox();
      for (const [x, y] of [
        [1, 1],
        [rect.width - 1, 1],
        [rect.width - 1, rect.height - 1],
        [1, rect.height - 1],
      ])
        await p.locator("#cam").tap({ position: { x, y } });
      await click("#content .primary");
      await p.waitForFunction(() => camera.active);
      await p.evaluate(() => {
        fakeGame.move("e4");
        drawFake(fakeGame);
      });
      await p.waitForFunction(() => board.turn() === "b");
      // Return a lifted piece to its square. The previous advice should resume.
      await p.evaluate(() => {
        const lifted = new Chess(fakeGame.fen());
        lifted.remove("e7");
        drawFake(lifted);
      });
      await p.locator("#tracking").waitFor({ state: "visible" });
      await p.evaluate(() => drawFake(fakeGame));
      await p.locator("#tracking").waitFor({ state: "hidden" });
      assert.equal(await p.evaluate(() => state.index), 1);
      assert.ok(await p.locator("#advice").isVisible());
      // Simulate missing a reply and the next move while a hand covers the board.
      await p.evaluate(() => {
        fakeGame.move("e5");
        fakeGame.move("Nf3");
        drawFake(fakeGame);
      });
      await p.locator("#tracking").waitFor({ state: "visible" });
      assert.ok(await p.locator("#advice").isHidden());
      await p.locator("#correct").waitFor({ state: "visible" });
      assert.equal(await read("trackingTitle"), "Check board");
      await click("#correct");
      assert.match(await read("lastSeen"), /e4.*Black to move/);
      await p.fill("#missed", "e5 e5");
      await click("#content .primary");
      assert.match(await read("error"), /No changes/);
      assert.equal(await p.evaluate(() => state.index), 1);
      await p.fill("#missed", "c5 Nf3");
      await click("#content .primary");
      assert.match(await read("error"), /Check square/);
      assert.equal(await p.evaluate(() => state.index), 1);
      await p.fill("#missed", "e5 Nf3");
      await click("#content .primary");
      assert.ok(
        await p.evaluate(() => camera.active && board.fen() === fakeGame.fen()),
      );
      assert.ok(await p.locator("#tracking").isHidden());
      assert.ok(await p.locator("#advice").isVisible());
      await p.evaluate(() => {
        fakeGame.move("Nc6");
        drawFake(fakeGame);
      });
      await p.waitForFunction(() => state.index === 4);
      assert.equal(await read("turn"), "White to move");
      await p.waitForFunction(
        () => suggested && !document.getElementById("advice").hidden,
      );
      assert.deepEqual(await p.evaluate(() => board.history()), [
        "e4",
        "e5",
        "Nf3",
        "Nc6",
      ]);
      await click("#camera");
      assert.ok(
        await p.evaluate(
          () =>
            !camera.active &&
            fakeStream.getVideoTracks()[0].readyState === "ended",
        ),
      );
    }
    await p.evaluate(() =>
      Object.defineProperty(navigator, "mediaDevices", {
        value: {
          getUserMedia: async () => {
            throw Error("denied");
          },
        },
      }),
    );
    await click("#camera");
    await p.waitForFunction(
      () => document.querySelector("#error")?.textContent,
    );
    assert.match(await read("error"), /unavailable/);
    await click(".close");
    await p.setViewportSize({ width: 320, height: 640 });
    assert.ok(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    assert.deepEqual(errors, []);
    console.log(
      browserType.name(),
      "offline controls, history, engine, game replay, promotion, camera tracking through 12...b4, permission denial and reload passed",
    );
  } finally {
    await browser.close();
  }
}
(async () => {
  for (const browser of [chromium, webkit]) await check(browser);
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
