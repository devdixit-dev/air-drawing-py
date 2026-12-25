"""Rebuild the phone study data and self-contained local HTML file."""

import base64
import hashlib
import json
import re
from pathlib import Path

import chess.pgn
import chess.svg

from chess_lessons import RESULTS, load_wins

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "mobile"
OUT = ROOT / "phone"


def study_data():
    games = []
    for path in sorted(RESULTS.glob("*.pgn")):
        with path.open(encoding="utf-8-sig") as stream:
            while (game := chess.pgn.read_game(stream)) is not None:
                if game.errors or game.headers.get("Result") not in ("1-0", "0-1"):
                    continue
                side = "Black" if game.headers["Result"] == "1-0" else "White"
                name = game.headers.get(side, "?")
                rating = game.headers.get(side + "Elo", "")
                games.append(
                    {
                        "title": (name + " " + rating).strip(),
                        "opponent": name,
                        "start": game.board().fen(),
                        "moves": [m.uci() for m in game.mainline_moves()],
                        "mate": game.end().board().is_checkmate(),
                    }
                )
    book = {
        " ".join(key): {m.uci(): names for m, names in moves.items()}
        for key, moves in load_wins().items()
    }
    licenses = "\n".join(
        (SITE / f).read_text()
        for f in ("NOTICE.txt", "vendor/chess-LICENSE.txt", "vendor/GPL-3.txt")
    )
    return {
        "games": games,
        "book": book,
        "pieces": chess.svg.PIECES,
        "licenses": licenses,
    }


def encode(path):
    return base64.b64encode((SITE / path).read_bytes()).decode("ascii")


def make_html():
    html = (SITE / "index.html").read_text()
    html = re.sub(r'<link rel="(manifest|apple-touch-icon)"[^>]+>', "", html)
    html = html.replace(
        '<link rel="stylesheet" href="styles.css">',
        "<style>" + (SITE / "styles.css").read_text() + "</style>",
    )
    html = html.replace(
        '"icon.svg"', '"data:image/svg+xml;base64,' + encode("icon.svg") + '"'
    )
    # Serve the neural network from the worker itself on file: and in WebViews.
    loader = """
function offlineWorker(){
    const js = 'const raw=atob("' + document.getElementById("net").textContent + '");'+
        'const bytes=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);'+
        'self.fetch=async()=>new Response(bytes,{headers:{"Content-Type":"application/wasm"}});'+
        document.getElementById("engine").textContent;
    return URL.createObjectURL(new Blob([js],{type:"text/javascript"}));
}
"""

    def inline(match):
        source = (SITE / match[1]).read_text().replace("</script", "<\\/script")
        return "<script>\n" + source + "\n</script>"

    html = re.sub(r'<script src="([^"]+)"></script>', inline, html)
    engine = (SITE / "vendor/stockfish.js").read_text()
    payload = (
        '<script type="text/plain" id="net">'
        + encode("vendor/stockfish.wasm")
        + "</script>"
    )
    payload += (
        '<script type="text/plain" id="engine">'
        + engine
        + "</script><script>"
        + loader
        + "</script>"
    )
    return html.replace("</main>", "</main>" + payload)


def main():
    data = study_data()
    (SITE / "data.js").write_text(
        "const LESSONS=" + json.dumps(data, ensure_ascii=False) + ";\n"
    )
    files = sorted(
        p.relative_to(SITE).as_posix()
        for p in SITE.rglob("*")
        if p.is_file() and p.name != "sw.js"
    )
    version = hashlib.sha256(
        b"".join((SITE / f).read_bytes() for f in files)
    ).hexdigest()[:16]
    (SITE / "sw.js").write_text(
        f'const CACHE="astra-{version}",FILES={json.dumps(files)};\n'
        + """
self.addEventListener('install',e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(FILES)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{
  if(e.request.method!=="GET")return;
  const url=new URL(e.request.url);
  if(url.href===self.registration.scope)url.pathname+="index.html";
  e.respondWith(caches.open(CACHE).then(c=>c.match(url.href)).then(r=>r||fetch(e.request)));
});
"""
    )
    OUT.mkdir(exist_ok=True)
    (OUT / "AstraChess.html").write_text(make_html())
    print(len(data["games"]), "games,", len(data["book"]), "positions")


if __name__ == "__main__":
    main()
