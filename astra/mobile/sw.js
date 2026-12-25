const CACHE="astra-ec3c77f7566f7ffa",FILES=["NOTICE.txt", "app.js", "camera.js", "data.js", "icon.svg", "icon180.png", "icon192.png", "icon512.png", "index.html", "manifest.webmanifest", "styles.css", "vendor/GPL-3.txt", "vendor/chess-LICENSE.txt", "vendor/chess.js", "vendor/stockfish.js", "vendor/stockfish.wasm"];

self.addEventListener('install',e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(FILES)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{
  if(e.request.method!=="GET")return;
  const url=new URL(e.request.url);
  if(url.href===self.registration.scope)url.pathname+="index.html";
  e.respondWith(caches.open(CACHE).then(c=>c.match(url.href)).then(r=>r||fetch(e.request)));
});
