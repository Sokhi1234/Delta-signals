const CACHE = "delta-signals-v1";
const SHELL = ["/", "/index.html", "/manifest.json", "/icon-192.png", "/icon-512.png"];

self.addEventListener("install", e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL))));
self.addEventListener("activate", e => e.waitUntil(
  caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k))))));
self.addEventListener("fetch", e => {
  if (new URL(e.request.url).pathname.startsWith("/api/")) return;   // always live data
  e.respondWith(fetch(e.request)
    .then(r => { caches.open(CACHE).then(c => c.put(e.request, r.clone())); return r; })
    .catch(() => caches.match(e.request)));   // network first, cache when offline
});

self.addEventListener("push", e => {
  const d = e.data ? e.data.json() : {title: "Delta Signals", body: "নতুন সিগন্যাল"};
  e.waitUntil(self.registration.showNotification(d.title, {body: d.body, icon: "/icon-192.png", tag: d.tag || "signal"}));
});
self.addEventListener("notificationclick", e => {
  e.notification.close();
  e.waitUntil(clients.matchAll({type: "window"}).then(list => list.length ? list[0].focus() : clients.openWindow("/")));
});
