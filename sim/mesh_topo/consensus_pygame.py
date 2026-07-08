"""Interactive pygame replay of a consensus scenario run.

The scenario test runner (`run_consensus.py --view <scenario>`) records one
viewer frame per beacon round and hands them here. Visual language follows
the DANCeRS web demo (robots tinted by their current decision, inter-robot
links, pause/run) — implementation is original, extended with OUR alert
annotations:

- fill colour      = vehicle's current decision (categorical palette)
- thick dark ring  = direct witness
- red outer ring   = decision disagrees with current ground truth
- dotted grey halo = vehicle rotated its ephemeral id this round
- faint lines      = beacons heard this round (toggle)
- bottom strip     = fraction-correct timeline, alert-change marker, playhead

Keys: SPACE play/pause | LEFT/RIGHT step | UP/DOWN speed | L links |
S screenshot | Q/ESC quit. Click the strip to seek.

Frame schema (shared with consensus_viz.write_html):
  {t, gt, fc, v: [{x, y, d, w, ok, rot}], e: [[recv_i, send_i], ...]}
"""
from __future__ import annotations

import math
import os

# categorical palette (validated); decision d -> CAT[d % 8]
CAT = [(42, 120, 214), (27, 175, 122), (237, 161, 0), (0, 131, 0),
       (74, 58, 167), (227, 73, 72), (232, 123, 164), (235, 104, 52)]
BG, SURFACE = (251, 250, 247), (255, 255, 255)
INK, MUTED, GRID = (38, 37, 30), (110, 109, 102), (227, 226, 220)
RED, GREY = (227, 73, 72), (154, 154, 150)

STRIP_H, PAD, W = 72, 26, 1100


class Viewer:
    def __init__(self, title: str, lanes, frames, switch_i: int = -1):
        self.title, self.lanes, self.frames, self.switch_i = title, lanes, frames, switch_i
        xs = [p[0] for l in lanes for p in l]
        ys = [p[1] for l in lanes for p in l]
        self.x0, x1 = min(xs), max(xs)
        self.y0, y1 = min(ys), max(ys)
        aspect = min(max((y1 - self.y0 + 40) / (x1 - self.x0 + 40), 0.25), 1.0)
        self.h = int(W * aspect)
        self.s = min((W - 2 * PAD) / max(x1 - self.x0, 1e-9),
                     (self.h - 2 * PAD) / max(y1 - self.y0, 1e-9))
        self.ox = (W - self.s * (x1 - self.x0)) / 2
        self.oy = (self.h + self.s * (y1 - self.y0)) / 2
        self.f, self.playing, self.fps, self.show_links = 0, False, 8, True

    def _xy(self, x, y):
        return (int(self.ox + self.s * (x - self.x0)),
                int(self.oy - self.s * (y - self.y0)))

    # ------------------------------------------------------------------ #
    def render(self, surf, pg, font):
        fr = self.frames[self.f]
        surf.fill(BG)
        pg.draw.rect(surf, SURFACE, (0, 0, W, self.h))
        for l in self.lanes:
            pg.draw.aalines(surf, GRID, False, [self._xy(*p) for p in l])
        if self.show_links:
            for a, b in fr["e"]:
                pg.draw.aaline(surf, (215, 214, 209),
                               self._xy(fr["v"][a]["x"], fr["v"][a]["y"]),
                               self._xy(fr["v"][b]["x"], fr["v"][b]["y"]))
        for v in fr["v"]:
            px, py = self._xy(v["x"], v["y"])
            if v["rot"]:                                     # dotted rotation halo
                for k in range(10):
                    a = k * math.tau / 10
                    pg.draw.circle(surf, GREY,
                                   (px + int(13 * math.cos(a)),
                                    py + int(13 * math.sin(a))), 1)
            pg.draw.circle(surf, CAT[v["d"] % len(CAT)], (px, py), 8)
            if v["w"]:
                pg.draw.circle(surf, INK, (px, py), 8, 3)
            if not v["ok"]:
                pg.draw.circle(surf, RED, (px, py), 12, 2)
        hud = (f"{self.title}   t = {fr['t']:.0f} s   truth: D{fr['gt']}   "
               f"correct: {fr['fc']:.0%}   [space] run  [l] links  "
               f"[arrows] step/speed  {self.fps} fps")
        surf.blit(font.render(hud, True, MUTED), (10, 8))
        self._strip(surf, pg, font)

    def _strip(self, surf, pg, font):
        n, top = len(self.frames), self.h
        pg.draw.rect(surf, SURFACE, (0, top, W, STRIP_H))
        pg.draw.rect(surf, GRID, (0, top, W, STRIP_H), 1)
        sx = lambda k: 8 + k / (n - 1) * (W - 16)
        sy = lambda v: top + STRIP_H - 10 - v * (STRIP_H - 26)
        if self.switch_i >= 0:
            x = sx(self.switch_i)
            for yy in range(top + 6, top + STRIP_H - 6, 6):
                pg.draw.line(surf, GREY, (x, yy), (x, yy + 3))
        pts = [(sx(k), sy(f["fc"])) for k, f in enumerate(self.frames)]
        pg.draw.aalines(surf, CAT[0], False, pts)
        pg.draw.circle(surf, INK, (int(sx(self.f)), int(sy(self.frames[self.f]["fc"]))), 4)
        surf.blit(font.render("fraction of uninformed vehicles at the correct decision",
                              True, MUTED), (10, top + 6))

    # ------------------------------------------------------------------ #
    def run(self):
        import pygame as pg
        pg.init()
        surf = pg.display.set_mode((W, self.h + STRIP_H))
        pg.display.set_caption(self.title)
        font = pg.font.SysFont(None, 17)
        clock, acc = pg.time.Clock(), 0.0
        shots = 0
        while True:
            for ev in pg.event.get():
                if ev.type == pg.QUIT:
                    pg.quit(); return
                if ev.type == pg.KEYDOWN:
                    if ev.key in (pg.K_q, pg.K_ESCAPE):
                        pg.quit(); return
                    if ev.key == pg.K_SPACE:
                        self.playing = not self.playing
                    if ev.key == pg.K_l:
                        self.show_links = not self.show_links
                    if ev.key == pg.K_RIGHT:
                        self.f = (self.f + 1) % len(self.frames)
                    if ev.key == pg.K_LEFT:
                        self.f = (self.f - 1) % len(self.frames)
                    if ev.key == pg.K_UP:
                        self.fps = min(self.fps * 2, 64)
                    if ev.key == pg.K_DOWN:
                        self.fps = max(self.fps // 2, 1)
                    if ev.key == pg.K_s:
                        pg.image.save(surf, f"out/viewer_shot_{shots}.png")
                        shots += 1
                if ev.type == pg.MOUSEBUTTONDOWN and ev.pos[1] > self.h:
                    frac = (ev.pos[0] - 8) / (W - 16)
                    self.f = max(0, min(len(self.frames) - 1,
                                        round(frac * (len(self.frames) - 1))))
            dt = clock.tick(60) / 1000.0
            if self.playing:
                acc += dt * self.fps
                while acc >= 1.0:
                    acc -= 1.0
                    self.f = (self.f + 1) % len(self.frames)
            self.render(surf, pg, font)
            pg.display.flip()

    def save_frames(self, indices, stem):
        """Headless render (for CI / verification): save PNGs of given frames."""
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame as pg
        pg.init()
        surf = pg.Surface((W, self.h + STRIP_H))
        font = pg.font.SysFont(None, 17)
        paths = []
        for i in indices:
            self.f = int(i)
            self.render(surf, pg, font)
            p = f"{stem}_f{self.f:03d}.png"
            pg.image.save(surf, p)
            paths.append(p)
        pg.quit()
        return paths
