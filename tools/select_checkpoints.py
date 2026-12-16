"""인접 프레임의 독립 평가용 대응점을 직접 찍는 도구. 자동 매칭·H 추정 없음."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import tempfile
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageTk

DATA = Path(__file__).resolve().parents[1] / "data"
W, H = 1280, 720
COUNT = 5
PAIRS = ((1, 0), (1, 1), (1, 2), (2, 0))  # (set, left frame)
COLORS = ("#49d9c1", "#ffc565", "#78b6ff", "#fa89b8", "#c0a2ff")
BG, PANEL, BUTTON = "#10151d", "#1a2330", "#293648"
TEXT, MUTED, ACCENT = "#f2f6fc", "#aec1d6", COLORS[0]
FONT = "Malgun Gothic" if sys.platform == "win32" else "TkDefaultFont"
Point = tuple[int | float, int | float]
Row = tuple[int | float, ...]


E7_PAIRS = (("E7", 240),)


def right_frame(group, i):
    return 463 if group == "E7" else i+1


def key(i, group=None):
    return f"{i}-{right_frame(group, i)}"


def read_frames(data, e7=False):
    frames = {}
    groups = (("E7", (240, 463)),) if e7 else ((1, range(4)), (2, range(2)))
    for group, indices in groups:
        for i in indices:
            folder = "E7" if e7 else f"set{group}"
            path = data / "frames" / folder / f"frame_{i:03d}.jpg"
            with Image.open(path) as image:
                if image.size != (W, H):
                    raise ValueError(f"{path}\n이미지 크기가 {W}×{H}이 아닙니다.")
                # Keep the raw JPG grid, without applying EXIF display orientation.
                frames[group, i] = image.convert("RGB")
    return frames


def unique_keys(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("중복된 프레임 쌍 키가 있습니다.")
    return result


def validate_rows(rows):
    if not isinstance(rows, (list, tuple)) or len(rows) != COUNT:
        raise ValueError("각 프레임 쌍에는 대응점 5개가 필요합니다.")
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError("좌표는 [x, y, x', y'] 형식이어야 합니다.")
        for value, bound in zip(row, (W, H, W, H)):
            if type(value) not in (int, float) or not 0 <= value <= bound - 1:
                raise ValueError(f"좌표가 유효하지 않습니다. {row}")
    for offset in (0, 2):
        if len({tuple(row[offset:offset+2]) for row in rows}) != COUNT:
            raise ValueError("같은 이미지에 중복된 점이 있습니다.")


class Store:
    """Preserve all other pairs and commit only complete records."""
    def __init__(self, data, group):
        self.path = data / "check_points" / ("E7.json" if group=="E7" else f"set{group}.json")
        self.raw = self.read()
        self.records = {}
        self.valid = {key(i,g) for g, i in PAIRS + E7_PAIRS if g == group}
        if self.raw is not None:
            try:
                records = json.loads(self.raw.decode("utf-8-sig"), object_pairs_hook=unique_keys)
                if not isinstance(records, dict) or not records.keys() <= self.valid:
                    raise ValueError("세트 또는 프레임 쌍 키를 확인하세요.")
                for name, rows in records.items():
                    validate_rows(rows)
                    self.records[name] = tuple(map(tuple, rows))
            except ValueError as exc:
                raise ValueError(f"{self.path}\n{exc}\n기존 파일을 변경하지 않았습니다.") from exc

    def read(self):
        try:
            return self.path.read_bytes()
        except FileNotFoundError:
            return None

    def save(self, name, rows):
        if name not in self.valid:
            raise ValueError("세트 또는 프레임 쌍 키를 확인하세요.")
        validate_rows(rows)
        records = {**self.records, name: rows}
        raw = (json.dumps(records, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.read() != self.raw:
            raise OSError(f"{self.path.name} 파일이 외부에서 변경됐습니다. 덮어쓰지 않았습니다.\n"
                          "다른 창의 저장 내용을 확인한 뒤 도구를 다시 여세요.")
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            temporary.write_bytes(raw)
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self.records, self.raw = records, raw


@dataclass
class Draft:
    saved: tuple[Row, ...] = ()
    pending: Point | None = None
    edit: tuple[int, int] | None = None
    history: list = field(default_factory=list)
    rows: tuple[Row, ...] = field(init=False)

    def __post_init__(self):
        self.rows = self.saved

    @property
    def dirty(self):
        return self.rows != self.saved or self.pending is not None

    @property
    def expected(self):
        if self.edit is not None:
            return self.edit[1]
        if len(self.rows) == COUNT:
            return None
        return int(self.pending is not None)

    def pick(self, side, point):
        if self.expected != side:
            raise ValueError("안내된 쪽에서 클릭하세요. 저장된 점은 아래 좌표를 눌러 수정합니다.")
        offset = side * 2
        idx = self.edit[0] if self.edit else len(self.rows)
        if ((side == 0 and point == self.pending) or
                any(row[offset:offset+2] == point for i, row in enumerate(self.rows) if i != idx)):
            raise ValueError("같은 이미지에서 이미 선택한 위치입니다.")
        self.history.append((self.rows, self.pending))
        if self.edit is not None:
            r = self.rows[idx]
            new = r[:offset] + point + r[offset+2:]
            self.rows = self.rows[:idx] + (new,) + self.rows[idx+1:]
            self.edit = None
        elif side == 0:
            self.pending = point
        else:
            self.rows += (self.pending + point,)
            self.pending = None

    def undo(self):
        if self.edit is not None:
            self.edit = None
        elif self.history:
            self.rows, self.pending = self.history.pop()
        elif self.pending is not None:
            self.pending = None
        elif self.rows:
            self.pending = self.rows[-1][:2]
            self.rows = self.rows[:-1]

    def cancel_pending(self):
        self.history.append((self.rows, self.pending))
        self.pending, self.edit = None, None

    def clear(self):
        self.history.append((self.rows, self.pending))
        self.rows, self.pending, self.edit = (), None, None


class Session:
    def __init__(self, data, e7=False):
        self.pairs = E7_PAIRS if e7 else PAIRS
        self.files = {g: Store(data, g) for g in dict(self.pairs)}
        self.drafts = [Draft(self.files[g].records.get(key(i,g), ())) for g, i in self.pairs]
        self.index = self.next_open(-1)
        if self.index is None:
            self.index = 0

    def next_open(self, start):
        for step in range(1, len(self.pairs)+1):
            i = (start + step) % len(self.pairs)
            if not self.drafts[i].saved or self.drafts[i].dirty:
                return i
        return None

    @property
    def current(self):
        return self.drafts[self.index]

    def commit(self):
        d = self.current
        if len(d.rows) != COUNT or d.pending is not None:
            raise ValueError("좌우 대응점 5쌍을 완성하세요.")
        group, i = self.pairs[self.index]
        self.files[group].save(key(i,group), d.rows)
        d.saved = d.rows


@dataclass
class View:
    """The actual integer display rectangle in canvas coordinates, including pan."""
    width: int = 1
    height: int = 1
    zoom: float = 1.
    left: int = 0
    top: int = 0

    @property
    def size(self):
        scale = min(self.width/W, self.height/H) * self.zoom
        return max(1, round(W*scale)), max(1, round(H*scale))

    def place(self, x, y):
        def bound(pos, panel, length):
            if length <= panel:
                return (panel-length)//2
            return max(panel-length, min(0, round(pos)))
        w, h = self.size
        self.left = bound(x, self.width, w)
        self.top = bound(y, self.height, h)

    def fit(self):
        self.zoom = 1.
        self.place(0, 0)

    def resize(self, width, height):
        w, h = self.size
        u = (self.width/2 - self.left)/w
        v = (self.height/2 - self.top)/h
        self.width, self.height = width, height
        w, h = self.size
        self.place(width/2 - u*w, height/2 - v*h)

    def magnify(self, factor, x, y):
        w, h = self.size
        u, v = (x+.5-self.left)/w, (y+.5-self.top)/h
        self.zoom = min(32., max(1., self.zoom*factor))
        w, h = self.size
        self.place(x+.5-u*w, y+.5-v*h)

    def source(self, dx, dy):
        # Integer pixel centres, with exact ties going to the right/bottom pixel.
        # Used identically for clicks and for rendering magnified pixels.
        w, h = self.size
        return (2*dx+1)*W//(2*w), (2*dy+1)*H//(2*h)

    def pixel(self, x, y):
        w, h = self.size
        dx, dy = x-self.left, y-self.top
        if not (0 <= dx < w and 0 <= dy < h and 0 <= x < self.width and 0 <= y < self.height):
            return None
        return self.source(dx, dy)

    def screen(self, point):
        w, h = self.size
        x = self.left + math.floor((point[0]+.5)*w/W)
        y = self.top + math.floor((point[1]+.5)*h/H)
        # A magnified pixel can be partially visible with its centre just off screen.
        edge = (min(max(0, x), self.width-1), min(max(0, y), self.height-1))
        if (x, y) != edge and self.pixel(*edge) == point:
            return edge
        return x, y

    def render(self, image):
        # Crop in source coordinates before scaling. At 32x, allocate only the visible tile.
        w, h = self.size
        x, y = max(0, self.left), max(0, self.top)
        x2, y2 = min(self.width, self.left+w), min(self.height, self.top+h)
        if w >= W:
            xs, ys = self.source(np.arange(x, x2)-self.left, np.arange(y, y2)-self.top)
            tile = np.asarray(image)[ys[:, None], xs]
            return Image.fromarray(tile), x, y
        box = ((x-self.left)*W/w, (y-self.top)*H/h,
               (x2-self.left)*W/w, (y2-self.top)*H/h)
        return image.resize((x2-x, y2-y), Image.Resampling.LANCZOS, box), x, y


def label(parent, text="", size=14, color=TEXT, bold=False, **kw):
    return tk.Label(parent, text=text, bg=parent["bg"], fg=color, bd=0,
                    font=(FONT, -size, "bold" if bold else "normal"), **kw)


def button(parent, text, command, **kw):
    return tk.Button(parent, text=text, command=command, font=(FONT, -14, "bold"),
                     bg=BUTTON, fg=TEXT, activebackground="#405268", activeforeground=TEXT,
                     disabledforeground="#71829a", bd=0, relief="flat", highlightthickness=0,
                     cursor="hand2", padx=10, pady=5, **kw)


class Pane:
    def __init__(self, parent, app, side):
        self.app, self.side, self.view = app, side, View()
        self.frame = tk.Frame(parent, bg=PANEL)
        self.frame.grid(row=0, column=side, sticky="nsew", padx=(0, 5) if not side else (5, 0))
        bar = tk.Frame(self.frame, bg=PANEL)
        bar.pack(fill="x", padx=8, pady=7)
        self.title = label(bar, bold=True)
        self.title.pack(side="left", padx=(4, 8))
        button(bar, "맞춤", self.fit).pack(side="right", padx=(6, 0))
        button(bar, "+", lambda: self.zoom(1.4)).pack(side="right")
        self.scale = label(bar, width=6)
        self.scale.pack(side="right")
        button(bar, "−", lambda: self.zoom(1/1.4)).pack(side="right")
        self.coords = label(bar, color=MUTED, size=13)
        self.coords.pack(side="right", padx=8)
        self.border = tk.Frame(self.frame, bg=PANEL, padx=2, pady=2)
        self.border.pack(fill="both", expand=True)
        c = self.canvas = tk.Canvas(self.border, bg="#090d13", width=1, height=1,
                                    highlightthickness=0, bd=0, cursor="crosshair")
        c.pack(fill="both", expand=True)
        self.image = None
        self.drag = None
        self.redraw_job = None
        self.background = c.create_image(0, 0, anchor="nw")
        c.bind("<Configure>", self.resize)
        c.bind("<Button-1>", self.click)
        c.bind("<Motion>", self.move)
        c.bind("<Leave>", lambda e: self.coords.config(text=""))
        c.bind("<MouseWheel>", lambda e: self.zoom(1.3 if e.delta > 0 else 1/1.3, e))
        c.bind("<Button-4>", lambda e: self.zoom(1.3, e))
        c.bind("<Button-5>", lambda e: self.zoom(1/1.3, e))
        for b in (2, 3):
            c.bind(f"<ButtonPress-{b}>", self.start_drag)
            c.bind(f"<B{b}-Motion>", self.pan)
            c.bind(f"<ButtonRelease-{b}>", self.stop_drag)

    def set_frame(self, group, index):
        self.image = self.app.images[group, index]
        self.title.config(text=f"{'오른쪽' if self.side else '왼쪽'}    Frame {index}")
        self.drag = None
        self.coords.config(text="")
        self.fit()

    def resize(self, e):
        self.view.resize(e.width, e.height)
        self.schedule()

    def fit(self):
        self.view.fit()
        self.schedule()

    def zoom(self, factor, event=None):
        v = self.view
        x, y = (event.x, event.y) if event else (v.width//2, v.height//2)
        v.magnify(factor, x, y)
        self.schedule()
        if event:
            self.move(event)

    def move(self, event):
        xy = self.view.pixel(event.x, event.y)
        self.coords.config(text=f"x {xy[0]}   y {xy[1]}" if xy else "")

    def start_drag(self, e):
        self.drag = e.x-self.view.left, e.y-self.view.top
        self.canvas.config(cursor="fleur")

    def pan(self, e):
        if self.drag:
            self.view.place(e.x-self.drag[0], e.y-self.drag[1])
            self.schedule()
            self.move(e)

    def stop_drag(self, event):
        self.drag = None
        self.canvas.config(cursor="crosshair")
        self.move(event)

    def schedule(self):
        if self.redraw_job is None:
            self.redraw_job = self.canvas.after_idle(self.redraw)

    def redraw(self):
        self.redraw_job = None
        if self.image is None:
            return
        tile, x, y = self.view.render(self.image)
        self.photo = ImageTk.PhotoImage(tile, master=self.canvas)
        self.canvas.coords(self.background, x, y)
        self.canvas.itemconfigure(self.background, image=self.photo)
        self.scale.config(text=f"{100*self.view.size[0]/W:.0f}%")
        self.markers()

    def click(self, e):
        if self.drag:
            return
        if self.redraw_job is not None:
            self.canvas.after_cancel(self.redraw_job)
            self.redraw()
        xy = self.view.pixel(e.x, e.y)
        if xy is not None:
            self.app.pick(self.side, xy)
        else:
            self.app.notice("검은 여백은 선택할 수 없습니다.", error=True)

    def markers(self):
        d = self.app.session.current
        active = d.expected == self.side
        self.border.config(bg=ACCENT if active else PANEL)
        self.title.config(fg=ACCENT if active else TEXT)
        self.canvas.delete("marker")
        for i, row in enumerate(d.rows):
            self.mark(i, row[2*self.side:2*self.side+2])
        if self.side == 0 and d.pending is not None:
            self.mark(len(d.rows), d.pending)

    def mark(self, i, point):
        v, c, color = self.view, self.canvas, COLORS[i]
        x, y = v.screen(point)
        if not (0 <= x < v.width and 0 <= y < v.height):
            return
        # Outer ring leaves the clicked feature visible, with an offset number badge.
        for radius, width, ink in [(8, 4, "#06101b"), (8, 2, color), (1, 1, color)]:
            c.create_oval(x-radius, y-radius, x+radius, y+radius, outline=ink,
                          width=width, tags="marker")
        bx = x+17 if x+29 < v.width else x-17
        by = y-17 if y >= 29 else y+17
        c.create_oval(bx-11, by-11, bx+11, by+11, fill=color, outline=BG, tags="marker")
        c.create_text(bx, by, text=str(i+1), fill=BG, font=("Arial", -14, "bold"), tags="marker")


class App:
    def __init__(self, root, data=DATA, e7=False):
        self.root = root
        self.session = Session(data, e7)
        self.images = read_frames(data, e7)
        root.title("수동 검증점 선택  |  Video Panorama")
        root.configure(bg=BG)
        root.geometry(f"{min(1540, root.winfo_screenwidth()-60)}x"
                      f"{min(950, root.winfo_screenheight()-100)}")
        root.minsize(940, 570)
        root.protocol("WM_DELETE_WINDOW", self.close)
        top = tk.Frame(root, bg=BG)
        top.pack(fill="x", padx=16, pady=(12, 8))
        label(top, "수동 검증점", 21, bold=True).pack(side="left", padx=(0, 18))
        self.tabs = []
        for j in range(len(self.session.pairs)):
            b = button(top, "", lambda n=j: self.switch(n))
            b.pack(side="left", padx=3)
            self.tabs.append(b)
        self.progress = label(top, color=ACCENT, bold=True)
        self.progress.pack(side="right")

        actions = tk.Frame(root, bg=BG)
        actions.pack(fill="x", padx=16, pady=(2, 10))
        self.hint = label(actions, size=16, bold=True)
        self.hint.pack(side="left")
        self.reset_btn = button(actions, "쌍 초기화", self.reset)
        self.undo_btn = button(actions, "한 단계 취소", self.undo)
        self.save_btn = button(actions, "저장 재시도", self.retry)
        for btn in (self.reset_btn, self.undo_btn):
            btn.pack(side="right", padx=(6, 0))

        # Reserve space for controls before expanding the two panes.
        foot = tk.Frame(root, bg=BG)
        foot.pack(side="bottom", fill="x", padx=16, pady=(4, 12))
        label(foot, "휠 확대·축소    우클릭 드래그 이동    F 맞춤    Ctrl+Z 취소    Esc 선택 취소",
              13, MUTED).pack(side="left")
        self.status = label(foot, size=13, color=ACCENT)
        self.status.pack(side="right")

        cards = tk.Frame(root, bg=BG)
        cards.pack(side="bottom", fill="x", padx=12, pady=4)
        self.slots = []
        for i, color in enumerate(COLORS):
            cards.columnconfigure(i, weight=1, uniform="slots")
            card = tk.Frame(cards, bg=PANEL)
            card.grid(row=0, column=i, sticky="ew", padx=4)
            label(card, f"{i+1:02}", 17, color, True).pack(side="left", padx=10)
            col = tk.Frame(card, bg=PANEL)
            col.pack(fill="x", expand=True, pady=3, padx=(0, 4))
            slot = []
            for side in range(2):
                btn = button(col, "", lambda n=i, s=side: self.edit(n, s))
                btn.config(anchor="w", padx=5, pady=3, font=(FONT, -13))
                btn.pack(fill="x", pady=1)
                slot.append(btn)
            self.slots.append(slot)

        note = tk.Frame(root, bg=BG)
        note.pack(side="bottom", fill="x", padx=16, pady=(8, 0))
        label(note, "추출 이미지 좌표  ·  1280 × 720", 13, MUTED, True).pack(side="left")
        label(note, "좌표 클릭으로 한쪽 수정    /    5쌍 완성 시 자동 저장 후 다음 미완료 쌍으로 이동",
              13, MUTED).pack(side="right")

        area = tk.Frame(root, bg=BG)
        area.pack(fill="both", expand=True, padx=16)
        area.rowconfigure(0, weight=1)
        for side in (0, 1):
            area.columnconfigure(side, weight=1, uniform="halves")
        self.panes = [Pane(area, self, side) for side in (0, 1)]
        root.bind("<Control-z>", lambda e: self.undo())
        root.bind("<BackSpace>", lambda e: self.undo())
        root.bind("<Escape>", lambda e: self.cancel())
        root.bind("<Key-f>", lambda e: self.fit())
        self.switch(self.session.index)

    def fit(self):
        for view in self.panes:
            view.fit()

    def notice(self, msg, error=False):
        self.status.config(text=msg, fg="#ffb399" if error else ACCENT)

    def switch(self, index):
        self.session.current.edit = None
        self.session.index = index
        group, i = self.session.pairs[index]
        for side, pane in enumerate(self.panes):
            pane.set_frame(group, right_frame(group, i) if side else i)
        d = self.session.current
        self.notice("미저장 변경 있음" if d.dirty else
                    "저장된 점 검토 중" if d.saved else "왼쪽부터 직접 선택하세요.")
        self.refresh()

    def refresh(self):
        d = self.session.current
        for j, ((group, i), draft, btn) in enumerate(zip(self.session.pairs, self.session.drafts, self.tabs)):
            active = j == self.session.index
            state = "*" if draft.dirty else ""
            btn.config(text=f"Set {group}   {i}–{right_frame(group,i)}   {len(draft.rows)}/5{state}",
                       bg=ACCENT if active else BUTTON, fg=BG if active else TEXT)
        complete = sum(bool(item.saved) for item in self.session.drafts)
        self.progress.config(text=f"저장 {complete} / {len(self.session.pairs)}")
        if d.edit is not None:
            i, side = d.edit
            hint = f"{i+1}번 수정  ·  {'오른쪽' if side else '왼쪽'} 이미지의 새 위치를 클릭하세요."
        elif len(d.rows) == COUNT:
            hint = "5쌍 완성  ·  아래 좌표를 누르면 해당 점만 수정할 수 있습니다."
        elif d.pending is not None:
            hint = f"{len(d.rows)+1}번  ·  오른쪽에서 같은 지점을 클릭하세요."
        else:
            hint = f"{len(d.rows)+1}번  ·  왼쪽에서 지점을 클릭하세요."
        self.hint.config(text=hint)
        if d.dirty and len(d.rows) == COUNT:
            self.save_btn.pack(side="right", padx=(6, 0))
        else:
            self.save_btn.pack_forget()
        for i, buttons in enumerate(self.slots):
            row = d.rows[i] if i < len(d.rows) else d.pending if i == len(d.rows) else None
            for side, btn in enumerate(buttons):
                xy = row[2*side:2*side+2] if row else ()
                selected = d.edit == (i, side)
                title = "우" if side else "좌"
                value = f"({xy[0]}, {xy[1]})" if xy else "—"
                btn.config(text=f"{title}   {value}", state="normal" if xy else "disabled",
                           bg=COLORS[i] if selected else BUTTON, fg=BG if selected else TEXT)
        for pane in self.panes:
            pane.markers()

    def edit(self, i, side):
        d = self.session.current
        if i == len(d.rows) and d.pending is not None:
            d.cancel_pending()
            self.notice("왼쪽 점을 다시 선택하세요.")
        elif i < len(d.rows):
            d.edit = None if d.edit == (i, side) else (i, side)
            self.notice("수정 취소는 Esc" if d.edit else "수정 취소")
        self.refresh()

    def pick(self, side, xy):
        d = self.session.current
        editing = d.edit is not None
        try:
            d.pick(side, xy)
        except ValueError as exc:
            self.notice(str(exc), error=True)
            return
        self.after_change(advance=not editing)

    def after_change(self, advance=False):
        d = self.session.current
        if len(d.rows) == COUNT and (d.dirty or advance):
            group, i = self.session.pairs[self.session.index]
            try:
                if d.dirty:
                    self.session.commit()
            except (OSError, ValueError) as exc:
                self.refresh()
                self.notice("저장 실패 · 변경 내용은 창에 유지됩니다.", error=True)
                messagebox.showerror("저장 실패", str(exc), parent=self.root)
                return
            next_idx = self.session.next_open(self.session.index)
            if advance and next_idx is not None:
                self.switch(next_idx)
            msg = f"{self.session.files[group].path.name}  {key(i,group)} 저장 완료"
            if all(item.saved and not item.dirty for item in self.session.drafts):
                msg += f"  ·  전체 {len(self.session.pairs)*COUNT}쌍 완료"
            self.notice(msg)
        else:
            self.notice("미저장 변경 있음" if d.dirty else "변경 사항 없음")
        self.refresh()

    def retry(self):
        self.after_change(advance=True)

    def undo(self):
        self.session.current.undo()
        self.after_change()

    def cancel(self):
        d = self.session.current
        if d.edit is not None:
            d.edit = None
        elif d.pending is not None:
            d.cancel_pending()
        else:
            return
        self.notice("선택 취소")
        self.refresh()

    def reset(self):
        d = self.session.current
        if not d.rows and d.pending is None:
            return
        if messagebox.askyesno("현재 프레임 쌍 초기화",
                               "현재 쌍의 선택을 비울까요?\n새로 5쌍을 완성하기 전까지 저장 파일은 유지됩니다.",
                               parent=self.root):
            d.clear()
            self.after_change()

    def close(self):
        if any(d.dirty for d in self.session.drafts):
            if not messagebox.askyesno("선택 종료", "저장하지 않은 변경 사항이 있습니다. 버리고 종료할까요?",
                                       parent=self.root):
                return
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e7", action="store_true", help="Set 1 원본 240과 463만 표시하고 E7.json에 저장")
    parser.add_argument("--check", action="store_true", help="입력 이미지와 저장 상태만 확인")
    args = parser.parse_args()
    if args.check:
        try:
            frames, session = read_frames(DATA, args.e7), Session(DATA, args.e7)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(f"입력 JPG {len(frames)}장 ({W}×{H})")
        for (g, i), d in zip(session.pairs, session.drafts):
            print(f"Set {g}  {key(i,g)}  {len(d.saved)}/{COUNT}")
        return
    if sys.platform == "win32":
        ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    try:
        App(root, e7=args.e7)
    except (ValueError, OSError) as exc:
        root.withdraw()
        messagebox.showerror("검증점 도구를 열 수 없습니다", str(exc), parent=root)
        root.destroy()
        return 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
