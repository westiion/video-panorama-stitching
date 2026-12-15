"""Tests use only in-memory images and temporary directories, never project data."""
import json
import os
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

if __package__:
    from . import select_checkpoints as cp
else:
    import select_checkpoints as cp


class Coordinates(unittest.TestCase):
    def test_fit_margins_and_pixel_centres(self):
        v = cp.View()
        v.resize(1280, 820)
        self.assertIsNone(v.pixel(0, 49))
        self.assertEqual(v.pixel(0, 50), (0, 0))
        self.assertEqual(v.pixel(1279, 769), (1279, 719))
        self.assertIsNone(v.pixel(1279, 770))
        v.resize(800, 360)
        self.assertEqual(v.size, (640, 360))
        self.assertIsNone(v.pixel(79, 1))
        self.assertEqual(v.pixel(80, 0), (1, 1))
        self.assertEqual(v.pixel(719, 359), (1279, 719))
        self.assertIsNone(v.pixel(720, 0))

    def test_zoom_pan_resize_match_displayed_pixels(self):
        # Encode the source pixel's index in its colour value.
        pixels = Image.new("I", (1280, 720))
        pixels.putdata(range(1280 * 720))
        v = cp.View()
        v.resize(643, 429)
        v.magnify(4.1, 500, 280)
        for w, h in [(643, 429), (710, 477), (800, 500)]:
            v.resize(w, h)
            for x, y in [(0, 0), (-391, -246), (-99999, -99999)]:
                v.place(x, y)
                tile, left, top = v.render(pixels)
                self.assertEqual((left, top, tile.size), (0, 0, (w, h)))
                # Compare every rendered pixel, including exact half-pixel ties.
                xs = np.array([v.pixel(i, 0)[0] for i in range(w)])
                ys = np.array([v.pixel(0, j)[1] for j in range(h)])
                np.testing.assert_array_equal(np.asarray(tile), ys[:, None]*1280 + xs)
                for i, j in [(0, 0), (332, 196), (w-1, h-1)]:
                    u, t = v.pixel(i, j)
                    self.assertEqual(tile.getpixel((i, j)), t * 1280 + u)
                    self.assertEqual(v.pixel(*v.screen((u, t))), (u, t))
        self.assertEqual(v.pixel(w-1, h-1), (1279, 719))
        v.fit()
        self.assertEqual(v.zoom, 1)


class Scratch(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)


class Selection(Scratch):
    def test_order_duplicates_undo_and_reset(self):
        d = cp.Draft()
        with self.assertRaises(ValueError):
            d.pick(1, (0, 0))
        d.pick(0, (0, 0))
        with self.assertRaises(ValueError):
            d.pick(0, (1, 2))
        d.pick(1, (1279, 719))
        with self.assertRaises(ValueError):
            d.pick(0, (0, 0))
        d.undo()
        self.assertEqual(d.pending, (0, 0))
        d.clear()
        self.assertFalse(d.dirty)
        d.undo()
        self.assertEqual(d.pending, (0, 0))
        d.undo()
        self.assertFalse(d.dirty)

    def test_complete_pairs_only_and_protect_files(self):
        session = cp.Session(self.data)
        path = self.data / "check_points/set1.json"
        for i in range(5):
            session.current.pick(0, (i, 0))
            with self.assertRaises(ValueError):
                session.commit()
            self.assertFalse(path.exists())
            session.current.pick(1, (i, 1))
        session.commit()
        reopened = cp.Session(self.data)
        self.assertEqual(reopened.index, 1)
        self.assertEqual(reopened.drafts[0].rows, session.current.rows)
        for invalid in ['{"0-1":[]}', '{"0-1":1,"0-1":2}', '{"2-0":[]}', '{']:
            path.write_text(invalid, encoding="utf-8")
            with self.assertRaises(ValueError):
                cp.Session(self.data)
            with self.assertRaises(OSError):
                session.commit()
            self.assertEqual(path.read_text(encoding="utf-8"), invalid)

    def test_bad_coordinate(self):
        for bad in (-1, 1280, True, float("nan"), "0"):
            with self.assertRaises(ValueError):
                cp.validate_rows([[bad, i, 0, i] for i in range(5)])


@unittest.skipUnless(os.environ.get("CHECKPOINT_GUI_TEST") == "1", "opt-in Tk test")
class Window(Scratch):
    def test_click_save_reopen_and_edit(self):
        for group, n in ((1, 4), (2, 2)):
            folder = self.data / "frames" / f"set{group}"
            folder.mkdir(parents=True)
            for i in range(n):
                Image.new("RGB", (1280, 720), (i, group, 0)).save(folder / f"frame_{i:03d}.jpg")
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.attributes("-alpha", 0.0)
        errors = []
        root.report_callback_exception = lambda cls, exc, tb: errors.append(exc)
        app = cp.App(root, self.data)
        root.geometry("1100x680")
        root.update()

        def click(side, x, y):
            pane = app.panes[side]
            expected = pane.view.pixel(x, y)
            self.assertIsNotNone(expected)
            pane.canvas.event_generate("<Button-1>", x=x, y=y)
            root.update()
            self.assertFalse(errors, errors)
            return expected

        records = {1: {}, 2: {}}
        for j, (group, index) in enumerate(cp.PAIRS):
            self.assertEqual(app.session.index, j)
            left, right = app.panes
            self.assertEqual(left.image.getpixel((0, 0)), app.images[group, index].getpixel((0, 0)))
            left.canvas.event_generate("<MouseWheel>", delta=120, x=250, y=170)
            root.update()
            self.assertGreater(left.view.zoom, 1)
            rows = []
            for i in range(5):
                a = click(0, 100+52*i, 180)
                self.assertTrue(left.canvas.find_withtag("marker"))
                self.assertEqual(app.session.current.pending, a)
                b = click(1, 120+52*i, 206)
                rows.append(list(a+b))
            records[group][cp.key(index)] = rows
            path = self.data / "check_points" / f"set{group}.json"
            self.assertEqual(json.loads(path.read_bytes()), records[group])

        self.assertIsNone(cp.Session(self.data).next_open(-1))
        app.tabs[0].invoke()
        root.update()
        app.slots[2][1].invoke()
        replacement = click(1, 360, 213)
        self.assertEqual(app.session.index, 0)
        original = cp.Session(self.data).current.rows
        self.assertEqual(original[2][2:], replacement)
        self.assertEqual(original[2][:2], tuple(records[1]["0-1"][2][:2]))
        app.undo_btn.invoke()
        self.assertEqual(json.loads((self.data / "check_points/set1.json").read_bytes()), records[1])
        with patch.object(cp.messagebox, "askyesno", return_value=True):
            app.reset_btn.invoke()
        self.assertEqual(app.session.current.rows, ())
        self.assertEqual(len(cp.Session(self.data).current.rows), 5)
        app.undo_btn.invoke()
        self.assertFalse(app.session.current.dirty)
        self.assertFalse(errors, errors)


if __name__ == "__main__":
    unittest.main()
