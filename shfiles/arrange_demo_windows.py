#!/usr/bin/env python3
"""Auto-tile RViz (left half) and Gazebo (right half) on X11 desktops.

Waits until BOTH Gazebo (main simulation window, ignoring small splash/dialog
windows) and RViz have finished loading before tiling them side-by-side, then
verifies their final geometry for a short settle period so Qt startup resizes
do not knock either window out of place.

Uses only the Python standard library and ``libX11.so.6`` via ``ctypes``.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import signal
import sys
import time
from typing import Dict, List, Optional, Tuple


class _XClientMessageData(ctypes.Union):
    _fields_ = [
        ("b", ctypes.c_char * 20),
        ("s", ctypes.c_short * 10),
        ("l", ctypes.c_long * 5),
    ]


class _XClientMessageEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("window", ctypes.c_ulong),
        ("message_type", ctypes.c_ulong),
        ("format", ctypes.c_int),
        ("data", _XClientMessageData),
    ]


class _XEvent(ctypes.Union):
    _fields_ = [
        ("type", ctypes.c_int),
        ("xclient", _XClientMessageEvent),
        ("pad", ctypes.c_long * 24),
    ]


_CLIENT_MESSAGE = 33
_SUBSTRUCTURE_REDIRECT_MASK = 1 << 20
_SUBSTRUCTURE_NOTIFY_MASK = 1 << 19
_ANY_PROPERTY_TYPE = 0


def _load_x11() -> ctypes.CDLL:
    x11 = ctypes.CDLL("libX11.so.6")
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x11.XCloseDisplay.restype = ctypes.c_int
    x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x11.XDefaultRootWindow.restype = ctypes.c_ulong
    x11.XDefaultScreen.argtypes = [ctypes.c_void_p]
    x11.XDefaultScreen.restype = ctypes.c_int
    x11.XDisplayWidth.argtypes = [ctypes.c_void_p, ctypes.c_int]
    x11.XDisplayWidth.restype = ctypes.c_int
    x11.XDisplayHeight.argtypes = [ctypes.c_void_p, ctypes.c_int]
    x11.XDisplayHeight.restype = ctypes.c_int
    x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    x11.XInternAtom.restype = ctypes.c_ulong
    x11.XGetWindowProperty.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_long,
        ctypes.c_long,
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    x11.XGetWindowProperty.restype = ctypes.c_int
    x11.XGetGeometry.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_uint),
    ]
    x11.XGetGeometry.restype = ctypes.c_int
    x11.XTranslateCoordinates.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulong),
    ]
    x11.XTranslateCoordinates.restype = ctypes.c_int
    x11.XFree.argtypes = [ctypes.c_void_p]
    x11.XFree.restype = ctypes.c_int
    x11.XSendEvent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_long,
        ctypes.POINTER(_XEvent),
    ]
    x11.XSendEvent.restype = ctypes.c_int
    x11.XMoveResizeWindow.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
    ]
    x11.XMoveResizeWindow.restype = ctypes.c_int
    x11.XFlush.argtypes = [ctypes.c_void_p]
    x11.XFlush.restype = ctypes.c_int
    x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
    x11.XSync.restype = ctypes.c_int
    return x11


class X11Tiler:
    """Minimal EWMH window inspector and mover/resizer."""

    def __init__(self, display_name: Optional[str] = None) -> None:
        self.x11 = _load_x11()
        raw = display_name.encode("utf-8") if display_name else None
        self.dpy = self.x11.XOpenDisplay(raw)
        if not self.dpy:
            raise RuntimeError(
                "cannot open X11 display {!r}".format(
                    display_name or os.environ.get("DISPLAY", "")
                )
            )
        self.root = int(self.x11.XDefaultRootWindow(self.dpy))
        self.screen = int(self.x11.XDefaultScreen(self.dpy))
        self.atoms = {
            name: int(self.x11.XInternAtom(self.dpy, name.encode("ascii"), 0))
            for name in (
                "_NET_WORKAREA",
                "_NET_CLIENT_LIST",
                "_NET_WM_NAME",
                "WM_NAME",
                "WM_CLASS",
                "_NET_WM_WINDOW_TYPE",
                "_NET_WM_WINDOW_TYPE_DIALOG",
                "_NET_WM_WINDOW_TYPE_SPLASH",
                "_NET_WM_WINDOW_TYPE_UTILITY",
                "_NET_WM_STATE",
                "_NET_WM_STATE_MAXIMIZED_HORZ",
                "_NET_WM_STATE_MAXIMIZED_VERT",
                "_NET_WM_STATE_FULLSCREEN",
                "_NET_MOVERESIZE_WINDOW",
                "_NET_FRAME_EXTENTS",
                "CARDINAL",
                "WINDOW",
                "ATOM",
            )
        }
        self._non_main_types = {
            self.atoms["_NET_WM_WINDOW_TYPE_DIALOG"],
            self.atoms["_NET_WM_WINDOW_TYPE_SPLASH"],
            self.atoms["_NET_WM_WINDOW_TYPE_UTILITY"],
        }

    def close(self) -> None:
        if self.dpy:
            self.x11.XCloseDisplay(self.dpy)
            self.dpy = None

    def __enter__(self) -> "X11Tiler":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _get_property(
        self, window: int, prop_atom: int, req_type: int = _ANY_PROPERTY_TYPE, length: int = 1024
    ):
        actual_type = ctypes.c_ulong()
        actual_fmt = ctypes.c_int()
        nitems = ctypes.c_ulong()
        bytes_after = ctypes.c_ulong()
        data = ctypes.c_void_p()
        status = self.x11.XGetWindowProperty(
            self.dpy,
            window,
            prop_atom,
            0,
            length,
            0,
            req_type,
            ctypes.byref(actual_type),
            ctypes.byref(actual_fmt),
            ctypes.byref(nitems),
            ctypes.byref(bytes_after),
            ctypes.byref(data),
        )
        if status != 0 or not data.value:
            return None
        try:
            if actual_fmt.value == 32:
                arr = (ctypes.c_ulong * nitems.value).from_address(data.value)
                return [int(v) for v in arr]
            if actual_fmt.value == 8:
                return ctypes.string_at(data.value, nitems.value)
            return None
        finally:
            self.x11.XFree(data)

    def get_workarea(self) -> Tuple[int, int, int, int]:
        wa = self._get_property(
            self.root, self.atoms["_NET_WORKAREA"], self.atoms["CARDINAL"], 16
        )
        if isinstance(wa, list) and len(wa) >= 4 and wa[2] > 0 and wa[3] > 0:
            return int(wa[0]), int(wa[1]), int(wa[2]), int(wa[3])
        width = int(self.x11.XDisplayWidth(self.dpy, self.screen))
        height = int(self.x11.XDisplayHeight(self.dpy, self.screen))
        return 0, 0, width, height

    def get_window_geometry(self, window: int) -> Optional[Tuple[int, int, int, int]]:
        """Return outer ``(x, y, width, height)`` in root coordinates."""
        root_ret = ctypes.c_ulong()
        x = ctypes.c_int()
        y = ctypes.c_int()
        w = ctypes.c_uint()
        h = ctypes.c_uint()
        bw = ctypes.c_uint()
        depth = ctypes.c_uint()
        if not self.x11.XGetGeometry(
            self.dpy,
            window,
            ctypes.byref(root_ret),
            ctypes.byref(x),
            ctypes.byref(y),
            ctypes.byref(w),
            ctypes.byref(h),
            ctypes.byref(bw),
            ctypes.byref(depth),
        ):
            return None
        rx = ctypes.c_int()
        ry = ctypes.c_int()
        child = ctypes.c_ulong()
        self.x11.XTranslateCoordinates(
            self.dpy, window, self.root, 0, 0, ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(child)
        )
        left, right, top, bottom = self._get_frame_extents(window)
        return (
            int(rx.value) - left,
            int(ry.value) - top,
            int(w.value) + left + right,
            int(h.value) + top + bottom,
        )

    def _is_dialog_or_splash(self, window: int) -> bool:
        wtypes = self._get_property(
            window, self.atoms["_NET_WM_WINDOW_TYPE"], self.atoms["ATOM"], 16
        )
        if isinstance(wtypes, list) and wtypes:
            return any(t in self._non_main_types for t in wtypes)
        return False

    def list_windows(self) -> List[Dict[str, object]]:
        clients = (
            self._get_property(
                self.root, self.atoms["_NET_CLIENT_LIST"], self.atoms["WINDOW"], 512
            )
            or []
        )
        results: List[Dict[str, object]] = []
        for wid in clients:
            raw_title = self._get_property(wid, self.atoms["_NET_WM_NAME"])
            if not raw_title:
                raw_title = self._get_property(wid, self.atoms["WM_NAME"])
            title = (
                raw_title.decode("utf-8", errors="replace").strip("\x00 ")
                if isinstance(raw_title, bytes)
                else ""
            )
            raw_class = self._get_property(wid, self.atoms["WM_CLASS"])
            if isinstance(raw_class, bytes):
                wm_class = " ".join(
                    part.decode("utf-8", errors="replace")
                    for part in raw_class.split(b"\x00")
                    if part
                )
            else:
                wm_class = ""
            geom = self.get_window_geometry(wid)
            results.append(
                {
                    "id": int(wid),
                    "title": title,
                    "wm_class": wm_class,
                    "geometry": geom,
                    "is_popup": self._is_dialog_or_splash(wid),
                }
            )
        return results

    def _send_client_message(
        self, window: int, message_type: int, data_longs: Tuple[int, int, int, int, int]
    ) -> None:
        ev = _XEvent()
        ev.xclient.type = _CLIENT_MESSAGE
        ev.xclient.send_event = 1
        ev.xclient.display = self.dpy
        ev.xclient.window = window
        ev.xclient.message_type = message_type
        ev.xclient.format = 32
        for idx, value in enumerate(data_longs):
            ev.xclient.data.l[idx] = int(value)
        self.x11.XSendEvent(
            self.dpy,
            self.root,
            0,
            _SUBSTRUCTURE_REDIRECT_MASK | _SUBSTRUCTURE_NOTIFY_MASK,
            ctypes.byref(ev),
        )

    def _get_frame_extents(self, window: int) -> Tuple[int, int, int, int]:
        ext = self._get_property(
            window, self.atoms["_NET_FRAME_EXTENTS"], self.atoms["CARDINAL"], 4
        )
        if isinstance(ext, list) and len(ext) >= 4:
            return int(ext[0]), int(ext[1]), int(ext[2]), int(ext[3])
        return 0, 0, 0, 0

    def place_window(self, window: int, x: int, y: int, width: int, height: int) -> None:
        self._send_client_message(
            window,
            self.atoms["_NET_WM_STATE"],
            (
                0,
                self.atoms["_NET_WM_STATE_MAXIMIZED_HORZ"],
                self.atoms["_NET_WM_STATE_MAXIMIZED_VERT"],
                2,
                0,
            ),
        )
        self._send_client_message(
            window,
            self.atoms["_NET_WM_STATE"],
            (
                0,
                self.atoms["_NET_WM_STATE_FULLSCREEN"],
                0,
                2,
                0,
            ),
        )
        self.x11.XSync(self.dpy, 0)

        left, right, top, bottom = self._get_frame_extents(window)
        inner_w = max(320, int(width) - left - right)
        inner_h = max(240, int(height) - top - bottom)
        flags = 10 | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (2 << 12)
        self._send_client_message(
            window,
            self.atoms["_NET_MOVERESIZE_WINDOW"],
            (flags, int(x), int(y), inner_w, inner_h),
        )
        self.x11.XMoveResizeWindow(
            self.dpy, window, int(x + left), int(y + top), inner_w, inner_h
        )
        self.x11.XFlush(self.dpy)


def classify_window(
    title: str,
    wm_class: str,
    geometry: Optional[Tuple[int, int, int, int]] = None,
    is_popup: bool = False,
) -> Optional[str]:
    """Return ``'rviz'`` or ``'gazebo'`` for main simulation windows only."""
    if is_popup:
        return None
    if geometry is not None:
        _, _, w, h = geometry
        # Ignore small Gazebo/Qt splash screens or transient progress bars.
        if w < 480 or h < 320:
            return None
    haystack = "{} {}".format(title, wm_class).lower()
    if not haystack.strip():
        return None
    if any(
        token in wm_class.lower()
        for token in ("edge", "firefox", "chrome", "chromium", "terminal", "code")
    ):
        return None
    if "rviz" in haystack:
        return "rviz"
    if "gazebo" in haystack or "gzclient" in haystack:
        return "gazebo"
    return None


def compute_split_rects(
    workarea: Tuple[int, int, int, int], gap_px: int = 0
) -> Dict[str, Tuple[int, int, int, int]]:
    """Split *workarea* ``(x, y, w, h)`` into left (RViz) and right (Gazebo) halves."""
    wx, wy, ww, wh = workarea
    gap = max(0, int(gap_px))
    left_w = max(320, (ww - gap) // 2)
    right_x = wx + left_w + gap
    right_w = max(320, ww - left_w - gap)
    return {
        "rviz": (wx, wy, left_w, wh),
        "gazebo": (right_x, wy, right_w, wh),
    }


def geometry_matches(
    actual: Optional[Tuple[int, int, int, int]],
    target: Tuple[int, int, int, int],
    tolerance_px: int = 40,
) -> bool:
    if actual is None:
        return False
    return all(abs(int(a) - int(b)) <= tolerance_px for a, b in zip(actual, target))


def find_target_windows(tiler: X11Tiler) -> Dict[str, Dict[str, object]]:
    """Pick the largest matching main window for each role (rviz / gazebo)."""
    best: Dict[str, Dict[str, object]] = {}
    for win in tiler.list_windows():
        geom = win.get("geometry")
        geom_tuple = geom if isinstance(geom, tuple) and len(geom) == 4 else None
        role = classify_window(
            str(win.get("title", "")),
            str(win.get("wm_class", "")),
            geometry=geom_tuple,
            is_popup=bool(win.get("is_popup", False)),
        )
        if role not in ("rviz", "gazebo"):
            continue
        area = (geom_tuple[2] * geom_tuple[3]) if geom_tuple else 0
        prev = best.get(role)
        prev_geom = prev.get("geometry") if prev else None
        prev_area = (
            prev_geom[2] * prev_geom[3]
            if isinstance(prev_geom, tuple) and len(prev_geom) == 4
            else -1
        )
        if prev is None or area >= prev_area:
            best[role] = win
    return best


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wait for Gazebo & RViz to load, then tile RViz left and Gazebo right."
    )
    parser.add_argument("--timeout-s", type=float, default=360.0)
    parser.add_argument(
        "--after-both-s",
        type=float,
        default=3.0,
        help="Wait this many seconds after BOTH Gazebo and RViz appear before tiling.",
    )
    parser.add_argument(
        "--settle-s",
        type=float,
        default=10.0,
        help="Keep verifying & re-applying window positions for this long after tiling.",
    )
    parser.add_argument("--poll-s", type=float, default=0.5)
    parser.add_argument("--gap-px", type=int, default=0)
    parser.add_argument(
        "--once",
        action="store_true",
        help="Tile any currently open RViz/Gazebo windows immediately and exit.",
    )
    parser.add_argument("--list", action="store_true", help="Print visible X11 windows and exit.")
    args = parser.parse_args(argv)

    stop_requested = False

    def _on_signal(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        tiler = X11Tiler()
    except Exception as exc:
        print("arrange_demo_windows: {}".format(exc), file=sys.stderr)
        return 1

    with tiler:
        workarea = tiler.get_workarea()
        rects = compute_split_rects(workarea, gap_px=args.gap_px)
        if args.list:
            print("workarea:", workarea)
            print("rects:", rects)
            for win in tiler.list_windows():
                geom = win["geometry"]
                role = classify_window(
                    str(win["title"]),
                    str(win["wm_class"]),
                    geometry=geom if isinstance(geom, tuple) else None,
                    is_popup=bool(win["is_popup"]),
                )
                print(
                    "  0x{:08x} role={!r} geom={!r} popup={} class={!r} title={!r}".format(
                        int(win["id"]), role, geom, win["is_popup"], win["wm_class"], win["title"]
                    )
                )
            return 0

        if args.once:
            targets = find_target_windows(tiler)
            for role, win in targets.items():
                x, y, w, h = rects[role]
                tiler.place_window(int(win["id"]), x, y, w, h)
                print(
                    "arrange_demo_windows: tiled {} (0x{:x}) -> {}x{}+{}+{}".format(
                        role, int(win["id"]), w, h, x, y
                    ),
                    flush=True,
                )
            return 0

        deadline = time.monotonic() + max(5.0, float(args.timeout_s))
        both_seen_at: Optional[float] = None
        first_tiled_at: Optional[float] = None
        announced_seen = set()

        # Phase 1: Wait until BOTH Gazebo and RViz main windows have loaded.
        while not stop_requested and time.monotonic() < deadline:
            now = time.monotonic()
            targets = find_target_windows(tiler)
            for role in ("gazebo", "rviz"):
                if role in targets and role not in announced_seen:
                    announced_seen.add(role)
                    print(
                        "arrange_demo_windows: detected {} main window (0x{:x}, geom={})".format(
                            role, int(targets[role]["id"]), targets[role]["geometry"]
                        ),
                        flush=True,
                    )
            if "gazebo" in targets and "rviz" in targets:
                if both_seen_at is None:
                    both_seen_at = now
                    print(
                        "arrange_demo_windows: both Gazebo and RViz are loaded; waiting {:.1f}s before tiling...".format(
                            float(args.after_both_s)
                        ),
                        flush=True,
                    )
                if now - both_seen_at >= max(0.0, float(args.after_both_s)):
                    if first_tiled_at is None:
                        first_tiled_at = now
                    all_aligned = True
                    for role in ("rviz", "gazebo"):
                        wid = int(targets[role]["id"])
                        target_rect = rects[role]
                        actual_geom = tiler.get_window_geometry(wid)
                        if not geometry_matches(actual_geom, target_rect):
                            all_aligned = False
                            tiler.place_window(wid, *target_rect)
                    if first_tiled_at == now:
                        print(
                            "arrange_demo_windows: tiled RViz (left {}) & Gazebo (right {})".format(
                                rects["rviz"], rects["gazebo"]
                            ),
                            flush=True,
                        )
                    if all_aligned and (now - first_tiled_at) >= max(2.0, float(args.settle_s)):
                        print("arrange_demo_windows: layout verified and settled.", flush=True)
                        return 0
                    if (now - first_tiled_at) >= max(2.0, float(args.settle_s)) + 6.0:
                        return 0
            else:
                both_seen_at = None
            time.sleep(max(0.2, float(args.poll_s)))

    return 0


if __name__ == "__main__":
    sys.exit(main())
