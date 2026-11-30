from __future__ import annotations

import math
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import OrderedDict
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

from PIL import Image as PILImage, ImageOps, ImageTk

from src.image import (HistogramComparator, LBTComparator, LCVBPComparator, ORBComparator, PHashComparator,
                       CNNComparator, CNNFeatureExtractor)
from src.metrics import Bhattacharyya, ChiSquare, Cosine, Euclidean, Hamming, Manhattan, Pearson


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

COLORS = {
    "bg": "#f3f4f6",
    "card": "#ffffff",
    "border": "#d8dce3",
    "text": "#1f2937",
    "muted": "#6b7280",
    "accent": "#2563eb",
    "accent_hover": "#1d4ed8",
    "accent_soft": "#dbeafe",
    "query": "#f59e0b",
    "preview_bg": "#1e2228",
    "preview_fg": "#9ca3af",
    "disabled": "#9ca3af",
}


def enable_hidpi():
    """Ostre renderowanie na ekranach ze skalowaniem (Windows). Wywołać przed tk.Tk()."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


# ==========================================
# 1. PARAMETRY METOD
# ==========================================

class ParamError(ValueError):
    pass


def _parse_int(text, label, lo, hi):
    try:
        value = int(str(text).strip())
    except ValueError:
        raise ParamError(f"„{label}”: podaj liczbę całkowitą.") from None
    if not lo <= value <= hi:
        raise ParamError(f"„{label}”: wartość musi być z zakresu {lo}–{hi}.")
    return value


class Param:
    """Pojedynczy parametr metody. Zmienne Tk są trwałe, więc wartości
    nie resetują się przy przełączaniu metod."""

    def __init__(self, key, label):
        self.key = key
        self.label = label

    def build(self, parent, row):
        raise NotImplementedError()

    def get(self):
        raise NotImplementedError()

    @staticmethod
    def _spinbox(parent, var, lo, hi, step):
        value = var.get()
        sb = ttk.Spinbox(parent, from_=lo, to=hi, increment=step, textvariable=var, width=6, justify="right")
        var.set(value)  # Spinbox potrafi nadpisać wartość dolną granicą zakresu
        return sb


class IntParam(Param):
    def __init__(self, key, label, default, lo, hi, step=1):
        super().__init__(key, label)
        self.default, self.lo, self.hi, self.step = default, lo, hi, step
        self._var = None

    def build(self, parent, row):
        self._ensure()
        ttk.Label(parent, text=self.label, style="Side.TLabel").grid(row=row, column=0, sticky="w", pady=3)
        self._spinbox(parent, self._var, self.lo, self.hi, self.step).grid(row=row, column=1, sticky="e", pady=3)

    def _ensure(self):
        if self._var is None:
            self._var = tk.StringVar(value=str(self.default))

    def get(self):
        self._ensure()
        return _parse_int(self._var.get(), self.label, self.lo, self.hi)


class SizeParam(Param):
    def __init__(self, key, label, default, lo, hi, step=1):
        super().__init__(key, label)
        self.default, self.lo, self.hi, self.step = default, lo, hi, step
        self._vars = None

    def build(self, parent, row):
        self._ensure()
        ttk.Label(parent, text=self.label, style="Side.TLabel").grid(row=row, column=0, sticky="w", pady=3)
        box = ttk.Frame(parent, style="Side.TFrame")
        self._spinbox(box, self._vars[0], self.lo, self.hi, self.step).pack(side=tk.LEFT)
        ttk.Label(box, text="×", style="SideMuted.TLabel").pack(side=tk.LEFT, padx=4)
        self._spinbox(box, self._vars[1], self.lo, self.hi, self.step).pack(side=tk.LEFT)
        box.grid(row=row, column=1, sticky="e", pady=3)

    def _ensure(self):
        if self._vars is None:
            self._vars = (tk.StringVar(value=str(self.default[0])), tk.StringVar(value=str(self.default[1])))

    def get(self):
        self._ensure()
        return tuple(_parse_int(v.get(), self.label, self.lo, self.hi) for v in self._vars)


class ChoiceParam(Param):
    def __init__(self, key, label, options, default):
        super().__init__(key, label)
        self.options = options
        self.default = default
        self._var = None

    def build(self, parent, row):
        self._ensure()
        ttk.Label(parent, text=self.label, style="Side.TLabel").grid(row=row, column=0, sticky="w", pady=3)
        ttk.Combobox(parent, textvariable=self._var, values=list(self.options), state="readonly", width=14) \
            .grid(row=row, column=1, sticky="e", pady=3)

    def _ensure(self):
        if self._var is None:
            self._var = tk.StringVar(value=self.default)

    def get(self):
        self._ensure()
        return self.options[self._var.get()]


def _metric_options(*metrics):
    return {m.name(): m for m in metrics}


# ==========================================
# 2. METODY WYSZUKIWANIA
# ==========================================

class Method:
    title = ""
    description = ""

    def __init__(self):
        self.params = self.make_params()

    def make_params(self):
        raise NotImplementedError()

    def build_params(self, parent):
        for row, param in enumerate(self.params):
            param.build(parent, row)

    def values(self):
        return {p.key: p.get() for p in self.params}

    def make_factory(self):
        """Waliduje parametry i zwraca (fabryka: ścieżka -> Comparator, metryka).
        Wywoływane w wątku GUI, fabryka może być użyta w wątku roboczym."""
        raise NotImplementedError()


class Histogram(Method):
    title = "Histogram kolorów"
    description = "Porównuje rozkład barw obrazów (histogram 2D odcień × nasycenie w przestrzeni HSV)."

    def make_params(self):
        return [
            ChoiceParam("metric", "Metryka",
                        _metric_options(Pearson(), ChiSquare(), Bhattacharyya(), Cosine(), Euclidean(), Manhattan()),
                        "Pearson"),
            SizeParam("bins", "Przedziały H × S", (50, 60), 1, 256),
        ]

    def make_factory(self):
        v = self.values()
        metric, bins = v["metric"], v["bins"]
        return (lambda path: HistogramComparator(path, metric, bins=bins)), metric


class _LocalPatternMethod(Method):
    comparator_cls = None

    def make_params(self):
        return [
            ChoiceParam("metric", "Metryka",
                        _metric_options(Euclidean(), Manhattan(), Cosine(), ChiSquare(), Pearson(), Bhattacharyya()),
                        "Euclidean"),
            SizeParam("resize", "Rozmiar obrazu", (256, 256), 16, 2048, 16),
            SizeParam("field", "Rozmiar komórki", (16, 16), 2, 512, 2),
            IntParam("R", "Promień R", 1, 1, 16),
            IntParam("P", "Liczba punktów P", 8, 1, 16),
        ]

    def make_factory(self):
        v = self.values()
        (rw, rh), (fw, fh) = v["resize"], v["field"]
        if rw % fw or rh % fh:
            raise ParamError(f"Rozmiar obrazu ({rw}×{rh}) musi być podzielny przez rozmiar komórki ({fw}×{fh}).")
        cls, metric = self.comparator_cls, v["metric"]
        return (lambda path: cls(path, metric, R=v["R"], P=v["P"], resize=v["resize"], field=v["field"])), metric


class LBT(_LocalPatternMethod):
    title = "Tekstura (LBP)"
    description = "Local Binary Patterns na obrazie w skali szarości – histogramy wzorców liczone w komórkach siatki."
    comparator_cls = LBTComparator


class LCVBP(_LocalPatternMethod):
    title = "Tekstura kolorowa (LCVBP)"
    description = "Wzorce binarne liczone dla normy wektora koloru oraz stosunków kanałów RGB (odporne na oświetlenie)."
    comparator_cls = LCVBPComparator


class ScoreKind:
    """Opis wyniku dla metod, które nie używają metryki z src.metrics (np. ORB)."""

    def __init__(self, name, higher_is_better=True):
        self._name, self._reverse = name, higher_is_better

    def name(self):
        return self._name

    def reverse_sort(self):
        return self._reverse


class ORB(Method):
    title = "Punkty kluczowe (ORB)"
    description = ("Detekcja punktów kluczowych ORB i dopasowanie deskryptorów binarnych (Brute-Force, "
                   "odległość Hamminga). Niezmiennicze względem obrotu – wynik to liczba poprawnych dopasowań.")

    def make_params(self):
        return [
            ChoiceParam("normalize", "Wynik", {"Liczba par": False, "Udział par": True}, "Liczba par"),
            IntParam("n_features", "Liczba punktów", 1000, 50, 10000, 50),
            IntParam("max_size", "Maks. bok obrazu", 640, 128, 4096, 64),
            IntParam("ratio", "Test Lowe'a (%)", 75, 50, 95, 5),
            ChoiceParam("ransac", "Weryfikacja RANSAC", {"Tak": True, "Nie": False}, "Tak"),
        ]

    def make_factory(self):
        v = self.values()
        score = ScoreKind("udział dopasowań" if v["normalize"] else "liczba dopasowań")
        kwargs = dict(n_features=v["n_features"], max_size=v["max_size"], ratio=v["ratio"] / 100,
                      ransac=v["ransac"], normalize=v["normalize"])
        return (lambda path: ORBComparator(path, **kwargs)), score


class PHash(Method):
    title = "Haszowanie percepcyjne (pHash)"
    description = ("Obraz zmniejszony do kwadratu i przekształcony DCT; niskie częstotliwości porównane z "
                   "medianą dają krótki hash binarny. Wynik: odległość Hamminga (liczba różnych bitów).")

    def make_params(self):
        return [
            IntParam("hash_size", "Rozmiar hasha (N)", 8, 4, 32),
            IntParam("factor", "Nadpróbkowanie DCT", 4, 1, 8),
            ChoiceParam("threshold", "Próg", {"Mediana": "median", "Średnia": "mean"}, "Mediana"),
        ]

    def make_factory(self):
        v = self.values()
        metric = Hamming()
        return (lambda path: PHashComparator(path, metric, hash_size=v["hash_size"], factor=v["factor"],
                                             threshold=v["threshold"])), metric


class _CNNFactory:
    """Fabryka komparatorów z krokiem `prepare` – wątek roboczy ładuje model,
    zanim zacznie liczyć postęp (pierwsze uruchomienie może pobierać wagi)."""

    status = "Ładowanie modelu sieci…"

    def __init__(self, metric, model, device):
        self.metric, self.model, self.device = metric, model, device

    def prepare(self):
        CNNFeatureExtractor.get(self.model, self.device)

    def __call__(self, path):
        return CNNComparator(path, self.metric, model=self.model, device=self.device)


class ResNet(Method):
    title = "Sieć neuronowa (ResNet)"
    description = ("Wytrenowana na ImageNet sieć ResNet jako ekstraktor cech – porównywane są wektory "
                   "z przedostatniej warstwy (512 / 2048 wartości). Rozpoznaje podobną treść obrazu.")

    def make_params(self):
        return [
            ChoiceParam("model", "Model", {name: name for name in CNNFeatureExtractor.MODELS}, "ResNet50"),
            ChoiceParam("device", "Urządzenie", {"Auto": "auto", "GPU (CUDA)": "cuda", "CPU": "cpu"}, "Auto"),
            ChoiceParam("metric", "Metryka", _metric_options(Cosine(), Euclidean(), Manhattan()), "Cosine"),
        ]

    def make_factory(self):
        v = self.values()
        return _CNNFactory(v["metric"], v["model"], v["device"]), v["metric"]


# ==========================================
# 3. NARZĘDZIA
# ==========================================

def format_score(value):
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "—"
    a = abs(value)
    if float(value).is_integer() and (a >= 1 or a == 0):  # np. liczba dopasowań ORB
        return str(int(value))
    if a >= 1000:
        return f"{value:,.0f}".replace(",", " ")
    if a >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def shorten(text, limit):
    return text if len(text) <= limit else text[: limit - 1] + "…"


def same_file(a, b):
    return a is not None and b is not None and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def open_with_system(path):
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


# ==========================================
# 4. INTERFEJS GRAFICZNY (GUI)
# ==========================================

class SimilarImagesApp:
    THUMB = 112          # rozmiar miniatury w punktach (przed skalowaniem DPI)
    PAGE_SIZE = 30
    THUMB_CACHE_LIMIT = 600

    def __init__(self, root):
        self.root = root
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96.0)
        self.thumb_px = int(self.THUMB * self.scale)

        root.title("Wyszukiwarka podobnych obrazów")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(int(1380 * self.scale), int(sw * 0.92)), min(int(840 * self.scale), int(sh * 0.88))
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 3)}")
        root.minsize(int(1000 * self.scale), int(620 * self.scale))
        root.configure(bg=COLORS["bg"])

        # Stan aplikacji
        self.folder = None
        self.all_images = []      # wszystkie obrazy w folderze (alfabetycznie)
        self.images = []          # aktualna kolejność w galerii (alfabetyczna lub wg wyników)
        self.scores = {}          # ścieżka -> wynik
        self.ranks = {}           # ścieżka -> pozycja w rankingu
        self.failed = set()
        self.results_info = None  # opis ostatniego wyszukiwania
        self.query_path = None
        self.preview_path = None
        self.page = 0

        self._thumb_cache = OrderedDict()
        self._blank_thumb = None
        self._tiles = {}
        self._tile_cols = 0
        self._thumb_job = None
        self._thumb_generation = 0
        self._preview_pil = None
        self._preview_photo = None
        self._preview_job = None
        self._query_photo = None
        self._search = None

        self.methods = {m.title: m for m in (Histogram(), LBT(), LCVBP(), ORB(), PHash(), ResNet())}

        self._setup_style()
        self._build_ui()
        self._bind_keys()
        self._refresh_all()
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- wygląd ----------

    def _setup_style(self):
        c = COLORS
        base = tkfont.nametofont("TkDefaultFont")
        family = "Segoe UI" if "Segoe UI" in tkfont.families() else base.actual("family")
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
            tkfont.nametofont(name).configure(family=family, size=10)
        self.font_title = (family, 12, "bold")
        self.font_section = (family, 9, "bold")
        self.font_small = (family, 9)
        self.font_bold = (family, 10, "bold")

        st = ttk.Style(self.root)
        st.theme_use("clam")
        st.configure(".", background=c["bg"], foreground=c["text"], bordercolor=c["border"],
                     lightcolor=c["card"], darkcolor=c["border"], focuscolor=c["accent"])

        st.configure("TFrame", background=c["bg"])
        st.configure("Side.TFrame", background=c["card"])
        st.configure("Card.TFrame", background=c["card"])
        st.configure("TLabel", background=c["bg"])
        st.configure("Side.TLabel", background=c["card"])
        st.configure("SideMuted.TLabel", background=c["card"], foreground=c["muted"], font=self.font_small)
        st.configure("Section.TLabel", background=c["card"], foreground=c["muted"], font=self.font_section)
        st.configure("Card.TLabel", background=c["card"])
        st.configure("CardTitle.TLabel", background=c["card"], font=self.font_title)
        st.configure("CardMuted.TLabel", background=c["card"], foreground=c["muted"], font=self.font_small)
        st.configure("Status.TLabel", background=c["bg"], foreground=c["muted"], font=self.font_small, padding=(12, 4))

        st.configure("TButton", background="#eceff3", padding=(10, 5), relief="flat",
                     bordercolor=c["border"], lightcolor="#eceff3", darkcolor="#eceff3")
        st.map("TButton",
               background=[("disabled", c["bg"]), ("pressed", c["accent_soft"]), ("active", "#e1e6ed")],
               lightcolor=[("disabled", c["bg"]), ("pressed", c["accent_soft"]), ("active", "#e1e6ed")],
               darkcolor=[("disabled", c["bg"]), ("pressed", c["accent_soft"]), ("active", "#e1e6ed")],
               bordercolor=[("disabled", "#e5e7eb"), ("focus", c["accent"])],
               foreground=[("disabled", c["disabled"])])
        st.configure("Accent.TButton", background=c["accent"], foreground="white", font=self.font_bold,
                     padding=(10, 9), bordercolor=c["accent"], lightcolor=c["accent"], darkcolor=c["accent"])
        st.map("Accent.TButton",
               background=[("disabled", c["disabled"]), ("pressed", c["accent_hover"]), ("active", c["accent_hover"])],
               foreground=[("disabled", "white")])
        st.configure("Nav.TButton", padding=(8, 3))

        st.configure("TCombobox", padding=4, arrowsize=14)
        st.map("TCombobox", fieldbackground=[("readonly", c["card"])], selectbackground=[("readonly", c["card"])],
               selectforeground=[("readonly", c["text"])])
        st.configure("TSpinbox", padding=3, arrowsize=12)
        st.configure("Horizontal.TProgressbar", background=c["accent"], troughcolor=c["bg"],
                     bordercolor=c["border"], lightcolor=c["accent"], darkcolor=c["accent"])
        st.configure("TPanedwindow", background=c["bg"])
        st.configure("Sash", sashthickness=int(6 * self.scale), gripcount=0, background=c["bg"])
        st.configure("Vertical.TScrollbar", background=c["card"], troughcolor=c["bg"], arrowsize=12)

        self.root.option_add("*TCombobox*Listbox.font", (family, 10))
        self.root.option_add("*TCombobox*Listbox.selectBackground", c["accent"])

    def px(self, value):
        return int(value * self.scale)

    # ---------- budowa interfejsu ----------

    def _build_ui(self):
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(self.root, style="Side.TFrame", padding=(self.px(16), self.px(8), self.px(16), self.px(16)))
        sidebar.grid(row=0, column=0, sticky="ns")
        self._build_sidebar(sidebar)

        pane = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        pane.grid(row=0, column=1, sticky="nsew", padx=(self.px(10), self.px(10)), pady=(self.px(10), 0))
        preview = ttk.Frame(pane, style="Card.TFrame")
        gallery = ttk.Frame(pane, style="Card.TFrame")
        pane.add(preview, weight=3)
        pane.add(gallery, weight=2)
        self._build_preview(preview)
        self._build_gallery(gallery)
        self._pane = pane
        pane.bind("<Configure>", self._init_sash)

        self.lbl_status = ttk.Label(self.root, style="Status.TLabel",
                                    text="Ctrl+O – otwórz folder   ·   ←/→ – poprzedni/następny   ·   "
                                         "PgUp/PgDn – strony   ·   dwuklik – ustaw wzorzec   ·   Enter – szukaj")
        self.lbl_status.grid(row=1, column=0, columnspan=2, sticky="ew")

    def _init_sash(self, event):
        # Pozycję separatora ustawiamy dopiero, gdy panel ma już realną szerokość
        if event.width > 100:
            self._pane.unbind("<Configure>")
            self._pane.sashpos(0, int(event.width * 0.55))

    def _section(self, parent, title, first=False):
        ttk.Label(parent, text=title.upper(), style="Section.TLabel") \
            .pack(anchor=tk.W, pady=(self.px(8) if first else self.px(18), self.px(6)))

    def _build_sidebar(self, parent):
        wrap = self.px(270)

        # --- Baza zdjęć ---
        self._section(parent, "1. Baza zdjęć", first=True)
        ttk.Button(parent, text="Otwórz folder…", command=self.load_folder).pack(fill=tk.X)
        self.lbl_folder = ttk.Label(parent, style="SideMuted.TLabel", wraplength=wrap)
        self.lbl_folder.pack(anchor=tk.W, pady=(self.px(4), 0))

        # --- Obraz wzorcowy ---
        self._section(parent, "2. Obraz wzorcowy")
        box = tk.Frame(parent, bg=COLORS["preview_bg"], width=wrap, height=self.px(150))
        box.pack(fill=tk.X)
        box.pack_propagate(False)
        self.lbl_query_img = tk.Label(box, bg=COLORS["preview_bg"], fg=COLORS["preview_fg"], font=self.font_small,
                                      text="Nie wybrano\n(dwuklik na miniaturze)", cursor="hand2")
        self.lbl_query_img.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        self.lbl_query_img.bind("<Button-1>", lambda e: self.query_path and self.show_preview(self.query_path))
        self.lbl_query_name = ttk.Label(parent, style="SideMuted.TLabel", wraplength=wrap)
        self.lbl_query_name.pack(anchor=tk.W, pady=(self.px(4), self.px(4)))
        row = ttk.Frame(parent, style="Side.TFrame")
        row.pack(fill=tk.X)
        row.columnconfigure((0, 1), weight=1, uniform="q")
        self.btn_use_preview = ttk.Button(row, text="Użyj podglądu", command=lambda: self.set_query(self.preview_path))
        self.btn_use_preview.grid(row=0, column=0, sticky="ew", padx=(0, self.px(3)))
        ttk.Button(row, text="Z pliku…", command=self.choose_query_file).grid(row=0, column=1, sticky="ew",
                                                                              padx=(self.px(3), 0))

        # --- Metoda ---
        self._section(parent, "3. Metoda i parametry")
        self.method_var = tk.StringVar(value=next(iter(self.methods)))
        cb = ttk.Combobox(parent, textvariable=self.method_var, values=list(self.methods), state="readonly")
        cb.pack(fill=tk.X)
        cb.bind("<<ComboboxSelected>>", lambda e: self.on_method_change())
        self.lbl_method_desc = ttk.Label(parent, style="SideMuted.TLabel", wraplength=wrap, justify=tk.LEFT)
        self.lbl_method_desc.pack(anchor=tk.W, fill=tk.X, pady=(self.px(6), self.px(6)))
        self.params_frame = ttk.Frame(parent, style="Side.TFrame")
        self.params_frame.pack(fill=tk.X)
        self.params_frame.columnconfigure(0, weight=1)
        self.on_method_change()

        # --- Wyszukiwanie (przyklejone do dołu) ---
        bottom = ttk.Frame(parent, style="Side.TFrame")
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        self.btn_search = ttk.Button(bottom, text="Szukaj podobnych", style="Accent.TButton", command=self.toggle_search)
        self.btn_search.pack(fill=tk.X)
        self.progress = ttk.Progressbar(bottom, orient=tk.HORIZONTAL, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(self.px(8), self.px(2)))
        self.lbl_progress = ttk.Label(bottom, style="SideMuted.TLabel", text="Gotowy", wraplength=wrap)
        self.lbl_progress.pack(anchor=tk.W)

    def _build_preview(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        head = ttk.Frame(parent, style="Card.TFrame", padding=(self.px(14), self.px(10), self.px(14), self.px(8)))
        head.grid(row=0, column=0, sticky="ew")
        self.lbl_preview_title = ttk.Label(head, style="CardTitle.TLabel", text="Podgląd")
        self.lbl_preview_title.pack(anchor=tk.W)
        self.lbl_preview_info = ttk.Label(head, style="CardMuted.TLabel", text="")
        self.lbl_preview_info.pack(anchor=tk.W)

        self.preview_box = tk.Frame(parent, bg=COLORS["preview_bg"])
        self.preview_box.grid(row=1, column=0, sticky="nsew", padx=self.px(10))
        self.lbl_preview = tk.Label(self.preview_box, bg=COLORS["preview_bg"], fg=COLORS["preview_fg"],
                                    text="Otwórz folder ze zdjęciami (Ctrl+O)", font=self.font_bold)
        self.lbl_preview.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        self.lbl_preview.bind("<Double-Button-1>", lambda e: self.open_preview_external())
        self.preview_box.bind("<Configure>", self._schedule_preview_render)

        foot = ttk.Frame(parent, style="Card.TFrame", padding=self.px(10))
        foot.grid(row=2, column=0, sticky="ew")
        self.btn_prev_img = ttk.Button(foot, text="◀  Poprzedni", command=lambda: self.step_preview(-1))
        self.btn_prev_img.pack(side=tk.LEFT)
        self.btn_next_img = ttk.Button(foot, text="Następny  ▶", command=lambda: self.step_preview(1))
        self.btn_next_img.pack(side=tk.RIGHT)
        mid = ttk.Frame(foot, style="Card.TFrame")
        mid.pack(side=tk.TOP)
        self.btn_set_query = ttk.Button(mid, text="★  Ustaw jako wzorzec", command=lambda: self.set_query(self.preview_path))
        self.btn_set_query.pack(side=tk.LEFT, padx=self.px(4))
        self.btn_open_ext = ttk.Button(mid, text="Otwórz plik", command=self.open_preview_external)
        self.btn_open_ext.pack(side=tk.LEFT, padx=self.px(4))

    def _build_gallery(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        head = ttk.Frame(parent, style="Card.TFrame", padding=(self.px(14), self.px(10), self.px(10), self.px(8)))
        head.grid(row=0, column=0, sticky="ew")
        self.btn_clear = ttk.Button(head, text="Wyczyść wyniki", command=self.clear_results)
        self.btn_clear.pack(side=tk.RIGHT, anchor=tk.N)
        ttk.Label(head, style="CardTitle.TLabel", text="Galeria").pack(anchor=tk.W)
        self.lbl_gallery_info = ttk.Label(head, style="CardMuted.TLabel", text="")
        self.lbl_gallery_info.pack(anchor=tk.W)

        body = ttk.Frame(parent, style="Card.TFrame")
        body.grid(row=1, column=0, sticky="nsew", padx=(self.px(6), 0))
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(body, bg=COLORS["card"], highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(body, orient=tk.VERTICAL, command=self.canvas.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=sb.set)
        self.gallery_inner = tk.Frame(self.canvas, bg=COLORS["card"])
        self._gallery_window = self.canvas.create_window((0, 0), window=self.gallery_inner, anchor="nw")
        self.gallery_inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", self._on_gallery_resize)
        self.root.bind_all("<MouseWheel>", self._on_mousewheel, add="+")
        self.root.bind_all("<Button-4>", self._on_mousewheel, add="+")
        self.root.bind_all("<Button-5>", self._on_mousewheel, add="+")

        nav = ttk.Frame(parent, style="Card.TFrame", padding=self.px(10))
        nav.grid(row=2, column=0, sticky="ew")
        inner = ttk.Frame(nav, style="Card.TFrame")
        inner.pack()
        self.btn_first = ttk.Button(inner, text="«", width=3, style="Nav.TButton", command=lambda: self.go_page(0))
        self.btn_prev = ttk.Button(inner, text="‹", width=3, style="Nav.TButton", command=lambda: self.go_page(self.page - 1))
        self.lbl_page = ttk.Label(inner, style="Card.TLabel", width=16, anchor=tk.CENTER)
        self.btn_next = ttk.Button(inner, text="›", width=3, style="Nav.TButton", command=lambda: self.go_page(self.page + 1))
        self.btn_last = ttk.Button(inner, text="»", width=3, style="Nav.TButton", command=lambda: self.go_page(self.page_count() - 1))
        for w in (self.btn_first, self.btn_prev, self.lbl_page, self.btn_next, self.btn_last):
            w.pack(side=tk.LEFT, padx=2)

    def _bind_keys(self):
        r = self.root
        r.bind("<Control-o>", lambda e: self.load_folder())
        r.bind("<Return>", lambda e: None if self._search else self.toggle_search())
        r.bind("<Escape>", lambda e: self.cancel_search())
        r.bind("<Left>", lambda e: self._nav_key(e, lambda: self.step_preview(-1)))
        r.bind("<Right>", lambda e: self._nav_key(e, lambda: self.step_preview(1)))
        r.bind("<Prior>", lambda e: self._nav_key(e, lambda: self.go_page(self.page - 1)))
        r.bind("<Next>", lambda e: self._nav_key(e, lambda: self.go_page(self.page + 1)))

    @staticmethod
    def _nav_key(event, action):
        if isinstance(event.widget, (tk.Entry, ttk.Entry)):  # Spinbox/Combobox dziedziczą po ttk.Entry
            return
        action()

    # ---------- metody / parametry ----------

    def current_method(self):
        return self.methods[self.method_var.get()]

    def on_method_change(self):
        for w in self.params_frame.winfo_children():
            w.destroy()
        method = self.current_method()
        self.lbl_method_desc.config(text=method.description)
        method.build_params(self.params_frame)

    # ---------- folder i wzorzec ----------

    def load_folder(self):
        if self._search:
            return
        folder = filedialog.askdirectory(title="Wybierz folder ze zdjęciami", initialdir=self.folder or os.getcwd())
        if not folder:
            return
        files = sorted((f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS)), key=str.lower)
        if not files:
            messagebox.showinfo("Brak zdjęć", "W wybranym folderze nie znaleziono żadnych obrazów\n"
                                              f"({', '.join(IMAGE_EXTENSIONS)}).")
            return
        self.folder = folder
        self.all_images = [os.path.normpath(os.path.join(folder, f)) for f in files]
        self._reset_results()
        if self.query_path and not os.path.exists(self.query_path):
            self.set_query(None)
        self.page = 0
        self.show_preview(self.all_images[0])
        self._refresh_all()
        self.set_status(f"Wczytano {len(self.all_images)} obrazów z folderu {folder}")

    def choose_query_file(self):
        path = filedialog.askopenfilename(
            title="Wybierz obraz wzorcowy", initialdir=self.folder or os.getcwd(),
            filetypes=[("Obrazy", " ".join(f"*{e}" for e in IMAGE_EXTENSIONS)), ("Wszystkie pliki", "*.*")])
        if path:
            self.set_query(path)

    def set_query(self, path):
        self.query_path = path
        if path is None:
            self._query_photo = None
            self.lbl_query_img.config(image="", text="Nie wybrano\n(dwuklik na miniaturze)")
            self.lbl_query_name.config(text="")
        else:
            try:
                img = self._open_image(path, (self.px(270), self.px(150)))
                self._query_photo = ImageTk.PhotoImage(img)
                self.lbl_query_img.config(image=self._query_photo, text="")
            except Exception as e:
                self._query_photo = None
                self.lbl_query_img.config(image="", text=f"Błąd odczytu:\n{e}")
            in_folder = any(same_file(path, p) for p in self.all_images)
            self.lbl_query_name.config(text=os.path.basename(path) + ("" if in_folder else "   (spoza folderu)"))
            self.set_status(f"Wzorzec: {os.path.basename(path)}")
        self._update_tile_styles()
        self._refresh_controls()

    # ---------- podgląd ----------

    @staticmethod
    def _open_image(path, max_size):
        img = PILImage.open(path)
        img.draft("RGB", max_size)  # szybkie dekodowanie JPEG w niższej rozdzielczości
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        img.thumbnail(max_size)
        return img

    def show_preview(self, path):
        self.preview_path = path
        self._preview_pil = None
        self._preview_dims = None
        if path:
            try:
                with PILImage.open(path) as raw:
                    w, h = raw.size
                    # Orientacje EXIF 5–8 oznaczają obrót o 90° – zamieniamy wymiary
                    self._preview_dims = (h, w) if raw.getexif().get(0x0112) in (5, 6, 7, 8) else (w, h)
                self._preview_pil = self._open_image(path, (2000, 2000))
            except Exception as e:
                self.lbl_preview.config(image="", text=f"Nie udało się wczytać obrazu:\n{e}")
        # Przejdź na stronę, na której jest obraz
        if path in self.images:
            page = self.images.index(path) // self.PAGE_SIZE
            if page != self.page:
                self.page = page
                self.render_gallery()
        self._render_preview()
        self._update_preview_info()
        self._update_tile_styles()
        self._refresh_controls()
        self._scroll_tile_into_view(path)

    def _update_preview_info(self):
        path = self.preview_path
        if not path:
            self.lbl_preview_title.config(text="Podgląd")
            self.lbl_preview_info.config(text="")
            return
        self.lbl_preview_title.config(text=os.path.basename(path))
        parts = []
        if path in self.images:
            parts.append(f"{self.images.index(path) + 1} / {len(self.images)}")
        if self._preview_dims:
            parts.append(f"{self._preview_dims[0]}×{self._preview_dims[1]} px")
        if same_file(path, self.query_path):
            parts.append("★ obraz wzorcowy")
        elif path in self.ranks:
            info = self.results_info
            parts.append(f"miejsce #{self.ranks[path]}  ·  wynik {format_score(self.scores[path])} "
                         f"({info['metric']}, {info['direction']})")
        elif path in self.failed:
            parts.append("błąd przetwarzania")
        self.lbl_preview_info.config(text="   ·   ".join(parts))

    def _schedule_preview_render(self, _event=None):
        if self._preview_job:
            self.root.after_cancel(self._preview_job)
        self._preview_job = self.root.after(40, self._render_preview)

    def _render_preview(self):
        self._preview_job = None
        if self._preview_pil is None:
            if not self.preview_path:
                self.lbl_preview.config(image="", text="Otwórz folder ze zdjęciami (Ctrl+O)")
            return
        w = self.preview_box.winfo_width() - self.px(16)
        h = self.preview_box.winfo_height() - self.px(16)
        if w < 20 or h < 20:
            return
        img = self._preview_pil
        ratio = min(w / img.width, h / img.height, 4.0)
        size = (max(1, int(img.width * ratio)), max(1, int(img.height * ratio)))
        self._preview_photo = ImageTk.PhotoImage(img.resize(size, PILImage.Resampling.LANCZOS))
        self.lbl_preview.config(image=self._preview_photo, text="")

    def step_preview(self, delta):
        if not self.images:
            return
        idx = self.images.index(self.preview_path) if self.preview_path in self.images else -delta
        new = max(0, min(len(self.images) - 1, idx + delta))
        if self.images[new] != self.preview_path:
            self.show_preview(self.images[new])

    def open_preview_external(self):
        if self.preview_path:
            try:
                open_with_system(self.preview_path)
            except Exception as e:
                messagebox.showerror("Błąd", f"Nie udało się otworzyć pliku:\n{e}")

    # ---------- galeria ----------

    def page_count(self):
        return max(1, math.ceil(len(self.images) / self.PAGE_SIZE))

    def go_page(self, page):
        page = max(0, min(self.page_count() - 1, page))
        if page != self.page:
            self.page = page
            self.render_gallery()
            self._refresh_controls()

    def render_gallery(self):
        self._thumb_generation += 1
        if self._thumb_job:
            self.root.after_cancel(self._thumb_job)
            self._thumb_job = None
        for w in self.gallery_inner.winfo_children():
            w.destroy()
        self._tiles.clear()
        self._tile_cols = 0

        start = self.page * self.PAGE_SIZE
        page_paths = self.images[start:start + self.PAGE_SIZE]
        for path in page_paths:
            self._tiles[path] = self._make_tile(path)
        self._layout_tiles()
        self._update_tile_styles()
        self.canvas.yview_moveto(0)
        self._load_thumbs_async([p for p in page_paths if p not in self._thumb_cache])

    def _make_tile(self, path):
        c = COLORS
        tile = tk.Frame(self.gallery_inner, bg=c["card"], highlightthickness=self.px(2), cursor="hand2")
        if self._blank_thumb is None:
            self._blank_thumb = tk.PhotoImage(width=self.thumb_px, height=self.thumb_px)
        # Z obrazem width/height są w pikselach – kafelki mają stały rozmiar niezależnie od proporcji zdjęcia
        img = tk.Label(tile, bg=c["bg"], width=self.thumb_px, height=self.thumb_px, compound=tk.CENTER,
                       image=self._thumb_cache.get(path, self._blank_thumb), fg=c["muted"])
        if path not in self._thumb_cache:
            img.config(text="…")
        img.pack(padx=self.px(3), pady=(self.px(3), 0))
        cap = tk.Label(tile, bg=c["card"], fg=c["muted"], font=self.font_small, text=self._caption(path))
        cap.pack(fill=tk.X, pady=(self.px(1), self.px(2)))
        tile.img_label, tile.caption = img, cap
        for w in (tile, img, cap):
            w.bind("<Button-1>", lambda e, p=path: self.show_preview(p))
            w.bind("<Double-Button-1>", lambda e, p=path: self.set_query(p))
        return tile

    def _caption(self, path):
        if same_file(path, self.query_path) and self.results_info:
            return "★ wzorzec"
        if path in self.ranks:
            return f"#{self.ranks[path]}  ·  {format_score(self.scores[path])}"
        if path in self.failed:
            return "⚠ błąd"
        return shorten(os.path.basename(path), 18)

    def _load_thumbs_async(self, paths):
        gen = self._thumb_generation

        def step():
            self._thumb_job = None
            if gen != self._thumb_generation or not paths:
                return
            path = paths.pop(0)
            try:
                photo = ImageTk.PhotoImage(self._open_image(path, (self.thumb_px, self.thumb_px)))
                self._thumb_cache[path] = photo
                while len(self._thumb_cache) > self.THUMB_CACHE_LIMIT:
                    self._thumb_cache.popitem(last=False)
                tile = self._tiles.get(path)
                if tile:
                    tile.img_label.config(image=photo, text="")
            except Exception:
                tile = self._tiles.get(path)
                if tile:
                    tile.img_label.config(text="⚠", fg="#dc2626")
            self._thumb_job = self.root.after(1, step)

        self._thumb_job = self.root.after(1, step)

    def _on_gallery_resize(self, event):
        self.canvas.itemconfigure(self._gallery_window, width=event.width)
        self._layout_tiles()

    def _layout_tiles(self):
        tile_w = self.thumb_px + self.px(16)
        cols = max(1, self.canvas.winfo_width() // tile_w)
        if cols == self._tile_cols:
            return
        for c in range(max(cols, self._tile_cols)):
            self.gallery_inner.columnconfigure(c, weight=1 if c < cols else 0)
        self._tile_cols = cols
        for i, tile in enumerate(self._tiles.values()):
            tile.grid(row=i // cols, column=i % cols, padx=self.px(3), pady=self.px(4))

    def _update_tile_styles(self):
        for path, tile in self._tiles.items():
            if path == self.preview_path:
                color = COLORS["accent"]
            elif same_file(path, self.query_path):
                color = COLORS["query"]
            else:
                color = COLORS["card"]
            tile.config(highlightbackground=color, highlightcolor=color)
            is_query = same_file(path, self.query_path)
            tile.caption.config(text=self._caption(path),
                                fg=COLORS["query"] if is_query else COLORS["muted"],
                                font=self.font_bold if is_query else self.font_small)

    def _scroll_tile_into_view(self, path):
        tile = self._tiles.get(path)
        if not tile:
            return
        self.root.update_idletasks()
        total = self.gallery_inner.winfo_height()
        if total <= 0:
            return
        top, bottom = tile.winfo_y(), tile.winfo_y() + tile.winfo_height()
        view_top, view_bottom = (f * total for f in self.canvas.yview())
        if top < view_top:
            self.canvas.yview_moveto(top / total)
        elif bottom > view_bottom:
            self.canvas.yview_moveto((bottom - (view_bottom - view_top)) / total)

    def _on_mousewheel(self, event):
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        if widget is None or not str(widget).startswith(str(self.canvas)):
            return
        if event.num == 4:
            delta = -1
        elif event.num == 5:
            delta = 1
        else:
            delta = -int(event.delta / 120) or (-1 if event.delta > 0 else 1)
        self.canvas.yview_scroll(delta * 2, "units")

    # ---------- wyszukiwanie ----------

    def toggle_search(self):
        if self._search:
            self.cancel_search()
            return
        if not self.all_images:
            messagebox.showwarning("Brak bazy zdjęć", "Najpierw otwórz folder ze zdjęciami (Ctrl+O).")
            return
        if not self.query_path:
            if not self.preview_path:
                messagebox.showwarning("Brak wzorca", "Wybierz obraz wzorcowy.")
                return
            self.set_query(self.preview_path)

        method = self.current_method()
        try:
            factory, metric = method.make_factory()
        except ParamError as e:
            messagebox.showwarning("Niepoprawne parametry", str(e))
            return

        paths = list(self.all_images)
        self._search = {
            "cancel": threading.Event(),
            "queue": queue.Queue(),
            "start": time.perf_counter(),
            "total": len(paths),
            "info": {
                "method": method.title,
                "metric": metric.name(),
                "reverse": metric.reverse_sort(),
                "direction": "wyżej = podobniej" if metric.reverse_sort() else "niżej = podobniej",
                "query": self.query_path,
            },
        }
        threading.Thread(target=self._search_worker, daemon=True,
                         args=(factory, self.query_path, paths, self._search["cancel"], self._search["queue"])).start()

        self.progress.config(maximum=len(paths), value=0)
        self.lbl_progress.config(text=f"Przetwarzanie: 0 / {len(paths)}")
        self.set_status(f"Wyszukiwanie metodą „{method.title}” ({metric.name()})…   Esc – anuluj")
        self._refresh_controls()
        self.root.after(50, self._poll_search)

    @staticmethod
    def _search_worker(factory, query_path, paths, cancel, out):
        prepare = getattr(factory, "prepare", None)
        if prepare:  # np. załadowanie modelu sieci neuronowej
            out.put(("status", getattr(factory, "status", "Przygotowanie…")))
            try:
                prepare()
            except Exception as e:
                out.put(("error", f"Nie udało się przygotować metody:\n{e}"))
                return
            out.put(("ready",))
        try:
            base = factory(query_path)
        except Exception as e:
            out.put(("error", f"Nie udało się przetworzyć obrazu wzorcowego:\n{e}"))
            return
        results, failed = [], []
        for i, path in enumerate(paths, 1):
            if cancel.is_set():
                out.put(("cancelled",))
                return
            if not same_file(path, query_path):
                try:
                    results.append((path, float(base.compare(factory(path)))))
                except Exception:
                    failed.append(path)
            out.put(("progress", i))
        out.put(("done", results, failed))

    def _poll_search(self):
        s = self._search
        if not s:
            return
        done = None
        try:
            while True:
                msg = s["queue"].get_nowait()
                if msg[0] == "progress":
                    s["done_count"] = msg[1]
                elif msg[0] == "status":
                    s["status"] = msg[1]
                elif msg[0] == "ready":
                    s["status"] = None
                    s["start"] = time.perf_counter()  # czas pozostały szacujemy bez ładowania modelu
                else:
                    done = msg
                    break
        except queue.Empty:
            pass

        n, total = s.get("done_count", 0), s["total"]
        self.progress.config(value=n)
        elapsed = time.perf_counter() - s["start"]
        text = s.get("status") or f"Przetwarzanie: {n} / {total}"
        if n and n < total and elapsed > 1:
            text += f"   ·   pozostało ok. {self._fmt_seconds(elapsed / n * (total - n))}"
        self.lbl_progress.config(text=text)

        if done:
            self._finish_search(done)
        else:
            self.root.after(50, self._poll_search)

    def _finish_search(self, msg):
        s, self._search = self._search, None
        elapsed = time.perf_counter() - s["start"]
        kind = msg[0]

        if kind == "done":
            results, failed = msg[1], msg[2]
            info = s["info"]
            results.sort(key=lambda r: r[1] if math.isfinite(r[1]) else (-math.inf if info["reverse"] else math.inf),
                         reverse=info["reverse"])
            query_in_folder = [p for p in self.all_images if same_file(p, info["query"])]
            self.images = query_in_folder + [p for p, _ in results] + failed
            self.scores = dict(results)
            self.ranks = {p: i for i, (p, _) in enumerate(results, 1)}
            self.failed = set(failed)
            self.results_info = info
            self.page = 0
            self.render_gallery()
            self.show_preview(results[0][0] if results else self.images[0])
            msg_text = f"Gotowe w {self._fmt_seconds(elapsed)} – porównano {len(results)} obrazów"
            if failed:
                msg_text += f", pominięto {len(failed)} (błąd odczytu)"
            self.lbl_progress.config(text=msg_text)
            self.set_status(f"{msg_text}.   Najlepsze dopasowanie: "
                            f"{os.path.basename(results[0][0]) if results else '—'}")
        elif kind == "cancelled":
            self.progress.config(value=0)
            self.lbl_progress.config(text="Anulowano")
            self.set_status("Wyszukiwanie anulowane.")
        else:
            self.progress.config(value=0)
            self.lbl_progress.config(text="Błąd")
            self.set_status("Wyszukiwanie przerwane z powodu błędu.")
            messagebox.showerror("Błąd obliczeń", msg[1])
        self._refresh_all()

    def cancel_search(self):
        if self._search:
            self._search["cancel"].set()
            self.lbl_progress.config(text="Anulowanie…")

    def clear_results(self):
        self._reset_results()
        self.page = 0
        self._refresh_all()
        if self.preview_path:
            self.show_preview(self.preview_path)
        self.set_status("Wyczyszczono wyniki – przywrócono kolejność alfabetyczną.")

    def _reset_results(self):
        self.images = list(self.all_images)
        self.scores, self.ranks, self.failed = {}, {}, set()
        self.results_info = None
        self.progress.config(value=0)
        self.lbl_progress.config(text="Gotowy")

    @staticmethod
    def _fmt_seconds(sec):
        return f"{sec:.1f} s" if sec < 60 else f"{int(sec // 60)} min {int(sec % 60)} s"

    # ---------- odświeżanie stanu ----------

    def set_status(self, text):
        self.lbl_status.config(text=text)

    def _refresh_all(self):
        self.render_gallery()
        self._update_preview_info()
        self._refresh_controls()

    def _refresh_controls(self):
        searching = self._search is not None
        has_images = bool(self.images)

        def state(cond):
            return ["!disabled"] if cond else ["disabled"]

        # Folder
        if self.folder:
            self.lbl_folder.config(text=f"{shorten(self.folder, 60)}\n{len(self.all_images)} obrazów")
        else:
            self.lbl_folder.config(text="Nie wybrano folderu")

        # Wyszukiwanie
        self.btn_search.config(text="Anuluj  (Esc)" if searching else "Szukaj podobnych  (Enter)")
        self.btn_search.state(state(searching or has_images))
        self.btn_use_preview.state(state(self.preview_path and not same_file(self.preview_path, self.query_path)))
        self.btn_set_query.state(state(self.preview_path and not same_file(self.preview_path, self.query_path)))
        self.btn_open_ext.state(state(self.preview_path))

        # Nawigacja po obrazach
        idx = self.images.index(self.preview_path) if self.preview_path in self.images else -1
        self.btn_prev_img.state(state(idx > 0))
        self.btn_next_img.state(state(0 <= idx < len(self.images) - 1))

        # Strony
        pages = self.page_count()
        self.lbl_page.config(text=f"Strona {self.page + 1} / {pages}" if has_images else "—")
        for btn in (self.btn_first, self.btn_prev):
            btn.state(state(self.page > 0))
        for btn in (self.btn_next, self.btn_last):
            btn.state(state(self.page < pages - 1))

        # Opis galerii
        self.btn_clear.state(state(self.results_info is not None and not searching))
        if self.results_info:
            info = self.results_info
            self.lbl_gallery_info.config(
                text=f"Wyniki: {info['method']} · {info['metric']}\n"
                     f"{info['direction']} · wzorzec: {shorten(os.path.basename(info['query']), 30)}")
        elif has_images:
            self.lbl_gallery_info.config(text=f"{len(self.images)} obrazów · kolejność alfabetyczna\n"
                                              "kliknij – podgląd, dwuklik – ustaw wzorzec")
        else:
            self.lbl_gallery_info.config(text="Brak obrazów\n ")

    def _on_close(self):
        if self._search:
            self._search["cancel"].set()
        self.root.destroy()
