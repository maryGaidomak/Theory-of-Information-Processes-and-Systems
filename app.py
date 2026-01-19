import tkinter as tk
from tkinter import ttk, messagebox
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ----------------------------
# Model and calculations
# ----------------------------

@dataclass
class Params:
    lambdas: List[float]
    mus: List[float]
    t_max: float
    dt: float
    top_k: int


def states_definition_3() -> Dict[int, Tuple[int, ...]]:
    return {
        0: tuple(),
        1: (1,),
        2: (2,),
        3: (3,),
        4: (1, 2),
        5: (1, 3),
        6: (2, 3),
        7: (1, 2, 3),
    }


STATES_3: Dict[int, Tuple[int, ...]] = states_definition_3()

MASK_BY_IDX: List[int] = []
for idx in range(8):
    m = 0
    for el in STATES_3[idx]:
        m |= 1 << (el - 1)
    MASK_BY_IDX.append(m)

IDX_BY_MASK: List[int] = [-1] * 8
for idx, m in enumerate(MASK_BY_IDX):
    IDX_BY_MASK[m] = idx


def build_generator_matrix_3(lambdas: np.ndarray, mus: np.ndarray) -> np.ndarray:
    if len(lambdas) != 3 or len(mus) != 3:
        raise ValueError("В этой работе граф фиксирован для 3 элементов.")

    Q = np.zeros((8, 8), dtype=float)

    for s_idx in range(8):
        mask = MASK_BY_IDX[s_idx]
        out_rate = 0.0

        for i in range(3):
            bit = 1 << i
            if (mask & bit) == 0:
                tmask = mask | bit
                t_idx = IDX_BY_MASK[tmask]
                rate = float(lambdas[i])
                if rate > 0:
                    Q[s_idx, t_idx] += rate
                    out_rate += rate

        for i in range(3):
            bit = 1 << i
            if (mask & bit) != 0:
                tmask = mask & ~bit
                t_idx = IDX_BY_MASK[tmask]
                rate = float(mus[i])
                if rate > 0:
                    Q[s_idx, t_idx] += rate
                    out_rate += rate

        Q[s_idx, s_idx] -= out_rate

    return Q


def rk4_integrate(p0: np.ndarray, Q: np.ndarray, t_max: float, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    if t_max <= 0 or dt <= 0:
        raise ValueError("t_max и dt должны быть > 0")

    steps = int(np.floor(t_max / dt)) + 1
    t_grid = np.linspace(0.0, dt * (steps - 1), steps)
    P = np.zeros((steps, Q.shape[0]), dtype=float)

    p = p0.astype(float).copy()
    P[0, :] = p

    def f(px: np.ndarray) -> np.ndarray:
        return px @ Q

    for k in range(1, steps):
        k1 = f(p)
        k2 = f(p + 0.5 * dt * k1)
        k3 = f(p + 0.5 * dt * k2)
        k4 = f(p + dt * k3)
        p = p + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        p[p < 0] = 0.0
        ssum = float(p.sum())
        if ssum > 0:
            if abs(ssum - 1.0) > 1e-10:
                p = p / ssum
        else:
            p[:] = 0.0
            p[0] = 1.0

        P[k, :] = p

    return t_grid, P


def label_failed_set(failed: Tuple[int, ...]) -> str:
    if not failed:
        return "-"
    return ",".join(map(str, failed))


def format_matrix(Q: np.ndarray, precision: int = 4) -> str:
    fmt = f"{{:.{precision}f}}"
    lines = []
    for r in range(Q.shape[0]):
        row = "  ".join(fmt.format(Q[r, c]) for c in range(Q.shape[1]))
        lines.append(row)
    return "\n".join(lines)


# ----------------------------
# GUI
# ----------------------------

class Markov3GraphApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Трёхэлементный граф состояний: λ/μ + расчёт вероятностей")
        self.geometry("1200x720")

        self.lambda_vars = [tk.StringVar(value="0.10") for _ in range(3)]
        self.mu_vars = [tk.StringVar(value="0.20") for _ in range(3)]
        self.tmax_var = tk.DoubleVar(value=10.0)
        self.dt_var = tk.DoubleVar(value=0.01)
        self.topk_var = tk.IntVar(value=8)

        self.last_Q: Optional[np.ndarray] = None
        self.last_t: Optional[np.ndarray] = None
        self.last_P: Optional[np.ndarray] = None

        self.last_report_text = ""
        self.last_matrix_text = ""
        self.current_view = "report"

        self._build_menu()
        self._build_layout()
        self._draw_graph()

    def _build_menu(self):
        menubar = tk.Menu(self)
        self.config(menu=menubar)

        info = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Справка", menu=info)
        info.add_command(label="Размерность", command=self._show_dimensionality)
        info.add_command(label="Пояснение состояний", command=self._show_states_help)
        info.add_separator()
        info.add_command(label="О программе", command=self._about)

        view = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Вид", menu=view)
        view.add_command(label="Показать результаты", command=self._show_report_view)
        view.add_command(label="Показать матрицу Q", command=self._show_Q_matrix)

    def _build_layout(self):
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        self.nb = ttk.Notebook(root)
        self.nb.pack(fill="both", expand=True)

        self.tab_calc = ttk.Frame(self.nb)
        self.nb.add(self.tab_calc, text="Ввод и результаты")

        self.tab_graph = ttk.Frame(self.nb)
        self.nb.add(self.tab_graph, text="Граф состояний (3 элемента)")

        self._build_calc_tab()
        self._build_graph_tab()

    def _build_calc_tab(self):
        left = ttk.Frame(self.tab_calc)
        left.pack(side="left", fill="y", padx=(0, 10))

        right = ttk.Frame(self.tab_calc)
        right.pack(side="right", fill="both", expand=True)

        box_inp = ttk.LabelFrame(left, text="Ввод λ и μ", padding=10)
        box_inp.pack(fill="x", pady=(0, 10))

        ttk.Label(box_inp, text="λi — интенсивность отказа элемента i").grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(box_inp, text="μi — интенсивность восстановления элемента i").grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 8))

        ttk.Label(box_inp, text="i").grid(row=2, column=0, sticky="w")
        ttk.Label(box_inp, text="λi").grid(row=2, column=1, sticky="w", padx=(8, 0))
        ttk.Label(box_inp, text="μi").grid(row=2, column=2, sticky="w", padx=(8, 0))

        for i in range(3):
            ttk.Label(box_inp, text=str(i + 1)).grid(row=3 + i, column=0, sticky="w", pady=2)
            ttk.Entry(box_inp, textvariable=self.lambda_vars[i], width=12).grid(row=3 + i, column=1, sticky="w", padx=(8, 0))
            ttk.Entry(box_inp, textvariable=self.mu_vars[i], width=12).grid(row=3 + i, column=2, sticky="w", padx=(8, 0))

        box_time = ttk.LabelFrame(left, text="Параметры расчёта", padding=10)
        box_time.pack(fill="x", pady=(0, 10))

        ttk.Label(box_time, text="t_max").grid(row=0, column=0, sticky="w")
        ttk.Entry(box_time, textvariable=self.tmax_var, width=10).grid(row=0, column=1, sticky="w", padx=(8, 0))

        ttk.Label(box_time, text="dt").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(box_time, textvariable=self.dt_var, width=10).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(6, 0))

        ttk.Label(box_time, text="Top-K состояний").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Spinbox(box_time, from_=1, to=8, textvariable=self.topk_var, width=8).grid(row=2, column=1, sticky="w", padx=(8, 0), pady=(6, 0))

        ttk.Button(left, text="Рассчитать", command=self._run).pack(fill="x")

        box_out = ttk.LabelFrame(right, text="Текстовый вывод", padding=10)
        box_out.pack(fill="x", pady=(0, 10))

        self.out_text = tk.Text(box_out, height=10, wrap="word")
        self.out_text.pack(fill="x")

        nav_keys = {"Left", "Right", "Up", "Down", "Home", "End", "Prior", "Next", "Shift_L", "Shift_R", "Control_L", "Control_R"}

        def _block_edit(e):
            if (e.state & 0x4):
                if e.keysym.lower() in ("c", "a"):
                    return
                return "break"
            if e.keysym in nav_keys:
                return
            return "break"

        self.out_text.bind("<Key>", _block_edit)
        self.out_text.bind("<Control-c>", lambda e: (self.out_text.event_generate("<<Copy>>"), "break"))
        self.out_text.bind("<Control-a>", lambda e: (self.out_text.tag_add("sel", "1.0", "end-1c"), "break"))
        self.out_text.bind("<Control-v>", lambda e: "break")
        self.out_text.bind("<Control-x>", lambda e: "break")
        self.out_text.bind("<<Paste>>", lambda e: "break")
        self.out_text.bind("<<Cut>>", lambda e: "break")

        self._out_ctx = tk.Menu(self, tearoff=0)
        self._out_ctx.add_command(label="Copy", command=lambda: self.out_text.event_generate("<<Copy>>"))
        self._out_ctx.add_command(label="Copy all", command=self._copy_all_output)

        def _show_ctx(e):
            self._out_ctx.tk_popup(e.x_root, e.y_root)

        self.out_text.bind("<Button-3>", _show_ctx)

        box_list = ttk.LabelFrame(right, text="Список вероятностей (на конце интервала)", padding=10)
        box_list.pack(fill="both", expand=True)

        list_frame = ttk.Frame(box_list)
        list_frame.pack(fill="both", expand=True)

        self.state_list = tk.Listbox(list_frame)
        ysb = ttk.Scrollbar(list_frame, orient="vertical", command=self.state_list.yview)
        self.state_list.configure(yscrollcommand=ysb.set)

        self.state_list.pack(side="left", fill="both", expand=True)
        ysb.pack(side="right", fill="y")

        box_plot = ttk.LabelFrame(right, text="График (выборка ключевых состояний)", padding=10)
        box_plot.pack(fill="both", expand=True, pady=(10, 0))

        fig = Figure(figsize=(7, 3.6), dpi=100)
        self.ax = fig.add_subplot(111)
        self.ax.set_xlabel("t")
        self.ax.set_ylabel("P(state)")
        self.ax.grid(True)

        self.canvas_plot = FigureCanvasTkAgg(fig, master=box_plot)
        self.canvas_plot.get_tk_widget().pack(fill="both", expand=True)

    def _copy_all_output(self):
        text = self.out_text.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(text)

    def _build_graph_tab(self):
        wrap = ttk.Frame(self.tab_graph, padding=10)
        wrap.pack(fill="both", expand=True)

        top = ttk.Frame(wrap)
        top.pack(fill="x")

        ttk.Button(top, text="Перерисовать", command=self._draw_graph).pack(side="left")

        self.graph_canvas = tk.Canvas(wrap, bg="white")
        self.graph_canvas.pack(fill="both", expand=True, pady=(10, 0))
        self.graph_canvas.bind("<Configure>", lambda e: self._draw_graph())

    def _show_dimensionality(self):
        messagebox.showinfo(
            "Размерность",
            "Трёхэлементная система:\n"
            "Число состояний = 2^3 = 8\n"
            "Матрица генератора Q: 8 x 8\n"
            "Состояния соответствуют множеству отказавших элементов."
        )

    def _show_states_help(self):
        lines = ["Нумерация состояний (как на схеме по уровням):"]
        for i in range(8):
            lines.append(f"{i}: {label_failed_set(STATES_3[i])}")
        messagebox.showinfo("Состояния", "\n".join(lines))

    def _about(self):
        messagebox.showinfo(
            "О программе",
            "Программа строит граф состояний трёхэлементной системы (отказы/восстановления)\n"
            "и рассчитывает вероятности состояний по уравнениям Колмогорова–Чепмена:\n"
            "dp/dt = pQ\n"
            "Численное решение методом RK4."
        )

    def _show_report_view(self):
        if not self.last_report_text:
            return
        self.current_view = "report"
        self._write_output(self.last_report_text)

    def _show_Q_matrix(self):
        if self.last_Q is None:
            messagebox.showwarning("Матрица Q", "Сначала нажми 'Рассчитать'.")
            return
        self.last_matrix_text = "Матрица Q (8x8):\n\n" + format_matrix(self.last_Q, precision=4)
        self.current_view = "Q"
        self._write_output(self.last_matrix_text)

    def _parse_params(self) -> Params:
        lambdas = []
        mus = []
        for i in range(3):
            try:
                l = float(self.lambda_vars[i].get().strip().replace(",", "."))
                m = float(self.mu_vars[i].get().strip().replace(",", "."))
            except ValueError:
                raise ValueError(f"Некорректное число в строке i={i+1}")

            if l < 0 or m < 0:
                raise ValueError("Интенсивности должны быть >= 0")

            lambdas.append(l)
            mus.append(m)

        t_max = float(self.tmax_var.get())
        dt = float(self.dt_var.get())
        top_k = int(self.topk_var.get())

        if t_max <= 0 or dt <= 0:
            raise ValueError("t_max и dt должны быть > 0")
        if not (1 <= top_k <= 8):
            raise ValueError("Top-K должен быть от 1 до 8")

        steps = int(np.floor(t_max / dt)) + 1
        if steps > 250000:
            raise ValueError(f"Слишком много шагов ({steps}). Увеличь dt или уменьши t_max.")

        return Params(lambdas=lambdas, mus=mus, t_max=t_max, dt=dt, top_k=top_k)

    def _write_output(self, text: str):
        self.out_text.delete("1.0", "end")
        self.out_text.insert("1.0", text)

    def _run(self):
        try:
            p = self._parse_params()
        except Exception as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return

        lambdas = np.array(p.lambdas, dtype=float)
        mus = np.array(p.mus, dtype=float)

        try:
            Q = build_generator_matrix_3(lambdas, mus)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
            return

        p0 = np.zeros(8, dtype=float)
        p0[0] = 1.0

        try:
            t_grid, P = rk4_integrate(p0, Q, p.t_max, p.dt)
        except Exception as e:
            messagebox.showerror("Ошибка расчёта", str(e))
            return

        self.last_Q = Q
        self.last_t = t_grid
        self.last_P = P

        pend = P[-1, :]
        idx_sorted = np.argsort(-pend)
        topk = min(p.top_k, 8)

        lines = []
        lines.append("Трёхэлементная система: 8 состояний")
        lines.append(f"t_max={p.t_max}, dt={p.dt}, steps={len(t_grid)}\n")
        lines.append(f"P(0: {label_failed_set(STATES_3[0])}) на конце = {pend[0]:.6f}")
        lines.append(f"P(7: {label_failed_set(STATES_3[7])}) на конце = {pend[7]:.6f}\n")
        lines.append(f"Top-{topk} состояний на конце интервала:")
        for r in range(topk):
            s = int(idx_sorted[r])
            lines.append(f"{r+1:2d}) state {s} ({label_failed_set(STATES_3[s])}) : {pend[s]:.6f}")

        text_out = "\n".join(lines)
        self.last_report_text = text_out
        self.current_view = "report"
        self._write_output(text_out)

        self.state_list.delete(0, "end")
        for s in range(8):
            self.state_list.insert("end", f"state {s:>1} ({label_failed_set(STATES_3[s]):>5})  P_end={pend[s]:.6f}")

        self.ax.clear()
        self.ax.set_xlabel("t")
        self.ax.set_ylabel("P(state)")
        self.ax.grid(True)

        self.ax.plot(t_grid, P[:, 0], label=f"0 ({label_failed_set(STATES_3[0])})")
        self.ax.plot(t_grid, P[:, 7], label=f"7 ({label_failed_set(STATES_3[7])})")

        extras = []
        for s in idx_sorted:
            s = int(s)
            if s in (0, 7):
                continue
            extras.append(s)
            if len(extras) >= max(0, topk - 2):
                break

        for s in extras:
            self.ax.plot(t_grid, P[:, s], label=f"{s} ({label_failed_set(STATES_3[s])})")

        self.ax.legend(loc="best", fontsize=8)
        self.canvas_plot.draw()

        self._draw_graph()

    def _draw_graph(self):
        c = self.graph_canvas
        c.delete("all")

        w = max(1, c.winfo_width())
        h = max(1, c.winfo_height())

        x0 = int(w * 0.12)
        x1 = int(w * 0.35)
        x2 = int(w * 0.65)
        x3 = int(w * 0.88)

        y_mid = int(h * 0.50)
        y1_top = int(h * 0.25)
        y1_mid = y_mid
        y1_bot = int(h * 0.75)

        pos = {
            0: (x0, y_mid),
            1: (x1, y1_top),
            2: (x1, y1_mid),
            3: (x1, y1_bot),
            4: (x2, y1_top),
            5: (x2, y1_mid),
            6: (x2, y1_bot),
            7: (x3, y_mid),
        }

        lambdas_txt = [v.get().strip() for v in self.lambda_vars]
        mus_txt = [v.get().strip() for v in self.mu_vars]

        pair_info: Dict[Tuple[int, int], Dict[str, Optional[str]]] = {}
        label_bboxes: List[Tuple[int, int, int, int]] = []

        def overlaps(bb, others, pad=6):
            x1_, y1_, x2_, y2_ = bb
            x1_ -= pad
            y1_ -= pad
            x2_ += pad
            y2_ += pad
            for ox1, oy1, ox2, oy2 in others:
                if not (x2_ < ox1 or x1_ > ox2 or y2_ < oy1 or y1_ > oy2):
                    return True
            return False

        def draw_arc(a: int, b: int, color: str):
            ax, ay = pos[a]
            bx, by = pos[b]

            dx = bx - ax
            dy = by - ay
            dist = max(1.0, float((dx * dx + dy * dy) ** 0.5))
            ux = dx / dist
            uy = dy / dist
            nx = -uy
            ny = ux

            r = 22.0
            sx = ax + ux * r
            sy = ay + uy * r
            tx = bx - ux * r
            ty = by - uy * r

            bend = 34.0
            mx = 0.5 * (sx + tx)
            my = 0.5 * (sy + ty)
            cx = mx + nx * bend
            cy = my + ny * bend

            c.create_line(sx, sy, cx, cy, tx, ty, smooth=True, arrow="last", width=2, fill=color)

        def remember_label(a: int, b: int, text: str):
            k = (a, b) if a < b else (b, a)
            if k not in pair_info:
                pair_info[k] = {"lam": None, "mu": None, "rendered": False}

            t = (text or "").strip()
            if t.startswith("λ") or t.lower().startswith("lam"):
                pair_info[k]["lam"] = t
            elif t.startswith("μ") or t.lower().startswith("mu"):
                pair_info[k]["mu"] = t

        def render_pair_label(k: Tuple[int, int]):
            entry = pair_info[k]
            if entry.get("rendered"):
                return
            if entry.get("lam") is None or entry.get("mu") is None:
                return

            a0, b0 = k
            ax0, ay0 = pos[a0]
            bx0, by0 = pos[b0]

            dx0 = bx0 - ax0
            dy0 = by0 - ay0
            dist0 = max(1.0, float((dx0 * dx0 + dy0 * dy0) ** 0.5))
            ux0 = dx0 / dist0
            uy0 = dy0 / dist0
            nx0 = -uy0
            ny0 = ux0

            r = 22.0
            sx0 = ax0 + ux0 * r
            sy0 = ay0 + uy0 * r
            tx0 = bx0 - ux0 * r
            ty0 = by0 - uy0 * r

            label = f"{entry['lam']}   {entry['mu']}"

            lifts = [18.0, 34.0, 50.0, -18.0, -34.0, -50.0, 66.0, -66.0]
            alphas = [0.50, 0.56, 0.44, 0.62, 0.38]

            for lift in lifts:
                for alpha in alphas:
                    px = sx0 * (1 - alpha) + tx0 * alpha + nx0 * lift
                    py = sy0 * (1 - alpha) + ty0 * alpha + ny0 * lift

                    text_id = c.create_text(px, py, text=label, fill="black", font=("Segoe UI", 9), anchor="center")
                    bb = c.bbox(text_id)
                    if not bb:
                        c.delete(text_id)
                        continue

                    pad_x, pad_y = 7, 5
                    rect_bb = (bb[0] - pad_x, bb[1] - pad_y, bb[2] + pad_x, bb[3] + pad_y)
                    if overlaps(rect_bb, label_bboxes):
                        c.delete(text_id)
                        continue

                    rect_id = c.create_rectangle(
                        rect_bb[0], rect_bb[1], rect_bb[2], rect_bb[3],
                        fill="white", outline="#777777", width=1
                    )
                    c.tag_raise(rect_id)
                    c.tag_raise(text_id)

                    label_bboxes.append(rect_bb)
                    entry["rendered"] = True
                    return

        for s_idx in range(8):
            mask = MASK_BY_IDX[s_idx]

            for i in range(3):
                bit = 1 << i
                if (mask & bit) == 0:
                    tmask = mask | bit
                    t_idx = IDX_BY_MASK[tmask]
                    k = (s_idx, t_idx) if s_idx < t_idx else (t_idx, s_idx)
                    label = f"λ{i+1}={lambdas_txt[i]}"
                    remember_label(s_idx, t_idx, label)
                    color = "#2e7d32" if (s_idx, t_idx) == k else "#c62828"
                    draw_arc(s_idx, t_idx, color)

            for i in range(3):
                bit = 1 << i
                if (mask & bit) != 0:
                    tmask = mask & ~bit
                    t_idx = IDX_BY_MASK[tmask]
                    k = (s_idx, t_idx) if s_idx < t_idx else (t_idx, s_idx)
                    label = f"μ{i+1}={mus_txt[i]}"
                    remember_label(s_idx, t_idx, label)
                    color = "#2e7d32" if (s_idx, t_idx) == k else "#c62828"
                    draw_arc(s_idx, t_idx, color)

        for k in list(pair_info.keys()):
            render_pair_label(k)

        def draw_node(idx: int):
            x, y = pos[idx]
            rr = 22
            c.create_oval(x - rr, y - rr, x + rr, y + rr, fill="#f2c94c", outline="#333333", width=1)
            c.create_text(x, y, text=str(idx), font=("Segoe UI", 11, "bold"))
            c.create_text(x, y - 32, text=label_failed_set(STATES_3[idx]), font=("Segoe UI", 9))

        for idx in range(8):
            draw_node(idx)


def main():
    app = Markov3GraphApp()
    app.mainloop()


if __name__ == "__main__":
    main()
