"""Run the offline desktop demo, or print rankings for a query passed on the CLI."""
import sys
import webbrowser
import numpy as np

from lexical import corpus, queries, tokens
from neural import VECTORS, verify
from search import Search

METHODS = {"Финальная выдача": "Final", "Гибрид RRF": "Hybrid",
           "Поиск по смыслу": "Dense", "BM25": "BM25", "Переранжирование 10": "Depth10"}


def url(doc):
    return f"https://pmc.ncbi.nlm.nih.gov/articles/{doc['id']}/"


def valid(query):
    return any(any(c.isalpha() for c in word) for word in tokens(query))


def desktop(engine):
    import tkinter as tk
    from tkinter import ttk
    from tkinter.scrolledtext import ScrolledText

    win = tk.Tk()
    win.title("Hybrid Search Engine   /   Environmental Health Perspectives")
    win.geometry("1160x760")
    win.minsize(850, 610)
    win.configure(bg="#f4f6f4")
    dark, teal, bg = "#132e36", "#006b60", "#f4f6f4"
    win.option_add("*Font", "{Segoe UI} 11")
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Treeview", rowheight=42, background="white", foreground=dark,
                    fieldbackground="white", borderwidth=0, font=("Segoe UI", 11))
    style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), padding=7,
                    background="#e4ecea", foreground=dark)
    style.map("Treeview", background=[("selected", "#cde9e2")],
              foreground=[("selected", "#06433e")])
    style.configure("TCombobox", padding=7)
    win.columnconfigure(0, weight=1)
    win.rowconfigure(4, weight=3)
    win.rowconfigure(6, weight=2)
    header = tk.Frame(win, bg=dark, padx=26, pady=14)
    header.grid(row=0, column=0, sticky="ew")
    tk.Label(header, text="Hybrid Search Engine", font=("Segoe UI", 18, "bold"),
             bg=dark, fg="white").pack(side="left")
    tk.Label(header, text=f"Environmental Health Perspectives     /     {len(engine.docs):,} публикаций".replace(",", " "),
             bg=dark, fg="#b8dcd4").pack(side="right")
    tk.Label(win, text="Введите запрос на английском или выберите пример",
             bg=bg, fg=dark).grid(row=1, column=0, sticky="w", padx=26, pady=(12, 5))
    bar = tk.Frame(win, bg=bg)
    bar.grid(row=2, column=0, sticky="ew", padx=26)
    entry = ttk.Combobox(bar, values=[r["query"] for r in queries()])
    entry.set("Does airplane noise disturb sleep near airports?")
    method = ttk.Combobox(bar, values=list(METHODS), state="readonly", width=24)
    method.current(0)
    status = tk.StringVar(value="Готово к поиску")
    tk.Label(win, textvariable=status, bg=bg, fg=teal).grid(row=3, column=0, sticky="w", padx=26, pady=7)
    table = ttk.Treeview(win, columns=("n", "bm", "final", "year", "title"),
                         show="headings", selectmode="browse", height=7)
    for key, title, width in [("n", "Место", 78), ("bm", "BM25", 80), ("final", "Final", 80),
                              ("year", "Год", 72), ("title", "Название публикации", 465)]:
        anchor = "w" if key == "title" else "center"
        table.heading(key, text=title, anchor=anchor)
        table.column(key, width=width, stretch=key == "title", anchor=anchor)
    table.grid(row=4, column=0, sticky="nsew", padx=(26, 42))
    scroll = ttk.Scrollbar(win, command=table.yview)
    scroll.grid(row=4, column=0, sticky="nse", padx=(0, 25))
    table.configure(yscrollcommand=scroll.set)
    caption = tk.Frame(win, bg=bg)
    caption.grid(row=5, column=0, sticky="ew", padx=26, pady=6)
    reference = tk.StringVar()
    tk.Label(caption, textvariable=reference, bg=bg, fg=teal).pack(side="left")
    detail = ScrolledText(win, wrap="word", fg=dark, bg="white", height=7, borderwidth=0,
                          padx=16, pady=12, font=("Segoe UI", 11), state="disabled")
    detail.grid(row=6, column=0, padx=26, pady=(0, 20), sticky="nsew")
    detail.tag_configure("title", font=("Segoe UI", 12, "bold"), spacing3=8)
    orders, positions = {}, {}
    last = ""

    def current():
        selection = table.selection()
        return engine.docs[int(selection[0])] if selection else None

    def describe(event=None):
        d = current()
        if d:
            reference.set(d["id"] + "    " + d["date"] + "    " + d["doi"])
            detail.config(state="normal")
            detail.delete("1.0", "end")
            detail.insert("end", d["title"] + "\n", "title")
            detail.insert("end", d["abstract"])
            detail.config(state="disabled")
            detail.yview_moveto(0)

    def display(event=None):
        if not orders:
            return
        name = METHODS[method.get()]
        table.delete(*table.get_children())
        for pos, i in enumerate(orders[name][:10], 1):
            doc = engine.docs[i]
            table.insert("", "end", iid=str(i), values=(pos, positions["BM25"][i],
                         positions["Final"][i], doc["date"][:4], doc["title"]))
        table.selection_set(table.get_children()[0])
        table.yview_moveto(0)
        status.set(f"Топ-10    /    {last}")

    def run(event=None):
        nonlocal last
        query = entry.get().strip()
        if not valid(query):
            status.set("Нужен содержательный запрос на английском языке.")
            return
        status.set("Ищу статьи и сравниваю первые 30 кандидатов…")
        win.update_idletasks()
        ranked, _ = engine.rank(query)
        last = query
        orders.update(ranked)
        for key in ("BM25", "Final"):
            positions[key] = np.argsort(orders[key]) + 1
        display()

    tk.Button(caption, text="Открыть в PMC ↗", bg=bg, fg=teal, bd=0, cursor="hand2",
              command=lambda: current() and webbrowser.open(url(current()))).pack(side="right")
    tk.Button(bar, text="Найти", command=run, bg=teal, fg="white", bd=0, padx=22,
              pady=6, cursor="hand2").pack(side="right")
    method.pack(side="right", padx=10)
    entry.pack(side="left", fill="x", expand=True)
    table.bind("<<TreeviewSelect>>", describe)
    method.bind("<<ComboboxSelected>>", display)
    entry.bind("<Return>", run)
    entry.bind("<<ComboboxSelected>>", run)
    entry.focus_set()
    win.after(100, run)
    win.mainloop()


if __name__ == "__main__":
    verify()
    engine = Search(corpus(), np.load(VECTORS))
    if len(sys.argv) == 1:
        desktop(engine)
    else:
        query = " ".join(sys.argv[1:])
        if not valid(query):
            sys.exit("Enter a search query in English.")
        orders, _ = engine.rank(query)
        for name, ids in orders.items():
            print(name)
            for rank, i in enumerate(ids[:10], 1):
                d = engine.docs[i]
                print(rank, d["title"], url(d))
