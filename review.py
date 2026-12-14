"""Blind second assessment. Save after each grade and resume on the next launch."""
import csv
import random
import tkinter as tk
from tkinter.scrolledtext import ScrolledText

from lexical import DATA, SEED, corpus, queries, write_table

PROGRESS = DATA / "review_progress.tsv"
FINAL = DATA / "reviewed.tsv"


def read_rows(file):
    with file.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main():
    rng = random.Random(SEED)
    docs = {d["id"]: d for d in corpus()}
    qs = {q["qid"]: q for q in queries()}
    pairs = []
    source = read_rows(DATA / "qrels.tsv")
    for qid in qs:
        group = [(qid, row["doc"]) for row in source if row["qid"] == qid]
        rng.shuffle(group)
        pairs.extend(group)
    grades = {}
    if PROGRESS.exists():
        grades = {(r["qid"], r["doc"]): int(r["grade"]) for r in read_rows(PROGRESS)}
        if not set(grades) <= set(pairs):
            raise ValueError("Progress belongs to a different pool")
    i = next((j for j, p in enumerate(pairs) if p not in grades), 0)
    win = tk.Tk()
    win.title("Hybrid Search Engine   /   Проверка релевантности")
    win.geometry("1000x730")
    win.configure(bg="#f4f6f4")
    caption = tk.StringVar()
    state = tk.StringVar()
    tk.Label(win, textvariable=caption, font=("Segoe UI", 15, "bold"), bg="#132e36",
             fg="white", wraplength=920, padx=20, pady=18).pack(fill="x")
    tk.Label(win, textvariable=state, font=("Segoe UI", 11), bg="#f4f6f4",
             fg="#006b60", pady=9).pack()
    bar = tk.Frame(win, bg="#f4f6f4")
    bar.pack(side="bottom", pady=16)
    box = ScrolledText(win, font=("Segoe UI", 12), padx=18, pady=14, wrap="word", bd=0)
    box.pack(fill="both", expand=True, padx=20)
    box.tag_configure("heading", font=("Segoe UI", 13, "bold"), spacing3=10)
    box.tag_configure("rule", foreground="#006b60", spacing3=10)

    def display():
        qid, pid = pairs[i]
        doc = docs[pid]
        caption.set(qs[qid]["query"])
        progress = "Готово, файл reviewed.tsv сохранён" if len(grades) == len(pairs) else "Оценено"
        state.set(f"{progress}  {len(grades)}/{len(pairs)}     Пара {i+1}     Ваша оценка: {grades.get(pairs[i], '—')}")
        box.config(state="normal")
        box.delete("1.0", "end")
        box.insert("end", qs[qid]["intent"] + "\n", "rule")
        box.insert("end", doc["title"] + "\n", "heading")
        box.insert("end", doc["abstract"] + "\n\n" + pid)
        box.config(state="disabled")
        box.yview_moveto(0)

    def move(step):
        nonlocal i
        i = max(0, min(len(pairs) - 1, i + step))
        display()

    def judge(value):
        grades[pairs[i]] = value
        rows = [dict(qid=k, doc=p, grade=g) for (k, p), g in sorted(grades.items())]
        write_table(PROGRESS, rows)
        if len(rows) == len(pairs):
            write_table(FINAL, rows)
        move(1)

    for text, action in [("Назад", lambda: move(-1)), ("0   Мимо", lambda: judge(0)),
                         ("1   Частично", lambda: judge(1)), ("2   Прямой ответ", lambda: judge(2)),
                         ("Далее", lambda: move(1))]:
        tk.Button(bar, text=text, command=action, font=("Segoe UI", 11), padx=12,
                  bg="#006b60", fg="white", pady=7, bd=0).pack(side="left", padx=4)
    for key in "012":
        win.bind(key, lambda event: judge(int(event.char)))
    display()
    win.mainloop()


if __name__ == "__main__":
    main()
