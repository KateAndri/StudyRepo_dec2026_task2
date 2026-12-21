import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

labels = {
    "text": "Основной текст", "plain_paragraph": "Абзац без CSS-класса",
    "heading": "Заголовок раздела", "syntax": "Синтаксис",
    "parameter": "Параметры", "constructor": "Конструкторы",
    "return_value": "Возвращаемое значение", "example_heading": "Заголовок примера",
    "code": "Код", "table": "Таблицы", "warning": "Замечания и предупреждения",
    "related_topics": "Связанные статьи", "other": "Прочее"
}
matrix = block_stats_v2.drop(columns="Всего").astype(int)
assert matrix.sum(axis=1).equals(block_stats_v2["Всего"].astype(int))
order = [key for key in labels if key in matrix.index]
matrix = matrix.loc[order + [key for key in matrix.index if key not in labels]]
totals = matrix.sum()
maximum = int(matrix.max().max())

# Нелинейная шкала помогает различить небольшие значения от 1 до 4.
colors = LinearSegmentedColormap.from_list(
    "infoexpert", ["#f1f5f8", "#a9e3df", "#35b5b3", "#12698a", "#102e50"]
)
norm = PowerNorm(gamma=0.5, vmin=0, vmax=maximum)
fig, ax = plt.subplots(figsize=(14, 8.6), facecolor="white")
fig.subplots_adjust(left=.245, right=.985, top=.765, bottom=.138)
im = ax.imshow(matrix.values, aspect="auto", cmap=colors, norm=norm)
ax.set_xticks(range(len(totals)), [
    f"{name.replace('_', '_'+chr(10))}\n{totals[name]}" for name in matrix.columns
], fontsize=10, color="#183650", weight="bold")
ax.xaxis.tick_top()
ax.set_yticks(range(len(matrix)), [labels.get(k,k) for k in matrix.index],
              fontsize=11, color="#183650")
ax.tick_params(length=0, pad=9)
for spine in ax.spines.values():
    spine.set_visible(False)
for i, row in enumerate(matrix.values):
    ax.axhline(i-.5, color="white", lw=2)
    for j, v in enumerate(row):
        ax.text(j, i, str(v) if v else "·", ha="center", va="center",
                color="white" if norm(v) >= .53 else ("#123754" if v else "#859cac"),
                fontsize=12, weight="bold" if v else "normal")
for j in range(len(totals)):
    ax.axvline(j-.5, color="white", lw=2)
fig.text(.032,.954,"INFOEXPERT    /    АНАЛИЗ ДОКУМЕНТАЦИИ",fontsize=10,color="#047875",weight="bold")
fig.text(.032,.895,"Из каких блоков состоят статьи справки",fontsize=23,color="#122f4d",weight="bold")
fig.text(.032,.85,f"Статей — {len(totals)}     •     Блоков — {totals.sum()}     •     Под названием статьи указано общее число блоков.",
         fontsize=12,color="#456077")
ticks = [v for v in [0,1,2,4,8,16] if v < maximum*.82] + [maximum]
cb = fig.colorbar(im, cax=fig.add_axes([.245,.067,.40,.018]), orientation="horizontal", ticks=ticks)
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, labelcolor="#183650", pad=5)
fig.text(.033,.065,"Количество блоков",fontsize=11,color="#183650")
fig.text(.70,.065,"Точка означает отсутствие блоков",fontsize=11,color="#456077")
fig.savefig("InfoExpert_Heatmap.png", dpi=160, facecolor="white")
plt.show()
