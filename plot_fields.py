from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_review import make_queue, order, read
from matplotlib import font_manager

families = {item.name for item in font_manager.fontManager.ttflist}
serif = next(f for f in ("Times New Roman", "TeX Gyre Termes", "Liberation Serif",
                         "DejaVu Serif") if f in families)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": serif, "font.size": 9,
                     "axes.linewidth": .55, "axes.axisbelow": True})

root = Path(__file__).parent
pages = read('pages.csv')
queue = make_queue(pages, read('signals.csv'))
# Fix the ranking before consulting labels. Only the displayed prefix changes.
styles = [
    ('ocr', 'Уверенность OCR', '.05', '-'),
    ('image', 'Качество изображения', '.42', (0, (4, 2))),
    ('diff8', 'Сверка с 8B', '.12', (0, (5, 1.8, 1.1, 1.8))),
    ('diff9', 'Сверка с 9B', '.35', '-'),
]
rankings = {k: order(queue, k) for k, *_ in styles}
errors = {k: set(pages[k]['errors'].split()) - queue[k]['marked'] for k in queue}
base = sum(len(p['marked']) for p in queue.values())
with (root/'results/equal_budget.csv').open(encoding='utf-8') as f:
    checks = {(r['method'], int(r['extra'])): int(r['left_pages_queue']) for r in csv.DictReader(f)}
x = list(range(51))
fig, ax = plt.subplots(figsize=(3.45, 2.45), layout='constrained')
curves = {}
for (k, label, color, line), mark in zip(styles, ['o', 's', '^', 'D']):
    left = {page: fields.copy() for page, fields in errors.items()}
    y = [sum(map(bool, left.values()))]
    for i, (page, field) in enumerate(rankings[k][:50], 1):
        left[page].discard(field)
        y.append(sum(map(bool, left.values())))
        if (k, i) in checks:
            assert checks[k, i] == y[i]
    assert y[0] == checks[k, 0] and base == 144
    curves[k] = y
    ax.step(x, y, where='post', lw=1.05, color=color, label=label, linestyle=line,
            marker=mark, markevery=[25], markersize=4, markerfacecolor='white',
            markeredgewidth=.9, markeredgecolor='black')
with (root/'results/field_curve.csv').open('w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f, lineterminator='\n')
    writer.writerow(['extra_fields', *curves])
    writer.writerows([i, *(y[i] for y in curves.values())] for i in x)
ax.set(xlim=(0, 50), ylim=(-0.8, 20.5), xticks=[0, 9, 15, 25, 35, 45, 50], yticks=[0, 5, 10, 15, 20])
ax.axvline(25, lw=.65, color='.6', zorder=0)
ax.grid(axis='y', color='.84', linewidth=.4)
ax.spines[['top','right']].set_visible(False)
ax.tick_params(labelsize=8.5, length=2)
ax.set_title('Страниц с ошибкой из 74', fontsize=9, loc='left')
ax.set_xlabel('Проверено полей сверх исходных 144', fontsize=9)
ax.legend(frameon=True, facecolor='white', framealpha=1, edgecolor='none', fancybox=False, fontsize=8.1, loc='center right', bbox_to_anchor=(1.025,.537),
          labelspacing=.26, handlelength=2.25, handletextpad=.5)
fig.savefig(root/'figures/field_curve.pdf',metadata={'CreationDate':None})
