from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_review import make_queue, order, read

root = Path(__file__).parent
pages = read('pages.csv')
queue = make_queue(pages, read('signals.csv'))
# Fix the ranking before consulting labels. Only the displayed prefix changes.
styles = [
    ('ocr', 'Уверенность OCR', '#615778', (0, (5, 2))),
    ('image', 'Качество изображения', '#b35414', (0, (2, 1))),
    ('diff8', 'Сверка с 8B', '#18735b', (0, (4, 2, 1, 2))),
    ('diff9', 'Сверка с 9B', '#144987', '-'),
]
rankings = {k: order(queue, k) for k, *_ in styles}
errors = {k: set(pages[k]['errors'].split()) - queue[k]['marked'] for k in queue}
base = sum(len(p['marked']) for p in queue.values())
with (root/'results/equal_budget.csv').open(encoding='utf-8') as f:
    checks = {(r['method'], int(r['extra'])): int(r['left_pages_queue']) for r in csv.DictReader(f)}
x = list(range(51))
fig, ax = plt.subplots(figsize=(3.45, 2.45), layout='constrained')
curves = {}
for k, label, color, line in styles:
    left = {page: fields.copy() for page, fields in errors.items()}
    y = [sum(map(bool, left.values()))]
    for i, (page, field) in enumerate(rankings[k][:50], 1):
        left[page].discard(field)
        y.append(sum(map(bool, left.values())))
        if (k, i) in checks:
            assert checks[k, i] == y[i]
    assert y[0] == checks[k, 0] and base == 144
    curves[k] = y
    ax.step(x, y, where='post', lw=1.35, color=color, label=label, linestyle=line)
    ax.plot(25, y[25], 'o', color=color, markersize=3.6)
with (root/'results/field_curve.csv').open('w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['extra_fields', *curves])
    writer.writerows([i, *(y[i] for y in curves.values())] for i in x)
ax.set(xlim=(0, 50), ylim=(-0.8, 20.5), xticks=[0, 9, 15, 25, 35, 45, 50], yticks=[0, 5, 10, 15, 20])
ax.axvline(25, lw=.65, color='#748595', zorder=0)
ax.grid(axis='y', color='#d7dce0', linewidth=.5)
ax.spines[['top','right']].set_visible(False)
ax.tick_params(labelsize=8, length=2)
ax.set_title('Страниц с ошибкой из 74', fontsize=9, loc='left')
ax.set_xlabel('Проверено полей сверх исходных 144', fontsize=8)
ax.legend(frameon=False, fontsize=7, loc='center right', bbox_to_anchor=(1.03,.54), labelspacing=.24)
matplotlib.rcParams['pdf.fonttype']=42
fig.savefig(root/'figures/field_curve.pdf',metadata={'CreationDate':None})
