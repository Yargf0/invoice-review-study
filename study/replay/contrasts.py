"""Paired differences in invoices with a residual error, at 100 checks per batch."""
from collections import defaultdict

from replay import ROOT, bootstrap, read, write


def compare(name, batches, left, right):
    rows = [batches[b] for b in sorted(batches)]
    delta = [r[left] - r[right] for r in rows]
    mean, low, high = bootstrap(delta)
    return dict(group=name, first=left, second=right, batches=len(delta),
                first_bad=sum(r[left] for r in rows), second_bad=sum(r[right] for r in rows),
                better=sum(x > 0 for x in delta), tied=delta.count(0),
                worse=sum(x < 0 for x in delta), mean=mean, low=low, high=high)


def load_file(filename, part, first, n):
    batches = defaultdict(dict)
    for r in read(ROOT / filename):
        b = int(r['batch'].lstrip('b'))
        if not (first <= b < first+n) or r.get('budget', '100') != '100':
            continue
        if part is not None and r.get('format', r.get('group')) != part:
            continue
        mode = r['mode']
        assert mode not in batches[b]
        batches[b][mode] = int(r['bad'])
    assert set(batches) == set(range(first, first+n))
    return batches


if __name__ == '__main__':
    original = load_file('by_batch.csv', None, 0, 48)
    results = [compare('main', original, base, 'adaptive') for base in ('dual', 'balance')]
    for group, first, n in [('test', 24, 24), ('dot', 0, 12), ('comma', 0, 12)]:
        batches = (load_file('learned_by_batch.csv', None, first, n) if group == 'test'
                   else load_file('fresh/by_batch.csv', group, first, n))
        controls = load_file('fresh/controls_by_batch.csv', group, first, n)
        for k, row in batches.items():
            assert row['trained_update'] == controls[k]['risk']
            assert row['adaptive'] == controls[k]['balance']
            row['numbers_first'] = controls[k]['numbers_first']
        for base in ('adaptive', 'trained', 'numbers_first'):
            results.append(compare(group, batches, base, 'trained_update'))
    write(ROOT / 'contrasts.csv', results)
