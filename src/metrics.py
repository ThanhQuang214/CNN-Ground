import csv
import math
from pathlib import Path

MODELS = ('CNN-A', 'ResNet-A', 'ResNet-B')
COLORS = ('blue', 'orange')
ALL = ('original', *COLORS)
FIELDS = 'model image_id variant y_true y_pred p_cat'.split()


def read(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(rows, labels, models=MODELS, variants=ALL):
    if not labels:
        raise ValueError('Không có ảnh')
    pairs = {m: {i: {} for i in labels} for m in models}
    for row in rows:
        m, i, v, y, pred, prob = (str(row[k]) for k in FIELDS)
        key = (m, i, v)
        if m not in pairs or i not in labels or v not in variants:
            raise ValueError(f'Sai mô hình, tập hoặc phiên bản {key}')
        pair = pairs[m][i]
        if v in pair:
            raise ValueError(f'Trùng khóa {key}')
        if y != str(labels[i]) or y not in ('0','1'):
            raise ValueError(f'Lệch nhãn {key}')
        p = float(prob)
        if not 0 <= p <= 1 or pred not in ('0','1') or (p != .5 and int(pred) != int(p < .5)):
            raise ValueError(f'Sai dự đoán {key}')
        pair[v] = (int(pred), p)
    for m, group in pairs.items():
        for i, pair in group.items():
            if set(pair) != set(variants):
                raise ValueError(f'Thiếu bản {m} {i} {set(variants)-pair.keys()}')
    return pairs


def summarize(pairs, labels):
    result = []
    n = len(labels)
    for m, group in pairs.items():
        original = aligned = reversed_count = flips = 0
        gaps = []
        for i, pair in group.items():
            y = labels[i]
            original += pair['original'][0] == y
            aligned += pair[COLORS[y]][0] == y
            reversed_count += pair[COLORS[1-y]][0] == y
            flips += pair['blue'][0] != pair['orange'][0]
            gaps.append(abs(pair['blue'][1] - pair['orange'][1]))
        result.append(dict(model=m, acc_original=original/n,
                           acc_color=(aligned+reversed_count)/(2*n), flip_rate=flips/n,
                           delta_p_cat=math.fsum(gaps)/n, acc_aligned=aligned/n,
                           acc_reversed=reversed_count/n))
    return result
