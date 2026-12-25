import base64
import io
from html import escape
from pathlib import Path

from .evaluate import FILES, samples, variants
from .metrics import COLORS, MODELS, check, read

CLASS = ('Mèo','Chó')


def choose(pairs):
    ids = list(next(iter(pairs.values())))
    def flip(i):
        return any(g[i]['blue'][0] != g[i]['orange'][0] for g in pairs.values())
    def gap(i):
        return max(abs(g[i]['blue'][1]-g[i]['orange'][1]) for g in pairs.values())
    first = max(ids,key=lambda i:(flip(i),gap(i)))
    ids.remove(first)
    return [first,min(ids,key=lambda i:(flip(i),gap(i)))]


def render(data, labels, pairs, ids, title):
    html = """<!doctype html><html lang="vi"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>CNN và màu nền</title><style>
    body{font:17px/1.5 Segoe UI,sans-serif;background:#eff4f7;color:#142c43;margin:auto;max-width:920px;padding:3%}
    article{background:white;padding:4%;border-radius:16px;margin:24px 0}
    section{display:flex;gap:3%}figure{margin:0;width:48%;text-align:center}
    img{width:100%;height:260px;object-fit:contain;background:#f4f6fa}
    table{width:100%;text-align:left;border-collapse:collapse;margin-top:18px}
    td,th{padding:8px;border-bottom:1px solid #dae1eb}
    th:nth-child(2){color:#225ac1}th:nth-child(3){color:#ad4500}
    @media(max-width:600px){table{font-size:12px}td,th{padding:3px}img{height:150px}}
    </style><body>"""
    html += f'<h1>{escape(title)}</h1>Dùng kết quả đã lưu. Xác suất trong bảng là P(mèo).'
    for i in ids:
        html += f'<article><h2>{escape(i)} · Nhãn thật: {CLASS[labels[i]]}</h2><section>'
        for v, im in variants(data[i],COLORS):
            im.thumbnail((600,600))
            buf = io.BytesIO()
            im.save(buf,'PNG')
            encoded = base64.b64encode(buf.getvalue()).decode()
            name = 'Nền xanh' if v=='blue' else 'Nền cam'
            html += f'<figure><img alt="{name}" src="data:image/png;base64,{encoded}">{name}</figure>'
        html += '</section><table><tr><th>Mạng</th><th>Xanh</th><th>Cam</th><th>Đổi nhãn</th></tr>'
        for m,g in pairs.items():
            pair = g[i]
            change = 'Có' if pair['blue'][0]!=pair['orange'][0] else 'Không'
            html += f'<tr><td>{m}</td>'
            for v in COLORS:
                pred,p = pair[v]
                html += f'<td>{CLASS[pred]} · {p:.2%}</td>'
            html += f'<td>{change}</td></tr>'
        html += '</table></article>'
    return html+'</body></html>'


def preview(stage='smoke', image_id=None):
    if stage == 'resnet-smoke':
        data, labels = samples('smoke')
        pairs = check(read('runs/smoke/resnet_check.csv'),labels,MODELS[1:])
        return render(data,labels,pairs,list(data) if image_id is None else [image_id],
                      'Chạy thử hai ResNet trên ảnh train · 1 epoch')
    if stage not in ('smoke','test'):
        raise ValueError(stage)
    data, labels = samples(stage)
    pairs = check(read(FILES[stage]),labels)
    ids = list(data) if stage == 'smoke' else choose(pairs)
    if image_id is not None:
        ids = [image_id]
    return render(data,labels,pairs,ids,'Thử trên train' if stage=='smoke' else 'Ảnh kiểm thử')


def report(data, labels, pairs):
    from PIL import Image, ImageDraw, ImageFont
    for folder in ('figures','docs','release'):
        Path(folder).mkdir(exist_ok=True)
    rows = read('results/metrics.csv')
    ids = choose(pairs)
    Path('release/Demo.html').write_text(render(data,labels,pairs,ids,'Màu nền có làm đổi dự đoán?'),encoding='utf8')
    chart = Image.new('RGB',(1080,400),'white')
    draw = ImageDraw.Draw(chart)
    for name in ('DejaVuSans.ttf','arial.ttf'):
        try:
            font = ImageFont.truetype(name,23)
            break
        except OSError:
            continue
    else:
        raise OSError('Cần DejaVu Sans hoặc Arial')
    for k,(key,title,color) in enumerate([('acc_color','Độ chính xác trên ảnh màu','#2563EB'),
                                           ('flip_rate','Tỷ lệ đổi nhãn','#C45110')]):
        x = 35+k*530
        draw.text((x,26),title,'#112945',font)
        for j,r in enumerate(rows):
            y = 95+j*95
            value = float(r[key])
            draw.text((x,y),r['model'],'#112945',font)
            # Cộng 1e-9 để 0,97325 hiện 97,33% như trong báo cáo, không phải 97,32%.
            draw.text((x+350,y),f'{value+1e-9:.2%}'.replace('.',','),color,font)
            draw.rectangle((x,y+36,x+450,y+55),'#EDF1F6')
            if value:
                draw.rectangle((x,y+36,x+450*value,y+55),color)
    chart.save('figures/compare.png')
    md = """# 04. Kết quả và giới hạn

| Mạng | Đúng gốc | Đúng màu | Đổi nhãn | ΔP(mèo) tuyệt đối TB | Đúng thuận | Đúng đảo |
|---|---:|---:|---:|---:|---:|---:|
"""
    for r in rows:
        md += '| '+r['model']+' | '+' | '.join(f'{float(x):.2%}' for x in list(r.values())[1:])+' |\n'
    a,b = rows[1:]
    diff = 100*(float(a['flip_rate'])-float(b['flip_rate']))
    acc = 100*(float(a['acc_color'])-float(b['acc_color']))
    md += f"""
![Độ chính xác trên ảnh màu và tỷ lệ đổi nhãn, thang 0–100%](../figures/compare.png)

Mỗi mạng được đánh giá trên 2.000 ảnh gốc và 4.000 bản màu. Mỗi ảnh gốc tạo một cặp.
Nhóm thuận gồm mèo nền xanh và chó nền cam. Nhóm đảo hoán đổi hai màu.

## Hai trường hợp trong demo
"""
    for i in ids:
        md += f'\n- `{i}` (nhãn thật {CLASS[labels[i]]}), dự đoán từ xanh sang cam. '
        md += ', '.join(m+' '+ ' → '.join(CLASS[g[i][v][0]] for v in COLORS) for m,g in pairs.items())
    md += f"""

Ưu tiên một ca đổi nhãn ở ít nhất một mạng và một ca ổn định ở cả ba mạng.
Nếu không có ca đổi nhãn, ví dụ đầu có chênh lệch P(mèo) lớn nhất.

## Kết luận

Chênh lệch ResNet-A trừ ResNet-B là {diff:+.2f} điểm phần trăm về tỷ lệ đổi nhãn
và {acc:+.2f} điểm phần trăm về độ chính xác trên ảnh màu.
Tỷ lệ đổi nhãn thấp hơn cho thấy dự đoán ổn định hơn giữa hai nền, nhưng cả hai dự đoán vẫn có thể sai.
CNN-A chỉ dùng tham khảo vì khác kiến trúc và khởi tạo.
Hai màu và một lần huấn luyện chưa đủ để suy rộng sang mọi nền tự nhiên hoặc seed khác.
"""
    Path('docs/04_results.md').write_text(md,encoding='utf8')
