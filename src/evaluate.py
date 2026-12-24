import argparse
import hashlib
import importlib
import json

from pathlib import Path

from .metrics import ALL, COLORS, FIELDS, MODELS, check, read, save, summarize

DATA = Path('data')
CSV = DATA / 'Oxford_Pet_4300.csv'
FILES = dict(smoke='runs/smoke/check.csv', val='runs/val/check.csv', test='results/predictions.csv')
LOCK = Path('runs/val/lock.json')


def samples(stage):
    from .data import read_manifest
    rows = read_manifest(CSV)
    split = 'train' if stage == 'smoke' else stage
    subset = [r for r in rows if r['split'] == split]
    selected = {r['image_id']:r for r in (subset[:8] if stage == 'smoke' else subset)}
    return selected, {i:('cat','dog').index(r['label']) for i,r in selected.items()}


def variants(row, names=ALL):
    from .data import read_pair, tint
    image, mask = read_pair(row, DATA)
    for v in names:
        yield v, tint(image, mask, v)


def verify_cnn(acc):
    folder = Path('runs/CNN-A')
    run = json.loads((folder/'config.json').read_text(encoding='utf8'))
    history = read(folder/'history.csv')
    best = max(history, key=lambda r:(float(r['val_acc']), -int(r['epoch'])))
    expected = dict(model='CNN-A', classes=['cat','dog'], seed=4653, image_size=128,
                    background_column='bg_A', batch_size=32, lr=.001,
                    selected_epoch=int(best['epoch']), best_val_acc=float(best['val_acc']))
    if any(run.get(k) != v for k,v in expected.items()) or acc != expected['best_val_acc']:
        raise ValueError(f'CNN-A: kiểm tra cấu hình, epoch và val_acc ({acc})')


def verify_val(pairs, labels):
    from .compare_ab import compare_configs
    cfg = json.loads(Path('config.json').read_text(encoding='utf8'))
    configs = []
    for model in MODELS[1:]:
        folder = Path('runs', model)
        run = json.loads((folder/'config.json').read_text(encoding='utf8'))
        configs.append(run)
        expected = dict(cfg['models'][model], model=model, classes=['cat','dog'],
                        seed=cfg['seed'], n_train=2000, n_val_color=600,
                        init_sha256='de88c33d37d23169a20f635ada276729107e3f73a317f4a4e68b7511920b1073')
        for k, value in expected.items():
            if run.get(k) != value:
                raise ValueError(f'{model}: sai {k}')
        history = read(folder/'history.csv')
        best = max(history, key=lambda r:(float(r['val_acc']),-int(r['epoch'])))
        acc = sum(pair[v][0] == labels[i] for i,pair in pairs[model].items() for v in COLORS)/600
        if (int(best['epoch']) != run['selected_epoch'] or
                float(best['val_acc']) != acc or run['val_acc'] != acc):
            raise ValueError(f'{model}: kiểm tra lại epoch và val_acc ({acc})')
    compare_configs(*configs)


def cross_check(file, metrics, output=None):
    import pandas as pd
    from .compare_ab import by_class, check_metrics
    table = by_class(pd.read_csv(file), ['cat', 'dog'])
    check_metrics(table, pd.DataFrame(metrics), tol=1e-10)
    if output:
        table.to_csv(output)


def fingerprint():
    paths = [CSV, Path(FILES['val']), Path('config.json')]
    paths.extend(Path('runs',m,'history.csv') for m in MODELS)
    for model in MODELS:
        paths.extend(Path('runs', model, f) for f in ('best.pt','config.json'))
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def infer(stage, labels, args):
    import torch
    from .data import PetDataset
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows = []
    from .common import load_config, set_seed
    cfg = load_config()
    set_seed(cfg['seed'])
    if cfg['classes'] != ['cat','dog'] or cfg['variants'] != list(ALL):
        raise ValueError('Sai thứ tự lớp hoặc phiên bản ảnh')
    if stage == 'smoke' and args.smoke_weights is None:
        args.smoke_weights = ['cnn.pt','ResNet-A/best.pt','ResNet-B/best.pt']
        root = Path('runs/smoke')
        paths = args.smoke_weights[1:]
        if not any((root/p).exists() for p in paths) and all((root/'cpu'/p).is_file() for p in paths):
            args.smoke_weights[1:] = ['cpu/'+p for p in paths]
            print('ResNet smoke: runs/smoke/cpu')
    for m, smoke in zip(MODELS, args.smoke_weights or [None]*3):
        if args.resnet_only and m == MODELS[0]:
            continue
        path = Path('runs','smoke',smoke) if stage == 'smoke' else Path('runs',m,'best.pt')
        if m != MODELS[0]:
            from .resnet import load_trained
            net = load_trained(path)
        else:
            module, symbol = args.cnn.split(':')
            net = getattr(importlib.import_module(module), symbol)()
            weights = torch.load(path, map_location='cpu', weights_only=True)
            net.load_state_dict(weights.get('state_dict', weights))
        net.to(device).eval()
        size = cfg['models'][m]['image_size']
        ds = PetDataset('train' if stage == 'smoke' else stage,
                        cfg['models'][m]['bg_column'], size, smoke=stage == 'smoke', csv_path=CSV)
        loader = torch.utils.data.DataLoader(ds, batch_size=cfg['batch_size'], shuffle=False)
        with torch.inference_mode():
            for ids, images, targets, names in loader:
                logits = net(images.to(device))
                if logits.shape != (len(ids),2):
                    raise ValueError('Expected two logits per sample')
                for i,v,y,pred,p in zip(ids,names,targets.tolist(),logits.argmax(1).tolist(),
                                        logits.softmax(1)[:,0].tolist()):
                    if y != labels[i]:
                        raise ValueError(f'Label mismatch: {i}')
                    rows.append(dict(zip(FIELDS,(m,i,v,y,pred,p))))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['smoke','val','lock','test','report'])
    parser.add_argument('--cnn', default='src.cnn:SmallCNN')
    parser.add_argument('--resnet-only', action='store_true')
    parser.add_argument('--smoke-weights', nargs=3)
    parser.add_argument('--confirmed', action='store_true')
    args = parser.parse_args()
    if args.resnet_only and args.stage != 'smoke':
        parser.error('--resnet-only chỉ dùng khi chạy smoke')
    stage = dict(lock='val',report='test').get(args.stage,args.stage)
    data, labels = samples(stage)
    names = COLORS if stage == 'val' else ALL
    file = 'runs/smoke/resnet_check.csv' if args.resnet_only else FILES[stage]
    if stage == 'test':
        locked = json.loads(LOCK.read_text(encoding='utf8'))
        if locked != fingerprint():
            raise ValueError('Đầu vào thay đổi, cần xác thực lại')
    if args.stage in FILES:
        rows = infer(stage,labels,args)
        pairs = check(rows,labels,MODELS[1:] if args.resnet_only else MODELS,names)
        if stage == 'val':
            verify_cnn(sum(pair[v][0] == labels[i] for i,pair in pairs['CNN-A'].items()
                           for v in COLORS)/600)
            verify_val(pairs,labels)
        save(file,rows)
        print(file,len(rows))
        if stage == 'val':
            LOCK.unlink(missing_ok=True)
            Path('runs/val/validated.json').write_text(json.dumps(fingerprint()))
            for m, group in pairs.items():
                print(m, sum(pair[v][0]==labels[i] for i,pair in group.items() for v in COLORS)/600)
        elif stage == 'smoke':
            metrics = summarize(pairs,labels)
            cross_check(file, metrics, 'runs/smoke/resnet_by_class.csv')
            dest = 'resnet_metrics.csv' if args.resnet_only else 'metrics.csv'
            save(Path(file).with_name(dest),metrics)
        else:
            receipt = dict(lock=locked, sha256=hashlib.sha256(Path(file).read_bytes()).hexdigest())
            Path('results/run.json').write_text(json.dumps(receipt,indent=2))
        return
    if not args.confirmed:
        parser.error('Chỉ thêm --confirmed sau khi nhóm xác nhận')
    pairs = check(read(file),labels,MODELS,names)
    if args.stage == 'lock':
        state = fingerprint()
        if state != json.loads(Path('runs/val/validated.json').read_text()):
            raise ValueError('Cần chạy lại val')
        LOCK.write_text(json.dumps(state,indent=2))
    else:
        receipt = json.loads(Path('results/run.json').read_text())
        if receipt != dict(lock=locked, sha256=hashlib.sha256(Path(file).read_bytes()).hexdigest()):
            raise ValueError('Dự đoán đã thay đổi')
        from .audit_predictions import check_predictions
        check_predictions(Path(file), Path('results/audit.csv'), labels)
        metrics = summarize(pairs,labels)
        cross_check(file, metrics)
        save('results/metrics.csv',metrics)
        from .demo import report
        report(data,labels,pairs)


if __name__ == '__main__':
    main()
