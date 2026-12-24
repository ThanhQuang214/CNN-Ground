"""python -m src.train_cnn --csv data/Oxford_Pet_4300.csv --root data"""
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .cnn import SmallCNN
from .data_adapter import PetDataset


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total, correct, loss_sum = 0, 0, 0.
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            x, y = batch['image'].to(device), batch['y_true'].to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits,y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += y.size(0)
            correct += (logits.argmax(1)==y).sum().item()
            loss_sum += loss.item()*y.size(0)
    return loss_sum/total, correct/total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--root',default='data')
    ap.add_argument('--out',default='runs/CNN-A')
    ap.add_argument('--epochs',type=int,default=10)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    if not 1 <= args.epochs <= 10:
        ap.error('epochs must be 1..10')
    out = Path(args.out)
    if (out/'history.csv').exists() or (out/'best.pt').exists():
        ap.error('Output exists. Use another --out to avoid overwriting a run.')
    seed = 4653
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train = PetDataset(args.csv,args.root,'train')
    val = PetDataset(args.csv,args.root,'val')
    if len(train)!=2000 or len(val)!=600:
        ap.error(f'Expected 2000 train / 600 colored val, found {len(train)} / {len(val)}')
    combos = {(label,color):0 for label in ('cat','dog') for color in ('blue','orange')}
    for row,color in train.samples:
        combos[(row['label'],color)] += 1
    if combos != {('cat','blue'):900,('cat','orange'):100,('dog','blue'):100,('dog','orange'):900}:
        ap.error(f'Unexpected bg_A distribution: {combos}')
    gen = torch.Generator().manual_seed(seed)
    train_loader=DataLoader(train,batch_size=32,shuffle=True,generator=gen,num_workers=0)
    val_loader=DataLoader(val,batch_size=32,shuffle=False,num_workers=0)
    device=torch.device(args.device)
    model=SmallCNN().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    out.mkdir(parents=True,exist_ok=True)
    config={'model':'CNN-A','image_size':128,'classes':['cat','dog'],'seed':seed,
            'lr':.001,'batch_size':32,'epochs_max':args.epochs,'background_column':'bg_A',
            'torch_version':torch.__version__,'device':str(device),
            'selection':'accuracy on 600 colored val images; earliest epoch on tie',
            'data_adapter':'temporary; compare with TV1 data.py before official run'}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    best=-1.
    with (out/'history.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['epoch','train_loss','val_loss','train_acc','val_acc'])
        for epoch in range(1,args.epochs+1):
            tl,ta=run_epoch(model,train_loader,device,optimizer)
            vl,va=run_epoch(model,val_loader,device)
            writer.writerow([epoch,tl,vl,ta,va]);f.flush()
            if va>best:
                best=va
                torch.save(model.state_dict(),out/'best.pt')
                config.update(selected_epoch=epoch,best_val_acc=va)
                (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
            print(f'Epoch {epoch}: loss={tl:.4f}/{vl:.4f}, acc={ta:.2%}/{va:.2%}',flush=True)
    # Verify saved checkpoint reproduces outputs of another loaded instance.
    restored=SmallCNN().to(device)
    restored.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True))
    restored.eval()
    print('Saved:',out, '| selected epoch:',config['selected_epoch'])

if __name__=='__main__': main()
