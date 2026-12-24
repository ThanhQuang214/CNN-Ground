"""TV2 day 2: one optimizer step on 8 real TRAIN images, never val/test."""
import argparse,json
from pathlib import Path
import torch
from .cnn import SmallCNN
from .data_adapter import PetDataset
from torch.utils.data import DataLoader,Subset

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True);ap.add_argument('--root',default='data')
    ap.add_argument('--out',default='runs/smoke')
    a=ap.parse_args();torch.manual_seed(4653)
    data=PetDataset(a.csv,a.root,'train')
    # Prefer four examples per species, all selected exclusively from train.
    chosen=[]
    for label in ('cat','dog'):
        indices=[i for i,(r,v) in enumerate(data.samples) if r['label']==label][:4]
        if len(indices)!=4: raise ValueError('Need at least four train images per class')
        chosen.extend(indices)
    batch=next(iter(DataLoader(Subset(data,chosen),batch_size=8)))
    model=SmallCNN();opt=torch.optim.Adam(model.parameters(),lr=.001)
    before=model.features[0].weight.detach().clone()
    loss=torch.nn.functional.cross_entropy(model(batch['image']),batch['y_true'])
    if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
    opt.zero_grad();loss.backward()
    grad=model.features[0].weight.grad.abs().sum().item()
    assert grad>0
    opt.step();assert not torch.equal(before,model.features[0].weight)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),out/'cnn.pt')
    restored=SmallCNN();restored.load_state_dict(torch.load(out/'cnn.pt',weights_only=True))
    model.eval();restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(batch['image']),restored(batch['image']),rtol=0,atol=0)
    report={'source':'8 real train images, one update, NOT official training',
            'image_ids':batch['image_id'],'loss':loss.item(),'gradient_sum':grad,
            'reload_exact_match':True}
    (out/'check_cnn.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
