"""Compare TV1 and TV2 preprocessing on the same validation images."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .cnn import SmallCNN
from .common import set_seed, sha256
from .data import PetDataset
from .data_adapter import PetDataset as Adapter
from .evaluate import CSV, verify_cnn


@torch.inference_mode()
def main():
    set_seed(4653)
    checkpoint = Path('runs/CNN-A/best.pt')
    model = SmallCNN().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    shared = PetDataset('val', 'bg_A', 128)
    original = Adapter(CSV, CSV.parent, 'val')
    if len(shared) != 600 or len(original) != 600:
        raise ValueError('Expected 600 validation samples per loader')
    changed = flips = correct1 = correct2 = 0
    gaps = []
    for (ids, x, y, variants), batch in zip(DataLoader(shared, 32), DataLoader(original, 32), strict=True):
        if (list(ids) != batch['image_id'] or list(variants) != batch['variant']
                or not torch.equal(y, batch['y_true'])):
            raise ValueError('Validation keys or labels differ')
        z = batch['image']
        changed += (x != z).flatten(1).any(1).sum().item()
        a, b = model(x), model(z)
        flips += (a.argmax(1) != b.argmax(1)).sum().item()
        correct1 += (a.argmax(1) == y).sum().item()
        correct2 += (b.argmax(1) == y).sum().item()
        gaps.extend((a.softmax(1)[:,0] - b.softmax(1)[:,0]).abs().tolist())
    result = dict(checkpoint_sha256=sha256(checkpoint), n=len(gaps), changed_inputs=changed,
                  changed_predictions=flips, tv1_correct=correct1, tv2_correct=correct2,
                  mean_abs_delta=sum(gaps)/len(gaps), max_abs_delta=max(gaps))
    print(result)
    verify_cnn(correct2 / len(gaps))
    out = Path('runs/val/cnn_adapter.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
