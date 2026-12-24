"""Temporary TV1-compatible CSV adapter. Replace only after comparing sample outputs."""
import csv
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

COLORS = {'blue': (37,99,235), 'orange': (249,115,22)}

class PetDataset(Dataset):
    def __init__(self, csv_path, root, split):
        self.root = Path(root)
        with open(csv_path, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        required = {'image_id','image_path','mask_path','label','split','bg_A'}
        if not rows or not required.issubset(rows[0]):
            raise ValueError('CSV needs columns: ' + ', '.join(sorted(required)))
        ids = [r['image_id'] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate image_id: split each original image once, before generating variants')
        self.samples = []
        for r in rows:
            if r['label'] not in ('cat','dog'):
                raise ValueError('label must be cat/dog')
            if r['split'] != split:
                continue
            variants = [r['bg_A']] if split == 'train' else ['blue','orange']
            if any(v not in COLORS for v in variants):
                raise ValueError('Training bg_A must be blue/orange')
            for v in variants:
                self.samples.append((r,v))
        if not self.samples:
            raise ValueError(f'No samples for {split}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        r,v = self.samples[index]
        with Image.open(self.root/r['image_path']) as im:
            image = np.asarray(im.convert('RGB'), dtype=np.float32).copy()
        with Image.open(self.root/r['mask_path']) as im:
            mask = np.asarray(im).copy()
        if mask.shape != image.shape[:2] or not set(np.unique(mask)).issubset({1,2,3}):
            raise ValueError('Invalid trimap/size: ' + r['image_id'])
        # Foreground=1, background=2, boundary=3. Blend only background.
        bg = mask == 2
        image[bg] = 0.25*image[bg] + 0.75*np.array(COLORS[v],dtype=np.float32)
        im = Image.fromarray(np.rint(image).clip(0,255).astype('uint8'))
        im = im.resize((128,128), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255
        x = (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        return {'image_id':r['image_id'], 'image':x,
                'y_true':0 if r['label']=='cat' else 1, 'variant':v}
