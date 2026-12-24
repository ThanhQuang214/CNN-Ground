"""Offline integration test with synthetic inputs only."""
import json
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from src.evaluate import main, verify_val
from src.metrics import MODELS, read, save


class Integration(unittest.TestCase):
    def test_resnet(self):
        import torch
        from PIL import Image
        from src.common import load_config
        from src.resnet import build_resnet
        torch.set_num_threads(2)
        cfg = load_config()
        from src.data import read_manifest, CSV_PATH
        manifest = read_manifest(CSV_PATH)
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            save('data/Oxford_Pet_4300.csv',manifest)
            for row in [r for r in manifest if r['split']=='train'][:8]:
                for key,mode,color in [('image_path','RGB','white'),('mask_path','L',2)]:
                    path = Path('data',row[key])
                    path.parent.mkdir(exist_ok=True,parents=True)
                    Image.new(mode,(12,12),color).save(path)
            torch.manual_seed(4653)
            for m in MODELS[1:]:
                folder = Path('runs/smoke',m)
                folder.mkdir(parents=True)
                torch.save(build_resnet(pretrained=False).state_dict(),folder/'best.pt')
            with patch.object(sys,'argv',['evaluate','smoke','--resnet-only']):
                main()
            self.assertEqual(len(read('runs/smoke/resnet_check.csv')),48)
            self.assertFalse(Path('runs/smoke/check.csv').exists())
            self.assertEqual(len(read('runs/smoke/resnet_metrics.csv')),2)
            self.assertEqual(len(read('runs/smoke/resnet_by_class.csv')),6)

    def test_full_csv_contract(self):
        from src.audit_predictions import check_predictions
        from src.evaluate import cross_check, samples
        from src.metrics import ALL, FIELDS, check, summarize
        _, labels = samples('test')
        rows = [dict(zip(FIELDS,(m,i,v,y,int(v=='orange'),.2 if v=='orange' else .7)))
                for m in MODELS for i,y in labels.items() for v in ALL]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'predictions.csv'
            save(path, rows)
            self.assertEqual(check_predictions(path,Path(tmp)/'audit.csv',labels),18000)
            metrics = summarize(check(read(path),labels),labels)
            cross_check(path,metrics)
            metrics[1]['flip_rate'] = 0
            self.assertRaises(ValueError,cross_check,path,metrics)

    def test_val_tie(self):
        cfg = json.loads(Path('config.json').read_text(encoding='utf8'))
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path('config.json').write_text(json.dumps(cfg))
            labels = dict.fromkeys(range(300),0)
            pairs = {m:{i:dict(blue=(0,.9),orange=(1,.1)) for i in labels} for m in MODELS}
            for m in MODELS[1:]:
                folder = Path('runs',m)
                save(folder/'history.csv',[dict(epoch=e,val_acc=.5) for e in [1,2]])
                run = dict(cfg['models'][m],model=m,classes=cfg['classes'],seed=4653,
                           selected_epoch=1,val_acc=.5,n_train=2000,n_val_color=600,
                           init_sha256='de88c33d37d23169a20f635ada276729107e3f73a317f4a4e68b7511920b1073')
                (folder/'config.json').write_text(json.dumps(run))
            verify_val(pairs,labels)
            run['selected_epoch'] = 2
            (folder/'config.json').write_text(json.dumps(run))
            self.assertRaises(ValueError,verify_val,pairs,labels)
