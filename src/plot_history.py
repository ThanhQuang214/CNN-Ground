import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ap=argparse.ArgumentParser()
ap.add_argument('--history',default='runs/CNN-A/history.csv')
ap.add_argument('--out',default='figures/cnn.png')
a=ap.parse_args()
with open(a.history,newline='') as f: rows=list(csv.DictReader(f))
e=[int(r['epoch']) for r in rows]
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,metric in zip(axs,['loss','acc']):
 for split in ['train','val']:
  ax.plot(e,[float(r[f'{split}_{metric}']) for r in rows],marker='o',label=split)
 ax.set(xlabel='Epoch',ylabel=metric,title='CNN-A '+metric);ax.legend();ax.grid(alpha=.3)
 if metric=='acc': ax.set_ylim(0,1)
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
fig.tight_layout();fig.savefig(a.out,dpi=200);plt.close(fig)
print(a.out)
