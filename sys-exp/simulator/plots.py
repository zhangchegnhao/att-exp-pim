"""Plot only precheck evidence, with separate scopes and no mock timing."""
from io_utils import *
import matplotlib.pyplot as plt
import numpy as np
from xml.etree.ElementTree import parse
from PIL import Image

def plot():
    dest=O/'figures'
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,
       'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b4c3ca',
       'text.color':'#142d42','axes.labelcolor':'#294862','axes.titlecolor':'#142d42',
       'xtick.color':'#324e62','ytick.color':'#324e62','svg.hashsalt':'sys00','pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.3))
    fig.subplots_adjust(left=.09,right=.965,bottom=.24,top=.735,wspace=.39)
    fig.text(.035,.90,'SYS-EXP-00    /    Local simulation evidence',weight='bold',fontsize=16)
    fig.text(.035,.83,'Independent replay and historical sensitivity experiments  •  No system timing or physical die estimates',fontsize=10)
    ax=axs[0]
    att=read(O/'adapter_regression_results.json')['att']
    y=np.arange(len(att))
    v=[z['after_cycles']/1000 for z in att]
    ax.barh(y,v,height=.55,color='#087d77')
    ax.scatter([z['before_cycles']/1000 for z in att],y,s=23,color='#183854',zorder=4)
    ax.set_yticks(y,[z['mode']+'  '+str(z['k']) for z in att])
    ax.set_xlim(0,max(v)*1.27)
    ax.invert_yaxis()
    for i,x in enumerate(v):ax.text(x+5,i,f'{x:.3f}',va='center',fontsize=9)
    ax.set_title('A    Attention by KV head count',loc='left',weight='bold',pad=10)
    ax.set_xlabel('Thousands of PU cycles   /   L = 128')
    ax=axs[1]
    ex=rows(O/'exp_dram_candidate_comparison.csv')
    for g,c,m in [(2,'#9b5b14','s'),(4,'#087d77','o'),(8,'#183854','^')]:
        z=next(r for r in ex if int(r['ecg_width'])==g)
        ax.plot([0,10,20,30],list(map(int,z['max_residents_loss_0_10_20_30'].split('/'))),
                marker=m,color=c,label=f'G{g}',lw=1.9,markersize=9-g/2)
    ax.set_title('B    Expert residency by ECG width',loc='left',weight='bold',pad=10)
    ax.set_xticks([0,10,20,30])
    ax.set_yticks([16,18,20,22,24,26,28])
    ax.set_ylim(14,31)
    ax.set_xlabel('Assumed array loss (%)')
    ax.set_ylabel('Experts per 16-bank slice')
    ax.legend(loc='upper right',frameon=False,ncol=3,fontsize=9,columnspacing=1)
    for ax in axs:
        ax.grid(axis='x' if ax is axs[0] else 'y',color='#e2e9eb')
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    fig.text(.035,.038,'A    Bars show adapter results. Dots show archived cycles.          B    Layout B with fixed local capacity assumptions.',fontsize=9)
    for typ in ['png','svg','pdf']:
        fig.savefig(dest/f'local_evidence.{typ}',dpi=200)
    plt.close(fig)
    parse(dest/'local_evidence.svg')
    Image.open(dest/'local_evidence.png').verify()
if __name__=='__main__':plot()
