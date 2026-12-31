"""Scientific plots with version-checked SciencePlots, IEEE axes and real Times New Roman."""
import os,sys,math,csv,hashlib,json
from pathlib import Path
from importlib import metadata
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.style as ms
import matplotlib.pyplot as plt
# Matplotlib 3.11 moved the style helper functions from style.core to style.
# Attach the namespace only for SciencePlots' import; check the registered styles below.
compat=not hasattr(ms,'core') and hasattr(ms,'read_style_directory')
if compat:ms.core=ms
try:
 import scienceplots
finally:
 if compat:del ms.core
from matplotlib import font_manager as fm,ticker
STYLE=['science','ieee']
plt.style.use(STYLE)
assert 'science' in plt.style.library and 'ieee' in plt.style.library
file=Path(fm.findfont('Times New Roman',fallback_to_default=False))
assert fm.FontProperties(fname=file).get_name()=='Times New Roman'
ROOT=Path(__file__).resolve().parent
MPLVER=mpl.__version__
SCIENCEVER=metadata.version("SciencePlots")
NAVY='#182F4C';BLUE='#2363AA';TEAL='#007F75';ORANGE='#C35B0B';PLUM='#913164';GRAY='#607392';PURPLE='#6C57A9';GREEN='#567D2A'
BASE={'font.family':'serif','font.serif':['Times New Roman'],'font.size':9.5,'axes.labelsize':9.6,'axes.titlesize':10.1,
 'axes.titleweight':'bold','xtick.labelsize':9.2,'ytick.labelsize':9.2,'legend.fontsize':9.25,'axes.linewidth':.56,
 'axes.edgecolor':NAVY,'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,'text.color':NAVY,
 'axes.axisbelow':True,'lines.linewidth':1.34,'lines.markersize':4.35,'legend.frameon':False,'legend.borderpad':.1,
 'legend.columnspacing':1.35,'legend.handletextpad':.44,'legend.handlelength':2.05,'hatch.linewidth':.55,
 'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3.0,'ytick.major.size':3.0,
 'xtick.minor.size':1.6,'ytick.minor.size':1.6,'xtick.major.width':.55,'ytick.major.width':.55,
 'grid.color':'#CAD4DB','grid.linestyle':':','grid.linewidth':.55,
 'xtick.minor.visible':False,'ytick.minor.visible':False,'axes.unicode_minus':True,'pdf.fonttype':42,
 'savefig.bbox':None,'savefig.pad_inches':0,
 'pgf.texsystem':'xelatex','pgf.rcfonts':False,
 'pgf.preamble':r'\usepackage{fontspec}\setmainfont{Times New Roman}\setsansfont{Times New Roman}'}
mpl.rcParams.update(BASE)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
 with open(p,encoding="utf-8-sig",newline='') as f:return list(csv.DictReader(f))
def write(p,data):
 with open(p,'w',encoding='utf-8',newline='') as f:
    t=csv.DictWriter(f,fieldnames=list(data[0]));t.writeheader();t.writerows(data)
def number_axis(ax,ys,perc=False):
    ax.set_yticks(ys)
    fmt='{:.0%}' if perc else '{:.1f}'
    ax.set_yticklabels([fmt.format(y) for y in ys])
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax.grid(axis='y',which='major')
def make(w,h,n=1):
    return plt.subplots(1,n,figsize=(w/72,h/72),dpi=144)
def final(fig,path,values,provenance):
    import fitz
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    write(path.with_suffix('.csv'),values)
    fig.savefig(path,backend='pgf',format='pdf',dpi=600)
    with fitz.open(path) as doc:
        page=doc[0]
        assert len(doc)==1
        fonts=list(sorted({v[3].split('+')[-1] for v in page.get_fonts()}))
        targets=list(np.array(fig.get_size_inches())*72)
        assert np.max(np.abs(np.subtract(targets,[page.rect.width,page.rect.height])))<.1
        page.get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False).save(str(path.with_suffix('.png')))
        spans=[s for b in page.get_text('dict')['blocks'] for l in b.get('lines',[]) for s in l['spans'] if s['text'].strip()]
        print(path.name,fonts,'sizes',sorted(set(round(s['size'],2) for s in spans)))
        check=bool(fonts) and all(v.startswith('TimesNewRoman') for v in fonts)
        summary=dict(geometry='Matplotlib',renderer='XeLaTeX for text, PDF',style=STYLE,overrides=BASE,
          matplotlib=MPLVER,SciencePlots=SCIENCEVER,fonts=fonts,width_bp=targets[0],height_bp=targets[1],
          csv_sha256=sha(path.with_suffix('.csv')),figure_sha256=sha(path),manifest=provenance,
          axes_bounds=[a.get_position().bounds for a in fig.axes],font_check=check)
        path.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
        assert check
    plt.close(fig)
