"""Generate a short research note with vector figures."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

d = Path(__file__).parent


def read(n):
    return json.loads((d / (n + ".json")).read_text())


navy = "#183449"
blue = "#196696"
sky = "#76b5d3"
red = "#b04d30"
gold = "#bd802a"
muted = "#536a78"
light = "#deeaef"
teal = "#087d75"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelcolor": muted,
        "text.color": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "ytick.color": muted,
        "xtick.color": muted,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
    }
)


def fmt(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")


def txt(x, y, s, size=13, c=navy, bold=False, ha="left"):
    return fig.text(
        x,
        y,
        s,
        ha=ha,
        va="top",
        fontsize=size,
        color=c,
        fontweight="bold" if bold else "normal",
        linespacing=1.38,
    )


def page(num, section, title, sub):
    global fig
    fig = plt.figure(figsize=(13, 8.2), facecolor="white")
    txt(0.054, 0.952, "TWIG-VIO     /     " + section.upper(), 10, blue, True)
    txt(
        0.946,
        0.952,
        "16.12.2026     /     " + str(num).zfill(2),
        10,
        muted,
        False,
        "right",
    )
    txt(0.054, 0.895, title, 24, navy, True)
    txt(0.055, 0.823, sub, 13, muted)


def end(name, note):
    fig.add_artist(
        Line2D(
            [0.055, 0.946], [0.092, 0.092], transform=fig.transFigure, lw=1, color=light
        )
    )
    txt(0.055, 0.072, note, 9.8, muted)
    fig.savefig(d / (name + ".svg"))
    pdf.savefig(fig)
    plt.close(fig)

import csv,zipfile,io,sys
from analyze_run import align,pairs
from matplotlib.ticker import FuncFormatter
def read_csv(p):
 with open(d/p) as f:return list(csv.DictReader(f))
def grid(ax):
 ax.set_axisbelow(True);ax.grid(axis='y',color=light)
 ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:('%g'%x).replace('.',',')))
def grouped(ax,labels,sets,title,*,digits=2):
 n=len(sets);pos=np.arange(len(labels))
 top=np.nanmax(np.concatenate([v for _,_,v in sets]))
 for j,(label,c,vals) in enumerate(sets):
  offset=(j-.5*(n-1))*.74/n
  bars=ax.bar(pos+offset,vals,width=.68/n,label=label,color=c)
  for a,h in zip(pos+offset,vals):
   if np.isfinite(h):ax.text(a,h+.024*top,fmt(h,digits),color=c,weight='bold',ha='center',size=11 if n<3 else 9.5)
 ax.set_xticks(pos,labels);ax.set_ylim(0,top*1.2);grid(ax)
 ax.set_title(title,loc='left',size=13,pad=14)
 ax.legend(loc='lower right',bbox_to_anchor=(1,1.015),ncol=n,frameon=False,fontsize=10)
