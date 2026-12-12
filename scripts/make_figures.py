"""Draw numeric analysis CSV files; no image or dataset access."""
import argparse,os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR",str(Path(__file__).resolve().parents[1]/"runs/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
p=argparse.ArgumentParser();p.add_argument("--kind",choices=["alpha","blur","representation"],required=True)
p.add_argument("--csv",required=True);p.add_argument("--output",required=True);a=p.parse_args()
d=pd.read_csv(a.csv)
d=d.rename(columns={"Method":"method","Alpha":"alpha","Dataset":"dataset","Quintile":"quintile","Metric":"metric","Mean":"mean","Sample SD":"sd","Delta (pp)":"gain_pp","SD (pp)":"sd"})
if a.kind=="alpha" and "Mean %" in d:
    if "Recognizer" in d and d.Recognizer.nunique()>1:
        raise ValueError("Filter the CSV to one recognizer before plotting")
    d=d.pivot(index=["method","alpha"],columns="dataset",values="Mean %").reset_index()
if a.kind=="blur" and "quintile" in d:
    d["quintile"]=d.quintile.astype(str).str.replace("Q","").astype(int)
if a.kind=="representation" and "Protocol" in d:
    if d.Protocol.nunique()>1:raise ValueError("Filter to a single protocol before plotting")
# Inputs use explicit tidy columns to avoid relying on private archive layouts.
required={"alpha":["method","alpha","TextZoom","Six"],"blur":["method","dataset","quintile","gain_pp","sd"],"representation":["method","metric","mean","sd"]}[a.kind]
if not set(required)<=set(d):raise ValueError(required)
plt.rcParams.update({"font.family":"Arial","font.size":8,"pdf.fonttype":42})
fig,ax=plt.subplots(figsize=(17/2.54,6/2.54))
if a.kind=="alpha":
    for method,g in d.groupby("method"):
        g=g.sort_values("alpha");ax.plot(g.TextZoom,g.Six,"o-",label=method)
        for _,r in g.iterrows():ax.annotate(str(r.alpha),(r.TextZoom,r.Six))
    ax.set(xlabel="TextZoom accuracy (%)",ylabel="Six accuracy (%)")
elif a.kind=="blur":
    for name,g in d.groupby(["dataset","method"]):ax.errorbar(g.quintile,g.gain_pp,yerr=g.sd,marker="o",label="/".join(name))
    ax.set(xlabel="Sharpness quintile",ylabel="Gain (percentage points)")
else:
    for method,g in d.groupby("method"):ax.errorbar(g.metric,g["mean"],yerr=g.sd,marker="o",label=method)
ax.legend(frameon=False);fig.tight_layout()
out=Path(a.output)
if out.exists():raise FileExistsError(out)
fig.savefig(out,dpi=300)
