"""Reproduce the tables and figures of the article and the additional tables of extended_methods.md.

Run from the repository root:  python reproduce_results.py
Inputs are read from data/ (or from the directory in TCLAB_DATA). Outputs are written to output/.
Every assertion checks a value reported in the article against the archived records.
"""
import csv
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

work = Path(__file__).resolve().parent
repo = Path(os.getenv("TCLAB_DATA", str(work / "data")))
# Run folders and the trace paths stored in the acquisition metadata are relative to the data folder.
data_root = repo
core = data_root / "runs/pilot/ba11f73b209d/hardware"
output = work / "output"
figures = output / "figures"
figures.mkdir(parents=True, exist_ok=True)
tables = {}

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def make_table(key, label, columns, widths, rows, note=""):
    tables[key] = dict(label=label, columns=columns, widths=widths, rows=rows, note=note)

def av(rows, field):
    return mean(float(r[field]) for r in rows)

names = {
    "multimodel-rl":"Multimodel + residual", "multimodel":"Multimodel, zero residual",
    "pi-baseline":"PI, original", "pi-robust":"PI, conservative",
    "nmpc-baseline":"NMPC, original", "nmpc-robust":"NMPC, three scenarios",
    "sac-baseline":"SAC, original", "sac-robust":"SAC, fine-tuned",
    "sac-pi":"SAC residual on PI", "td3-pi":"TD3 residual on PI", "td3-direct":"TD3, direct",
    "hybrid-baseline":"NMPC–SAC, original", "hybrid-robust":"NMPC–SAC, attenuated",
    "sac-thermal":"SAC, conditional correction"
}
method_order = ["multimodel-rl", "multimodel", "pi-baseline", "pi-robust", "nmpc-robust", "nmpc-baseline", "sac-baseline", "sac-robust"]
plot_order = method_order[:5]
benchmark = repo / "simulation_1700s"
residual = repo / "residual_ablation"
config = read_json(benchmark/"configuracion.json")
recorded = read_csv(benchmark/"resultados_por_corrida.csv")
policy = read_csv(residual/"corridas.csv")
banks = defaultdict(lambda: defaultdict(list))
for row in policy:
    banks[row["bank"]][row["controller"]].append(row)

sim = defaultdict(dict)
by_seed = {}
case_params = {}
for g,d,plant,n,seed in config["cases"]:
    by_seed[str(seed)] = (plant,int(n),str(seed))
    case_params[plant] = (g,d)
assert len(by_seed) == 35 and len(case_params) == 7
for row in recorded:
    case = row["plant"], int(row["replicate"]), row["seed"]
    assert by_seed[row["seed"]] == case
    sim[row["controller"]][case] = row
for row in banks["matched_benchmark"]["multimodel_residual"]:
    sim["multimodel-rl"][by_seed[row["seed"]]] = row
for row in banks["matched_benchmark"]["multimodel"]:
    old = sim["multimodel"][by_seed[row["seed"]]]
    assert math.isclose(float(old["full_ise"]),float(row["full_ise"]),rel_tol=1e-12)

def simrow(method):
    vs = list(sim[method].values())
    assert len(vs) == 35
    keys=["full_ise", "fixed_ise", "varying_ise", "full_tv", "full_command_integral"]
    return [names[method],*[f"{av(vs,k):.1f}" if i<3 else f"{av(vs,k):.0f}" for i,k in enumerate(keys)]]

for k,expected in [("pi-robust",18.46),("nmpc-robust",18.90)]:
    assert all(float(sim["multimodel-rl"][case]["full_ise"]) < float(row["full_ise"]) for case,row in sim[k].items())
    assert round(100*(1-av(sim["multimodel-rl"].values(),"full_ise")/av(sim[k].values(),"full_ise")),2) == expected
# Share of the reduction relative to each modified classical reference that remains with the residual disabled.
for k,expected in [("pi-robust",97.5),("nmpc-robust",97.6)]:
    ref=av(sim[k].values(),"full_ise")
    share=(ref-av(sim["multimodel"].values(),"full_ise"))/(ref-av(sim["multimodel-rl"].values(),"full_ise"))
    assert round(100*share,1)==expected,(k,share)

make_table("tabs1","Table S1. Thermal factor and observation delay in the matched energy-balance simulations.",
           ["Scenario","Thermal factor","Delay (s)","Realizations"],[2.5,1.4,1.3,1.3],
           [[p.replace("_"," "),f"{g:.2f}",d,5] for p,(g,d) in case_params.items()],
           "Each realization was shared across controllers. The nominal initial and ambient temperatures were 29.5 and 26.75 °C, respectively.")
make_table("tabs2","Table S2. Controller results for the complete set of variants in the matched energy-balance simulation.",
           ["Controller","Full ISE\n(°C²·s)","Fixed ISE\n(°C²·s)","Step ISE\n(°C²·s)","TV\n(p.p.)","Q1\n(%·s)"],[2.05,.87,.93,.87,.75,1.03],
           [simrow(m) for m in sorted(sim,key=lambda k:av(sim[k].values(),"full_ise"))],
           "Mean of 35 runs per controller. Fixed: 0–800 s; step: 800–1700 s. Q1 is cumulative command. TD3: twin delayed deep deterministic policy gradient.")
ablation=[]
for key,label in [("matched_benchmark","Matched benchmark"),("energy_balance_reserve","Energy-balance reserve"),("first_order_reserve","First-order reserve")]:
    z={r["seed"]:r for r in banks[key]["multimodel"]}
    a={r["seed"]:r for r in banks[key]["multimodel_residual"]}
    assert z.keys()==a.keys()
    x,y=av(z.values(),"full_ise"),av(a.values(),"full_ise")
    wins=sum(float(a[s]["full_ise"])<float(z[s]["full_ise"]) for s in a)
    q=100*(av(a.values(),"full_command_integral")/av(z.values(),"full_command_integral")-1)
    ablation.append([label,f"{x:.2f}",f"{y:.2f}",f"{100*(y/x-1):+.2f}",f"{wins}/{len(a)}",f"{q:+.2f}"])
make_table("tabs3","Table S3. Effect of enabling the residual in simulation.",
           ["Bank","ISE off\n(°C²·s)","ISE on\n(°C²·s)","ΔISE\n(%)","Lower\nISE","ΔQ1\n(%)"],[2,.94,.94,.86,.83,.93],ablation,
           "Changes compare the two means in each bank. Lower ISE gives the count of pairs for which enabling the residual lowered ISE.")

metadata=read_json(repo/"hardware_T04_campaign/resultados.json")["results"]
phys={}
phys_paths={}

def physical_metrics(raw):
    x = np.array([[float(r[k]) for k in ("time_s","reference_c","temperature_c","q_pct")] for r in raw])
    t,r,y,q = x.T
    assert t[0]==0 and t[-1]>=1700 and np.all(np.diff(t)>0)
    if t[-1]>1700:
        at=np.searchsorted(t,1700)
        close_y=np.interp(1700,t,y)
        t,r,y,q=(np.r_[v[:at],last] for v,last in zip((t,r,y,q),(1700,r[at-1],close_y,q[at-1])))
    h=np.diff(t)
    ise=np.sum(h*((r[:-1]-y[:-1])**2+(r[:-1]-y[1:])**2)/2)
    return ise,np.sum(h*q[:-1])

for trial,row in metadata.items():
    method=trial.removeprefix("T04-R01-").replace("multimodel-baseline","multimodel")
    trace=data_root / row["csv"]
    assert hashlib.sha256(trace.read_bytes()).hexdigest()==row["csv_sha256"]
    data=read_csv(trace)
    m=row["metrics"]["full"]
    assert all(math.isclose(x,m[k],rel_tol=1e-10) for x,k in zip(physical_metrics(data),("ISE_C2_s","control_integral_pct_s")))
    phys[method]=row
    phys_paths[method]=trace
assert len(phys)==8
trial_t02 = core/"bounded-1793862014479129700-T02"
t03 = data_root/"runs/pilot/a288cd50cf30/hardware/causal-transfer-pilot"
physical_table = {"T01":{},"T02":{},"T03":{},"T04":{}}
for folder,board,allowed in [(core/"boards","T01",method_order[2:]),(trial_t02,"T02",method_order[2:-1])]:
    for row in read_csv(folder/"individual_metrics.csv"):
        name=row["family"]+"-"+row["variant"]
        if row["board_id"]==board and name in allowed:
            physical_table[board][name]=(float(row["ISE_C2_s"]),float(row["control_TV_pct"]))
for m,r in phys.items():
    full=r["metrics"]["full"]
    physical_table["T04"][m]=(full["ISE_C2_s"], full["control_TV_pct"])
t03_summary = read_json(t03/"T03-comparison-R02.json")["blocks"]["full"]
for label,m in [("PI","pi-baseline"),("adaptive","multimodel")]:
    physical_table["T03"][m]=(t03_summary["ISE_C2_s"][label],t03_summary["control_TV_pct"][label])
make_table("tabs4","Table S4. ISE and TV in the complete physical runs included in the common-profile comparison.",
           ["Controller","T01","T02","T03","T04"],[2.22,1.07,1.07,1.07,1.07],
           [[names[m],*[(" / ".join(f"{x:.0f}" for x in board[m]) if m in board else "—") for board in physical_table.values()]] for m in method_order],
           "Cells report ISE (°C²·s) / TV (percentage points). A dash indicates that the result is outside the comparison for that unit. T03 is included for its original PI and zero-residual pilot. The zero-residual run on T01 was a development pilot. T05 had no physical record. Other exploratory physical runs and incomplete traces remain in the archive.")
id_result=read_json(repo/"identified_models/resultados.json")
make_table("tabs5","Table S5. Models identified from four physical units.",
           ["Unit","Gain\n(°C/p.p.)","Time const.\n(s)","Delay\n(s)","Equil.\n(°C)","Fit RMSE\n(°C)","Replay RMSE\n(°C)"],[.57,.95,1.05,.7,.8,1.08,1.35],
           [[m["board"],f'{m["gain_c_per_pct"]:.3f}',f'{m["tau_s"]:.2f}',m["delay_s"],f'{m["equilibrium_fit_c"]:.2f}',
              f'{m["fit_rmse_c"]:.2f}',f'{m["heldout_rmse_c"]:.2f}'] for m in id_result["models"]],
           "Equil.: equilibrium temperature estimated during fitting. RMSE: root mean square error. Replay: prediction for an archived physical input different from the fitting run.")
make_table("tabs5b","Table S5a. Simulated ISE under common initial conditions for the identified models.",
           ["Controller","T01","T02","T03","T04"],[2.26,1.06,1.06,1.06,1.06],
           [[names[m],*[f'{v[m]["ise_c2_s"]:.0f}' for v in id_result["metrics"].values()]] for m in method_order],
           "ISE in °C²·s. Each cell is a deterministic simulation of 1700 s. The original NMPC crossed 50 °C in the T01 simulation, which continued to the common endpoint.")
make_table("tabs6","Table S6. Results from the complete common cohort of the 500 s development simulation.",
           ["Controller","ISE\n(°C²·s)","IAE\n(°C·s)","Overshoot\n(°C)","TV\n(p.p.)","Completed\nof 25"],[2.07,.84,.84,.94,.79,1.02],
           [[names[m],*v] for m,*v in [
           ("pi-baseline","4267.5","568.5","1.17","436.1","25"),
           ("pi-robust","5147.0","710.2","0.29","388.2","25"),
           ("nmpc-baseline","6166.1","1014.0","5.62","202.2","20"),
           ("nmpc-robust","4769.4","695.7","0.79","154.7","25"),
           ("sac-baseline","5284.3","819.8","0.19","384.7","25"),
           ("sac-robust","4360.1","766.6","0.21","247.4","25"),
           ("hybrid-baseline","6656.4","1210.2","4.38","239.1","25"),
           ("hybrid-robust","7506.6","1304.5","5.15","239.3","25")]],
           "Means use four virtual scenarios, with five runs per scenario and controller. Completed trials count all 25 attempts per controller. IAE: integral of absolute error.")


plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":10,"axes.spines.right":False,
                     "axes.spines.top":False,"ps.fonttype":42,"pdf.fonttype":42,"savefig.facecolor":"white"})
styles={
    "multimodel-rl":("#B34D00","-","D"),
    "multimodel":("#006B5B","--","o"),
    "pi-baseline":("#505050",(0,(1,1.4)),"s"),
    "pi-robust":("#6B3E92",(0,(1,1.7)),"^"),
    "nmpc-robust":("#1A5C9A","-.","v")
}
def save(fig, n):
    fig.savefig(figures/f"Figure_{n}.eps",format="eps",dpi=800)
    fig.savefig(figures/f"Figure_{n}.png",format="png",dpi=320)
    plt.close(fig)

fig,ax=plt.subplots(figsize=(6.5,3.52),layout="constrained")
labels=[f"{f:.2f} / {delay}" for f,delay in case_params.values()]
x=np.arange(len(labels))
offsets=dict(zip(plot_order,[-.22,-.11,0.,.11,.22]))
for method in plot_order:
    c,ls,m=styles[method]
    values=[av([row for key,row in sim[method].items() if key[0]==plant],"full_ise") for plant in case_params]
    ax.scatter(x+offsets[method],values,color=c,marker=m,s=26,label=names[method],zorder=5)
ax.set_xticks(x,labels)
ax.set_xlabel("Thermal factor / delay (s)")
ax.set_ylabel("ISE (°C²·s)")
ax.grid(axis="y",color="#dedede",linewidth=.65)
ax.legend(loc="upper center",bbox_to_anchor=(.5,1.23),ncols=3,frameon=False,fontsize=8)
save(fig,2)

fig,axs=plt.subplots(2,1,figsize=(6.5,4.35),sharex=True,layout="constrained")
for method in ["multimodel","multimodel-rl"]:
    a=read_csv(phys_paths[method])
    t,y,q,r=(np.asarray([float(w[k]) for w in a]) for k in ("time_s","temperature_c","q_pct","reference_c"))
    color,linestyle,_=styles[method]
    if method=="multimodel":
        axs[0].step(t,r,where="post",color="#686868",linestyle=":",linewidth=1.5,label="Setpoint")
    axs[0].plot(t,y,color=color,linestyle=linestyle,linewidth=1.15,label=names[method])
    axs[1].step(t,q,where="post",color=color,linestyle=linestyle,linewidth=1.05)
for i,ax in enumerate(axs):
    ax.grid(axis="y",color="#dedede",linewidth=.65)
    ax.text(.94,.88,f"({chr(97+i)})",transform=ax.transAxes,fontweight="bold")
axs[0].legend(loc="upper center",bbox_to_anchor=(.5,1.23),ncols=3,frameon=False,fontsize=8)
axs[0].set_ylabel("T1 (°C)")
axs[1].set_ylabel("Q1 (%)")
axs[1].set_xlabel("Time (s)")
axs[1].set_xticks([0,500,800,1100,1400,1700])
axs[1].set_xlim(0,1700)
save(fig,4)
print("Verified 35 matched simulation runs, residual result against 3 banks, and all 8 T04 trace hashes and integrals.")


from statistics import stdev
import copy

def complete_cases(folder, family):
    rows=read_csv(folder/"individual_metrics.csv")
    groups={version:{} for version in ("baseline","robust")}
    for r in rows:
        if r["family"]==family:
            groups[r["variant"]][(r["board_id"],r["repeat"])]=r
    return groups

def contrasts(folder,family):
    g=complete_cases(folder,family)
    b,a=g["baseline"],g["robust"]
    pairs=set(a)&set(b)
    by_board=sorted({k[0] for k in pairs})
    def mean_matched(rows,col):
        return mean(mean(float(rows[k][col]) for k in pairs if k[0]==board) for board in by_board)
    orig=[mean_matched(b,c) for c in ("ISE_C2_s","overshoot_C","control_TV_pct")]
    cand=[mean_matched(a,c) for c in ("ISE_C2_s","overshoot_C","control_TV_pct")]
    changes=[100*(cand[0]/orig[0]-1),cand[1]-orig[1],100*(cand[2]/orig[2]-1)]
    plant_changes={}
    for board in by_board:
        vals= [k for k in pairs if k[0]==board]
        plant_changes[board]=100*(mean(float(a[k]["ISE_C2_s"]) for k in vals)/mean(float(b[k]["ISE_C2_s"]) for k in vals)-1)
    return len(pairs),changes,25-len(b),25-len(a),plant_changes,orig,cand

virtual=data_root/"runs/pilot"
initial=virtual/"70a661f5bc16/simulation/study"
nmpc_dev=virtual/"2bc939f11f86/simulation/delay-aware-500s-r5"
sac_dev=virtual/"0ebcff2cbb92/simulation/heldout-500s-r5"
common=virtual/"e815b87eef6d/simulation/study"
development=[
    ("Initial PI, conservative", initial, "pi"),
    ("Initial NMPC, three models", initial, "nmpc"),
    ("Initial SAC, filtered", initial, "sac"),
    ("Initial NMPC–SAC, attenuated", initial, "hybrid"),
    ("Revised NMPC, delay-aware", nmpc_dev, "nmpc"),
    ("Fine-tuned SAC, reserved", sac_dev, "sac"),
]
dev_rows=[]
for title,folder,family in development:
    count,changes,nb,na,_,_,_=contrasts(folder,family)
    dev_rows.append([title,count,f"{changes[0]:+.2f}",f"{changes[1]:+.3f}",f"{changes[2]:+.2f}",f"{nb} / {na}"])
for row,target in zip(dev_rows,[" +16.43"," -1.15"," +4.80"," +15.52"," -21.81"," -11.61"]):
    assert row[2]==target.strip(),(row,target)
make_table("main_dev","Table 1. Complete-pair comparisons in the 500 s constant-setpoint evaluations.",
           ["Candidate","Pairs","ΔISE\n(%)","Δ overshoot\n(°C)","ΔTV\n(%)","Interruptions\n(orig. / cand.)"],
           [2.05,.52,.77,1.10,.79,1.27],dev_rows,"Each change refers to the original controller of the same family. Means were computed within each virtual plant, with equal weighting across plants contributing complete pairs. Twenty-five runs were attempted per condition. The initial and reserved assessments used different sets of virtual plants.")
joint_fields=["ISE_C2_s","IAE_C_s","overshoot_C","control_TV_pct"]
joint_rows=read_csv(common/"individual_metrics.csv")
conditions=defaultdict(dict)
for row in joint_rows:
    conditions[row["family"]+"-"+row["variant"]][(row["board_id"],row["repeat"])]=row
cohort=set.intersection(*(set(coll) for coll in conditions.values()))
assert len(cohort)==20
table_notes=tables["tabs6"]["note"]
tables["tabs6"]["rows"]=[
    [names[c],*[f"{av([conditions[c][key] for key in cohort],v):.{d}f}" for v,d in zip(joint_fields,(1,1,2,1))],str(len(conditions[c]))]
    for c in ["pi-baseline","pi-robust","nmpc-baseline","nmpc-robust","sac-baseline","sac-robust","hybrid-baseline","hybrid-robust"]
]
tables["main_bench"]=copy.deepcopy(tables["tabs2"])
tables["main_bench"]["label"]="Table 2. Tracking error and actuator activity in the 1700 s simulations across seven thermal scenarios."
tables["main_bench"]["note"]="Means of 35 runs per controller (five matched noise realizations on each of seven thermal scenarios). The fixed interval is 0–800 s and the stepped interval is 800–1700 s. Q1 is cumulative heater command. The simulator retained runs after a thermal threshold crossing."
tables["tabs2"]["label"]="Table S2. Scenario-level integral of squared error for five representative controllers."
tables["tabs2"]["columns"]=["Thermal factor\n/ delay (s)","Multimodel\n+ residual","Multimodel\nzero residual","PI\noriginal","PI\nconservative","NMPC\nthree scenarios"]
tables["tabs2"]["widths"]=[1.32,1.07,1.08,.9,1.02,1.11]
tables["tabs2"]["rows"]=[
    [f"{g:.2f} / {delay}",*[f"{av([row for key,row in sim[ctrl].items() if key[0]==plant],'full_ise'):.1f}" for ctrl in plot_order]]
    for plant,(g,delay) in case_params.items()]
tables["tabs2"]["note"]="Each cell is mean ISE (°C²·s) over five matching noise realizations for a given virtual scenario."

paired_rows=[]
for lab,c,b in [("PI, conservative", "pi-robust","pi-baseline"),
                ("NMPC, three scenarios","nmpc-robust","nmpc-baseline"),
                ("SAC, fine-tuned","sac-robust","sac-baseline")]:
    vals=[]
    for board in ("T01","T02","T04"):
        d=physical_table[board]
        vals.append("—" if c not in d or b not in d else " / ".join(f"{100*(a/z-1):+.2f}" for a,z in zip(d[c],d[b])))
    paired_rows.append([lab,*vals])
make_table("main_pair","Table 3. Changes from the corresponding original controller in the complete hardware pairs.",
           ["Candidate","T01","T02","T04"],[2.45,1.35,1.35,1.35],paired_rows,
           "Cells give percentage change in ISE followed by percentage change in command TV. A dash indicates no complete matched pair for that controller and unit.")

def physical_window(raw,start,stop):
    a=np.array([[float(r[k]) for k in ("time_s","reference_c","temperature_c","q_pct")] for r in raw])
    tt=np.r_[start,a[(a[:,0]>start)&(a[:,0]<stop),0],stop]
    rr=a[np.searchsorted(a[:,0],tt[:-1],side="right")-1,1]
    yy=np.interp(tt,a[:,0],a[:,2])
    uu=a[np.searchsorted(a[:,0],tt[:-1],side="right")-1,3]
    h=np.diff(tt)
    return np.sum(h*((rr-yy[:-1])**2+(rr-yy[1:])**2)/2),np.sum(h*uu)

main4=[]
for m in method_order:
    r=phys[m]
    a=read_csv(phys_paths[m])
    x,y=(physical_window(a,lo,hi)[0] for lo,hi in [(0,500),(500,1700)])
    stats=r["metrics"]["full"]
    assert math.isclose(x+y,stats["ISE_C2_s"],rel_tol=1e-4), (m,x,y,stats["ISE_C2_s"])
    main4.append([names[m],f'{r["initial_c"]:.2f}',f'{stats["ISE_C2_s"]:.2f}',f'{x:.2f}',f'{y:.2f}',
                  f'{stats["overshoot_C"]:.2f}',f'{stats["control_TV_pct"]:.0f}',f'{stats["control_integral_pct_s"]:.2f}'])
make_table("main_t04","Table 4. Measured tracking and command use in the complete T04 pilot runs.",
           ["Controller","Initial T1\n(°C)","Full ISE","P1 ISE","P2 ISE","OS\n(°C)","TV\n(p.p.)","Q1\n(%·s)"],
           [1.67,.65,.79,.67,.67,.51,.54,1.0],main4,
           "ISE in °C²·s. Initial T1 is the reading recorded in the run metadata at the start of control. P1: 0–500 s. P2: 500–1700 s, including 300 s before the first change in setpoint. OS: directional overshoot. One complete run per controller. The incomplete TD3-on-PI run is excluded from full-profile metrics.")

id_models=id_result["metrics"]
selected_models=method_order[:5]
model_rows=[]
for model in id_result["models"]:
    b=model["board"]; row=id_models[b]
    model_rows.append([b,f'{model["heldout_rmse_c"]:.2f}',*[f'{row[m]["ise_c2_s"]:.0f}' for m in selected_models]])
make_table("main_models","Table 5. Input replay error and simulated tracking on the four identified plant models.",
           ["Unit","Replay\nRMSE (°C)","Multimodel\n+ residual","Multimodel\nzero residual","PI\noriginal","PI\nconservative","NMPC\nthree scenarios"],
           [.52,.92,1.08,1.07,.87,1.00,1.04],model_rows,
           "The replay RMSE compares a model prediction with a separate hardware trajectory given the recorded command. Remaining columns are simulated ISE (°C²·s) at common initial and equilibrium temperatures of 32 °C.")

baseline600=read_csv(repo/"baseline_600s/baseline_600s_replicates.csv")
def baseline600_values(source,family,key):
    group=[float(r[key]) for r in baseline600 if r["source"]==source and r["family"]==family]
    assert len(group)==4
    return f"{mean(group):.1f} ± {stdev(group):.1f}"
make_table("tabs8","Table S8. Tracking and actuator activity in the 600 s baseline development campaign.",
           ["Controller","Simulation ISE","Reported hardware ISE","Simulation TV","Reported hardware TV"],
           [1.37,1.26,1.45,1.17,1.25],
           [[lab,*[baseline600_values(source,m,metric) for metric in ("ISE","TV") for source in ("simulation","reported_hardware")]]
            for m,lab in [("pi","PI"),("nmpc","NMPC"),("sac","SAC"),("hybrid","NMPC–SAC")]],
           "Mean ± sample standard deviation of four replicates for each condition and source. ISE is in °C²·s and TV in percentage points. Hardware designation follows the campaign record, which does not identify the physical unit of each trial.")
# Thermal-condition indicators for the T04 pilot (Table A9).
# The command needed to hold a temperature and the passive cooling rate depend on the plant
# and its surroundings, not on the controller, so they indicate run-to-run thermal differences.
def trace_array(path):
    rows=read_csv(path)
    return np.array([[float(r[k]) for k in ("time_s","temperature_c","q_pct","temperature2_c")] for r in rows])

def window_mean(a,lo,hi,col):
    m=(a[:,0]>=lo)&(a[:,0]<hi)
    return a[m,col].mean()

hold=(650,800)
diag_rows=[]
hold_q={}
for m in method_order:
    a=trace_array(phys_paths[m])
    hold_q[m]=window_mean(a,*hold,2)
    diag_rows.append([names[m],f"{a[0,1]:.2f}",f"{window_mean(a,*hold,1):.2f}",f"{hold_q[m]:.2f}",f"{window_mean(a,*hold,3):.2f}"])
others=[hold_q[m] for m in method_order if not m.startswith("multimodel")]
hold_t=[float(r[2]) for r,m in zip(diag_rows,method_order) if not m.startswith("multimodel")]
hold_change=100*(hold_q["multimodel-rl"]/hold_q["multimodel"]-1)
assert round(hold_change,2)==-26.34 and round(min(others),2)==13.59 and round(max(others),2)==14.83
assert (min(hold_t),max(hold_t))==(39.89,41.20)
assert [r[2:4] for r in diag_rows[:2]]==[["40.78","11.33"],["40.69","15.38"]]
# Initial-error check for the warm-up block and location of the extra step-interval error.
on_raw,off_raw=read_csv(phys_paths["multimodel-rl"]),read_csv(phys_paths["multimodel"])
init_ratio=((40.8-phys["multimodel-rl"]["initial_c"])/(40.8-phys["multimodel"]["initial_c"]))**2
warm_ratio=physical_window(on_raw,0,500)[0]/physical_window(off_raw,0,500)[0]
assert round(init_ratio,2)==1.16 and round(warm_ratio,2)==1.17
down=physical_window(on_raw,1100,1400)[0]-physical_window(off_raw,1100,1400)[0]
step=physical_window(on_raw,800,1700)[0]-physical_window(off_raw,800,1700)[0]
assert down>0.5*step>0
print(f"Initial-error ratio {init_ratio:.3f}, warm-up ISE ratio {warm_ratio:.3f}; extra ISE 1100-1400 s {down:.1f} of {step:.1f} over 800-1700 s")
cooling={}
for m in ["multimodel","multimodel-rl"]:
    a=trace_array(phys_paths[m])
    assert np.all(a[(a[:,0]>=1100)&(a[:,0]<1210),2]==0)
    cooling[m]=window_mean(a,1100,1110,1)-window_mean(a,1200,1210,1)
assert round(cooling["multimodel"],2)==4.77 and round(cooling["multimodel-rl"],2)==3.84
same_policy={}
for v in ("baseline","robust"):
    raw=read_csv(trial_t02/f"T02-R01-sac-{v}.csv")
    full=physical_window(raw,0,1700); late=physical_window(raw,500,1700)
    a=trace_array(trial_t02/f"T02-R01-sac-{v}.csv")
    same_policy[v]=(full[0],late[0],full[1],window_mean(a,*hold,2),window_mean(a,*hold,1))
assert read_json(trial_t02/"T02-R01-sac-robust.json")["correction_active"] is False
sp=[100*(same_policy["robust"][i]/same_policy["baseline"][i]-1) for i in range(4)]
assert [round(x,2) for x in sp[:3]]==[-9.61,-27.70,-9.85]
make_table("tabs9","Table S9. Thermal-condition indicators in the complete T04 runs.",
           ["Controller","Initial T1\n(°C)","Hold T1\n(°C)","Hold Q1\n(%)","Hold T2\n(°C)"],[2.3,1.05,1.05,1.05,1.05],diag_rows,
           "Hold values are means over 650–800 s, the last 150 s at the 40.8 °C setpoint before the first step. The command needed to hold a given temperature depends on heat loss to the surroundings. Initial T1 is the first logged sample. Q2 was off and T2 was not controlled.")
print(f"Hold Q1 change with residual {hold_change:.2f}%; other runs {min(others):.2f}-{max(others):.2f}%")
print(f"Passive cooling 1105-1205 s at Q1=0: zero residual {cooling['multimodel']:.2f} C, residual {cooling['multimodel-rl']:.2f} C")
print("T02 identical-policy pair (ISE full, ISE 500-1700, command, hold Q1):",[f"{x:+.2f}%" for x in sp], "hold T1", [f"{same_policy[v][4]:.2f}" for v in ("baseline","robust")])
# Paired uncertainty of the simulated comparisons (Table A10).
# Matched benchmark: 7 scenarios x 5 noise realizations; the bootstrap resamples realizations within each
# scenario and keeps equal scenario weights. Reserved banks: 20 independent cases, resampled as pairs.
rng=np.random.default_rng(20261201)
B=10000
plants=list(case_params)
def sign_test(wins,n):
    k=min(wins,n-wins)
    return min(1.0,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
def matched_arrays(a,b):
    return [(np.array([float(sim[a][key]["full_ise"]) for key in sorted(sim[a]) if key[0]==pl]),
             np.array([float(sim[b][key]["full_ise"]) for key in sorted(sim[b]) if key[0]==pl])) for pl in plants]
def stratified(a,b):
    pairs=matched_arrays(a,b)
    est=100*(np.mean([x.mean() for x,_ in pairs])/np.mean([y.mean() for _,y in pairs])-1)
    boot=np.empty(B)
    for i in range(B):
        xs=[];ys=[]
        for x,y in pairs:
            idx=rng.integers(0,len(x),len(x)); xs.append(x[idx].mean()); ys.append(y[idx].mean())
        boot[i]=100*(np.mean(xs)/np.mean(ys)-1)
    rel=np.concatenate([100*(x/y-1) for x,y in pairs])
    wins=int(np.sum(rel<0))
    return est,np.percentile(boot,[2.5,97.5]),np.median(rel),rel.min(),rel.max(),wins,len(rel)
def unstratified(on,off):
    est=100*(on.mean()/off.mean()-1)
    idx=rng.integers(0,len(on),(B,len(on)))
    boot=100*(on[idx].mean(1)/off[idx].mean(1)-1)
    rel=100*(on/off-1); wins=int(np.sum(rel<0))
    return est,np.percentile(boot,[2.5,97.5]),np.median(rel),rel.min(),rel.max(),wins,len(rel)
paired_stats=[]
for label,a,b in [("Hybrid vs PI, original","multimodel-rl","pi-baseline"),("Hybrid vs PI, conservative","multimodel-rl","pi-robust"),
                  ("Hybrid vs NMPC, three scenarios","multimodel-rl","nmpc-robust"),("Residual on vs off, matched benchmark","multimodel-rl","multimodel")]:
    paired_stats.append((label,stratified(a,b)))
for key,label in [("energy_balance_reserve","Residual on vs off, energy-balance reserve"),("first_order_reserve","Residual on vs off, first-order reserve")]:
    z={r["seed"]:float(r["full_ise"]) for r in banks[key]["multimodel"]}
    a={r["seed"]:float(r["full_ise"]) for r in banks[key]["multimodel_residual"]}
    seeds=sorted(a)
    paired_stats.append((label,unstratified(np.array([a[k] for k in seeds]),np.array([z[k] for k in seeds]))))
s10=[]
for label,(est,ci,med,lo,hi,wins,n) in paired_stats:
    s10.append([label,f"{est:+.2f}",f"{ci[0]:+.2f} to {ci[1]:+.2f}",f"{med:+.2f}",f"{lo:+.2f} to {hi:+.2f}",f"{wins}/{n}",f"{sign_test(wins,n):.1g}"])
    print("PAIRED",label,f"{est:+.2f} CI {ci[0]:+.2f} {ci[1]:+.2f} median {med:+.2f} range {lo:+.2f} {hi:+.2f} wins {wins}/{n} p {sign_test(wins,n):.2g}")
assert round(paired_stats[0][1][0],2)==-7.02 and round(paired_stats[1][1][0],2)==-18.46 and round(paired_stats[2][1][0],2)==-18.90
assert round(paired_stats[3][1][0],2)==-0.56 and round(paired_stats[4][1][0],2)==-0.33 and round(paired_stats[5][1][0],2)==-0.37
make_table("tabs10","Table S10. Paired comparisons of ISE in the simulated banks.",
           ["Comparison","Mean change\n(%)","95% bootstrap\ninterval (%)","Median paired\nchange (%)","Range of paired\nchanges (%)","Lower\nISE","Sign test\np"],
           [2.2,.75,1.05,.85,1.05,.6,.6],s10,
           "Changes are relative to the second controller. The mean change uses the ratio of mean ISE (equal scenario weights in the matched benchmark). The matched-benchmark interval resamples the five noise realizations within each of the seven fixed scenarios (so it reflects measurement-noise variation only), and the reserve intervals resample the 20 cases (10,000 bootstrap replicates). Two-sided exact sign test on the number of pairs with lower ISE.")

# Trial flow of the T04 campaign (Table A11), from the metadata of every acquisition attempt.
flow_dirs=[data_root/"runs/pilot/ba11f73b209d/hardware/boards",data_root/"runs/pilot/725d3a466931/hardware",
           data_root/"runs/pilot/f59197deb4a8/hardware/multimodel-residual-rl-pilot",data_root/"runs/pilot/20f15801f7e1/hardware/td3-pi-r2-pilot"]
flow=defaultdict(list)
for folder in flow_dirs:
    for f in sorted(folder.rglob("T04-R01-*.json")):
        d=read_json(f)
        if isinstance(d,dict) and d.get("status"):
            flow[d["family"]+"-"+d["variant"]].append(d)
flow_names=dict(names, **{"multimodel-baseline":"Multimodel, zero residual","td3pi-residual":"TD3 residual on PI"})
flow_order=["multimodel-rl","multimodel-baseline","pi-baseline","pi-robust","nmpc-robust","nmpc-baseline","sac-baseline","sac-robust","td3pi-residual"]
s11=[]
for k in flow_order:
    v=flow[k]; done=[d for d in v if d["status"]=="complete"]
    s11.append([flow_names[k],str(len(v)),str(sum(d["status"]=="rejected_precheck" for d in v)),
                str(sum(d["status"] in ("interrupted","started") for d in v)),str(len(done)),
                done[0]["started_utc"][:16].replace("T"," ") if done else "—"])
assert all(r[4]=="1" for r in s11[:-1]) and s11[-1][4]=="0"
on_start=[d for d in flow["multimodel-rl"] if d["status"]=="complete"][0]["started_utc"]
off_start=[d for d in flow["multimodel-baseline"] if d["status"]=="complete"][0]["started_utc"]
from datetime import datetime
gap_h=(datetime.fromisoformat(off_start)-datetime.fromisoformat(on_start)).total_seconds()/3600
between=sum(1 for k in flow_order for d in flow[k] if d["status"]=="complete" and on_start<d["started_utc"]<off_start)
assert round(gap_h,2)==3.22 and between==4
print(f"T04 residual run {on_start[:16]}, zero-residual run {off_start[:16]}, {gap_h:.3f} h apart, {between} complete runs between")
for r in s11: print("FLOW",r)
make_table("tabs11","Table S11. Acquisition attempts in the T04 campaign.",
           ["Controller","Attempts","Precheck\nrejections","Interrupted\nor aborted","Complete","Start of complete\nrun (UTC)"],
           [2.1,.75,.9,.95,.75,1.45],s11,
           "Precheck rejections occurred before heating, when the temperatures were not stable or the two sensors were not in equilibrium. No complete 1700 s run was discarded. The TD3-on-PI trial stopped when T2 reached 51.85 °C.")

# Computation time on T04 (Table A12).
s12=[]
for m in method_order:
    f=phys[m]["metrics"]["full"]
    s12.append([names[m],f'{1e3*f["compute_s_mean"]:.2f}',f'{1e3*f["compute_s_p95"]:.2f}',f'{1e3*f["compute_s_max"]:.2f}',
                f'{f["loop_s_mean"]:.3f}',f'{f["sample_gap_s_max"]:.3f}',str(f["optimizer_fallbacks"])])
assert max(float(r[5]) for r in s12)<=1.021 and all(r[6]=="0" for r in s12)
make_table("tabs12","Table S12. Computation and sampling times in the complete T04 runs.",
           ["Controller","Compute\nmean (ms)","Compute\np95 (ms)","Compute\nmax (ms)","Loop\nmean (s)","Max sample\ngap (s)","Optimizer\nfallbacks"],
           [2.05,.8,.8,.8,.75,.85,.8],s12,
           "Compute is the time to calculate the command at each sample. Loop includes the serial reading and writing of the TCLab. The nominal sampling interval was 1 s.")
tables["tabs5b"]["label"]=tables["tabs5b"]["label"].replace("S5a.","S6.")
tables["tabs6"]["label"]=tables["tabs6"]["label"].replace("S6.","S7.")
paper_tables={k:v for k,v in tables.items() if k.startswith("main_") or k.startswith("tabs")}
for key,t in paper_tables.items():
    if key.startswith("tabs"):
        t["label"]=t["label"].replace("Table S","Table A",1)   # additional tables of extended_methods.md
(output/"tables.json").write_text(json.dumps(paper_tables,ensure_ascii=False,indent=2),encoding="utf8")
table_dir=output/"tables"
table_dir.mkdir(exist_ok=True)
for t in paper_tables.values():
    name=t["label"].split(".")[0].replace(" ","_")
    with (table_dir/f"{name}.csv").open("w",newline="",encoding="utf-8") as stream:
        w=csv.writer(stream)
        w.writerow([c.replace("\n"," ") for c in t["columns"]])
        w.writerows(t["rows"])

fig,axs=plt.subplots(1,2,figsize=(6.5,2.9),sharey=True,layout="constrained")
for ax,(folder,ctrl,title) in zip(axs,[(nmpc_dev,"nmpc","(a) Three-scenario NMPC"),(sac_dev,"sac","(b) Fine-tuned SAC")]):
    _,_,_,_,pm,_,_=contrasts(folder,ctrl)
    xpos=np.arange(5)
    vals=list(pm.values())
    ax.axhline(0,color="#444444",linewidth=.65)
    ax.bar(xpos[:len(vals)],vals,color="#1A5C9A" if ctrl=="nmpc" else "#006B5B",width=.58)
    if len(vals)==4:
        ax.text(4,-4,"No pair",ha="center",va="top",fontsize=8)
    for xi,v in zip(xpos,vals):
        if abs(v)<2:
            ax.text(xi,v+1.2,f"{v:+.2f}%",ha="center",va="bottom",fontsize=7.5)
    ax.set_xticks(xpos,[f"V{i:02d}" for i in range(1,6)])
    ax.set_xlim(-0.5,4.5)
    ax.set_title(title,loc="left",fontsize=9.5)
    ax.set_xlabel("Virtual scenario")
    ax.set_ylim(-49,27)
    ax.grid(axis="y",color="#e3e3e3",linewidth=.6)
axs[0].set_ylabel("Change in mean ISE (%)")
save(fig,1)

fig,axs=plt.subplots(3,1,figsize=(6.5,5.6),sharex=True,sharey=True,layout="constrained")
fds={"T01":core/"boards","T02":trial_t02,"T04":core/"boards"}
for ax,(board,folder) in zip(axs,fds.items()):
    for j,(kind,tag,color,ls) in enumerate([("baseline","Original NMPC","#1A5C9A","--"),("robust","Three-scenario NMPC","#006B5B","-")]):
        path=phys_paths["nmpc-"+kind] if board=="T04" else next(folder.glob(f"{board}-R01-nmpc-{kind}.csv"))
        rr=read_csv(path)
        dt=physical_window(rr,0,1700)[0]
        assert math.isclose(dt,physical_table[board]["nmpc-"+kind][0],rel_tol=1e-9)
        t,y,r=(np.asarray([float(x[field]) for x in rr]) for field in ("time_s","temperature_c","reference_c"))
        if j==0: ax.step(t,r,where="post",linestyle=":",color="#505050",label="Setpoint",linewidth=1.1)
        ax.plot(t,y,linestyle=ls,color=color,label=tag,linewidth=1.0)
    ax.text(.95,.85,board,transform=ax.transAxes,ha="right",fontweight="bold")
    ax.grid(axis="y",color="#e1e1e1",linewidth=.6)
axs[0].legend(loc="upper center",bbox_to_anchor=(.5,1.26),ncols=3,frameon=False,fontsize=8)
axs[1].set_ylabel("Measured temperature (°C)")
axs[-1].set_xlabel("Time (s)")
axs[-1].set_xlim(0,1700)
axs[-1].set_xticks([0,500,800,1100,1400,1700])
save(fig,3)
print("Development, 600 s baseline, matched physical and 500 s common-cohort tables were recomputed.")
for title,folder,family in development[-2:]:
    print(title,contrasts(folder,family))
base_r=read_csv(phys_paths["multimodel"]); on_r=read_csv(phys_paths["multimodel-rl"])
for a,b in [(0,500),(500,1700),(800,1700)]:
    off,on=physical_window(base_r,a,b),physical_window(on_r,a,b)
    print(a,b,off,on,[(r/z-1)*100 for r,z in zip(on,off)])
print("T04 time diagnostics")
for m in ["multimodel","multimodel-rl","nmpc-baseline","nmpc-robust"]:
    d=phys[m]["metrics"]["full"]
    print(m,[(k,d.get(k)) for k in ("compute_s_p95","loop_s_p95","sample_gap_s_max","optimizer_fallbacks")])
