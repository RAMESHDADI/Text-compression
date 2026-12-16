"""Section 5.7 of the manuscript: where the differences between SCBTC and T5-small arise.

Reads only the files in ../results and writes Table 9 (Gigaword by source length), the data of Fig. 3
(CNN/DailyMail by article length and use of the lead) and Fig. 3 itself.

    python further_analysis.py          # from this folder; needs numpy, pandas, matplotlib, rouge-score
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rouge_score import rouge_scorer

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)


def ci(x, B=10000):
    x = np.asarray(x, float); m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def seedavg(ds, v, seeds):
    return sum(pd.read_parquet(f"{R}/metrics_{ds}_{v}_s{s}.parquet").select_dtypes("number") for s in seeds) / len(seeds)


# ---- Gigaword -------------------------------------------------------------------------------------------------
T = seedavg("gigaword", "t5", [42, 43, 44]); C = seedavg("gigaword", "scbtc", [42, 43, 44])
d = (C.rL - T.rL) * 100; dn = C.nli - T.nli; dl = C.out_words - T.out_words
print("Gigaword per-document ROUGE-L: better %.3f tie %.3f worse %.3f" % ((d > .5).mean(), (d.abs() <= .5).mean(), (d < -.5).mean()))
q = pd.qcut(T.src_words, 4, labels=["Q1", "Q2", "Q3", "Q4"]); rows = []
for lab in ["Q1", "Q2", "Q3", "Q4"]:
    m = (q == lab).values; a, b = ci(d[m]); c1, c2 = ci(dn[m])
    rows.append(dict(quartile=lab, n=int(m.sum()), src_min=int(T.src_words[m].min()), src_max=int(T.src_words[m].max()),
                     src_mean=T.src_words[m].mean(), d_rL=d[m].mean(), d_rL_lo=a, d_rL_hi=b,
                     d_nli=dn[m].mean(), d_nli_lo=c1, d_nli_hi=c2, d_len=dl[m].mean()))
pd.DataFrame(rows).to_csv(f"{OUT}/table9_gigaword_by_length.csv", index=False)
same = (C.out_words.round() == T.out_words.round()).values
print("equal-length outputs: n=%d  dROUGE-L %.2f %s  dNLI %.4f %s" % (same.sum(), d[same].mean(), ci(d[same]).round(2), dn[same].mean(), ci(dn[same]).round(4)))

# ---- CNN/DailyMail --------------------------------------------------------------------------------------------
TC = seedavg("cnn_dailymail", "t5", [42, 43]); CC = seedavg("cnn_dailymail", "scbtc", [42, 43])
dc = (CC.rLsum - TC.rLsum) * 100
print("CNN/DM per-document ROUGE-Lsum: better %.3f tie %.3f worse %.3f" % ((dc > .5).mean(), (dc.abs() <= .5).mean(), (dc < -.5).mean()))
rs = rouge_scorer.RougeScorer(["rouge2"], use_stemmer=True)
lead = json.load(open(f"{R}/outputs_cnn_dailymail/lead.json"))["preds"]
def lead_bigram_precision(sysname):
    preds = json.load(open(f"{R}/outputs_cnn_dailymail/{sysname}.json"))["preds"]
    return np.array([rs.score(l, o)["rouge2"].precision for o, l in zip(preds, lead)])
t5p = (lead_bigram_precision("t5_s42") + lead_bigram_precision("t5_s43")) / 2
scp = (lead_bigram_precision("scbtc_s42") + lead_bigram_precision("scbtc_s43")) / 2
print("Lead-3 bigram precision: T5 %.3f SCBTC %.3f  -Pos %.3f" % (t5p.mean(), scp.mean(), lead_bigram_precision("scbtc_noPos_s42").mean()))
print("Lead-3 bigram precision difference: %.4f %s" % ((scp - t5p).mean(), ci(scp - t5p).round(4)))
long_ = (TC.src_words > 300).values
print("articles > 300 words: n=%d  dROUGE-Lsum %.2f %s" % (long_.sum(), dc.values[long_].mean(), ci(dc.values[long_]).round(2)))
labs = ["≤300", "301–400", "401–600", "601–900", ">900"]
bins = pd.cut(TC.src_words, [0, 300, 400, 600, 900, 5000], labels=labs); rows = []
for lab in labs:
    m = (bins == lab).values; x = dc.values[m]; y = (scp - t5p)[m]
    rows.append((lab, int(m.sum()), x.mean(), *ci(x), y.mean(), *ci(y)))
F = pd.DataFrame(rows, columns=["bin", "n", "d", "lo", "hi", "dl", "dllo", "dlhi"])
F.to_csv(f"{OUT}/fig3_data_cnn_by_length.csv", index=False); print(F.round(3))

# ---- Fig. 3 ---------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8)); xs = np.arange(len(labs))
for a, (col, lo, hi, ylab, title, letter) in zip(ax, [
        ("d", "lo", "hi", "ROUGE-Lsum difference\n(SCBTC − T5-small)", "Summary quality", "a"),
        ("dl", "dllo", "dlhi", "Lead-3 bigram precision\ndifference (SCBTC − T5-small)", "Use of the article's first three sentences", "b")]):
    a.axhline(0, color="#999999", lw=0.8)
    a.errorbar(xs, F[col], yerr=[F[col] - F[lo], F[hi] - F[col]], fmt="o", color="#1f77b4", capsize=3, ms=4)
    a.set_xticks(xs); a.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(F.bin, F.n)], fontsize=7)
    a.set_xlabel("Article length (words)"); a.set_ylabel(ylab); a.set_title(title, loc="left", fontsize=9)
    a.axvspan(-0.5, 0.5, color="#eeeeee", zorder=0); a.margins(x=0.08)
    a.text(-0.2, 1.02, letter, transform=a.transAxes, fontweight="bold")
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_cnn_by_length.png", dpi=300)
print("written: table9_gigaword_by_length.csv, fig3_data_cnn_by_length.csv, fig3_cnn_by_length.png")
