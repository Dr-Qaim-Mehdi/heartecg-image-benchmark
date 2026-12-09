# NEW EXPERIMENTS. Paste ALL of this into ONE empty cell in a NEW Google Colab notebook with a GPU, then run it.
# If Colab disconnects, run the same cell again. Finished runs are kept in MyDrive/HeartECG_v2.
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'timm==1.0.31'], check=True)
from google.colab import drive, files
drive.mount('/content/drive')

# New experiments for the revised paper, following EXPERIMENT_PLAN.md (written before any of these results were seen).
# It READS from MyDrive/HeartECG and WRITES only to MyDrive/HeartECG_v2. Finished runs are kept, so it is safe to run again.
import hashlib, importlib.util, inspect, io, json, math, os, platform, subprocess, sys, time, urllib.request, zipfile
from importlib import metadata
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import butter, filtfilt, resample_poly
from scipy.stats import rankdata

OLD = Path("/content/drive/MyDrive/HeartECG")       # read only
NEW = Path("/content/drive/MyDrive/HeartECG_v2")    # all new results go here
LOCAL = Path("/content/v2_local")                   # temporary files
PLAN_SHA = "c44f8fc4f5b43c76"
SOURCE_SHA = "f500700aa265bc786ef6b3274b583fccb8db1972453c01b7bed9fd052f710ce3"
SOURCE_URL = "https://raw.githubusercontent.com/Dr-Qaim-Mehdi/heartecg-image-benchmark/v1.0.1/code/heartecg.py"
ACS_FILES = {"CSV.zip": ("https://ndownloader.figshare.com/files/62951134", "1cb46279c0e68e6512bd39214fc56528"),
             "ECG_row_data.zip": ("https://ndownloader.figshare.com/files/62951395", "acea6ca86a2d0b937ecfe7d1df6d30a2")}
EXPECT = dict(ptb_records=21388, ptb_patients=18617, test_records=2158, test_patients=1877, ext=[284, 239, 233, 172],
              acs_ecgs=17960, acs_patients=17018, acs_ami=2679, acs_omi=1151, acs_stemi=1442, acs_nstemi=1235, acs_ua=6213, hash_pairs=1061, hash_groups=491)
SEEDS = [10, 11, 12, 13, 14]
IMAGE_ARMS = ["convnext_t", "vit_s", "tristream", "convnext_t_clean", "vit_s_clean", "tristream_cleanaug", "tristream_nohc", "tristream_noxattn"]
ARMS = IMAGE_ARMS + ["sig1d"]
ARTS = ["crease", "shadow", "perspective", "handwriting", "stain", "photo"]
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]; MI = 1
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
N_BOOT = 1000
T0 = time.time()
say = lambda *a: print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def stop(msg):
    raise RuntimeError("STOPPED: " + msg + "\nPlease send this message to Claude. Finished runs are safe.")


# ============================================================ unfamiliar image problems (settings fixed in advance)
def artefact(img, kind, index):
    """Apply one simulated image problem that was not used in training. The result depends only on the image, the problem, and the record."""
    r = np.random.default_rng([2026, ARTS.index(kind), int(index)]); H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def crease(a):
        for vertical in (True, False):
            size, along, across = (W, yy, xx) if vertical else (H, xx, yy)
            pos = r.uniform(0.25, 0.75) * size + (along - along.mean()) * math.tan(math.radians(r.uniform(-3, 3)))
            d = across - pos
            moved = np.roll(a, int(r.integers(1, 3)) * int(r.choice([-1, 1])), axis=0 if vertical else 1)
            a = np.where((d > 0)[..., None], moved, a)
            a = a * (1 - 0.40 * np.exp(-(d / 1.6) ** 2) + 0.12 * np.exp(-((d - 4) / 2.0) ** 2))[..., None]
        return a

    def shadow(a):
        t = r.uniform(0, 2 * math.pi); d = (xx / W - r.uniform(0.35, 0.65)) * math.cos(t) + (yy / H - r.uniform(0.35, 0.65)) * math.sin(t)
        return a * (1 - 0.55 / (1 + np.exp(-d / 0.06)))[..., None]

    def perspective(a):
        s = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
        q = s + r.uniform(0.01, 0.06, (4, 2)) * [W, H] * [[1, 1], [-1, 1], [-1, -1], [1, -1]]
        A, b = [], []
        for (x, y), (u, v) in zip(q, s):                                  # output point -> input point
            A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]; b += [u, v]
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        return np.asarray(im.transform((W, H), Image.PERSPECTIVE, np.linalg.solve(np.array(A), np.array(b)).tolist(), Image.BILINEAR, fillcolor=(122, 108, 96)), np.float32)

    def handwriting(a):
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
        for _ in range(3):
            n = 60; x = r.uniform(0.05, 0.70) * W + np.linspace(0, 0.22 * W, n); k = r.uniform(5, 9)
            y = r.uniform(0.12, 0.88) * H + 8 * np.sin(np.linspace(0, 2 * math.pi * k, n) + r.uniform(0, 6)) * r.uniform(0.5, 1.0, n)
            dr.line([(float(p), float(q)) for p, q in zip(x + 4 * np.cos(np.linspace(0, 2 * math.pi * k, n)), y)], fill=(28, 44, 140), width=2)
        return np.asarray(im, np.float32)

    def stain(a):
        for _ in range(2):
            cx, cy, rx, ry = r.uniform(0.1, 0.9) * W, r.uniform(0.1, 0.9) * H, r.uniform(28, 60), r.uniform(25, 50)
            m = 0.45 / (1 + np.exp((np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) - 1) / 0.08))
            a = a * (1 - m[..., None]) + np.array([150, 110, 62], np.float32) * m[..., None]
        return a

    a = img.astype(np.float32)
    if kind != "photo":
        return np.clip(dict(crease=crease, shadow=shadow, perspective=perspective, handwriting=handwriting, stain=stain)[kind](a), 0, 255).astype(np.uint8)
    a = perspective(shadow(crease(a)))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)); buf = io.BytesIO(); im.save(buf, "JPEG", quality=40)
    return np.asarray(Image.open(buf).convert("RGB")).copy()


# ============================================================ angiography cohort
def read_record(hea_text, dat_bytes):
    """Read one WFDB format-16 record. Returns (signal in mV at 100 Hz after the PTB-XL filter, None) or (None, reason)."""
    L = [x.split() for x in hea_text.strip().splitlines() if x.strip() and not x.startswith("#")]
    nsig, fs, n = int(L[0][1]), float(L[0][2]), int(L[0][3]); S = L[1:1 + nsig]
    if nsig != 12 or fs != 500: return None, "not 12 leads at 500 Hz"
    names = [x[-1] for x in S]
    if sorted(names) != sorted(LEADS): return None, "unexpected lead names"
    if n < 5000: return None, "shorter than 10 seconds"
    raw = np.frombuffer(dat_bytes, "<i2")
    if any(x[1] != "16" for x in S) or raw.size < n * 12: return None, "unexpected signal format"
    gain, base = [], []
    for x in S:
        g, _, unit = x[2].partition("/")
        if unit.lower() != "mv": return None, "unit is not mV"
        g0, _, b0 = g.partition("("); gain.append(float(g0)); base.append(float(b0.rstrip(")")) if b0 else float(x[4]))
    sig = raw[:n * 12].reshape(n, 12).astype(np.float64); sig[sig == -32768] = np.nan     # -32768 marks a missing sample
    sig = (sig - np.array(base)) / np.array(gain)
    sig = np.nan_to_num(sig[:5000, [names.index(l) for l in LEADS]])
    sig = resample_poly(sig, 1, 5, axis=0).astype(np.float32)
    b, a = butter(2, 0.5 / 50.0, "high")                                   # the same filter as for PTB-XL
    return filtfilt(b, a, sig, axis=0).astype(np.float16), None


def build_acs(table, read):
    """table: the labelled CSV. read(stem) -> (header text, data bytes). Returns signals, the matching rows, and exclusions."""
    X, rows, out = [], [], {}
    for i, rec in enumerate(table.ecg_row_record.astype(str)):
        s, why = read_record(*read(Path(rec).stem))
        if s is None: out[why] = out.get(why, 0) + 1
        else: X.append(s); rows.append(i)
    return np.stack(X), table.iloc[rows].reset_index(drop=True), out


def check_acs_table(t):
    got = dict(acs_ecgs=len(t), acs_patients=t.Patient_id.nunique(), acs_ami=int(t.AMI.sum()), acs_omi=int(t.OMI.sum()),
               acs_stemi=int(t.STEMI.sum()), acs_nstemi=int(t.NSTEMI.sum()), acs_ua=int(t.UA.sum()))
    bad = {k: (v, EXPECT[k]) for k, v in got.items() if v != EXPECT[k]}
    if bad: stop(f"the angiography labels do not match the expected counts (found, expected): {bad}")


# ============================================================ statistics
sig_ = lambda z: 1 / (1 + np.exp(-np.clip(np.asarray(z, np.float64), -40, 40)))
logit_ = lambda p: np.log(p / (1 - p + 1e-9) + 1e-9)


def auc(y, s):
    r = rankdata(s); p = np.asarray(y) > 0.5; n1 = int(p.sum()); n0 = len(p) - n1
    return float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def macro(y, s):
    v = [auc(y[:, k], s[:, k]) for k in range(y.shape[1])]
    return float(np.mean([x for x in v if x == x]))


def auprc(y, s):
    o = np.argsort(-s, kind="stable"); yy = np.asarray(y)[o]; ss = np.asarray(s)[o]
    end = np.r_[np.where(np.diff(ss))[0], len(ss) - 1]; tp = np.cumsum(yy)[end]
    return float(np.sum(np.diff(np.r_[0, tp / tp[-1]]) * tp / (end + 1)))


def youden(y, s):
    """The threshold that maximises sensitivity + specificity - 1 (the same rule as in the paper)."""
    t = np.unique(s)[::-1]; pos, neg = np.sort(s[y > 0.5]), np.sort(s[y <= 0.5])
    tpr = 1 - np.searchsorted(pos, t, "left") / len(pos); fpr = 1 - np.searchsorted(neg, t, "left") / len(neg)
    return float(t[np.argmax(tpr - fpr)])


def fit_T(z, y):
    f = lambda t: -np.mean(y * np.log(sig_(z / t) + 1e-9) + (1 - y) * np.log(1 - sig_(z / t) + 1e-9))
    return float(minimize_scalar(f, bounds=(0.05, 20), method="bounded").x)


def ece(p, y, bins=15):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum((b == k).mean() * abs(p[b == k].mean() - y[b == k].mean()) for k in range(bins) if (b == k).any()))


def logistic(X, y, offset=0.0):
    f = lambda w: float(np.mean(np.logaddexp(0, X @ w + offset) - y * (X @ w + offset)))
    g = lambda w: X.T @ (sig_(X @ w + offset) - y) / len(y)
    return minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS", options=dict(gtol=1e-8)).x


def boot(groups, n, seed):
    """Yield bootstrap samples that keep all records from the same patient (or image group) together."""
    r = np.random.default_rng(seed); _, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv, kind="stable"); cnt = np.bincount(inv); start = np.r_[0, np.cumsum(cnt)[:-1]]; m = len(cnt)
    for _ in range(n):
        g = r.integers(0, m, m); c = cnt[g]
        yield order[np.repeat(start[g], c) + np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)]


def interval(v):
    v = np.asarray(v, float); ok = v[np.isfinite(v)]
    return dict(ci=[float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))] if len(ok) else None, skipped=int(len(v) - len(ok)))


def p_boot(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float(min(1.0, 2 * min(np.mean(v <= 0), np.mean(v >= 0)) + 1 / len(v)))


def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); last = 0.0
    for rank, i in enumerate(o):
        last = max(last, min(1.0, (len(p) - rank) * p[i])); out[i] = last
    return out.tolist()


# ============================================================ analysis (runs only when all the training runs are complete)
PAIRS = [("tristream", "convnext_t"), ("tristream", "avg"), ("tristream", "tristream_nohc"), ("tristream", "tristream_noxattn"),
         ("convnext_t", "convnext_t_clean"), ("vit_s", "vit_s_clean"), ("tristream", "tristream_cleanaug"), ("avg", "convnext_t"), ("convnext_t", "sig1d")]
PRIMARY = [("tristream", "convnext_t", "ptb_macro"), ("tristream", "avg", "ptb_macro"), ("convnext_t", "convnext_t_clean", "art_mean"),
           ("vit_s", "vit_s_clean", "art_mean"), ("tristream", "tristream_cleanaug", "art_mean")]


def analyse(pred_dir, yv, yt, pid_t, my, ext_groups, acs, nb=N_BOOT, seeds=SEEDS):
    P = {}                                                                # P[model][part] = one probability array per seed
    for a in ARMS:
        runs = [np.load(Path(pred_dir) / f"{a}_s{s}.npz") for s in seeds]
        P[a] = {k: [sig_(r[k]) for r in runs] for k in runs[0].files if k in ("val", "test", "ext", "acs") or k.startswith("art_")}
    P["avg"] = {k: [(x + y) / 2 for x, y in zip(P["convnext_t"][k], P["vit_s"][k])] for k in P["convnext_t"]}
    names = ARMS + ["avg"]; E = {a: {k: np.mean(v, 0) for k, v in P[a].items()} for a in names}
    inf = ((my == 1) | (my == 3)).astype(int)
    ext_sets = dict(ext_normal=np.where((inf == 1) | (my == 0))[0], ext_heartbeat=np.where((inf == 1) | (my == 2))[0], ext_both=np.arange(len(my)))
    ami, st, nst, ua, omi = (acs[c].values.astype(int) for c in ("AMI", "STEMI", "NSTEMI", "UA", "OMI")); non = ami == 0
    acs_sets = dict(acs_ami=(np.arange(len(ami)), ami), acs_stemi=(np.where((st == 1) | non)[0], st), acs_nstemi=(np.where((nst == 1) | non)[0], nst),
                    acs_ami_vs_ua=(np.where((ami == 1) | (ua == 1))[0], ami), acs_omi=(np.arange(len(omi)), omi))
    R = dict(plan_sha=PLAN_SHA, source_sha=SOURCE_SHA, seeds=list(seeds), n_boot=nb, single={}, ensemble={}, pairs={}, primary=[], acs={})

    metrics = {"ptb_macro": ("test", pid_t, 1, np.arange(len(yt)), lambda b, s: macro(yt[b], s[b])),
               "ptb_mi": ("test", pid_t, 1, np.arange(len(yt)), lambda b, s: auc(yt[b, MI], s[b, MI]))}
    for k in ARTS:
        metrics["art_" + k] = ("art_" + k, pid_t, 1, np.arange(len(yt)), lambda b, s: macro(yt[b], s[b]))
    for k, ix in ext_sets.items():
        metrics[k] = ("ext", ext_groups, 2, ix, lambda b, s: auc(inf[b], s[b, MI]))
    for k, (ix, lab) in acs_sets.items():
        metrics[k] = ("acs", acs.Patient_id.values, 3, ix, lambda b, s, lab=lab: auc(lab[b], s[b, MI]))

    r = np.random.default_rng(77); pick = r.integers(0, len(seeds), (nb, len(seeds)))     # the same seed resamples are used everywhere
    SB, SP, EB, EP = {}, {}, {}, {}
    for m, (part, groups, bs, ix, fn) in metrics.items():
        use = [a for a in names if part in P[a]]
        SP[m] = {a: np.array([fn(ix, s) for s in P[a][part]]) for a in use}; EP[m] = {a: fn(ix, E[a][part]) for a in use}
        sb = {a: np.empty((nb, len(seeds))) for a in use}; eb = {a: np.empty(nb) for a in use}
        for j, loc in enumerate(boot(np.asarray(groups)[ix], nb, bs)):
            b = ix[loc]
            for a in use:
                sb[a][j] = [fn(b, s) for s in P[a][part]]; eb[a][j] = fn(b, E[a][part])
        SB[m], EB[m] = sb, eb; say("bootstrap done:", m)
    im = [a for a in names if a != "sig1d"]                               # mean of the six unfamiliar image problems
    mean6 = lambda D: {a: np.mean([D["art_" + k][a] for k in ARTS], 0) for a in im}
    SB["art_mean"], SP["art_mean"], EB["art_mean"], EP["art_mean"] = mean6(SB), mean6(SP), mean6(EB), mean6(EP)

    for m in SP:
        for a in SP[m]:
            v = SP[m][a]; bm = np.take_along_axis(SB[m][a], pick, 1).mean(1)
            R["single"].setdefault(a, {})[m] = dict(values=v.tolist(), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None, **interval(bm))
            R["ensemble"].setdefault(a, {})[m] = dict(value=float(EP[m][a]), **interval(EB[m][a]))

    def paired(a, b, m):
        d = SP[m][a] - SP[m][b]; bd = np.take_along_axis(SB[m][a] - SB[m][b], pick, 1).mean(1); ed = EB[m][a] - EB[m][b]
        return dict(per_seed=d.tolist(), mean=float(d.mean()), **interval(bd), p=p_boot(bd),
                    ensemble_diff=float(EP[m][a] - EP[m][b]), ensemble_interval=interval(ed))
    for a, b in PAIRS:
        R["pairs"][f"{a} minus {b}"] = {m: paired(a, b, m) for m in SP if a in SP[m] and b in SP[m]}
    prim = [dict(first=a, second=b, metric=m, **paired(a, b, m)) for a, b, m in PRIMARY]
    for q, h in zip(prim, holm([q["p"] for q in prim])):
        q["p_holm"] = h
    R["primary"] = prim
    say("paired comparisons done")

    # angiography cohort: operating points, calibration, net benefit, subgroups, and sensitivity analyses
    y = ami; pats = acs.Patient_id.values; B = list(boot(pats, nb, 4)); rate = lambda x: float(np.mean(x)) if len(x) else float("nan")
    sex, age = acs.gender.values, acs.age.values
    groups = {"men": sex == 1, "women": sex == 0, "age<50": age < 50, "age50-69": (age >= 50) & (age < 70), "age>=70": age >= 70}
    closest = np.zeros(len(acs), bool); closest[acs.assign(_i=np.arange(len(acs))).sort_values(["Time_Interval", "_i"]).drop_duplicates("Patient_id")._i.values] = True
    sens = {"excluding VF/VT or paced": (acs.VF_VT.values == 0) & (acs.Paced.values == 0), "excluding previous PCI": acs.Prior_PCI.values == 0,
            "within 24 hours": acs.Time_Interval.values <= 1440, "one ECG per patient": closest}
    ths = [round(0.05 * k, 2) for k in range(1, 9)]
    for a in ("convnext_t", "vit_s", "tristream", "avg", "sig1d"):
        s, v = E[a]["acs"][:, MI], E[a]["val"][:, MI]; thr = youden(yv[:, MI], v); T = fit_T(logit_(v), yv[:, MI]); z = logit_(s) / T; pc = sig_(z); h = s >= thr

        def op(b):
            yy, hh = y[b], h[b]
            return [rate(hh[yy == 1]), rate(~hh[yy == 0]), rate(yy[hh]), rate(1 - yy[~hh])]
        pt = op(np.arange(len(y))); bo = np.array([op(b) for b in B]); one = np.ones((len(y), 1)); prev = y.mean()
        D = dict(n=len(y), n_ami=int(y.sum()), threshold=thr, temperature=T, auprc=dict(value=auprc(y, s), **interval([auprc(y[b], s[b]) for b in B])),
                 **{k: dict(value=pt[j], **interval(bo[:, j])) for j, k in enumerate(("sensitivity", "specificity", "ppv", "npv"))})
        D["calibration"] = dict(brier=float(np.mean((pc - y) ** 2)), ece=ece(pc, y), mean_predicted=float(pc.mean()), observed=float(prev),
                                in_the_large=float(logistic(one, y, z)[0]), slope=float(logistic(np.hstack([one, z[:, None]]), y)[1]))
        D["net_benefit"] = dict(thresholds=ths, flag_all=[float(prev - (1 - prev) * t / (1 - t)) for t in ths],
                                model=[float(((pc >= t) & (y == 1)).mean() - ((pc >= t) & (y == 0)).mean() * t / (1 - t)) for t in ths])
        D["subgroups"], D["sensitivity_analyses"] = {}, {}
        for g, m in groups.items():
            ix = np.where(m)[0]; yy, ss, hh = y[ix], s[ix], h[ix]; res = []
            for l in boot(pats[ix], nb, 5):
                q = yy[l]; res.append([auc(q, ss[l]), rate(hh[l][q == 1]), rate(~hh[l][q == 0])])
            res = np.array(res); point = [auc(yy, ss), rate(hh[yy == 1]), rate(~hh[yy == 0])]
            D["subgroups"][g] = dict(n=len(ix), n_ami=int(yy.sum()), **{k: dict(value=point[j], **interval(res[:, j])) for j, k in enumerate(("auc", "sensitivity", "specificity"))})
        for g, m in sens.items():
            ix = np.where(m)[0]
            D["sensitivity_analyses"][g] = dict(n=len(ix), n_ami=int(y[ix].sum()), auc=auc(y[ix], s[ix]), **interval([auc(y[ix][l], s[ix][l]) for l in boot(pats[ix], nb, 6)]))
        R["acs"][a] = D; say("angiography analyses done:", a)
    return R


def clean_json(o):
    if isinstance(o, dict): return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean_json(v) for v in o]
    if isinstance(o, np.generic): o = o.item()
    return None if isinstance(o, float) and not np.isfinite(o) else o


# ============================================================ data, training, and main program (Colab)
def download(url, path, md5):
    def digest():
        m = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""): m.update(chunk)
        return m.hexdigest()
    if not (path.exists() and digest() == md5):
        say("downloading", path.name); subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", "-o", str(path), url], check=True)
        if digest() != md5: stop(f"{path.name} does not match its published MD5 fingerprint")


def load_source():
    path = LOCAL / "heartecg.py"
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(SOURCE_URL, timeout=60).read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA: stop("heartecg.py does not match the v1.0.1 release")
    spec = importlib.util.spec_from_file_location("heartecg", path); h = importlib.util.module_from_spec(spec); sys.modules["heartecg"] = h; spec.loader.exec_module(h)
    src = inspect.getsource(h.run_train)
    if src.count("    res = dict(hist=") != 1: stop("the original training function could not be reused")
    body = src.split("    res = dict(hist=")[0].replace("def run_train(key, seed):", "def train_only(key, seed):")
    exec(compile(body + "    return model, np.array(hist), (time.time() - t0) / 60\n", "train_only", "exec"), h.__dict__)   # the original loop, unchanged
    h.RUNS["convnext_t_clean"] = (lambda: h.Single("convnext_t"), "clean"); h.RUNS["vit_s_clean"] = (lambda: h.Single("vit_s"), "clean")
    return h


def environment(h):
    v = {p: metadata.version(p) for p in ("torch", "timm", "numpy", "pandas", "scipy", "scikit-learn", "opencv-python", "pillow") if _has(p)}
    import cv2
    v.update(python=platform.python_version(), cv2=cv2.__version__, cuda=str(h.torch.version.cuda), gpu=h.torch.cuda.get_device_name(0))
    return v


def _has(p):
    try: metadata.version(p); return True
    except metadata.PackageNotFoundError: return False


def evaluate(h, model, key, data, idx, limit=None):
    """Return the outputs (logits) for every test set needed for one model."""
    X, Y, Xa, MX = data["X"], data["Y"], data["Xa"], data["MX"]; cut = lambda a: a if limit is None else a[:limit]; res = {}
    Ya = np.zeros((len(Xa), 5), np.float32); ia = cut(np.arange(len(Xa)))
    mk = (lambda A, B, i: h.Sig(A, B, i)) if key == "sig1d" else (lambda A, B, i: h.ECGImages(A, B, i))
    res["val"] = h.predict(model, h.loader(mk(X, Y, cut(idx["val"]))))[0]
    res["test"] = h.predict(model, h.loader(mk(X, Y, cut(idx["test"]))))[0]
    res["acs"] = h.predict(model, h.loader(mk(Xa, Ya, ia)))[0]
    if key != "sig1d":
        class Art(h.torch.utils.data.Dataset):
            def __init__(s, kind): s.kind, s.ix = kind, cut(idx["test"])
            def __len__(s): return len(s.ix)
            def __getitem__(s, i):
                j = int(s.ix[i]); return h.to_tensor(artefact(h.render(X[j]), s.kind, j)), h.torch.zeros(5)
        for k in ARTS:
            res["art_" + k] = h.predict(model, h.loader(Art(k)))[0]
        res["ext"] = h.predict(model, h.loader(h.Arr(MX if limit is None else MX[:limit])))[0]
    bad = [k for k, v in res.items() if not np.isfinite(v).all()]
    if bad: stop(f"{key} produced invalid outputs for {bad}")
    return res


def hash_groups(h, MX):
    """The same image-similarity groups as in the paper."""
    import cv2
    g = np.stack([cv2.resize(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY), (17, 16), interpolation=cv2.INTER_AREA) for im in MX])
    q = (g[:, :, 1:] > g[:, :, :-1]).reshape(len(g), -1); D = (q[:, None] != q[None]).sum(2); par = np.arange(len(g))

    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i, j in zip(*np.where(np.triu(D <= 6, 1))): par[find(i)] = find(j)
    grp = np.array([find(i) for i in range(len(g))]); pairs = int(np.triu(D <= 6, 1).sum()); ok = pairs == EXPECT["hash_pairs"] and len(set(grp.tolist())) == EXPECT["hash_groups"]
    return (grp if ok else np.arange(len(g))), dict(match=ok, pairs=pairs, groups=len(set(grp.tolist())))


def main():
    if sys.platform.startswith("linux"):                                # data-loading workers need this in newer Python versions
        import multiprocessing; multiprocessing.set_start_method("fork", force=True)
    for d in (LOCAL, NEW / "preds", NEW / "weights"): d.mkdir(parents=True, exist_ok=True)
    final = LOCAL / "HEART_NEW_EXPERIMENTS.zip"; final.unlink(missing_ok=True)
    need = [OLD / f for f in ("ptbxl_X.npy", "ptbxl_meta.csv", "mend_X.npy", "mend_y.npy")]
    if [p for p in need if not p.exists()]: stop("missing input files: " + ", ".join(str(p) for p in need if not p.exists()))
    h = load_source()
    if h.DEV != "cuda": stop("no GPU found. Choose Runtime > Change runtime type > GPU, then run this cell again")
    for p in need:                                                        # copy the inputs to fast local storage; the originals are not changed
        q = LOCAL / p.name
        if not q.exists() or q.stat().st_size != p.stat().st_size: subprocess.run(["cp", str(p), str(q)], check=True)
    h.CFG["work"] = str(LOCAL); env = environment(h); say("software:", env)
    X, Y, meta, idx = h.load_ptbxl(); MX, my = h.load_mend(); te = idx["test"]
    got = [len(meta), meta.patient_id.nunique(), len(te), meta.patient_id.iloc[te].nunique()]
    if got != [EXPECT[k] for k in ("ptb_records", "ptb_patients", "test_records", "test_patients")] or [int((my == i).sum()) for i in range(4)] != EXPECT["ext"]:
        stop(f"the PTB-XL or external image counts do not match the paper: {got}, {[int((my == i).sum()) for i in range(4)]}")
    split = [set(meta.patient_id.iloc[idx[k]]) for k in ("train", "val", "test")]
    if split[0] & split[1] or split[0] & split[2] or split[1] & split[2]: stop("a patient appears in more than one PTB-XL split")

    # angiography cohort
    for name, (url, md5) in ACS_FILES.items(): download(url, LOCAL / name, md5)
    with zipfile.ZipFile(LOCAL / "CSV.zip") as z: table = pd.read_csv(io.BytesIO(z.read("CSV/train.csv")), encoding="utf-8-sig", dtype={"Patient_id": str, "ecg_row_record": str})
    check_acs_table(table); cache = LOCAL / "acs_X.npy"
    if not (cache.exists() and (LOCAL / "acs_rows.csv").exists() and (LOCAL / "acs_excluded.json").exists()):
        say("preparing the angiography ECGs")
        with zipfile.ZipFile(LOCAL / "ECG_row_data.zip") as z:
            Xa, acs, excluded = build_acs(table, lambda s: (z.read(f"row_data/{s}.hea").decode(), z.read(f"row_data/{s}.dat")))
        np.save(cache, Xa); acs.to_csv(LOCAL / "acs_rows.csv", index=False); (LOCAL / "acs_excluded.json").write_text(json.dumps(excluded))
    Xa = np.load(cache, mmap_mode="r"); acs = pd.read_csv(LOCAL / "acs_rows.csv", dtype={"Patient_id": str, "ecg_row_record": str}); excluded = json.loads((LOCAL / "acs_excluded.json").read_text())
    say(f"angiography cohort: {len(acs)} ECGs, {acs.Patient_id.nunique()} patients, {int(acs.AMI.sum())} with AMI; excluded: {excluded or 'none'}")
    if len(Xa) != len(acs) or len(acs) < 0.99 * EXPECT["acs_ecgs"]: stop("too many angiography ECGs were excluded, or the files do not match")
    data = dict(X=X, Y=Y, Xa=Xa, MX=MX); finger = dict(acs=hashlib.sha256(acs.to_csv(index=False).encode()).hexdigest()[:16], n_acs=len(acs))
    grp, hinfo = hash_groups(h, MX); say("external image groups:", hinfo)
    Image.fromarray(np.vstack([np.hstack([artefact(h.render(X[te[0]]), k, te[0]) for k in ARTS[i:i + 3]]) for i in (0, 3)])).save(NEW / "example_image_problems.png")

    # short test of every model on a small subset before the long run (these results are discarded)
    todo = [(a, s) for s in SEEDS for a in ARMS if not (NEW / "preds" / f"{a}_s{s}.npz").exists()]
    if todo:
        say(f"{len(todo)} of {len(ARMS) * len(SEEDS)} training runs to do. First, a short test of every model...")
        real, ep = h.load_ptbxl, h.CFG["epochs"]; small = dict(train=idx["train"][:256], val=idx["val"][:128], test=te[:64])
        try:
            h.load_ptbxl = lambda: (X, Y, meta, small); h.CFG["epochs"] = 1
            for a in ARMS:
                model, _, _ = h.train_only(a, 999); evaluate(h, model, a, data, small, limit=16); del model; h.torch.cuda.empty_cache(); say("short test passed:", a)
        finally:
            h.load_ptbxl, h.CFG["epochs"] = real, ep
        if h.CFG["epochs"] != 12: stop("the number of training epochs is not 12")
    for n, (a, s) in enumerate(todo, 1):
        say(f"training run {n} of {len(todo)}: {a}, seed {s}")
        model, hist, minutes = h.train_only(a, s); res = evaluate(h, model, a, data, idx)
        if a == "convnext_t":                                             # keep the main model's weights, about 110 MB for each seed
            h.torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, NEW / "weights" / f"{a}_s{s}.pt")
        out = NEW / "preds" / f"{a}_s{s}.npz"; tmp = out.with_name("partial_" + out.name)
        np.savez_compressed(tmp, hist=hist, minutes=minutes, info=json.dumps(dict(env=env, data=finger, source=SOURCE_SHA, plan=PLAN_SHA, epochs=h.CFG["epochs"])), **res)
        os.replace(tmp, out); del model; h.torch.cuda.empty_cache(); say("saved:", out.name)

    # analysis
    files = [NEW / "preds" / f"{a}_s{s}.npz" for a in ARMS for s in SEEDS]
    if [f for f in files if not f.exists()]: stop("not all training runs are complete")
    info = [json.loads(str(np.load(f)["info"])) for f in files]
    if any(i["data"] != finger or i["source"] != SOURCE_SHA or i["plan"] != PLAN_SHA or i["epochs"] != 12 for i in info): stop("some saved runs used different data, code, settings, or a different plan")
    envs = [json.loads(x) for x in sorted({json.dumps(i["env"], sort_keys=True) for i in info})]
    say("all runs are complete. Starting the analysis (about 15-30 minutes)" + ("" if len(envs) == 1 else f"; NOTE: {len(envs)} software environments were used and will be reported"))
    R = analyse(NEW / "preds", Y[idx["val"]], Y[te], meta.patient_id.values[te], my, grp, acs)
    R.update(environments=envs, hash_groups=hinfo, acs_excluded=excluded, acs_counts=dict(ecgs=len(acs), patients=int(acs.Patient_id.nunique()), ami=int(acs.AMI.sum()), omi=int(acs.OMI.sum())),
             minutes={a: [float(np.load(NEW / "preds" / f"{a}_s{s}.npz")["minutes"]) for s in SEEDS] for a in ARMS})
    (NEW / "new_results.json").write_text(json.dumps(clean_json(R), indent=1, allow_nan=False), encoding="utf-8")
    with zipfile.ZipFile(final, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("new_results.json", "example_image_problems.png"): z.write(NEW / f, f)
    say("Finished:", final)
    return final

result = main()
print('If no download starts, open the folder icon on the left, go to content/v2_local,')
print('right-click HEART_NEW_EXPERIMENTS.zip and choose Download.')
files.download(str(result))
