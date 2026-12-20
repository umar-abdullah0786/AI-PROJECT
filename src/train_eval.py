"""Train + evaluate the four permitted ML models, then fit & save the final one.

Protocols (see report section 09):
  A  leaky benchmark   : published train/test files (test rows already seen in train)
  B  honest CV         : 5-fold stratified CV on de-duplicated rows, inner 3-fold grid search
  C  robustness        : test rows with only a fraction of symptoms reported / extra spurious ones
Augmentation and tuning only ever see the training part of each fold (no leakage).
Run:  python -m src.train_eval
"""
import json, time, collections, warnings
import numpy as np, joblib
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score

from .data import ROOT, load_dedup, load_raw, tier_of
from .augment import augment, drop_symptoms

warnings.filterwarnings("ignore")
SEED = 42
KEEPS = [1.0, 0.75, 0.5, 0.3]
DRAWS = 5  # random dropout draws per test row for keep < 1

MODELS = {
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
        {"criterion": ["gini", "entropy"], "max_depth": [None, 12], "min_samples_leaf": [1, 2]}),
    "KNN": (KNeighborsClassifier(algorithm="brute", weights="distance"),
        {"n_neighbors": [1, 3, 5], "metric": ["hamming", "cosine"]}),
    "Logistic Regression": (LogisticRegression(max_iter=3000),
        {"C": [0.1, 1, 10]}),
    "ANN (MLP)": (MLPClassifier(max_iter=600, random_state=SEED),
        {"hidden_layer_sizes": [(64,), (128, 64)], "alpha": [1e-3, 1e-2]}),
}


def topk_acc(P, y_idx, k=3):
    top = np.argsort(-P, axis=1)[:, :k]
    return float(np.mean([y in t for y, t in zip(y_idx, top)]))


def make_inputs(Xte, keep, rng, extra=0):
    """Return (inputs, source_row_index) for one robustness scenario."""
    if keep == 1.0 and extra == 0:
        return Xte, np.arange(len(Xte))
    reps = DRAWS
    rows, src = [], []
    for _ in range(reps):
        for i, x in enumerate(Xte):
            z = drop_symptoms(x, keep, rng) if keep < 1 else x.copy()
            if extra:
                off = np.flatnonzero(z == 0)
                z[rng.choice(off, extra, replace=False)] = 1
            rows.append(z); src.append(i)
    return np.array(rows), np.array(src)


def main():
    t0 = time.time()
    X, y, symptoms = load_dedup()
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    res = {"n_unique_rows": int(len(X)), "n_symptoms": len(symptoms), "n_diseases": len(classes)}

    # ---------- Protocol A: leaky benchmark on the published files ----------
    tr, te = load_raw()
    Xtr_raw, ytr_raw = tr.drop(columns="prognosis").to_numpy(np.uint8), tr["prognosis"].to_numpy()
    Xte_raw, yte_raw = te.drop(columns="prognosis").to_numpy(np.uint8), te["prognosis"].to_numpy()
    seen = {tuple(r) for r in Xtr_raw}
    res["raw_train_rows"], res["raw_test_rows"] = int(len(Xtr_raw)), int(len(Xte_raw))
    res["test_rows_seen_in_train"] = int(sum(tuple(r) in seen for r in Xte_raw))
    res["leaky"] = {}
    for name, (est, _) in MODELS.items():
        m = clone(est).fit(Xtr_raw, ytr_raw)
        res["leaky"][name] = float(accuracy_score(yte_raw, m.predict(Xte_raw)))

    # ---------- Protocols B + C: nested CV ----------
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    SC = [("keep", k) for k in KEEPS] + [("noise", 2)]
    acc = {m: {v: {s: [] for s in SC} for v in ("plain", "aug")} for m in MODELS}   # per-fold acc
    top3 = {m: {v: {s: [] for s in SC} for v in ("plain", "aug")} for m in MODELS}
    f1 = {m: {v: [] for v in ("plain", "aug")} for m in MODELS}
    oof = {}  # (model,variant,scenario) -> (P, y_idx) concatenated over folds
    best_params = {m: [] for m in MODELS}
    fit_time = {m: [] for m in MODELS}

    for f, (a, b) in enumerate(outer.split(X, yi)):
        Xa, ya = X[a], yi[a]; Xb, yb = X[b], yi[b]
        Xaug, yaug = augment(Xa, ya, copies=5, seed=SEED + f)   # train fold only
        for name, (est, grid) in MODELS.items():
            gs = GridSearchCV(est, grid, cv=inner, scoring="accuracy", n_jobs=-1).fit(Xa, ya)
            bp = gs.best_params_; best_params[name].append(json.dumps(bp, sort_keys=True))
            for variant, (Xf, yf) in {"plain": (Xa, ya), "aug": (Xaug, yaug)}.items():
                t = time.time(); m = clone(est).set_params(**bp).fit(Xf, yf)
                if variant == "aug": fit_time[name].append(time.time() - t)
                assert list(m.classes_) == list(range(len(classes)))
                rng = np.random.default_rng(1000 + f)
                for sc in SC:
                    Z, src = make_inputs(Xb, sc[1], rng) if sc[0] == "keep" else make_inputs(Xb, 1.0, rng, extra=sc[1])
                    P = m.predict_proba(Z); yt = yb[src]
                    acc[name][variant][sc].append(float(np.mean(P.argmax(1) == yt)))
                    top3[name][variant][sc].append(topk_acc(P, yt))
                    if sc in (("keep", 1.0), ("keep", 0.5)):
                        k = (name, variant, sc[1])
                        old = oof.get(k)
                        oof[k] = (P, yt) if old is None else (np.vstack([old[0], P]), np.concatenate([old[1], yt]))
                    if sc == ("keep", 1.0):
                        f1[name][variant].append(float(f1_score(yt, P.argmax(1), average="macro")))
        print(f"fold {f+1}/5 done  ({time.time()-t0:.0f}s)", flush=True)

    def ms(v): return [float(np.mean(v)), float(np.std(v))]
    res["cv"] = {m: {v: {"macro_f1": ms(f1[m][v]),
                         "acc": {f"{s[0]}{s[1]}": ms(acc[m][v][s]) for s in SC},
                         "top3": {f"{s[0]}{s[1]}": ms(top3[m][v][s]) for s in SC}}
                     for v in ("plain", "aug")} for m in MODELS}
    mode_params = {m: json.loads(collections.Counter(best_params[m]).most_common(1)[0][0]) for m in MODELS}
    res["best_params"] = mode_params
    res["best_params_per_fold"] = {m: best_params[m] for m in MODELS}

    # choose final model: highest mean top-1 accuracy of the augmented variant over the 4 keep levels
    score = {m: float(np.mean([np.mean(acc[m]["aug"][("keep", k)]) for k in KEEPS])) for m in MODELS}
    final_name = max(score, key=score.get)
    res["robust_score_aug"] = score; res["final_model"] = final_name

    # ---------- Protocol D: asymmetric-error (triage) + abstention on OOF predictions ----------
    tiers = np.array([tier_of(c) for c in classes])
    def triage(P, yt, tau=None):
        true_t = tiers[yt]
        top = tiers[P.argmax(1)]
        if tau is None: pred_t = top
        else: pred_t = np.maximum(top, np.array([tiers[p >= tau].max() if (p >= tau).any() else 0 for p in P]))
        ser = true_t >= 1
        return {"under": float(np.mean(pred_t < true_t)), "over": float(np.mean(pred_t > true_t)),
                "serious_missed_as_routine": float(np.mean(pred_t[ser] == 0)),
                "emergency_recall": float(np.mean(pred_t[true_t == 2] == 2))}
    res["triage"] = {}
    for sc_name, k in (("clean", 1.0), ("half", 0.5)):
        P, yt = oof[(final_name, "aug", k)]
        res["triage"][sc_name] = {"top1": triage(P, yt), "rule_tau0.10": triage(P, yt, 0.10),
                                  "rule_tau0.05": triage(P, yt, 0.05)}
    res["abstain"] = {}
    for sc_name, k in (("clean", 1.0), ("half", 0.5)):
        P, yt = oof[(final_name, "aug", k)]
        conf = P.max(1); rows = []
        for th in np.arange(0, 0.95, 0.05):
            keep = conf >= th
            rows.append({"threshold": round(float(th), 2), "coverage": float(keep.mean()),
                         "selective_acc": float(np.mean(P.argmax(1)[keep] == yt[keep])) if keep.any() else None})
        res["abstain"][sc_name] = rows
    # per-class recall (clean)
    P, yt = oof[(final_name, "aug", 1.0)]
    res["per_class_recall_clean"] = {c: float(np.mean(P.argmax(1)[yt == i] == i)) for i, c in enumerate(classes)}

    np.savez_compressed(ROOT / "reports" / "oof.npz", classes=classes,
        **{f"{m}|{v}|{k}|P": oof[(m, v, k)][0] for (m, v, k) in oof},
        **{f"{m}|{v}|{k}|y": oof[(m, v, k)][1] for (m, v, k) in oof})

    # ---------- Final model on ALL unique rows ----------
    Xall, yall = augment(X, yi, copies=5, seed=SEED)
    est = MODELS[final_name][0]
    t = time.time(); final = clone(est).set_params(**mode_params[final_name]).fit(Xall, yall)
    res["final_fit_seconds"] = time.time() - t
    prof = np.array([X[yi == i].mean(0) for i in range(len(classes))])  # disease x symptom frequency
    bundle = {"model": final, "classes": list(classes), "symptoms": symptoms, "profile": prof,
              "tiers": tiers.tolist(), "name": final_name, "params": mode_params[final_name]}
    joblib.dump(bundle, ROOT / "models" / "final_model.joblib", compress=3)
    res["model_file_kb"] = (ROOT / "models" / "final_model.joblib").stat().st_size / 1024
    z = X[:1]; t = time.time()
    for _ in range(200): final.predict_proba(z)
    res["inference_ms"] = (time.time() - t) / 200 * 1000
    res["mean_cv_fit_seconds_aug"] = {m: float(np.mean(v)) for m, v in fit_time.items()}
    res["total_runtime_s"] = time.time() - t0
    (ROOT / "reports" / "results.json").write_text(json.dumps(res, indent=2))
    print("FINAL MODEL:", final_name, score)


if __name__ == "__main__":
    main()
