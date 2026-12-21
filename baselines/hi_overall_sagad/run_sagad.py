#!/usr/bin/env python3
"""Official SAGAD model and losses on frozen HI-Small group 5-fold."""
import argparse, hashlib, json, os, random, resource, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

O = Path(__file__).resolve().parent
R = O.parents[1]
G = R / "outputs/amlworld_hi_overall_graphsage_v1"
S = R / "outputs/external_inputs/FROZEN_SPLITS.parquet"
sys.path.insert(0, str(R / "outputs/amlworld_hi_overall_sagad_v1/official_sagad"))
from model import SAGAD, NodeDimGatedFusion


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def save(n, obj):
    p = O / n
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    os.replace(t, p)


def inputs():
    c = json.loads((O / "CONTRACT.json").read_text())
    assert json.loads((O / "MRQ_FULL_VALIDATION.json").read_text())["status"] == "PASS"
    for p, h in c["source_sha256"].items():
        assert sha(R / p) == h, p
    assert (
        sha(O / "PRECOMPUTED.pt") == c["precomputed_sha256"]
        and sha(O / "MRQ_EDGES.npz") == c["mrq_edges_sha256"]
    )
    d = pd.read_parquet(S).sort_values("account_id").reset_index(drop=True)
    m = pd.read_parquet(G / "ACCOUNT_NODE_MAPPING.parquet")
    assert (
        len(d) == 396218
        and d.label.sum() == 5943
        and d.account_id.equals(m.account_id)
        and d.account_id.is_unique
    )
    z = torch.load(O / "PRECOMPUTED.pt", weights_only=False)
    assert len(z["Tx"]) == 6 and z["gate"].shape == (515088, 28)
    return c, d, m, z


def train(fold, sanity=False):
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.08, 0)
    torch.cuda.reset_peak_memory_stats()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    started = time.monotonic()
    c, d, m, z = inputs()
    ix = m.node_index.to_numpy()
    outer = d.fold.ne(fold).to_numpy()
    inner = pd.read_parquet(G / "INNER_SPLITS.parquet")
    inner = (
        inner[inner.outer_fold.eq(fold)].set_index("account_id").reindex(d.account_id)
    )
    fit = outer & inner.partition.eq("fit").to_numpy()
    val = outer & inner.partition.eq("validation").to_numpy()
    test = ~outer
    assert np.array_equal(fit | val, outer) and set(d.overall_group[fit]).isdisjoint(
        set(d.overall_group[val])
    )
    fi = ix[fit]
    vi = ix[val]
    ti = ix[test]
    yf = d.label.to_numpy()[fit]
    yv = d.label.to_numpy()[val]
    assert set(yf) == {0, 1} and set(yv) == {0, 1}
    if sanity:
        fi = np.r_[
            fi[np.flatnonzero(yf == 0)[:1024]], fi[np.flatnonzero(yf == 1)[:256]]
        ]
        yf = np.r_[np.zeros(1024, dtype=np.int64), np.ones(256, dtype=np.int64)]
        vi = vi[:1024]
        yv = yv[:1024]
    # Only training and validation labels are transferred; test labels are absent.
    device = torch.device("cuda:0")
    fitidx = torch.as_tensor(fi, device=device)
    validx = torch.as_tensor(vi, device=device)
    testidx = torch.as_tensor(ti, device=device)
    alltx = [x.to(device) for x in z["Tx"]]
    X = z["gate"].to(device)
    txtrain = [x[fitidx] for x in alltx]
    txval = [x[validx] for x in alltx]
    xtrain = X[fitidx]
    xval = X[validx]
    ytrain = torch.as_tensor(yf, dtype=torch.long, device=device)
    w = float((len(yf) - yf.sum()) / yf.sum())
    weights = torch.tensor([1.0, w], device=device)
    weights_re = torch.ones(len(yf), device=device)
    weights_re[ytrain == 1] = w
    targets = torch.ones(len(yf), device=device)
    targets[ytrain == 1] = 0.8
    model = SAGAD(
        28,
        14,
        hid_dims=[32, 2],
        K=5,
        dropout=0.0,
        activation="ReLU",
        mlp_norm="none",
        fusion=NodeDimGatedFusion(28, 14, 2),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.0001)
    best = -1.0
    bestep = 0
    hist = []
    ck = O / f"CHECKPOINT_FOLD{fold}.pt"
    start_epoch = 1
    contract_hash = sha(O / "CONTRACT.json")
    if not sanity and ck.exists():
        state = torch.load(ck, map_location="cpu", weights_only=False)
        assert state["contract_sha256"] == contract_hash
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        best = state["best"]
        bestep = state["bestep"]
        hist = state["history"]
        start_epoch = state["epoch"] + 1
        print("RESUME", fold, start_epoch, flush=True)
    for epoch in range(start_epoch, 501):
        t = time.monotonic()
        model.train()
        opt.zero_grad()
        logits, coefs = model(txtrain, xtrain, return_coefs=True)
        ce = F.cross_entropy(logits, ytrain, weight=weights)
        fg = F.binary_cross_entropy(coefs.mean(1), targets, weight=weights_re)
        loss = ce + fg
        assert torch.isfinite(loss)
        loss.backward()
        if sanity:
            assert all(
                torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.grad is not None
            )
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in model.fusion.parameters()
            )
            assert (
                model.chebnet.temp_low.grad is not None
                and model.chebnet.temp_high.grad is not None
            )
        opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(txval, xval).softmax(1)[:, 1].cpu().numpy()
        assert np.isfinite(vp).all()
        if sanity:
            save(
                "SANITY.json",
                {
                    "status": "PASS_NOT_EVALUATION",
                    "fold": fold,
                    "fit_n": len(fi),
                    "val_n": len(vi),
                    "weighted_CE": float(ce.detach()),
                    "frequency_guidance_loss": float(fg.detach()),
                    "gate_and_both_filter_gradients_finite": True,
                    "peak_gpu_mib": torch.cuda.max_memory_allocated() / 1024**2,
                },
            )
            print("SANITY_PASS", flush=True)
            return
        auc = float(roc_auc_score(yv, vp))
        ap = float(average_precision_score(yv, vp))
        if auc > best:
            best = auc
            bestep = epoch
            torch.save(model.state_dict(), O / f"BEST_FOLD{fold}.pt")
        hist.append(
            {
                "epoch": epoch,
                "train_CE": float(ce.detach()),
                "frequency_guidance_loss": float(fg.detach()),
                "validation_AUROC": auc,
                "validation_AP": ap,
                "best_validation_AUROC": best,
                "seconds": time.monotonic() - t,
            }
        )
        if epoch % 10 == 0 or epoch == 1:
            print("FOLD", fold, json.dumps(hist[-1]), flush=True)
        tmp = ck.with_suffix(".tmp")
        torch.save(
            {
                "contract_sha256": contract_hash,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "epoch": epoch,
                "best": best,
                "bestep": bestep,
                "history": hist,
            },
            tmp,
        )
        os.replace(tmp, ck)
        if epoch - bestep > 50:
            print("EARLY_STOP", fold, epoch, flush=True)
            break
    model.load_state_dict(
        torch.load(O / f"BEST_FOLD{fold}.pt", map_location=device, weights_only=True)
    )
    model.eval()
    with torch.no_grad():
        pred = (
            model([x[testidx] for x in alltx], X[testidx])
            .softmax(1)[:, 1]
            .cpu()
            .numpy()
        )
    assert len(pred) == len(ti) and np.isfinite(pred).all()
    np.save(O / f"PRED_FOLD{fold}.npy", pred)
    save(
        f"RUN_FOLD{fold}.json",
        {
            "fold": fold,
            "epochs_run": len(hist),
            "best_epoch": bestep,
            "best_validation_AUROC": best,
            "fit_and_inference_seconds": time.monotonic() - started,
            "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "peak_host_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "train_n": len(fi),
            "val_n": len(vi),
            "test_n": len(ti),
            "train_positives": int(yf.sum()),
            "class_weight_from_fit_only": w,
            "history": hist,
            "model_sha256": sha(O / f"BEST_FOLD{fold}.pt"),
            "pred_sha256": sha(O / f"PRED_FOLD{fold}.npy"),
        },
    )
    print("FOLD_COMPLETE", fold, flush=True)


def evaluate():
    d = pd.read_parquet(S).sort_values("account_id").reset_index(drop=True)
    old = d.copy()
    pred = np.full(len(d), np.nan)
    for f in range(1, 6):
        run = json.loads((O / f"RUN_FOLD{f}.json").read_text())
        p = O / f"PRED_FOLD{f}.npy"
        assert (
            sha(p) == run["pred_sha256"]
            and sha(O / f"BEST_FOLD{f}.pt") == run["model_sha256"]
        )
        pred[d.fold.eq(f).to_numpy()] = np.load(p)
    assert np.isfinite(pred).all()
    old["score_SAGAD"] = pred
    old.to_parquet(O / "OOF_SCORES.parquet", index=False)
    names = [("SAGAD", "score_SAGAD")]
    y = d.label.to_numpy()
    ids = d.account_id.to_numpy()
    rows = []
    folds = []
    for name, col in names:
        s = old[col].to_numpy()
        rank = np.lexsort((ids, -s))
        ap = average_precision_score(y, s)
        auc = roc_auc_score(y, s)
        for k in [1000, 3033, 19810]:
            hit = int(y[rank[:k]].sum())
            rows.append(
                {
                    "model": name,
                    "AP": ap,
                    "AUROC": auc,
                    "K": k,
                    "precision": hit / k,
                    "recall": hit / y.sum(),
                    "positives": hit,
                }
            )
        for f in range(1, 6):
            q = d.fold.eq(f).to_numpy()
            folds.append(
                {
                    "model": name,
                    "fold": f,
                    "n": int(q.sum()),
                    "positives": int(y[q].sum()),
                    "AP": average_precision_score(y[q], s[q]),
                    "AUROC": roc_auc_score(y[q], s[q]),
                }
            )
    pd.DataFrame(rows).to_csv(O / "METRICS.csv", index=False)
    pd.DataFrame(folds).to_csv(O / "FOLD_METRICS.csv", index=False)
    save(
        "VALIDATION.json",
        {
            "n": len(d),
            "positives": int(y.sum()),
            "unique_accounts": True,
            "all_folds_scored_once": True,
            "same_account_labels_folds_as_previous": True,
            "contract_sha256": sha(O / "CONTRACT.json"),
            "oof_sha256": sha(O / "OOF_SCORES.parquet"),
        },
    )
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["sanity", "train", "evaluate"])
    p.add_argument("--fold", type=int, choices=range(1, 6))
    a = p.parse_args()
    if a.action == "evaluate":
        evaluate()
    else:
        assert a.fold
        rp = O / f"RUN_FOLD{a.fold}.json"
        if a.action == "train" and rp.exists():
            z = json.loads(rp.read_text())
            assert (
                sha(O / f"PRED_FOLD{a.fold}.npy") == z["pred_sha256"]
                and sha(O / f"BEST_FOLD{a.fold}.pt") == z["model_sha256"]
            )
            print("REUSE", a.fold)
        else:
            train(a.fold, a.action == "sanity")
