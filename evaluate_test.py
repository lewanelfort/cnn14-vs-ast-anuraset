"""Avaliacao unica do teste, protocolo OSF 10.17605/OSF.IO/XHVU4.

Usa os pesos escolhidos so na validacao: sonda linear de probes-out e
sonda atentiva corrigida de probes-out-corrigida. Calcula macro-F1 com
limiares da validacao, micro-mAP e cmAP nas 32 especies elegiveis, e
bootstrap pareado por gravacao com 2000 replicas, mesma reamostragem
para todos os modelos, delta medio entre as 3 sementes por replica.
"""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

SPECIES = [
    "ADEDIP", "ADEMAR", "AMEPIC", "BOAALB", "BOAALM", "BOABIS", "BOAFAB",
    "BOALEP", "BOALUN", "BOAPRA", "BOARAN", "DENCRU", "DENELE", "DENMIN",
    "DENNAH", "DENNAN", "ELABIC", "ELAMAT", "LEPELE", "LEPFLA", "LEPFUS",
    "LEPLAB", "LEPLAT", "LEPNOT", "LEPPOD", "PHYALB", "PHYCUV", "PHYDIS",
    "PHYMAR", "PHYNAT", "PHYSAU", "PITAZU", "RHIICT", "RHIORN", "RHISCI",
    "SCIALT", "SCIFUS", "SCIFUV", "SCINAS", "SCIPER", "SCIRIZ", "SPHSUR",
]
ARMS = {"cnn14": {"tokens": 9, "dim": 2048}, "ast": {"tokens": 29, "dim": 768}}
SEEDS = [42, 1332, 2026]
BOOT_REPLICAS = 2000
BOOT_SEED = 20270101


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_events(strong_zip):
    events = {}
    with zipfile.ZipFile(strong_zip) as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            rec = Path(name).stem
            rows = []
            for line in z.read(name).decode().splitlines():
                parts = line.split("\t")
                if len(parts) >= 3:
                    rows.append((float(parts[0]), float(parts[1]),
                                 parts[2].split("_")[0]))
            events[rec] = rows
    return events


def build_labels(index_csv, events):
    with open(index_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    sp_idx = {s: i for i, s in enumerate(SPECIES)}
    y = np.zeros((len(rows), len(SPECIES)), dtype=np.float32)
    for i, row in enumerate(rows):
        start, end = float(row["start_s"]), float(row["end_s"])
        for ev_start, ev_end, sp in events.get(row["recording_id"], []):
            if ev_start < end and ev_end > start and sp in sp_idx:
                y[i, sp_idx[sp]] = 1.0
    return rows, y


class LinearProbe(nn.Module):
    def __init__(self, dim, n_classes):
        super().__init__()
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        return self.fc(x.mean(dim=1))


class AttentiveProbe(nn.Module):
    def __init__(self, dim, n_classes):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.Linear(dim, 1, bias=False)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        w = torch.softmax(self.attn(self.norm(x)).squeeze(-1), dim=1)
        return self.fc((x * w.unsqueeze(-1)).sum(dim=1))


class EmbeddingDataset(Dataset):
    def __init__(self, emb):
        self.emb = emb

    def __len__(self):
        return len(self.emb)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.emb[i], dtype=np.float32))


@torch.no_grad()
def predict(model, emb, device):
    loader = DataLoader(EmbeddingDataset(emb), batch_size=256, shuffle=False,
                        num_workers=0)
    outs = [model(x.to(device)).cpu().numpy() for x in loader]
    logits = np.concatenate(outs)
    return 1.0 / (1.0 + np.exp(-logits))


def average_precision(y_true, y_score):
    pos = y_true.sum()
    if pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y_sorted) + 1)
    return float((precision * y_sorted).sum() / pos)


def metrics(y, scores, eligible_idx, threshold):
    aps = [average_precision(y[:, j], scores[:, j]) for j in eligible_idx]
    cmap = float(np.nanmean(aps))
    micro = average_precision(y[:, eligible_idx].ravel(),
                              scores[:, eligible_idx].ravel())
    pred = (scores[:, eligible_idx] >= threshold).astype(np.float32)
    true = y[:, eligible_idx]
    tp = (pred * true).sum(axis=0)
    fp = (pred * (1 - true)).sum(axis=0)
    fn = ((1 - pred) * true).sum(axis=0)
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return {"cmap": cmap, "micro_map": micro, "macro_f1": float(f1.mean()),
            "ap_by_eligible_species": aps,
            "f1_by_eligible_species": [float(v) for v in f1]}


def bootstrap_ap(y_col, scores_col, rec_idx, weights, device):
    """AP por replica com multiplicidades de gravacao.

    weights: (replicas, n_gravacoes) contagens. Segmentos ordenados por
    escore; copias de um mesmo segmento entram em grupo e a precisao de
    cada copia positiva e somada exatamente.
    """
    order = np.argsort(-scores_col, kind="mergesort")
    y_sorted = torch.tensor(y_col[order], dtype=torch.float32, device=device)
    rec_sorted = rec_idx[order]
    out = []
    chunk = 250
    for start in range(0, len(weights), chunk):
        w = torch.tensor(weights[start:start + chunk][:, rec_sorted],
                         dtype=torch.float32, device=device)
        total_before = torch.cumsum(w, dim=1) - w
        tp_before = torch.cumsum(w * y_sorted, dim=1) - w * y_sorted
        total_pos = (w * y_sorted).sum(dim=1)
        contrib = torch.zeros_like(w)
        max_w = int(w.max().item())
        for k in range(1, max_w + 1):
            active = (w >= k) & (y_sorted > 0)
            contrib = contrib + torch.where(
                active, (tp_before + k) / (total_before + k),
                torch.zeros_like(w))
        ap = torch.where(total_pos > 0, contrib.sum(dim=1) / total_pos,
                         torch.full_like(total_pos, float("nan")))
        out.append(ap.cpu().numpy())
    return np.concatenate(out)


def bootstrap_macro_f1(y, scores, eligible_idx, threshold, rec_idx, weights):
    pred = (scores[:, eligible_idx] >= threshold).astype(np.float32)
    true = y[:, eligible_idx]
    n_rec = weights.shape[1]
    seg_w = weights[:, rec_idx].astype(np.float32)
    f1s = []
    for j in range(len(eligible_idx)):
        tp = seg_w @ (pred[:, j] * true[:, j])
        fp = seg_w @ (pred[:, j] * (1 - true[:, j]))
        fn = seg_w @ ((1 - pred[:, j]) * true[:, j])
        denom = 2 * tp + fp + fn
        f1s.append(np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0))
    return np.mean(np.stack(f1s, axis=1), axis=1)


def main():
    emb_dir = Path("embeddings-out")
    split = json.loads(Path("split.json").read_text())
    eligible = split["eligible_species"]
    eligible_idx = [SPECIES.index(s) for s in eligible]
    events = load_events("strong_labels.zip")
    rows, y = build_labels(emb_dir / "segment_index_test.csv", events)
    recordings = sorted({r["recording_id"] for r in rows})
    rec_to_idx = {r: i for i, r in enumerate(recordings)}
    rec_idx = np.array([rec_to_idx[r["recording_id"]] for r in rows])
    print(f"teste: {len(rows)} segmentos, {len(recordings)} gravacoes",
          flush=True)
    print("positivos elegiveis por especie min "
          f"{int(y[:, eligible_idx].sum(axis=0).min())} max "
          f"{int(y[:, eligible_idx].sum(axis=0).max())}", flush=True)

    summaries = {
        "linear": json.loads(Path("probes-out/probes_summary.json").read_text()),
        "attentive": json.loads(
            Path("probes-out-corrigida/probes_summary.json").read_text()),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"dispositivo: {device}", flush=True)

    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(recordings),
                         size=(BOOT_REPLICAS, len(recordings)))
    weights = np.zeros((BOOT_REPLICAS, len(recordings)), dtype=np.int32)
    for b in range(BOOT_REPLICAS):
        weights[b] = np.bincount(draws[b], minlength=len(recordings))

    results = {}
    boot = {}
    for arm, spec in ARMS.items():
        emb = np.load(emb_dir / f"embeddings_{arm}_test.npy", mmap_mode="r")
        expected = (len(rows), spec["tokens"], spec["dim"])
        if emb.shape != expected:
            raise SystemExit(f"{arm}: forma {emb.shape}, esperada {expected}")
        for probe in ("linear", "attentive"):
            chosen = summaries[probe]["chosen"][f"{arm}_{probe}"]
            lr = chosen["lr"]
            out_dir = Path("probes-out" if probe == "linear"
                           else "probes-out-corrigida")
            for seed in SEEDS:
                run_id = f"{arm}_{probe}_lr{lr:g}_seed{seed}"
                model = (LinearProbe(spec["dim"], len(SPECIES))
                         if probe == "linear"
                         else AttentiveProbe(spec["dim"], len(SPECIES)))
                state = torch.load(out_dir / f"{run_id}.pt",
                                   map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                model.to(device).eval()
                scores = predict(model, emb, device)
                threshold = chosen["thresholds_by_seed"][str(seed)]["threshold"]
                m = metrics(y, scores, eligible_idx, threshold)
                results[run_id] = {"arm": arm, "probe": probe, "lr": lr,
                                   "seed": seed, "threshold": threshold, **m}
                print(f"[{run_id}] cmAP {m['cmap']:.4f} "
                      f"micro-mAP {m['micro_map']:.4f} "
                      f"macro-F1 {m['macro_f1']:.4f}", flush=True)
                aps = np.stack([
                    bootstrap_ap(y[:, j], scores[:, j], rec_idx, weights,
                                 device)
                    for j in eligible_idx], axis=1)
                micro = bootstrap_ap(y[:, eligible_idx].ravel(),
                                     scores[:, eligible_idx].ravel(),
                                     np.tile(rec_idx, len(eligible_idx)),
                                     weights, device)
                f1 = bootstrap_macro_f1(y, scores, eligible_idx, threshold,
                                        rec_idx, weights)
                boot[run_id] = {"cmap": np.nanmean(aps, axis=1),
                                "micro_map": micro, "macro_f1": f1,
                                "ap_by_species": aps}
                print(f"[{run_id}] bootstrap concluido", flush=True)

    def delta(probe, metric):
        per_seed = []
        for seed in SEEDS:
            lr_a = summaries[probe]["chosen"][f"ast_{probe}"]["lr"]
            lr_c = summaries[probe]["chosen"][f"cnn14_{probe}"]["lr"]
            per_seed.append(
                boot[f"ast_{probe}_lr{lr_a:g}_seed{seed}"][metric]
                - boot[f"cnn14_{probe}_lr{lr_c:g}_seed{seed}"][metric])
        d = np.mean(np.stack(per_seed), axis=0)
        point = float(np.mean([
            results[f"ast_{probe}_lr{summaries[probe]['chosen'][f'ast_{probe}']['lr']:g}_seed{s}"][metric]
            - results[f"cnn14_{probe}_lr{summaries[probe]['chosen'][f'cnn14_{probe}']['lr']:g}_seed{s}"][metric]
            for s in SEEDS]))
        return {"point_delta_ast_minus_cnn14": point,
                "ci95_low": float(np.percentile(d, 2.5)),
                "ci95_high": float(np.percentile(d, 97.5)),
                "per_seed_point": [float(np.mean([
                    results[f"ast_{probe}_lr{summaries[probe]['chosen'][f'ast_{probe}']['lr']:g}_seed{s}"][metric]
                    - results[f"cnn14_{probe}_lr{summaries[probe]['chosen'][f'cnn14_{probe}']['lr']:g}_seed{s}"][metric]]))
                    for s in SEEDS]}

    def within_arm(arm, metric):
        per_seed = []
        for seed in SEEDS:
            lr_a = summaries["attentive"]["chosen"][f"{arm}_attentive"]["lr"]
            lr_l = summaries["linear"]["chosen"][f"{arm}_linear"]["lr"]
            per_seed.append(
                boot[f"{arm}_attentive_lr{lr_a:g}_seed{seed}"][metric]
                - boot[f"{arm}_linear_lr{lr_l:g}_seed{seed}"][metric])
        d = np.mean(np.stack(per_seed), axis=0)
        return {"ci95_low": float(np.percentile(d, 2.5)),
                "ci95_high": float(np.percentile(d, 97.5))}

    affected = {}
    for j, sp in enumerate(eligible):
        any_run = next(iter(boot.values()))["ap_by_species"][:, j]
        affected[sp] = float(np.isnan(any_run).mean() * 100)

    summary = {
        "eligible_species": eligible,
        "n_test_segments": len(rows),
        "n_test_recordings": len(recordings),
        "bootstrap_replicas": BOOT_REPLICAS,
        "bootstrap_seed": BOOT_SEED,
        "results": results,
        "contrasts": {
            probe: {metric: delta(probe, metric)
                    for metric in ("cmap", "micro_map", "macro_f1")}
            for probe in ("attentive", "linear")
        },
        "within_arm_attentive_minus_linear_ci95": {
            arm: {metric: within_arm(arm, metric)
                  for metric in ("cmap", "micro_map", "macro_f1")}
            for arm in ARMS
        },
        "bootstrap_replicas_without_positive_pct_by_species": affected,
        "script_sha256": sha256(Path(__file__)),
    }
    out = Path("test_results.json")
    out.write_text(json.dumps(summary, indent=2))
    for probe in ("attentive", "linear"):
        for metric in ("cmap", "micro_map", "macro_f1"):
            c = summary["contrasts"][probe][metric]
            print(f"delta {probe} {metric}: "
                  f"{c['point_delta_ast_minus_cnn14']:+.4f} "
                  f"IC95 [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}]",
                  flush=True)
    print("AVALIACAO DO TESTE CONCLUIDA: test_results.json", flush=True)


if __name__ == "__main__":
    main()
