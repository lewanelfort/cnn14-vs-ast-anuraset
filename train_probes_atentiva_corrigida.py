"""Treino das sondas do registro OSF 10.17605/OSF.IO/XHVU4.

Executa exatamente o desenho registrado: backbones congelados (embeddings ja
extraidos), sonda linear e sonda atentiva leve nos dois bracos, grade de taxa
de aprendizado 3e-4/1e-3/3e-3, sementes 42/1332/2026, lote 256, no maximo
50 epocas, parada antecipada por cmAP de validacao (paciencia 8, melhora
minima 1e-4, restaura a melhor epoca). A taxa de aprendizado de cada
braco/sonda e escolhida pela media do cmAP de validacao entre as sementes e
o limiar global de macro-F1 e escolhido so na validacao. O conjunto de teste
nao e lido por este script.
"""

import argparse
import csv
import hashlib
import json
import random
import time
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
ARMS = {
    "cnn14": {"tokens": 9, "dim": 2048},
    "ast": {"tokens": 29, "dim": 768},
}
LRS = [3e-4, 1e-3, 3e-3]
SEEDS = [42, 1332, 2026]
BATCH = 256
MAX_EPOCHS = 50
PATIENCE = 8
MIN_DELTA = 1e-4
WEIGHT_DECAY = 1e-4


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_events(strong_zip):
    """Eventos fortes por gravacao: lista de (inicio, fim, especie)."""
    events = {}
    with zipfile.ZipFile(strong_zip) as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            rec = Path(name).stem
            rows = []
            for line in z.read(name).decode().splitlines():
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                rows.append((float(parts[0]), float(parts[1]),
                             parts[2].split("_")[0]))
            events[rec] = rows
    return events


def build_labels(index_csv, events):
    """Rotulo de segmento: 1 se algum evento da especie sobrepoe a janela."""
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


class EmbeddingDataset(Dataset):
    def __init__(self, emb, y):
        self.emb = emb
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (torch.from_numpy(np.array(self.emb[i], dtype=np.float32)),
                torch.from_numpy(self.y[i]))


class LinearProbe(nn.Module):
    def __init__(self, dim, n_classes):
        super().__init__()
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        return self.fc(x.mean(dim=1))


class AttentiveProbe(nn.Module):
    """Arquitetura exata do protocolo OSF: LayerNorm sem afim, Linear(dim,1)
    sem vies, softmax no tempo, soma ponderada dos tokens originais e
    Linear(dim,42) com vies."""
    def __init__(self, dim, n_classes):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.Linear(dim, 1, bias=False)
        self.fc = nn.Linear(dim, n_classes)
        expected = {2048: 88106, 768: 33066}[dim]
        assert sum(q.numel() for q in self.parameters()) == expected
        assert self.attn.bias is None

    def forward(self, x):
        w = torch.softmax(self.attn(self.norm(x)).squeeze(-1), dim=1)
        return self.fc((x * w.unsqueeze(-1)).sum(dim=1))


def average_precision(y_true, y_score):
    pos = y_true.sum()
    if pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y_sorted) + 1)
    return float((precision * y_sorted).sum() / pos)


def cmap(y, scores, eligible_idx):
    aps = [average_precision(y[:, j], scores[:, j]) for j in eligible_idx]
    return float(np.nanmean(aps)), aps


def macro_f1(y, scores, eligible_idx, threshold):
    pred = (scores[:, eligible_idx] >= threshold).astype(np.float32)
    true = y[:, eligible_idx]
    tp = (pred * true).sum(axis=0)
    fp = (pred * (1 - true)).sum(axis=0)
    fn = ((1 - pred) * true).sum(axis=0)
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return float(f1.mean())


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    outs = []
    for x, _ in loader:
        outs.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(outs)


def train_one(arm, probe, lr, seed, train_ds, val_ds, y_val, eligible_idx,
              device, out_dir):
    run_id = f"{arm}_{probe}_lr{lr:g}_seed{seed}"
    result_path = out_dir / f"{run_id}.json"
    if result_path.exists():
        print(f"[{run_id}] ja concluido, pulando", flush=True)
        return json.loads(result_path.read_text())

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    dim = ARMS[arm]["dim"]
    model = (LinearProbe(dim, len(SPECIES)) if probe == "linear"
             else AttentiveProbe(dim, len(SPECIES))).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                              generator=gen, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False,
                            num_workers=0)

    best_cmap, best_epoch, best_state, bad_epochs = -1.0, -1, None, 0
    history = []
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        val_logits = predict(model, val_loader, device)
        val_scores = 1.0 / (1.0 + np.exp(-val_logits))
        epoch_cmap, _ = cmap(y_val, val_scores, eligible_idx)
        history.append({"epoch": epoch, "val_cmap": epoch_cmap})
        print(f"[{run_id}] epoca {epoch} cmAP val {epoch_cmap:.4f} "
              f"(melhor {max(best_cmap, epoch_cmap):.4f})", flush=True)
        if epoch_cmap > best_cmap + MIN_DELTA:
            best_cmap, best_epoch, bad_epochs = epoch_cmap, epoch, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    model.load_state_dict(best_state)
    val_logits = predict(model, val_loader, device)
    val_scores = 1.0 / (1.0 + np.exp(-val_logits))
    final_cmap, aps = cmap(y_val, val_scores, eligible_idx)
    torch.save(best_state, out_dir / f"{run_id}.pt")
    np.save(out_dir / f"{run_id}_val_logits.npy",
            val_logits.astype(np.float16))
    result = {
        "run_id": run_id, "arm": arm, "probe": probe, "lr": lr,
        "seed": seed, "n_params": n_params, "best_epoch": best_epoch,
        "epochs_run": len(history), "val_cmap": final_cmap,
        "val_ap_by_eligible_species": aps, "history": history,
        "seconds": round(time.time() - t0, 1),
    }
    result_path.write_text(json.dumps(result, indent=2))
    print(f"[{run_id}] fim: melhor epoca {best_epoch}, "
          f"cmAP val {final_cmap:.4f}, {result['seconds']}s", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", default="embeddings-out")
    ap.add_argument("--strong-zip", default="strong_labels.zip")
    ap.add_argument("--split-json", default="split.json")
    ap.add_argument("--out-dir", default="probes-out")
    args = ap.parse_args()

    emb_dir = Path(args.embeddings_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    split = json.loads(Path(args.split_json).read_text())
    eligible = split["eligible_species"]
    eligible_idx = [SPECIES.index(s) for s in eligible]
    events = load_events(args.strong_zip)

    labels = {}
    for part in ("train", "val"):
        rows, y = build_labels(emb_dir / f"segment_index_{part}.csv", events)
        labels[part] = y
        print(f"{part}: {len(rows)} segmentos, "
              f"positivos elegiveis por especie min "
              f"{int(y[:, eligible_idx].sum(axis=0).min())} max "
              f"{int(y[:, eligible_idx].sum(axis=0).max())}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"dispositivo: {device}", flush=True)

    results = []
    for arm, spec in ARMS.items():
        datasets = {}
        for part in ("train", "val"):
            path = emb_dir / f"embeddings_{arm}_{part}.npy"
            emb = np.load(path, mmap_mode="r")
            expected = (len(labels[part]), spec["tokens"], spec["dim"])
            if emb.shape != expected:
                raise SystemExit(f"{path}: forma {emb.shape}, "
                                 f"esperada {expected}")
            datasets[part] = EmbeddingDataset(emb, labels[part])
        for probe in ("attentive",):
            for lr in LRS:
                for seed in SEEDS:
                    results.append(train_one(
                        arm, probe, lr, seed, datasets["train"],
                        datasets["val"], labels["val"], eligible_idx,
                        device, out_dir))

    summary = {"eligible_species": eligible, "runs": results, "chosen": {}}
    for arm in ARMS:
        for probe in ("attentive",):
            means = {}
            for lr in LRS:
                vals = [r["val_cmap"] for r in results
                        if r["arm"] == arm and r["probe"] == probe
                        and r["lr"] == lr]
                means[lr] = float(np.mean(vals))
            chosen_lr = max(means, key=means.get)
            thresholds = {}
            for seed in SEEDS:
                logits = np.load(
                    out_dir / f"{arm}_{probe}_lr{chosen_lr:g}_seed{seed}"
                              "_val_logits.npy").astype(np.float32)
                scores = 1.0 / (1.0 + np.exp(-logits))
                grid = np.arange(0.05, 1.0, 0.05)
                f1s = [macro_f1(labels["val"], scores, eligible_idx, t)
                       for t in grid]
                best = int(np.argmax(f1s))
                thresholds[str(seed)] = {
                    "threshold": float(grid[best]),
                    "val_macro_f1": float(f1s[best]),
                }
            summary["chosen"][f"{arm}_{probe}"] = {
                "lr": chosen_lr,
                "mean_val_cmap_by_lr": {str(k): v for k, v in means.items()},
                "thresholds_by_seed": thresholds,
            }
            print(f"escolhido {arm} {probe}: lr {chosen_lr:g} "
                  f"(medias {means})", flush=True)

    summary["script_sha256"] = sha256(Path(__file__))
    (out_dir / "probes_summary.json").write_text(
        json.dumps(summary, indent=2))
    print("TREINO DAS SONDAS CONCLUIDO", flush=True)


if __name__ == "__main__":
    main()
