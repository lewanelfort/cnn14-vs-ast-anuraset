#!/usr/bin/env python3
"""Extrator congelado de embeddings da expansao empirica.

Backbones congelados em eval, um braco por vez. Nao treina nada.
Modo parity: roda em 3 segmentos reais de treino, sem extrair embeddings
definitivos, e grava parity-log.json.
Modo extract: grava embeddings FP16 em memmap por blocos, um braco por
vez, somente treino e validacao. Teste exige a flag explicita
--allow-test-after-osf, que so deve ser usada depois do registro no OSF.

Front-ends corrigidos apos auditoria da Gen:
  CNN14: STFT pad_mode reflect, melW do checkpoint,
         10*log10(mel.clamp(min=1e-10)), igual ao torchlibrosa/PANNs.
  AST: replica integral do kaldi.fbank oficial: remocao de DC por frame,
       pre-enfase 0,97, janela hanning de 400 amostras, zero-padding
       para n_fft 512, snip_edges, banco mel HTK 20 a 8000 Hz, log
       natural, normalizacao oficial do AudioSet. Se torchaudio estiver
       disponivel, o modo parity compara contra
       torchaudio.compliance.kaldi.fbank e registra max_abs_diff.

Pontos de corte dos tokens:
  CNN14: saida de conv_block6 pos-ReLU (B,2048,9,2), media em
         frequencia, tokens (B,9,2048). Sem fc1, sem dropout em eval.
  AST: tokens de patch pos v.norm (B,12,29,768), media em frequencia,
       tokens (B,29,768). cls, dist e head_norm fora.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 42
SAMPLE_RATE = 16000
SAMPLES = 48000
AST_MEAN = -4.2677393
AST_STD = 4.5689974
CHECKPOINT_FILES = {
    "cnn14": "Cnn14_16k_mAP=0.438.pth",
    "ast": "audioset_10_10_0.4593.pth",
}
TOKEN_SHAPES = {"cnn14": (9, 2048), "ast": (29, 768)}


def file_hash(path, algo="sha256"):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state_dict(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    cleaned = {}
    for k, v in obj.items():
        cleaned[k[7:] if k.startswith("module.") else k] = v
    return cleaned


def kaldi_mel_filterbank(n_fft=512, mel_bins=128, fmin=20.0, fmax=8000.0,
                         sample_rate=16000):
    """Banco mel HTK no estilo Kaldi, shape (freq_bins, mel_bins)."""
    def hz_to_mel(hz):
        return 1127.0 * math.log(1.0 + hz / 700.0)
    def mel_to_hz(mel):
        return 700.0 * (math.exp(mel / 1127.0) - 1.0)
    freq_bins = n_fft // 2 + 1
    fft_freqs = [i * sample_rate / n_fft for i in range(freq_bins)]
    mel_low, mel_high = hz_to_mel(fmin), hz_to_mel(fmax)
    mel_points = [mel_low + i * (mel_high - mel_low) / (mel_bins + 1)
                  for i in range(mel_bins + 2)]
    hz_points = [mel_to_hz(m) for m in mel_points]
    fb = torch.zeros(freq_bins, mel_bins)
    for j in range(mel_bins):
        left, center, right = hz_points[j], hz_points[j + 1], hz_points[j + 2]
        for i, f in enumerate(fft_freqs):
            if left <= f <= center and center > left:
                fb[i, j] = (f - left) / (center - left)
            elif center < f <= right and right > center:
                fb[i, j] = (right - f) / (right - center)
    return fb


class Cnn14Frontend(nn.Module):
    """Log-mel oficial PANNs: dB sobre o melW do checkpoint."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mel_fb", torch.zeros(257, 64))
        self.register_buffer("hann", torch.hann_window(512))

    def forward(self, waveform):
        spec = torch.stft(
            waveform, n_fft=512, hop_length=160, win_length=512,
            window=self.hann, center=True, pad_mode="reflect",
            return_complex=True,
        )
        power = spec.real ** 2 + spec.imag ** 2
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb.to(power.dtype))
        return 10.0 * torch.log10(mel.clamp(min=1e-10))


class AstFrontend(nn.Module):
    """Replica do kaldi.fbank oficial do AST, sem depender de torchaudio."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mel_fb", kaldi_mel_filterbank())
        self.register_buffer("hann", torch.hann_window(400, periodic=False))

    def forward(self, waveform):
        # waveform (batch, 48000). Frames de 400, passo 160, snip_edges.
        frames = waveform.unfold(1, 400, 160)          # (batch, 298, 400)
        frames = frames - frames.mean(dim=2, keepdim=True)   # DC por frame
        pre = torch.empty_like(frames)
        pre[:, :, 0] = frames[:, :, 0] * (1.0 - 0.97)
        pre[:, :, 1:] = frames[:, :, 1:] - 0.97 * frames[:, :, :-1]
        windowed = pre * self.hann
        spec = torch.fft.rfft(windowed, n=512, dim=2)
        power = spec.real ** 2 + spec.imag ** 2        # (batch, 298, 257)
        mel = torch.matmul(power, self.mel_fb.to(power.dtype))
        logmel = torch.log(mel.clamp(min=1.1920928955078125e-07))
        return (logmel - AST_MEAN) / (AST_STD * 2.0)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.pool = pool

    def forward(self, x):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if self.pool != (1, 1):
            x = F.avg_pool2d(x, kernel_size=self.pool)
        return x


class Cnn14(nn.Module):
    def __init__(self):
        super().__init__()
        self.logmel = Cnn14Frontend()
        self.bn0 = nn.BatchNorm2d(64)
        channels = [64, 128, 256, 512, 1024, 2048]
        pools = [(2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (1, 1)]
        blocks, in_ch = [], 1
        for out_ch, pool in zip(channels, pools):
            blocks.append(ConvBlock(in_ch, out_ch, pool))
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)
        for i, block in enumerate(self.blocks, start=1):
            setattr(self, f"conv_block{i}", block)
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, NUM_CLASSES)

    def frontend_stats(self, waveform):
        x = self.logmel(waveform)                      # (batch, frames, 64)
        x = x.unsqueeze(1).transpose(1, 3)             # (batch, 64, frames, 1)
        post_bn0 = self.bn0(x)
        return x, post_bn0

    def tokens(self, waveform):
        x = self.logmel(waveform)
        x = x.unsqueeze(1).transpose(1, 3)
        x = self.bn0(x).transpose(1, 3)                # (batch, 1, frames, 64)
        for block in self.blocks:
            x = block(x)
        # x: (batch, 2048, 9, 2) pos conv_block6 e pos-ReLU, sem fc1.
        return x.mean(dim=3).transpose(1, 2)           # (batch, 9, 2048)


class AstBlock(nn.Module):
    def __init__(self, dim=768, heads=12, mlp=3072):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, dim * 3)
        self.attn_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp_fc1 = nn.Linear(dim, mlp)
        self.mlp_fc2 = nn.Linear(mlp, dim)
        self.heads = heads
        self.dim = dim

    def forward(self, x):
        h = self.norm1(x)
        b, n, d = h.shape
        qkv = self.attn_qkv(h).reshape(b, n, 3, self.heads, d // self.heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.attn_proj(attn.transpose(1, 2).reshape(b, n, d))
        h = self.norm2(x)
        return x + self.mlp_fc2(F.gelu(self.mlp_fc1(h)))


class Ast(nn.Module):
    def __init__(self):
        super().__init__()
        self.logmel = AstFrontend()
        self.patch_proj = nn.Conv2d(1, 768, kernel_size=16, stride=10)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.zeros(1, 350, 768))
        self.blocks = nn.ModuleList([AstBlock() for _ in range(12)])
        self.norm = nn.LayerNorm(768)
        self.head_norm = nn.LayerNorm(768)
        self.head = nn.Linear(768, NUM_CLASSES)

    def tokens(self, waveform):
        x = self.logmel(waveform)                      # (batch, 298, 128)
        x = x.transpose(1, 2).unsqueeze(1)             # (batch, 1, 128, 298)
        x = self.patch_proj(x)                         # (batch, 768, 12, 29)
        x = x.flatten(2).transpose(1, 2)               # (batch, 348, 768)
        b = x.shape[0]
        tokens = torch.cat([self.cls_token.expand(b, -1, -1),
                            self.dist_token.expand(b, -1, -1), x], dim=1)
        tokens = tokens + self.pos_embed[:, :tokens.shape[1]]
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)                     # pos v.norm
        patch = tokens[:, 2:]                          # fora cls e dist
        patch = patch.reshape(b, 12, 29, 768)
        return patch.mean(dim=1)                       # (batch, 29, 768)


def adapt_ast_pos_embed(pos, target_f=12, target_t=29):
    if pos.shape[1] == 2 + target_f * target_t:
        return pos
    head, grid = pos[:, :2], pos[:, 2:]
    src_t = grid.shape[1] // target_f
    grid = grid.reshape(1, target_f, src_t, -1).permute(0, 3, 1, 2).float()
    grid = F.interpolate(grid, size=(target_f, target_t),
                         mode="bilinear", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, target_f * target_t, -1)
    return torch.cat([head.float(), grid], dim=1)


def load_cnn14(model, state):
    own = model.state_dict()
    matched, skipped, missing = 0, [], []
    mel_w = state.get("logmel_extractor.melW")
    if mel_w is None or tuple(mel_w.shape) != (257, 64):
        raise RuntimeError("melW do checkpoint ausente ou com forma inesperada")
    own["logmel.mel_fb"] = mel_w.float()
    matched += 1
    for key in list(own.keys()):
        if key.startswith("blocks.") or key in ("logmel.mel_fb", "logmel.hann"):
            continue
        src = state.get(key)
        if src is None:
            missing.append(key)
        elif tuple(src.shape) != tuple(own[key].shape):
            skipped.append(key)
        else:
            own[key] = src.float()
            matched += 1
    model.load_state_dict(own)
    return {"matched": matched, "skipped_shape": skipped, "missing": missing}


def load_ast(model, state):
    mapping = {
        "patch_proj.weight": "v.patch_embed.proj.weight",
        "patch_proj.bias": "v.patch_embed.proj.bias",
        "cls_token": "v.cls_token", "dist_token": "v.dist_token",
        "norm.weight": "v.norm.weight", "norm.bias": "v.norm.bias",
        "head_norm.weight": "mlp_head.0.weight",
        "head_norm.bias": "mlp_head.0.bias",
    }
    for i in range(12):
        mapping[f"blocks.{i}.norm1.weight"] = f"v.blocks.{i}.norm1.weight"
        mapping[f"blocks.{i}.norm1.bias"] = f"v.blocks.{i}.norm1.bias"
        mapping[f"blocks.{i}.attn_qkv.weight"] = f"v.blocks.{i}.attn.qkv.weight"
        mapping[f"blocks.{i}.attn_qkv.bias"] = f"v.blocks.{i}.attn.qkv.bias"
        mapping[f"blocks.{i}.attn_proj.weight"] = f"v.blocks.{i}.attn.proj.weight"
        mapping[f"blocks.{i}.attn_proj.bias"] = f"v.blocks.{i}.attn.proj.bias"
        mapping[f"blocks.{i}.norm2.weight"] = f"v.blocks.{i}.norm2.weight"
        mapping[f"blocks.{i}.norm2.bias"] = f"v.blocks.{i}.norm2.bias"
        mapping[f"blocks.{i}.mlp_fc1.weight"] = f"v.blocks.{i}.mlp.fc1.weight"
        mapping[f"blocks.{i}.mlp_fc1.bias"] = f"v.blocks.{i}.mlp.fc1.bias"
        mapping[f"blocks.{i}.mlp_fc2.weight"] = f"v.blocks.{i}.mlp.fc2.weight"
        mapping[f"blocks.{i}.mlp_fc2.bias"] = f"v.blocks.{i}.mlp.fc2.bias"
    own = model.state_dict()
    matched, skipped, missing = 0, [], []
    for key in list(own.keys()):
        if key in ("logmel.mel_fb", "logmel.hann", "head.weight", "head.bias"):
            continue
        if key == "pos_embed":
            src = state.get("v.pos_embed")
            if src is None:
                missing.append("v.pos_embed")
            else:
                own[key] = adapt_ast_pos_embed(src)
                matched += 1
            continue
        src = state.get(mapping.get(key, ""))
        if src is None:
            missing.append(key)
        elif tuple(src.shape) != tuple(own[key].shape):
            skipped.append(key)
        else:
            own[key] = src.float()
            matched += 1
    model.load_state_dict(own)
    return {"matched": matched, "skipped_shape": skipped, "missing": missing}


class LinearProbe(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.out = nn.Linear(dim, NUM_CLASSES)

    def forward(self, tokens):
        return self.out(tokens.mean(dim=1))


class AttentiveProbe(nn.Module):
    """Atencao leve: LayerNorm sem afim, Linear(D,1) sem vies, softmax
    no tempo, soma ponderada, Linear(D,42). Parametros: CNN14 88.106,
    AST 33.066."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.query = nn.Linear(dim, 1, bias=False)
        self.out = nn.Linear(dim, NUM_CLASSES)

    def forward(self, tokens):
        weights = torch.softmax(self.query(self.norm(tokens)), dim=1)
        pooled = (weights * tokens).sum(dim=1)
        return self.out(pooled)


def probe_param_counts():
    counts = {}
    for arm, (_, dim) in TOKEN_SHAPES.items():
        counts[arm] = {
            "linear": sum(p.numel() for p in LinearProbe(dim).parameters()),
            "attentive": sum(p.numel() for p in AttentiveProbe(dim).parameters()),
        }
    return counts


def build_model(arm, checkpoint_dir, device):
    path = Path(checkpoint_dir) / CHECKPOINT_FILES[arm]
    if not path.exists():
        raise FileNotFoundError(f"checkpoint nao encontrado: {path}")
    state = load_state_dict(path)
    model = Cnn14() if arm == "cnn14" else Ast()
    report = load_cnn14(model, state) if arm == "cnn14" else load_ast(model, state)
    if report["missing"]:
        raise RuntimeError(f"tensores ausentes no checkpoint {arm}: {report['missing']}")
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    info = {"path": str(path), "sha256": file_hash(path), "load_report": report}
    return model, info


def list_segments(zip_path, split_csv):
    assign = {}
    with open(split_csv, newline="") as f:
        for row in csv.DictReader(f):
            assign[row["recording_id"]] = row["partition"]
    segments = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.lower().endswith(".wav"):
                continue
            stem = name.rsplit("/", 1)[-1][:-4]
            parts = stem.split("_")
            start, end = int(parts[-2]), int(parts[-1])
            recording = "_".join(parts[:-2])
            partition = assign.get(recording)
            if partition is None:
                partition = assign.get(recording.replace("INCT4_", "INCT04_", 1))
            if partition is None:
                raise RuntimeError(f"segmento sem particao: {name}")
            segments.append({"wav": name, "recording_id": recording,
                             "partition": partition, "start_s": start,
                             "end_s": end})
    segments.sort(key=lambda s: (s["partition"], s["recording_id"], s["start_s"]))
    return segments


def decode_segment(zf, wav_name):
    import soundfile as sf
    from scipy import signal
    data, sr = sf.read(io.BytesIO(zf.read(wav_name)), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = math.gcd(sr, SAMPLE_RATE)
        data = signal.resample_poly(data, SAMPLE_RATE // g, sr // g).astype("float32")
    if len(data) < SAMPLES:
        data = np.pad(data, (0, SAMPLES - len(data)))
    return data[:SAMPLES]


def stats(tensor):
    t = tensor.detach().float()
    return {"mean": float(t.mean()), "std": float(t.std()),
            "min": float(t.min()), "max": float(t.max()),
            "shape": list(t.shape)}


def run_parity(args, device):
    segments = [s for s in list_segments(args.zip, args.split)
                if s["partition"] == "train"][:3]
    if len(segments) < 3:
        raise RuntimeError("menos de 3 segmentos de treino encontrados")
    result = {
        "mode": "parity", "segments": segments,
        "extractor_sha256": file_hash(Path(__file__)),
        "probe_param_counts": probe_param_counts(),
        "torch": torch.__version__, "device": str(device),
        "arms": {},
    }
    with zipfile.ZipFile(args.zip) as zf:
        waves = np.stack([decode_segment(zf, s["wav"]) for s in segments])
    wave_t = torch.from_numpy(waves).to(device)

    cnn, cnn_info = build_model("cnn14", args.checkpoints, device)
    with torch.no_grad():
        pre_bn0, post_bn0 = cnn.frontend_stats(wave_t)
        cnn_tokens = cnn.tokens(wave_t)
    result["arms"]["cnn14"] = {
        "checkpoint": cnn_info,
        "logmel_db": stats(pre_bn0), "post_bn0": stats(post_bn0),
        "post_bn0_per_segment": [stats(post_bn0[i]) for i in range(len(segments))],
        "tokens": stats(cnn_tokens),
        "expected_post_bn0": "media perto de 0, desvio perto de 1",
    }
    del cnn
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ast, ast_info = build_model("ast", args.checkpoints, device)
    with torch.no_grad():
        ast_logmel = ast.logmel(wave_t)
        ast_tokens = ast.tokens(wave_t)
    ast_result = {
        "checkpoint": ast_info,
        "post_normalization": stats(ast_logmel),
        "post_normalization_per_segment": [stats(ast_logmel[i]) for i in range(len(segments))],
        "tokens": stats(ast_tokens),
        "expected_post_normalization": "media perto de 0, desvio perto de 0,5",
    }
    try:
        import torchaudio
        diffs = []
        for i in range(len(segments)):
            ref = torchaudio.compliance.kaldi.fbank(
                wave_t[i:i + 1].cpu(), sample_frequency=16000,
                frame_length=25, frame_shift=10, num_mel_bins=128,
                low_freq=20, high_freq=8000, window_type="hanning",
                use_energy=False, energy_floor=0.0, dither=0.0,
                remove_dc_offset=True, preemphasis_coefficient=0.97,
                htk_compat=True, snip_edges=True)
            ref = (ref - AST_MEAN) / (AST_STD * 2.0)
            diffs.append(float((ast_logmel[i].cpu() - ref).abs().max()))
        ast_result["torchaudio"] = {
            "version": torchaudio.__version__,
            "max_abs_diff_per_segment": diffs,
            "max_abs_diff": max(diffs),
        }
    except Exception as exc:
        ast_result["torchaudio"] = {"available": False, "error": repr(exc)}
    result["arms"]["ast"] = ast_result

    out = Path(args.out) / "parity-log.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Log de paridade salvo em {out}")
    return 0


def run_extract(args, device):
    partitions = [p.strip() for p in args.partitions.split(",") if p.strip()]
    if "test" in partitions and not args.allow_test_after_osf:
        raise SystemExit("teste bloqueado: so depois do registro no OSF, "
                         "com --allow-test-after-osf")
    arm = args.arm
    model, info = build_model(arm, args.checkpoints, device)
    segments = [s for s in list_segments(args.zip, args.split)
                if s["partition"] in partitions]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_steps, dim = TOKEN_SHAPES[arm]
    meta = {"arm": arm, "partitions": partitions,
            "extractor_sha256": file_hash(Path(__file__)),
            "checkpoint": info, "token_shape": [t_steps, dim],
            "dtype": "float16", "files": {}}
    with zipfile.ZipFile(args.zip) as zf:
        for partition in partitions:
            part_segments = [s for s in segments if s["partition"] == partition]
            npy_path = out_dir / f"embeddings_{arm}_{partition}.npy"
            memmap = np.lib.format.open_memmap(
                npy_path, mode="w+", dtype=np.float16,
                shape=(len(part_segments), t_steps, dim))
            started = time.time()
            for start in range(0, len(part_segments), args.batch):
                batch = part_segments[start:start + args.batch]
                waves = np.stack([decode_segment(zf, s["wav"]) for s in batch])
                with torch.no_grad():
                    tokens = model.tokens(torch.from_numpy(waves).to(device))
                memmap[start:start + len(batch)] = tokens.cpu().numpy().astype(np.float16)
                memmap.flush()
                done = start + len(batch)
                print(f"{arm} {partition}: {done}/{len(part_segments)}", flush=True)
            del memmap
            index_path = out_dir / f"segment_index_{partition}.csv"
            with open(index_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(part_segments[0].keys()))
                writer.writeheader()
                writer.writerows(part_segments)
            meta["files"][partition] = {
                "embeddings": str(npy_path), "index": str(index_path),
                "segments": len(part_segments),
                "seconds": round(time.time() - started, 1),
            }
    meta_path = out_dir / f"extraction_{arm}.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Extracao {arm} concluida. Metadados em {meta_path}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["parity", "extract"], required=True)
    ap.add_argument("--arm", choices=["cnn14", "ast"],
                    help="obrigatorio em extract: um braco por vez")
    ap.add_argument("--zip", default=os.path.expandvars(
        r"%USERPROFILE%\Downloads\anuraset.zip") if os.name == "nt"
        else "anuraset.zip")
    ap.add_argument("--split", default="split.csv")
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--out", default="embeddings-out")
    ap.add_argument("--partitions", default="train,val")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--allow-test-after-osf", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "parity":
        return run_parity(args, device)
    if not args.arm:
        ap.error("--arm e obrigatorio em extract, um braco por vez")
    return run_extract(args, device)


if __name__ == "__main__":
    sys.exit(main())
