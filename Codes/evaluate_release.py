"""Reproduce the released checkpoint MAE table from the SDVED audio."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from feature_schema import FEATURE_COLUMNS_44D
from train_target import (
    FACodecDecoder,
    FACodecEncoder,
    HybridTimbreHead,
    hf_hub_download,
    load_and_lufs_normalize,
)

HERE = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
SEGMENT_LENGTH = 2 * SAMPLE_RATE
BATCH_SIZE = 32
FACODEC_REVISION = "314afc3ea1455ba881a0e484ef9408b6cb996736"


def load_facodec(device):
    encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
    decoder = FACodecDecoder(
        in_channels=256, upsample_initial_channel=1024, ngf=32,
        up_ratios=[5, 5, 4, 2], vq_num_q_c=2, vq_num_q_p=1, vq_num_q_r=3,
        vq_dim=256, codebook_dim=8, codebook_size_prosody=10,
        codebook_size_content=10, codebook_size_residual=10,
        use_gr_residual_f0=True, use_gr_residual_phone=True, use_gr_x_timbre=True,
    )
    for model, component in ((encoder, "encoder"), (decoder, "decoder")):
        path = hf_hub_download(
            "amphion/naturalspeech3_facodec", f"ns3_facodec_{component}.bin",
            revision=FACODEC_REVISION,
        )
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval().to(device)
    return encoder, decoder


def iter_segments(audio_root, rows):
    for index, row in enumerate(rows):
        path = audio_root / row["filename"]
        info = torchaudio.info(str(path))
        sample_count = int(info.num_frames / info.sample_rate * SAMPLE_RATE)
        count = max(1, sample_count // SEGMENT_LENGTH)
        if count != int(row["segments"]):
            raise ValueError(f"{path}: expected {row['segments']} segments, found {count}")
        waveform = load_and_lufs_normalize(str(path), SAMPLE_RATE)
        if waveform is None:
            raise ValueError(f"Could not decode {path}")
        for offset in range(0, count * SEGMENT_LENGTH, SEGMENT_LENGTH):
            segment = waveform[0, offset : min(offset + SEGMENT_LENGTH, sample_count)]
            yield index, F.pad(segment, (0, SEGMENT_LENGTH - segment.numel()))


def evaluate_group(audio_root, rows, models, encoder, decoder, device):
    features = np.asarray(
        [[float(row[name]) for name in FEATURE_COLUMNS_44D] for row in rows],
        dtype=np.float32,
    )
    inputs = {}
    totals = dict.fromkeys(models, 0.0)
    for name, (_, metadata, stats) in models.items():
        center = np.asarray(stats["mean"], dtype=np.float32)
        scale = np.asarray(stats["scale"], dtype=np.float32)
        normalized = torch.from_numpy((features - center) / scale).to(device)
        labels = torch.tensor([float(row[metadata["target"]]) for row in rows], device=device)
        inputs[name] = normalized, labels

    segment_total = sum(int(row["segments"]) for row in rows)
    batch_indices, batch_audio = [], []
    embedding_cache = {}
    count = 0
    for index, audio in iter_segments(audio_root, rows):
        batch_indices.append(index)
        batch_audio.append(audio)
        count += 1
        if len(batch_audio) == BATCH_SIZE or count == segment_total:
            # Keep the same waveform cache and batch grouping as the reference run.
            keys = [hashlib.blake2b(audio.numpy().tobytes()).digest() for audio in batch_audio]
            missing = [i for i, key in enumerate(keys) if key not in embedding_cache]
            if missing:
                audio = torch.stack([batch_audio[i] for i in missing]).unsqueeze(1).to(device)
                encoded = encoder(audio)
                timbre = decoder.timbre_encoder(encoded.transpose(1, 2), None, None)
                batch_embeddings = timbre.transpose(1, 2).mean(dim=2)
                embedding_cache.update((keys[i], embedding) for i, embedding in zip(missing, batch_embeddings))
            embeddings = torch.stack([embedding_cache[key] for key in keys])
            for name, (head, _, _) in models.items():
                manual, labels = inputs[name]
                scores = head(embeddings, manual[batch_indices]).flatten()
                totals[name] += (scores - labels[batch_indices]).abs().sum().item()
            batch_indices.clear()
            batch_audio.clear()
    return {name: total / count for name, total in totals.items()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, required=True, help="SDVED audio root with singer ID subdirectories")
    parser.add_argument("--checkpoint-dir", type=Path, default=HERE.parent / "checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gender", choices=("F", "M"), help="Evaluate only one model group")
    args = parser.parse_args()
    stats = json.loads((HERE / "normalization_44d.json").read_text(encoding="utf-8"))
    if stats["feature_columns"] != FEATURE_COLUMNS_44D:
        raise ValueError("Normalization feature order does not match feature_schema.py")
    with (HERE / "release_evaluation_44d.csv").open(encoding="utf-8", newline="") as manifest:
        rows = list(csv.DictReader(manifest))
    device = torch.device(args.device)
    groups = {"F": {}, "M": {}}
    for name, metadata in stats["checkpoints"].items():
        if args.gender is not None and metadata["gender"] != args.gender:
            continue
        path = args.checkpoint_dir / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError(f"{path}: SHA-256 differs from the released evaluation checkpoint")
        head = HybridTimbreHead()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        head.load_state_dict(checkpoint["model_state_dict"])
        groups[metadata["gender"]][name] = head.eval().to(device), metadata, stats["statistics"][metadata["statistics"]]
    encoder, decoder = load_facodec(device)
    scores = {}
    for gender, models in groups.items():
        if not models:
            continue
        group_rows = [row for row in rows if row["gender"] == gender]
        scores.update(evaluate_group(args.audio_root, group_rows, models, encoder, decoder, device))

    print("Checkpoint,MAE,Reference MAE")
    for name, metadata in stats["checkpoints"].items():
        if name in scores:
            print(f"{name},{scores[name]:.6f},{metadata['reference_mae']:.6f}")
    print(f"Mean MAE: {mean(scores.values()):.6f}")
    print(f"Population standard deviation: {pstdev(scores.values()):.6f}")


if __name__ == "__main__":
    main()
