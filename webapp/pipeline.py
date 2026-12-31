"""Self-contained SleepFM-Clinical inference pipeline for single-file and batch analysis.

Runs locally on CPU or CUDA without requiring ground-truth label CSVs.
Supports raw .edf/.EDF recordings and pre-converted .hdf5/.h5 files.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt

REPO_ROOT = Path(__file__).resolve().parent.parent
SLEEPFM_DIR = REPO_ROOT / "sleepfm"
if str(SLEEPFM_DIR) not in sys.path:
    sys.path.insert(0, str(SLEEPFM_DIR))

from models.models import (  # noqa: E402
    DiagnosisFinetuneFullLSTMCOXPHWithDemo,
    SetTransformer,
    SleepEventLSTMClassifier,
)

STAGE_LABELS = ["Wake", "N1", "N2", "N3", "REM"]
MODALITIES = ["BAS", "RESP", "EKG", "EMG"]
RESAMPLE_RATE = 128
CHUNK_MINUTES = 5
SAMPLES_PER_CHUNK = CHUNK_MINUTES * 60 * RESAMPLE_RATE  # 38,400
EMBED_EPOCH_SECONDS = 5
EPOCHS_PER_CHUNK = (CHUNK_MINUTES * 60) // EMBED_EPOCH_SECONDS  # 60

ProgressCallback = Callable[[str, float, str], None]


def _strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def _safe_torch_load(path: Path, device: torch.device) -> Any:
    try:
        return torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=device)


def _safe_standardize(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64)
    mean = np.nanmean(signal)
    std = np.nanstd(signal)
    if not np.isfinite(mean):
        mean = 0.0
    signal = np.where(np.isfinite(signal), signal, mean)
    if std == 0 or not np.isfinite(std):
        return (signal - mean).astype(np.float32)
    return ((signal - mean) / std).astype(np.float32)


def _lowpass_filter(signal: np.ndarray, sample_rate: float, target_rate: int = RESAMPLE_RATE) -> np.ndarray:
    nyquist = sample_rate / 2.0
    cutoff = min(target_rate / 2.0, nyquist * 0.99)
    normalized_cutoff = cutoff / nyquist
    if normalized_cutoff <= 0.0 or normalized_cutoff >= 1.0:
        return signal
    b, a = butter(4, normalized_cutoff, btype="low", analog=False)
    return filtfilt(b, a, signal)


def read_edf_to_hdf5(
    edf_path: Path,
    hdf5_path: Path,
    resample_rate: int = RESAMPLE_RATE,
) -> Dict[str, Any]:
    """Read an EDF/EDF+ file, resample to 128 Hz, standardize, and save to HDF5."""
    signals: List[np.ndarray] = []
    sample_rates: List[float] = []
    channel_names: List[str] = []

    try:
        import mne

        mne.set_log_level("ERROR")
        raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
        sfreq = float(raw.info["sfreq"])
        for ch_name in raw.ch_names:
            signals.append(raw.get_data(picks=[ch_name])[0])
            sample_rates.append(sfreq)
            channel_names.append(str(ch_name))
    except Exception as mne_err:
        try:
            import pyedflib

            with pyedflib.EdfReader(str(edf_path)) as edf:
                n = edf.signals_in_file
                for i in range(n):
                    signals.append(edf.readSignal(i))
                    sample_rates.append(float(edf.getSampleFrequency(i)))
                    channel_names.append(str(edf.getLabel(i)).strip())
        except Exception as pyedf_err:
            raise RuntimeError(
                f"Failed to read EDF file '{edf_path.name}'. MNE error: {mne_err}; pyedflib error: {pyedf_err}"
            ) from pyedf_err

    if not signals:
        raise ValueError(f"No signal channels found in '{edf_path.name}'.")

    resampled_signals: List[np.ndarray] = []
    kept_names: List[str] = []
    duration_sec = 0.0

    for sig, rate, name in zip(signals, sample_rates, channel_names):
        if rate <= 0 or len(sig) == 0:
            continue
        dur = len(sig) / rate
        duration_sec = max(duration_sec, dur)
        new_count = int(dur * resample_rate)
        if new_count <= 0:
            continue

        sig_work = np.asarray(sig, dtype=np.float64)
        if rate > resample_rate:
            try:
                sig_work = _lowpass_filter(sig_work, rate, resample_rate)
            except Exception:
                pass

        orig_t = np.linspace(0.0, dur, num=len(sig_work), endpoint=False)
        new_t = np.linspace(0.0, dur, num=new_count, endpoint=False)
        resampled = np.interp(new_t, orig_t, sig_work)
        standardized = _safe_standardize(resampled)
        if np.isnan(standardized).any():
            continue
        resampled_signals.append(standardized)
        kept_names.append(name)

    if not resampled_signals:
        raise ValueError(f"All channels in '{edf_path.name}' produced invalid/NaN signals.")

    samples_per_chunk = 5 * 60 * resample_rate
    hdf5_path.parent.mkdir(parents=True, exist_ok=True)
    saved_names: List[str] = []
    with h5py.File(str(hdf5_path), "w") as hdf:
        for sig, name in zip(resampled_signals, kept_names):
            ds_name = name
            idx = 1
            while ds_name in hdf:
                ds_name = f"{name}_{idx}"
                idx += 1
            chunk_len = min(samples_per_chunk, len(sig))
            hdf.create_dataset(
                ds_name,
                data=sig,
                dtype="float16",
                chunks=(chunk_len,),
                compression="gzip",
            )
            saved_names.append(ds_name)

    return {
        "duration_sec": float(duration_sec),
        "num_channels": len(saved_names),
        "channels": saved_names,
        "resample_rate": resample_rate,
    }


def map_channels_to_modalities(
    channel_names: List[str],
    channel_groups: Dict[str, List[str]],
    custom_overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Map HDF5 dataset names to BAS, RESP, EKG, EMG modalities."""
    exact_sets = {m: set(channel_groups.get(m, [])) for m in MODALITIES}
    lower_sets = {
        m: {c.strip().lower() for c in channel_groups.get(m, [])}
        for m in MODALITIES
    }
    overrides = custom_overrides or {}

    modality_to_channels: Dict[str, List[str]] = {m: [] for m in MODALITIES}
    unmapped: List[str] = []

    for ch in channel_names:
        if ch in overrides and overrides[ch] in MODALITIES:
            modality_to_channels[overrides[ch]].append(ch)
            continue

        matched = False
        for m in MODALITIES:
            if ch in exact_sets[m]:
                modality_to_channels[m].append(ch)
                matched = True
        if not matched:
            ch_norm = ch.strip().lower()
            for m in MODALITIES:
                if ch_norm in lower_sets[m]:
                    modality_to_channels[m].append(ch)
                    matched = True
        if not matched:
            unmapped.append(ch)

    return {
        "modality_to_channels": modality_to_channels,
        "unmapped_channels": unmapped,
        "present_modalities": [m for m in MODALITIES if len(modality_to_channels[m]) > 0],
        "missing_modalities": [m for m in MODALITIES if len(modality_to_channels[m]) == 0],
    }


class SleepFMEngine:
    """Lazy-loaded, thread-safe SleepFM model runner for CPU and CUDA."""

    def __init__(self, repo_root: Path = REPO_ROOT):
        self.repo_root = Path(repo_root)
        self.sleepfm_dir = self.repo_root / "sleepfm"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()

        with open(self.sleepfm_dir / "configs" / "channel_groups.json", "r", encoding="utf-8") as f:
            self.channel_groups: Dict[str, List[str]] = json.load(f)

        self.label_mapping_df = pd.read_csv(self.sleepfm_dir / "configs" / "label_mapping.csv")

        self._base_model: Optional[SetTransformer] = None
        self._base_config: Optional[Dict[str, Any]] = None
        self._staging_model: Optional[SleepEventLSTMClassifier] = None
        self._staging_config: Optional[Dict[str, Any]] = None
        self._diagnosis_model: Optional[DiagnosisFinetuneFullLSTMCOXPHWithDemo] = None
        self._diagnosis_config: Optional[Dict[str, Any]] = None

    def get_system_info(self) -> Dict[str, Any]:
        ckpt_dir = self.sleepfm_dir / "checkpoints"
        return {
            "device": str(self.device),
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_version": torch.__version__,
            "checkpoints": {
                "model_base": (ckpt_dir / "model_base" / "best.pt").is_file(),
                "model_sleep_staging": (ckpt_dir / "model_sleep_staging" / "best.pth").is_file(),
                "model_diagnosis": (ckpt_dir / "model_diagnosis" / "best.pth").is_file(),
            },
            "demo_edf_available": (self.repo_root / "notebooks" / "demo_data" / "demo_psg.edf").is_file(),
            "num_phenotypes": int(len(self.label_mapping_df)),
        }

    def _load_base_model(self) -> Tuple[SetTransformer, Dict[str, Any]]:
        if self._base_model is not None and self._base_config is not None:
            return self._base_model, self._base_config

        model_dir = self.sleepfm_dir / "checkpoints" / "model_base"
        with open(model_dir / "config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

        model = SetTransformer(
            in_channels=cfg["in_channels"],
            patch_size=cfg["patch_size"],
            embed_dim=cfg["embed_dim"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            pooling_head=cfg["pooling_head"],
            dropout=0.0,
        )
        ckpt = _safe_torch_load(model_dir / "best.pt", self.device)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(_strip_module_prefix(state_dict))
        model.to(self.device)
        model.eval()

        self._base_model = model
        self._base_config = cfg
        return model, cfg

    def _load_staging_model(self) -> Tuple[SleepEventLSTMClassifier, Dict[str, Any]]:
        if self._staging_model is not None and self._staging_config is not None:
            return self._staging_model, self._staging_config

        model_dir = self.sleepfm_dir / "checkpoints" / "model_sleep_staging"
        with open(model_dir / "config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

        params = dict(cfg["model_params"])
        params["dropout"] = 0.0
        model = SleepEventLSTMClassifier(**params)
        ckpt = _safe_torch_load(model_dir / "best.pth", self.device)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(_strip_module_prefix(state_dict))
        model.to(self.device)
        model.eval()

        self._staging_model = model
        self._staging_config = cfg
        return model, cfg

    def _load_diagnosis_model(self) -> Tuple[DiagnosisFinetuneFullLSTMCOXPHWithDemo, Dict[str, Any]]:
        if self._diagnosis_model is not None and self._diagnosis_config is not None:
            return self._diagnosis_model, self._diagnosis_config

        model_dir = self.sleepfm_dir / "checkpoints" / "model_diagnosis"
        with open(model_dir / "config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

        params = dict(cfg["model_params"])
        params["dropout"] = 0.0
        model = DiagnosisFinetuneFullLSTMCOXPHWithDemo(**params)
        ckpt = _safe_torch_load(model_dir / "best.pth", self.device)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(_strip_module_prefix(state_dict))
        model.to(self.device)
        model.eval()

        self._diagnosis_model = model
        self._diagnosis_config = cfg
        return model, cfg

    def _generate_embeddings(
        self,
        hdf5_path: Path,
        modality_to_channels: Dict[str, List[str]],
        out_5s_path: Path,
        out_5m_path: Path,
        batch_size: int = 8,
        progress: Optional[ProgressCallback] = None,
    ) -> Dict[str, Any]:
        model, cfg = self._load_base_model()
        samples_per_chunk = cfg["sampling_duration"] * 60 * cfg["sampling_freq"]
        embed_dim = cfg["embed_dim"]

        present_modalities = [m for m in MODALITIES if modality_to_channels[m]]
        if not present_modalities:
            raise ValueError(
                "None of the channels in this recording matched SleepFM's channel_groups.json "
                "(BAS, RESP, EKG, EMG). Check channel names or provide channel overrides."
            )

        with h5py.File(str(hdf5_path), "r") as hf:
            first_ch = modality_to_channels[present_modalities[0]][0]
            num_samples = int(hf[first_ch].shape[0])
            num_chunks = num_samples // samples_per_chunk
            if num_chunks == 0:
                raise ValueError(
                    f"Recording is shorter than 5 minutes ({num_samples / RESAMPLE_RATE:.1f}s). "
                    "SleepFM requires at least 5 minutes (300 seconds) of PSG data."
                )

            modality_5s: Dict[str, List[np.ndarray]] = {m: [] for m in present_modalities}
            modality_5m: Dict[str, List[np.ndarray]] = {m: [] for m in present_modalities}

            chunk_starts = list(range(0, num_chunks * samples_per_chunk, samples_per_chunk))
            total_batches = (len(chunk_starts) + batch_size - 1) // batch_size

            with torch.no_grad():
                for b_idx, start_i in enumerate(range(0, len(chunk_starts), batch_size)):
                    batch_starts = chunk_starts[start_i : start_i + batch_size]
                    bsz = len(batch_starts)

                    for m in present_modalities:
                        ch_list = modality_to_channels[m]
                        c_count = len(ch_list)
                        arr = np.zeros((bsz, c_count, samples_per_chunk), dtype=np.float32)
                        for j, cs in enumerate(batch_starts):
                            for ci, ds_name in enumerate(ch_list):
                                seg = hf[ds_name][cs : cs + samples_per_chunk]
                                arr[j, ci, : len(seg)] = seg

                        x = torch.from_numpy(arr).to(self.device, dtype=torch.float32)
                        mask = torch.zeros((bsz, c_count), dtype=torch.bool, device=self.device)
                        emb_5m, emb_5s = model(x, mask)
                        modality_5m[m].append(emb_5m.cpu().numpy())  # (bsz, 128)
                        modality_5s[m].append(emb_5s.cpu().numpy())  # (bsz, 60, 128)

                    if progress:
                        frac = (b_idx + 1) / max(total_batches, 1)
                        progress(
                            "embeddings",
                            0.20 + 0.45 * frac,
                            f"Extracting SleepFM embeddings (batch {b_idx + 1}/{total_batches}, {num_chunks} x 5-min chunks)...",
                        )

        emb_5s_arrays: Dict[str, np.ndarray] = {}
        emb_5m_arrays: Dict[str, np.ndarray] = {}

        out_5s_path.parent.mkdir(parents=True, exist_ok=True)
        out_5m_path.parent.mkdir(parents=True, exist_ok=True)

        with h5py.File(str(out_5s_path), "w") as f5s, h5py.File(str(out_5m_path), "w") as f5m:
            for m in present_modalities:
                arr_5s = np.concatenate(modality_5s[m], axis=0).reshape(-1, embed_dim)
                arr_5m = np.concatenate(modality_5m[m], axis=0).reshape(-1, embed_dim)
                emb_5s_arrays[m] = arr_5s
                emb_5m_arrays[m] = arr_5m
                f5s.create_dataset(m, data=arr_5s, dtype="float32")
                f5m.create_dataset(m, data=arr_5m, dtype="float32")

        return {
            "num_chunks": int(num_chunks),
            "num_5s_epochs": int(num_chunks * EPOCHS_PER_CHUNK),
            "analyzed_duration_sec": float(num_chunks * CHUNK_MINUTES * 60),
            "present_modalities": present_modalities,
            "emb_5s": emb_5s_arrays,
            "emb_5m": emb_5m_arrays,
        }

    def _run_sleep_staging(
        self,
        emb_5s: Dict[str, np.ndarray],
        present_modalities: List[str],
    ) -> Dict[str, Any]:
        model, cfg = self._load_staging_model()
        max_channels = int(cfg["max_channels"])
        max_seq_len = cfg["model_params"]["max_seq_length"]

        x_list = [emb_5s[m] for m in MODALITIES if m in present_modalities]
        x_np = np.stack(x_list, axis=0)  # (C, S, E)
        c, s, e = x_np.shape
        c_use = min(c, max_channels)
        s_use = min(s, max_seq_len) if max_seq_len is not None else s

        padded_x = torch.zeros((1, max_channels, s_use, e), dtype=torch.float32, device=self.device)
        mask = torch.ones((1, max_channels, s_use), dtype=torch.float32, device=self.device)
        padded_x[0, :c_use, :s_use, :] = torch.from_numpy(x_np[:c_use, :s_use, :]).to(self.device)
        mask[0, :c_use, :s_use] = 0.0

        with torch.no_grad():
            logits, _ = model(padded_x, mask)
            probs = torch.softmax(logits, dim=-1)[0, :s_use, :].cpu().numpy()  # (S, 5)

        preds_5s = np.argmax(probs, axis=-1)  # (S,)

        # Build 30-second standard PSG epochs by averaging probabilities across 6 x 5-sec windows
        n_30s = len(preds_5s) // 6
        if n_30s > 0:
            probs_30s = probs[: n_30s * 6].reshape(n_30s, 6, 5).mean(axis=1)
            preds_30s = np.argmax(probs_30s, axis=-1)
        else:
            probs_30s = probs
            preds_30s = preds_5s

        # Clinical sleep summary metrics (computed on 30-sec epochs, or 5-sec if very short)
        epoch_sec = 30.0 if n_30s > 0 else 5.0
        stages_for_metrics = preds_30s if n_30s > 0 else preds_5s
        total_epochs = len(stages_for_metrics)
        trt_min = (total_epochs * epoch_sec) / 60.0

        sleep_indices = np.where(stages_for_metrics > 0)[0]
        tst_epochs = int(len(sleep_indices))
        tst_min = (tst_epochs * epoch_sec) / 60.0
        sleep_efficiency = (tst_min / trt_min * 100.0) if trt_min > 0 else 0.0

        if len(sleep_indices) > 0:
            first_sleep = int(sleep_indices[0])
            last_sleep = int(sleep_indices[-1])
            sol_min = (first_sleep * epoch_sec) / 60.0
            waso_epochs = int(np.sum(stages_for_metrics[first_sleep : last_sleep + 1] == 0))
            waso_min = (waso_epochs * epoch_sec) / 60.0
        else:
            sol_min = trt_min
            waso_min = 0.0

        rem_indices = np.where(stages_for_metrics == 4)[0]
        rem_latency_min: Optional[float] = None
        if len(sleep_indices) > 0 and len(rem_indices) > 0:
            rem_after_sleep = rem_indices[rem_indices >= sleep_indices[0]]
            if len(rem_after_sleep) > 0:
                rem_latency_min = float(((int(rem_after_sleep[0]) - int(sleep_indices[0])) * epoch_sec) / 60.0)

        stage_minutes: Dict[str, float] = {}
        stage_pct_trt: Dict[str, float] = {}
        stage_pct_tst: Dict[str, float] = {}
        for idx, name in enumerate(STAGE_LABELS):
            mins = float(np.sum(stages_for_metrics == idx) * epoch_sec / 60.0)
            stage_minutes[name] = round(mins, 2)
            stage_pct_trt[name] = round((mins / trt_min * 100.0) if trt_min > 0 else 0.0, 2)
            if idx == 0:
                stage_pct_tst[name] = 0.0
            else:
                stage_pct_tst[name] = round((mins / tst_min * 100.0) if tst_min > 0 else 0.0, 2)

        transitions = int(np.sum(stages_for_metrics[1:] != stages_for_metrics[:-1])) if total_epochs > 1 else 0

        metrics = {
            "total_recording_time_min": round(trt_min, 2),
            "total_sleep_time_min": round(tst_min, 2),
            "sleep_efficiency_pct": round(sleep_efficiency, 2),
            "sleep_onset_latency_min": round(sol_min, 2),
            "waso_min": round(waso_min, 2),
            "rem_latency_min": round(rem_latency_min, 2) if rem_latency_min is not None else None,
            "stage_transitions": transitions,
            "num_5s_epochs": int(len(preds_5s)),
            "num_30s_epochs": int(n_30s),
            "stage_minutes": stage_minutes,
            "stage_pct_trt": stage_pct_trt,
            "stage_pct_tst": stage_pct_tst,
        }

        return {
            "preds_5s": preds_5s,
            "probs_5s": probs,
            "preds_30s": preds_30s,
            "probs_30s": probs_30s,
            "metrics": metrics,
        }

    def _run_disease_prediction(
        self,
        emb_5s: Dict[str, np.ndarray],
        present_modalities: List[str],
        age_years: float = 55.0,
        sex: str = "female",
    ) -> Dict[str, Any]:
        model, cfg = self._load_diagnosis_model()
        max_channels = int(cfg["max_channels"])
        max_seq_len = cfg["model_params"]["max_seq_length"]

        x_list = [emb_5s[m] for m in MODALITIES if m in present_modalities]
        x_np = np.stack(x_list, axis=0)  # (C, S, E)
        c, s, e = x_np.shape
        c_use = min(c, max_channels)
        seq_len_target = max_seq_len if max_seq_len is not None else s
        s_use = min(s, seq_len_target)

        padded_x = torch.zeros((1, max_channels, seq_len_target, e), dtype=torch.float32, device=self.device)
        mask = torch.ones((1, max_channels, seq_len_target), dtype=torch.float32, device=self.device)
        padded_x[0, :c_use, :s_use, :] = torch.from_numpy(x_np[:c_use, :s_use, :]).to(self.device)
        mask[0, :c_use, :s_use] = 0.0

        # Normalize age into [0, 1] if given in years (> 1.0); pass through if already normalized
        age_norm = float(age_years) / 100.0 if float(age_years) > 1.0 else float(age_years)
        age_norm = float(np.clip(age_norm, 0.0, 1.2))
        sex_str = str(sex).strip().lower()
        gender_val = 1.0 if sex_str in {"1", "m", "male"} else 0.0
        demo_tensor = torch.tensor([[age_norm, gender_val]], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            hazards = model(padded_x, mask, demo_tensor)[0].cpu().numpy()  # (1065,)

        df = self.label_mapping_df.copy()
        df["log_hazard"] = hazards.astype(float)
        # Rank percentile within the 1,065 conditions for quick visual reference
        df["rank"] = df["log_hazard"].rank(ascending=False, method="min").astype(int)
        df_sorted = df.sort_values("log_hazard", ascending=False).reset_index(drop=True)

        return {
            "age_input": float(age_years),
            "age_normalized": round(age_norm, 4),
            "sex": "male" if gender_val == 1.0 else "female",
            "table": df_sorted,
            "raw_table": df,
        }

    def analyze_file(
        self,
        input_path: Path,
        output_dir: Path,
        subject_id: Optional[str] = None,
        age_years: float = 55.0,
        sex: str = "female",
        run_sleep_staging: bool = True,
        run_disease_prediction: bool = True,
        keep_embeddings: bool = True,
        channel_overrides: Optional[Dict[str, str]] = None,
        progress: Optional[ProgressCallback] = None,
    ) -> Dict[str, Any]:
        """Run the full SleepFM pipeline on a single .edf or .hdf5 recording."""
        t0 = time.time()
        input_path = Path(input_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        subject_id = subject_id or input_path.stem

        suffix = input_path.suffix.lower()
        temp_hdf5: Optional[Path] = None

        if suffix == ".edf":
            if progress:
                progress("preprocessing", 0.05, f"Reading and resampling EDF '{input_path.name}' to 128 Hz...")
            temp_hdf5 = output_dir / f"{subject_id}_preprocessed.hdf5"
            pre_info = read_edf_to_hdf5(input_path, temp_hdf5, resample_rate=RESAMPLE_RATE)
            hdf5_path = temp_hdf5
        elif suffix in {".hdf5", ".h5"}:
            if progress:
                progress("preprocessing", 0.10, f"Inspecting HDF5 recording '{input_path.name}'...")
            hdf5_path = input_path
            with h5py.File(str(hdf5_path), "r") as hf:
                ch_names = [k for k in hf.keys() if isinstance(hf[k], h5py.Dataset)]
                dur = float(hf[ch_names[0]].shape[0] / RESAMPLE_RATE) if ch_names else 0.0
            pre_info = {
                "duration_sec": dur,
                "num_channels": len(ch_names),
                "channels": ch_names,
                "resample_rate": RESAMPLE_RATE,
            }
        else:
            raise ValueError(f"Unsupported file type '{input_path.suffix}'. Upload .edf or .hdf5 files.")

        channel_map = map_channels_to_modalities(
            pre_info["channels"],
            self.channel_groups,
            custom_overrides=channel_overrides,
        )

        emb_5s_path = output_dir / f"{subject_id}_embeddings_5s.hdf5"
        emb_5m_path = output_dir / f"{subject_id}_embeddings_5min.hdf5"

        with self._lock:
            if progress:
                progress("embeddings", 0.20, "Loading SleepFM base model and generating embeddings...")
            emb_info = self._generate_embeddings(
                hdf5_path=hdf5_path,
                modality_to_channels=channel_map["modality_to_channels"],
                out_5s_path=emb_5s_path,
                out_5m_path=emb_5m_path,
                progress=progress,
            )

            staging_result: Optional[Dict[str, Any]] = None
            if run_sleep_staging:
                if progress:
                    progress("sleep_staging", 0.72, "Running SleepFM sleep staging model...")
                staging_result = self._run_sleep_staging(
                    emb_5s=emb_info["emb_5s"],
                    present_modalities=emb_info["present_modalities"],
                )

            diagnosis_result: Optional[Dict[str, Any]] = None
            if run_disease_prediction:
                if progress:
                    progress("disease_prediction", 0.86, "Running SleepFM disease risk prediction (1,065 phenotypes)...")
                diagnosis_result = self._run_disease_prediction(
                    emb_5s=emb_info["emb_5s"],
                    present_modalities=emb_info["present_modalities"],
                    age_years=age_years,
                    sex=sex,
                )

        # Clean up temporary preprocessed HDF5 if created from EDF
        if temp_hdf5 is not None and temp_hdf5.exists():
            try:
                temp_hdf5.unlink()
            except OSError:
                pass

        downloads: Dict[str, str] = {}
        if keep_embeddings:
            downloads["embeddings_5s_hdf5"] = emb_5s_path.name
            downloads["embeddings_5min_hdf5"] = emb_5m_path.name
        else:
            for p in (emb_5s_path, emb_5m_path):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

        staging_payload: Optional[Dict[str, Any]] = None
        if staging_result is not None:
            # Save 5-second CSV
            n5 = len(staging_result["preds_5s"])
            df_5s = pd.DataFrame(
                {
                    "subject_id": subject_id,
                    "epoch_index": np.arange(n5),
                    "start_sec": np.arange(n5) * 5,
                    "end_sec": (np.arange(n5) + 1) * 5,
                    "stage_id": staging_result["preds_5s"],
                    "stage_label": [STAGE_LABELS[int(i)] for i in staging_result["preds_5s"]],
                    "prob_wake": np.round(staging_result["probs_5s"][:, 0], 5),
                    "prob_n1": np.round(staging_result["probs_5s"][:, 1], 5),
                    "prob_n2": np.round(staging_result["probs_5s"][:, 2], 5),
                    "prob_n3": np.round(staging_result["probs_5s"][:, 3], 5),
                    "prob_rem": np.round(staging_result["probs_5s"][:, 4], 5),
                }
            )
            f_5s = output_dir / f"{subject_id}_sleep_staging_5s.csv"
            df_5s.to_csv(f_5s, index=False)
            downloads["sleep_staging_5s_csv"] = f_5s.name

            # Save 30-second CSV
            n30 = len(staging_result["preds_30s"])
            df_30s = pd.DataFrame(
                {
                    "subject_id": subject_id,
                    "epoch_index": np.arange(n30),
                    "start_sec": np.arange(n30) * 30,
                    "end_sec": (np.arange(n30) + 1) * 30,
                    "stage_id": staging_result["preds_30s"],
                    "stage_label": [STAGE_LABELS[int(i)] for i in staging_result["preds_30s"]],
                    "prob_wake": np.round(staging_result["probs_30s"][:, 0], 5),
                    "prob_n1": np.round(staging_result["probs_30s"][:, 1], 5),
                    "prob_n2": np.round(staging_result["probs_30s"][:, 2], 5),
                    "prob_n3": np.round(staging_result["probs_30s"][:, 3], 5),
                    "prob_rem": np.round(staging_result["probs_30s"][:, 4], 5),
                }
            )
            f_30s = output_dir / f"{subject_id}_sleep_staging_30s.csv"
            df_30s.to_csv(f_30s, index=False)
            downloads["sleep_staging_30s_csv"] = f_30s.name

            staging_payload = {
                "metrics": staging_result["metrics"],
                "epochs_30s": {
                    "stage_ids": [int(x) for x in staging_result["preds_30s"].tolist()],
                    "probs": np.round(staging_result["probs_30s"], 4).tolist(),
                },
            }

        diagnosis_payload: Optional[Dict[str, Any]] = None
        if diagnosis_result is not None:
            df_diag = diagnosis_result["table"].copy()
            df_diag.insert(0, "subject_id", subject_id)
            f_diag = output_dir / f"{subject_id}_disease_predictions.csv"
            df_diag.to_csv(f_diag, index=False)
            downloads["disease_predictions_csv"] = f_diag.name

            all_rows = [
                {
                    "rank": int(r.rank),
                    "label_idx": int(r.label_idx),
                    "phecode": str(r.phecode),
                    "phenotype": str(r.phenotype),
                    "log_hazard": round(float(r.log_hazard), 4),
                }
                for r in diagnosis_result["table"].itertuples(index=False)
            ]
            diagnosis_payload = {
                "age_input": diagnosis_result["age_input"],
                "age_normalized": diagnosis_result["age_normalized"],
                "sex": diagnosis_result["sex"],
                "num_conditions": len(all_rows),
                "top_25": all_rows[:25],
                "all_conditions": all_rows,
            }

        elapsed = round(time.time() - t0, 2)
        summary = {
            "subject_id": subject_id,
            "source_filename": input_path.name,
            "device": str(self.device),
            "elapsed_sec": elapsed,
            "recording": {
                "duration_sec": round(pre_info["duration_sec"], 2),
                "analyzed_duration_sec": round(emb_info["analyzed_duration_sec"], 2),
                "num_5min_chunks": emb_info["num_chunks"],
                "num_5s_epochs": emb_info["num_5s_epochs"],
                "num_channels": pre_info["num_channels"],
                "channels": pre_info["channels"],
                "modality_to_channels": channel_map["modality_to_channels"],
                "present_modalities": channel_map["present_modalities"],
                "missing_modalities": channel_map["missing_modalities"],
                "unmapped_channels": channel_map["unmapped_channels"],
            },
            "sleep_staging": staging_payload,
            "disease_prediction": diagnosis_payload,
            "downloads": downloads,
        }

        summary_path = output_dir / f"{subject_id}_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        downloads["summary_json"] = summary_path.name

        # Create a ZIP bundle for one-click download
        zip_path = output_dir / f"{subject_id}_sleepfm_results.zip"
        with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for key, fname in downloads.items():
                fpath = output_dir / fname
                if fpath.is_file():
                    zf.write(str(fpath), arcname=fname)
        downloads["results_zip"] = zip_path.name

        # Rewrite summary JSON with zip included
        summary["downloads"] = downloads
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        if progress:
            progress("done", 1.0, f"Completed analysis for {subject_id} in {elapsed}s.")
        return summary


def build_batch_dataset(
    batch_dir: Path,
    results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-recording outputs into cohort-level CSV datasets and a ZIP bundle."""
    summary_rows: List[Dict[str, Any]] = []
    hazard_rows: List[Dict[str, Any]] = []
    stage_30s_frames: List[pd.DataFrame] = []

    for res in results:
        sid = res["subject_id"]
        rec = res.get("recording", {})
        row: Dict[str, Any] = {
            "subject_id": sid,
            "source_filename": res.get("source_filename", ""),
            "status": res.get("status", "ok"),
            "error": res.get("error", ""),
            "duration_min": round(rec.get("duration_sec", 0.0) / 60.0, 2) if rec else None,
            "analyzed_min": round(rec.get("analyzed_duration_sec", 0.0) / 60.0, 2) if rec else None,
            "present_modalities": ",".join(rec.get("present_modalities", [])),
            "missing_modalities": ",".join(rec.get("missing_modalities", [])),
            "elapsed_sec": res.get("elapsed_sec"),
        }

        st = res.get("sleep_staging")
        if st and st.get("metrics"):
            m = st["metrics"]
            row.update(
                {
                    "trt_min": m["total_recording_time_min"],
                    "tst_min": m["total_sleep_time_min"],
                    "sleep_efficiency_pct": m["sleep_efficiency_pct"],
                    "sol_min": m["sleep_onset_latency_min"],
                    "waso_min": m["waso_min"],
                    "rem_latency_min": m["rem_latency_min"],
                    "stage_transitions": m["stage_transitions"],
                    "wake_min": m["stage_minutes"]["Wake"],
                    "n1_min": m["stage_minutes"]["N1"],
                    "n2_min": m["stage_minutes"]["N2"],
                    "n3_min": m["stage_minutes"]["N3"],
                    "rem_min": m["stage_minutes"]["REM"],
                    "n1_pct_tst": m["stage_pct_tst"]["N1"],
                    "n2_pct_tst": m["stage_pct_tst"]["N2"],
                    "n3_pct_tst": m["stage_pct_tst"]["N3"],
                    "rem_pct_tst": m["stage_pct_tst"]["REM"],
                }
            )
            # Load 30s CSV if present
            f30 = res.get("_sub_dir")
            if f30 and res.get("downloads", {}).get("sleep_staging_30s_csv"):
                p30 = Path(f30) / res["downloads"]["sleep_staging_30s_csv"]
                if p30.is_file():
                    stage_30s_frames.append(pd.read_csv(p30))

        diag = res.get("disease_prediction")
        if diag and diag.get("all_conditions"):
            row["age_input"] = diag.get("age_input")
            row["sex"] = diag.get("sex")
            top5 = diag.get("top_25", [])[:5]
            row["top_5_phenotypes"] = "; ".join(
                f"{c['phenotype']} ({c['log_hazard']:.2f})" for c in top5
            )
            h_row: Dict[str, Any] = {
                "subject_id": sid,
                "age_input": diag.get("age_input"),
                "sex": diag.get("sex"),
            }
            for c in diag["all_conditions"]:
                col_name = f"phecode_{c['phecode']}__{c['phenotype']}"
                h_row[col_name] = c["log_hazard"]
            hazard_rows.append(h_row)

        summary_rows.append(row)

    downloads: Dict[str, str] = {}

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = batch_dir / "batch_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    downloads["batch_summary_csv"] = summary_csv.name

    if hazard_rows:
        hazards_df = pd.DataFrame(hazard_rows)
        hazards_csv = batch_dir / "batch_disease_hazards.csv"
        hazards_df.to_csv(hazards_csv, index=False)
        downloads["batch_disease_hazards_csv"] = hazards_csv.name

    if stage_30s_frames:
        stages_df = pd.concat(stage_30s_frames, ignore_index=True)
        stages_csv = batch_dir / "batch_sleep_stages_30s.csv"
        stages_df.to_csv(stages_csv, index=False)
        downloads["batch_sleep_stages_30s_csv"] = stages_csv.name

    zip_path = batch_dir / "sleepfm_batch_dataset.zip"
    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in downloads.values():
            fpath = batch_dir / fname
            if fpath.is_file():
                zf.write(str(fpath), arcname=fname)
        # Include per-subject CSVs and summaries
        for res in results:
            sub_dir = res.get("_sub_dir")
            if not sub_dir:
                continue
            sub_path = Path(sub_dir)
            sid = res["subject_id"]
            for key, fname in res.get("downloads", {}).items():
                if key == "results_zip":
                    continue
                fpath = sub_path / fname
                if fpath.is_file():
                    zf.write(str(fpath), arcname=f"recordings/{sid}/{fname}")
    downloads["batch_dataset_zip"] = zip_path.name

    return {
        "rows": summary_rows,
        "downloads": downloads,
    }
