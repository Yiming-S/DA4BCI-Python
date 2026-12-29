"""Turn motor imagery recordings into one covariance file per participant.

Every trial is band-passed to 8-35 Hz, cut to the first three seconds of
imagery and resampled to 128 Hz. All later features derive from the sample
covariance in microvolts squared. The script never downloads data. MOABB may
move files inside the folder it reads, so point it at links, not at originals.
"""
import argparse
import os
import pickle
import re
from pathlib import Path

import numpy as np

BAND, SECONDS, RATE = (8.0, 35.0), 3.0, 128.0
SAMPLES = int(SECONDS * RATE)
# Montages with more than 22 named electrodes keep these positions.
MOTOR = ("FC5 FC3 FC1 FCZ FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6 "
         "CP5 CP3 CP1 CPZ CP2 CP4 CP6").split()
DATASETS = {"BNCI2014_001": 9, "BNCI2014_004": 9, "Zhou2016": 4, "Zhou2020": 20,
            "Kumar2024": 18, "Ma2020": 25, "Ma2022": 25, "Yang2025": 51, "Stieger2021": 62}


def quiet():
    import logging
    import warnings
    import mne
    warnings.filterwarnings("ignore")
    mne.set_log_level("ERROR")
    for name in ("moabb", "moabb.datasets", "moabb.paradigms"):
        logging.getLogger(name).setLevel(logging.ERROR)
    import pooch
    retrieve = pooch.retrieve

    def local_only(url, known_hash, fname=None, path=None, **kwargs):
        if fname is None or path is None or not (Path(path) / fname).is_file():
            raise RuntimeError(f"Missing recording, downloads are disabled: {path}/{fname}")
        return retrieve(url, known_hash, fname=fname, path=path, **kwargs)
    pooch.retrieve = local_only
    return mne


def from_moabb(name, subject):
    """Sessions of a dataset that MOABB can read from its own folder layout."""
    import moabb.datasets as datasets
    from moabb.paradigms import LeftRightImagery
    paradigm = LeftRightImagery(fmin=BAND[0], fmax=BAND[1], tmin=0, tmax=SECONDS, resample=RATE)
    epochs, labels, meta = paradigm.get_data(getattr(datasets, name)(), [subject], return_epochs=True)
    order = sorted(meta["session"].unique(), key=lambda s: int(re.search(r"\d+", str(s)).group()))
    data = epochs.get_data(copy=False) * 1e6
    return [(data[(meta["session"] == s).to_numpy()], (labels[meta["session"] == s] == "right_hand").astype(int))
            for s in order], list(epochs.ch_names)


def from_cache(folder, name, subject):
    """Epochs written earlier with the same band, window and rate."""
    path = Path(folder) / f"{name}_S{subject}_rs128_v2_8-35Hz_0-3s_62eeg.pkl"
    with open(path, "rb") as stream:
        sessions = pickle.load(stream)
    unit = 1e6 if name == "Ma2020" else 1.0  # the Ma2020 reader kept volts
    for s in sessions:
        assert tuple(s["band_hz"]) == BAND and tuple(s["analysis_window_s"]) == (0.0, SECONDS)
        assert s["sfreq"] == RATE and s["X"].shape[2] == SAMPLES
    return [(s["X"].astype(float) * unit, np.asarray(s["y"])) for s in sessions], sessions[0].get("ch_names")


def read_ma2022(path):
    """Channel names and microvolt data of one Ma2022 file.

    Nine files leave the amplitude range of one channel blank (A2, F3 or T6),
    which generic readers reject. Those channels become NaN and are not used.
    """
    with open(path, "rb") as stream:
        head = stream.read(256)
        n = int(head[252:256])
        fields = stream.read(256 * n)
        raw = np.frombuffer(stream.read(), "<i2").reshape(-1, n, 250)
    names = [fields[16 * i:16 * i + 16].decode("latin1").strip() for i in range(n)]

    def numbers(offset):
        cells = [fields[offset * n + 8 * i:offset * n + 8 * i + 8].decode("latin1").strip() for i in range(n)]
        return np.array([float(c) if c else np.nan for c in cells])
    low, high, dlow, dhigh = (numbers(offset) for offset in (104, 112, 120, 128))
    gain = (high - low) / (dhigh - dlow)
    data = raw.transpose(1, 0, 2).reshape(n, -1)
    return names, (data - dlow[:, None]) * gain[:, None] + low[:, None]


def from_ma2022(root, subject, mne):
    """The figshare release stores filtered four-second trials back to back."""
    sessions = []
    for session in range(1, 6):
        stem = f"{root}/sub-{subject:03d}/sub-{subject:03d}_ses-{session:02d}_task_motorimagery"
        names, data = read_ma2022(stem + "_eeg.edf")
        rows = [line.split("\t") for line in Path(stem + "_events.tsv").read_text().splitlines()]
        kinds = [r[2].strip() for r in rows if r[2].strip() in ("left", "right")]
        trials = data.reshape(len(names), -1, 1000).transpose(1, 0, 2)
        assert len(kinds) == len(trials)
        used = [i for i, n in enumerate(names) if n.upper() in MOTOR]
        trials = mne.filter.filter_data(trials[:, used], 250.0, *BAND)
        trials = mne.filter.resample(trials, up=RATE, down=250.0)[:, :, :SAMPLES]
        sessions.append((trials, np.array([k == "right" for k in kinds], int)))
    return sessions, [names[i] for i in used]


def from_ma2020(root, subject, mne):
    """Fifteen blocks per participant. Annotation 1 is the right hand, 2 the right elbow."""
    sessions = []
    for path in sorted(Path(root, f"sub-{subject:03d}").glob("*motorimagery*.cnt")):
        raw = mne.io.read_raw_cnt(path, preload=True)
        names = {c.upper(): c for c in raw.ch_names}
        raw.pick([names[c] for c in MOTOR]).reorder_channels([names[c] for c in MOTOR])
        raw.filter(*BAND)
        raw.resample(RATE)
        events, codes = mne.events_from_annotations(raw)
        epochs = mne.Epochs(raw, events, {k: codes[k] for k in "12"}, tmin=0, tmax=SECONDS, baseline=None,
                            preload=True)
        trials = epochs.get_data(copy=False)[:, :, :SAMPLES] * 1e6
        sessions.append((trials, (epochs.events[:, 2] == codes["2"]).astype(int)))
    return sessions, list(MOTOR)


def from_yang2025(root, subject, mne):
    """Imagery starts 1.5 s after the cue marker, as in MOABB."""
    sessions = []
    for session in range(1, 4):
        folder = f"{root}/sub-{subject:03d}/ses-{session:02d}/eeg"
        if not os.path.exists(folder + "/data.bdf"):
            continue
        raw = mne.io.read_raw_bdf(folder + "/data.bdf", preload=True)
        raw.drop_channels([c for c in ("ECG", "HEOR", "HEOL", "VEOU", "VEOL") if c in raw.ch_names])
        # The header unit of this release is unreadable; its table says microvolts.
        scale = 1.0 if np.median(np.abs(raw.get_data(stop=20000))) > 1e-3 else 1e6
        notes = mne.read_annotations(folder + "/evt.bdf")
        marks = [(o, d) for o, d in zip(notes.onset, notes.description) if str(d) in ("1", "2")]
        raw.filter(*BAND)
        raw.resample(RATE)
        data, keep, y = raw.get_data() * scale, [], []
        for onset, code in marks:
            start = int(round((onset + 1.5) * RATE))
            if start + SAMPLES <= data.shape[1]:
                keep.append(data[:, start:start + SAMPLES])
                y.append(int(str(code) == "2"))
        sessions.append((np.array(keep), np.array(y)))
    return sessions, raw.ch_names


def covariance(trials):
    trials = trials - trials.mean(axis=2, keepdims=True)
    return trials @ trials.transpose(0, 2, 1) / trials.shape[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("subject", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", help="folder with earlier epoch files")
    parser.add_argument("--raw", help="folder of the Ma2020, Ma2022 or Yang2025 release")
    parser.add_argument("--channels", help="comma-separated names if the cache has none")
    args = parser.parse_args()
    mne = quiet()
    if args.dataset == "Ma2022":
        sessions, names = from_ma2022(args.raw, args.subject, mne)
    elif args.dataset == "Ma2020" and args.raw:
        sessions, names = from_ma2020(args.raw, args.subject, mne)
    elif args.dataset == "Yang2025":
        sessions, names = from_yang2025(args.raw, args.subject, mne)
    elif args.cache:
        sessions, names = from_cache(args.cache, args.dataset, args.subject)
        names = names or (args.channels.split(",") if args.channels else None)
    else:
        sessions, names = from_moabb(args.dataset, args.subject)

    width = sessions[0][0].shape[1]
    names = [n.upper() for n in names] if names else [f"EEG{i + 1}" for i in range(width)]
    assert len(names) == width
    chosen = [names.index(c) for c in MOTOR if c in names] if width > 22 else []
    chosen = chosen or list(range(width))
    covs, labels, index, dropped = [], [], [], 0
    for number, (trials, y) in enumerate(sessions):
        c = covariance(trials[:, chosen])
        power = np.diagonal(c, axis1=1, axis2=2)
        good = np.isfinite(c).all(axis=(1, 2)) & (power > 1e-6).all(axis=1)
        dropped += int((~good).sum())
        covs.append(c[good])
        labels.append(y[good])
        index.append(np.full(good.sum(), number))
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / f"{args.dataset}_{args.subject:03d}.npz"
    np.savez_compressed(target, cov=np.concatenate(covs), y=np.concatenate(labels),
                        session=np.concatenate(index), channels=np.array(names)[chosen], dropped=dropped)
    counts = [len(y) for y in labels]
    print(target.name, "channels", len(chosen), "trials", counts, "right", round(np.concatenate(labels).mean(), 3),
          "median uV2", round(float(np.median([np.median(np.diagonal(c, axis1=1, axis2=2)) for c in covs])), 2),
          "dropped", dropped, flush=True)


if __name__ == "__main__":
    main()
