import mne
import numpy as np

CHANNELS = ["FC3", "FC4", "C3", "Cz", "C4", "CP3", "CP4"]

def recording(seed, gain, n_trials=80, sfreq=160):
    """Simulate motor imagery. The 10 Hz rhythm weakens on the opposite side."""
    rng = np.random.default_rng(seed)
    classes = rng.permutation(np.repeat([1, 2], n_trials // 2))
    time = np.arange(3 * sfreq) / sfreq
    noise = np.cumsum(rng.normal(size=(n_trials, 7, len(time))), axis=2)
    noise -= noise.mean(axis=2, keepdims=True)
    left, right = np.array([1, 0, 1, .4, 0, 1, 0]), np.array([0, 1, 0, .4, 1, 0, 1])
    amplitude = rng.gamma(8, 1 / 8, size=(n_trials, 2)) * 9
    amplitude[classes == 1, 1] *= 0.6   # left hand: weaker over the right side
    amplitude[classes == 2, 0] *= 0.6   # right hand: weaker over the left side
    phase = rng.uniform(0, 2 * np.pi, size=(n_trials, 2, 1))
    rhythm = amplitude[:, :, None] * np.sin(2 * np.pi * 10 * time + phase)
    eeg = noise + np.einsum("tsn,sc->tcn", rhythm, np.array([left, right]))
    eeg = (eeg + 2 * rng.normal(size=eeg.shape)) * np.array(gain)[:, None]
    events = np.column_stack([np.arange(n_trials) * 1000, 0 * classes, classes])
    info = mne.create_info(CHANNELS, sfreq, "eeg")
    names = {"left": 1, "right": 2}
    volts = eeg * 1e-6
    return mne.EpochsArray(volts, info, events, event_id=names, verbose=False)

epochs_1 = recording(seed=1, gain=[1, 1, 1, 1, 1, 1, 1])
epochs_2 = recording(seed=2, gain=[1.6, 0.7, 1.5, 1.0, 0.6, 1.4, 0.8])
