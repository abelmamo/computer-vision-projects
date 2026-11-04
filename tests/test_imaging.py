"""
Fast checks for the two simulation-based imaging projects (no GPU, no data
download): phase reconstruction and dry mass for quantitative phase imaging,
and motion correction, neuron detection and spike deconvolution for calcium
imaging.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODULES = ("simulate", "reconstruct", "pipeline", "spike_cnn", "evaluate")


def load_module(project: str, name: str):
    """Imports <project>/<name>.py with that folder on sys.path. Both projects
    have a simulate.py, so cached copies are dropped first."""
    project_dir = str(ROOT / project)
    for cached in LOCAL_MODULES:
        sys.modules.pop(cached, None)
    sys.path.insert(0, project_dir)
    spec = importlib.util.spec_from_file_location(f"{project}_{name}", ROOT / project / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.remove(project_dir)
    return module


# ---------- quantitative phase imaging ----------

def test_phase_reconstruction_matches_truth():
    sim = load_module("quantitative-phase-imaging", "simulate")
    rec = load_module("quantitative-phase-imaging", "reconstruct")
    optics = sim.Optics(size=256)
    field = sim.simulate_field(optics, seed=3, n_cells=3)
    phase = rec.reconstruct_phase(field["sample"], field["background"], radius=0.12)
    inner = (slice(16, -16), slice(16, -16))
    error = np.sqrt(((phase - field["phase"])[inner] ** 2).mean())
    assert error < 0.1, error


def test_sideband_found_at_carrier():
    sim = load_module("quantitative-phase-imaging", "simulate")
    rec = load_module("quantitative-phase-imaging", "reconstruct")
    optics = sim.Optics(size=256)
    holo = sim.record_hologram(np.zeros((256, 256)), np.zeros((256, 256)), optics, np.random.default_rng(0))
    fy, fx = rec.find_sideband(holo)
    assert abs(abs(fx) - optics.carrier[0]) < 2 / 256 and abs(abs(fy) - optics.carrier[1]) < 2 / 256


def test_dry_mass_of_uniform_disk():
    rec = load_module("quantitative-phase-imaging", "reconstruct")
    labels = np.zeros((64, 64), dtype=np.int32)
    yy, xx = np.mgrid[:64, :64]
    labels[(yy - 32) ** 2 + (xx - 32) ** 2 < 15 ** 2] = 1
    phase = (labels == 1) * 1.0
    mass = rec.dry_mass(phase, labels, pixel_um=0.2, wavelength_um=0.532)[0]
    expected = 0.532 / (2 * np.pi * 0.19) * (labels == 1).sum() * 0.2 ** 2
    assert np.isclose(mass, expected)


# ---------- calcium imaging ----------

def test_oasis_recovers_noiseless_spikes():
    pipe = load_module("calcium-imaging-analysis", "pipeline")
    g = 0.9
    spikes = np.zeros(300)
    spikes[[20, 90, 91, 200]] = [1, 1, 2, 1]
    calcium = np.zeros(300)
    for t in range(300):
        calcium[t] = (g * calcium[t - 1] if t else 0) + spikes[t]
    _, s = pipe.oasis_ar1(calcium, g, lam=0.0)
    assert np.allclose(s, spikes, atol=1e-6)


def test_event_counts_use_event_size():
    pipe = load_module("calcium-imaging-analysis", "pipeline")
    score = np.zeros(100)
    score[[10, 40, 70]] = [5.0, 5.0, 10.0]
    counts = pipe.events_to_counts(score, threshold=2.0)
    assert counts[10] == 1 and counts[40] == 1 and counts[70] == 2 and counts.sum() == 4


def test_detect_rois_finds_separate_blobs():
    pipe = load_module("calcium-imaging-analysis", "pipeline")
    rng = np.random.default_rng(0)
    image = rng.normal(0, 0.05, (64, 64))
    for cy, cx in [(16, 16), (40, 45)]:
        yy, xx = np.mgrid[:64, :64]
        image += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 3 ** 2))
    labels = pipe.detect_rois(image)
    assert labels.max() == 2


def test_motion_correction_removes_known_shifts():
    pipe = load_module("calcium-imaging-analysis", "pipeline")
    rng = np.random.default_rng(1)
    base = ndi.gaussian_filter(rng.uniform(0, 1, (64, 64)), 2) * 100
    true = rng.uniform(-2, 2, (20, 2))
    movie = np.stack([ndi.shift(base, s, order=3, mode="wrap") for s in true])
    _, applied = pipe.motion_correct(movie)
    residual = true + applied
    residual -= residual.mean(axis=0)
    assert np.sqrt((residual ** 2).sum(axis=1).mean()) < 0.15
