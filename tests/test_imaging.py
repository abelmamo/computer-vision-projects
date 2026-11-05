"""
Fast checks for the simulation-based imaging projects (no GPU, no data
download): phase reconstruction and dry mass for quantitative phase imaging,
motion correction, neuron detection and spike deconvolution for calcium
imaging, 3D refractive index reconstruction for holotomography, and the
data, model and nucleus segmentation for virtual staining.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODULES = ("simulate", "reconstruct", "pipeline", "spike_cnn", "evaluate", "phantoms", "segment",
                 "unet", "train")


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


# ---------- holotomography ----------

def _small_setup(sim):
    return sim.Setup(nxy=64, nz=48, dx=0.15, dz=0.15, noise=0.0)


def test_bpm_phase_matches_projection_for_weak_object():
    sim = load_module("holotomography", "simulate")
    setup = _small_setup(sim)
    z, y, x = sim.grid(setup)
    ri = np.full(z.shape, setup.n_medium, dtype=np.float32)
    ri[(z ** 2 + y ** 2 + x ** 2) < 1.5 ** 2] = setup.n_medium + 0.005
    u = sim.bpm_field(ri, (0.0, 0.0), setup)
    u0 = sim.bpm_field(np.full_like(ri, setup.n_medium), (0.0, 0.0), setup)
    phase_sum = np.angle(u / u0).sum()
    projection_sum = setup.k0 * (ri - setup.n_medium).sum() * setup.dz
    assert abs(phase_sum / projection_sum - 1) < 0.02


def test_tomography_recovers_integral_and_location():
    sim = load_module("holotomography", "simulate")
    rec = load_module("holotomography", "reconstruct")
    setup = _small_setup(sim)
    z, y, x = sim.grid(setup)
    ri = np.full(z.shape, setup.n_medium, dtype=np.float32)
    ri[((z - 0.5) ** 2 + (y + 1) ** 2 + x ** 2) < 1.5 ** 2] = setup.n_medium + 0.01
    k_in = sim.illumination_angles(setup, 17)
    background = np.full_like(ri, setup.n_medium)
    sample = np.array([sim.bpm_field(ri, k, setup) for k in k_in])
    bg = np.array([sim.bpm_field(background, k, setup) for k in k_in])
    out = rec.reconstruct(sample, bg, k_in, setup.dx, setup.dz, setup.nz, setup.wavelength,
                          setup.n_medium, setup.na_objective, "rytov", iterations=0)
    excess, true_excess = out - setup.n_medium, ri - setup.n_medium
    assert abs(excess.sum() / true_excess.sum() - 1) < 0.05
    peak = np.unravel_index(np.argmax(ndi.gaussian_filter(excess, 1)), excess.shape)
    center = np.unravel_index(np.argmax(ndi.gaussian_filter(true_excess, 1)), excess.shape)
    assert np.abs(np.array(peak) - np.array(center)).max() <= 3


# ---------- virtual staining ----------

def test_phantom_pair_is_consistent():
    ph = load_module("virtual-staining", "phantoms")
    pair = ph.make_pair(ph.Field(), seed=0)
    assert pair["phase"].shape == pair["stain"].shape == pair["nuclei"].shape == (128, 128)
    inside = pair["stain_clean"][pair["nuclei"] > 0].mean()
    outside = pair["stain_clean"][pair["nuclei"] == 0].mean()
    assert inside > 5 * outside


def test_stain_unet_preserves_size():
    import torch

    unet = load_module("virtual-staining", "unet")
    model = unet.StainUNet(base=8).eval()
    assert model(torch.randn(2, 1, 64, 64)).shape == (2, 1, 64, 64)


def test_nucleus_watershed_splits_touching_disks():
    seg = load_module("virtual-staining", "segment")
    yy, xx = np.mgrid[:64, :64]
    image = (((yy - 32) ** 2 + (xx - 24) ** 2) < 8 ** 2) | (((yy - 32) ** 2 + (xx - 39) ** 2) < 8 ** 2)
    labels = seg.segment_nuclei(image.astype(float), threshold=0.5)
    assert labels.max() == 2
