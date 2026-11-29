"""Unit tests matching the TRD test plan (run: python -m pytest -q)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from nmslt.data import stream_dim
from nmslt.metrics import corpus_scores, paired_bootstrap
from nmslt.model import CueGatedFusion, SLTModel, StreamEncoder, downsampled_lengths
from nmslt.partition import centre_unit, head_pose_features, procrustes, to_head_frame
from nmslt.text import NEGATION, Vocab, build_vocab, has_number, tokenize


def test_T03_procrustes_recovers_rotation():
    rng = np.random.default_rng(0)
    mu = centre_unit(rng.normal(size=(478, 3)))
    R_true = Rotation.from_euler("yxz", [10, -5, 3], degrees=True).as_matrix()
    X = (2.5 * mu @ R_true.T + np.array([1.0, -2.0, 0.5]))[None]
    R, s, t = procrustes(X, mu)
    ang = np.degrees(Rotation.from_matrix(R[0] @ R_true.T).magnitude())
    assert ang < 1.0
    assert abs(s[0] - 2.5) < 1e-3
    back = to_head_frame(X, R, s, t)[0]
    assert np.allclose(back, mu, atol=1e-4)                        # head motion removed
    hp = head_pose_features(R, t)
    assert np.allclose(np.degrees(hp[0, :3]), [10, -5, 3], atol=0.5)


def test_T05_shapes_and_lengths():
    enc = StreamEncoder(stream_dim("M"), 32, 1, 4, 64, 0.0)
    x = torch.randn(2, 11, stream_dim("M"))
    h, pad = enc(x, torch.tensor([11, 7]))
    assert h.shape == (2, 6, 32)
    assert pad[1].tolist() == [False] * 4 + [True] * 2
    assert downsampled_lengths(torch.tensor([1, 2, 3, 10])).tolist() == [1, 1, 2, 5]


def test_T06_gated_fusion_is_residual():
    fus = CueGatedFusion(32, ["U", "O"], 4, 0.0).eval()
    m = torch.randn(2, 5, 32)
    enc = {"M": m, "U": torch.randn(2, 5, 32), "O": torch.randn(2, 5, 32)}
    pads = {k: torch.zeros(2, 5, dtype=torch.bool) for k in enc}
    f, gates = fus(enc, pads, force_zero=True)
    assert torch.allclose(f, m)
    f, gates = fus(enc, pads)
    for g in gates.values():
        assert g.min() >= 0 and g.max() <= 1


def _tiny_cfg(streams, fusion):
    return {"d_model": 32, "heads": 4, "ff_dim": 64, "dropout": 0.0, "streams": streams, "fusion": fusion,
            "cue_dropout": 0.2, "encoder_layers": {"M": 1, "other": 1}, "temporal_layers": 1, "decoder_layers": 1}


@pytest.mark.parametrize("streams,fusion", [(["M"], "none"), (["M", "U", "O", "H"], "concat"),
                                            (["M", "U", "O", "H"], "gated"), (["M", "F"], "gated"),
                                            (["U", "O", "H"], "concat")])
def test_model_forward_and_decoding(streams, fusion):
    torch.manual_seed(0)
    V = 12
    model = SLTModel(_tiny_cfg(streams, fusion), {s: stream_dim(s) for s in streams}, V, 0)
    batch = {"streams": {s: torch.randn(2, 9, stream_dim(s)) for s in streams},
             "lengths": torch.tensor([9, 6]), "tgt": torch.tensor([[1, 5, 6, 2], [1, 7, 2, 0]])}
    model.train()
    logits, gates, pad = model(batch)
    assert logits.shape == (2, 3, V)
    model.eval()
    ys, _, _ = model.greedy(batch["streams"], batch["lengths"], 1, 2, max_len=5)
    seqs, _, _ = model.beam_search(batch["streams"], batch["lengths"], 1, 2, beam=3, max_len=5)
    assert ys.shape[0] == 2 and len(seqs) == 2


def test_T07_overfit_tiny_batch():
    torch.manual_seed(0)
    streams = ["M", "U"]
    model = SLTModel(_tiny_cfg(streams, "gated"), {s: stream_dim(s) for s in streams}, 10, 0)
    batch = {"streams": {s: torch.randn(4, 8, stream_dim(s)) for s in streams},
             "lengths": torch.tensor([8, 8, 7, 6]),
             "tgt": torch.tensor([[1, 4, 5, 2], [1, 6, 7, 2], [1, 8, 9, 2], [1, 5, 4, 2]])}
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    crit = torch.nn.CrossEntropyLoss(ignore_index=0)
    for _ in range(150):
        logits, _, _ = model(batch)
        loss = crit(logits.reshape(-1, 10), batch["tgt"][:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_T09_metric_identity():
    s = corpus_scores(["am tag regen im norden", "morgen sonne"], ["Am tag regen im norden", "morgen sonne"])
    assert s["bleu"] == pytest.approx(100.0)
    assert s["chrf"] == pytest.approx(100.0)
    assert "tok:13a" in s["bleu_sig"]


def test_T11_bootstrap_self_comparison():
    hyp = ["am tag regen", "morgen sonne im sueden", "kein regen"]
    ref = ["am tag regen im norden", "morgen sonne", "kein regen heute"]
    r = paired_bootstrap(hyp, hyp, ref, n=100)
    assert r["delta_bleu"] == 0 and r["p_bleu"] == 1.0


def test_vocab_and_subsets():
    v = Vocab(build_vocab([tokenize("Am Tag Regen"), tokenize("morgen regen")]))
    ids = v.encode(tokenize("am tag schnee"))
    assert ids[0] == v.bos and ids[-1] == v.eos and v.unk in ids
    assert v.decode(ids) == ["am", "tag", "<unk>"]
    assert has_number(tokenize("minus zehn grad")) and has_number(tokenize("am 12 mai"))
    assert not has_number(tokenize("ein bisschen regen"))
    assert "nicht" in NEGATION


def test_report_range_check_statuses():
    from nmslt.report import range_check

    def status(v, lo=9.94):
        return range_check("Performance", "PF", "Dev BLEU-4", v, lo, 35.0, 1.0, "BLEU", "Dev BLEU-4")["Status"]

    assert status(11.95) == "PASS"
    assert status(9.5) == "WARNING"          # slightly below the minimum
    assert status(5.0) == "FAIL"             # far below the minimum
    assert status(40.0) == "WARNING"         # suspiciously high
    assert status(None) == "NOT EVALUATED"   # never filled with an assumed value
    assert status(20.0, lo=None) == "NOT APPLICABLE"


def test_report_records_failed_run(tmp_path, monkeypatch):
    import sys

    from nmslt import report

    monkeypatch.setattr(report, "ERRORS", tmp_path / "training_errors.csv")
    monkeypatch.setattr(report, "quiet_build", lambda: None)
    monkeypatch.setattr(sys, "argv", ["train", "--run", str(tmp_path / "c0_manual_seed1")])

    def crashing_main(argv):
        raise MemoryError("Unable to allocate 2.81 MiB")

    with pytest.raises(MemoryError):
        report.tracked(crashing_main, "training")
    rows = report.load_errors()
    assert len(rows) == 1
    e = rows[0]
    assert e["Error ID"] == "E-001" and e["Error Type"] == "MemoryError"
    assert e["Resolved (Yes/No)"] == "No" and e["Effect on the Run"] == "Failed"
    assert "RAM" in e["Possible Reason"]


def test_accum_steps_gives_same_gradient_as_full_batch():
    """train.py accum_steps=2 (split batch, summed loss / tokens of the whole batch) must give the
    same gradient as one full batch with the mean loss."""
    from nmslt.train import split_batch
    torch.manual_seed(0)
    streams = ["M", "U", "O", "H"]
    model = SLTModel(_tiny_cfg(streams, "gated"), {s: stream_dim(s) for s in streams}, 10, 0)
    model.eval()  # no dropout / cue dropout, so both ways are deterministic
    batch = {"streams": {s: torch.randn(5, 9, stream_dim(s)) for s in streams},
             "lengths": torch.tensor([9, 4, 7, 6, 3]),
             "tgt": torch.tensor([[1, 4, 5, 2, 0], [1, 6, 7, 8, 2], [1, 8, 2, 0, 0],
                                  [1, 5, 4, 2, 0], [1, 3, 2, 0, 0]])}
    crit = torch.nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
    crit_sum = torch.nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1, reduction="sum")
    logits, _, _ = model(batch)
    crit(logits.reshape(-1, 10), batch["tgt"][:, 1:].reshape(-1)).backward()
    full = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad()
    n_tok = int((batch["tgt"][:, 1:] != 0).sum())
    for part in split_batch(batch, 2):
        lg, _, _ = model(part)
        (crit_sum(lg.reshape(-1, 10), part["tgt"][:, 1:].reshape(-1)) / n_tok).backward()
    split = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(full) == len(split)
    for a, b in zip(full, split):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
