"""Translation metrics (sacreBLEU) and a paired bootstrap test.

BLEU-4: sacreBLEU defaults (13a tokenisation, exponential smoothing), corpus level.
chrF:   character 6-grams, beta = 2 (sacreBLEU CHRF defaults).
Both inputs are lower-cased before scoring, so case never counts.
"""
from __future__ import annotations

import numpy as np
import sacrebleu


def _lc(xs):
    return [x.strip().lower() for x in xs]


def corpus_scores(hyps: list[str], refs: list[str]) -> dict:
    h, r = _lc(hyps), _lc(refs)
    bleu, chrf = sacrebleu.BLEU(), sacrebleu.CHRF()
    b = bleu.corpus_score(h, [r])
    c = chrf.corpus_score(h, [r])
    return {"bleu": float(b.score), "chrf": float(c.score), "bleu_sig": str(bleu.get_signature()),
            "chrf_sig": str(chrf.get_signature()), "n": len(h),
            "bleu_precisions": [float(p) for p in b.precisions], "bleu_bp": float(b.bp)}


def paired_bootstrap(hyp_a: list[str], hyp_b: list[str], refs: list[str], n: int = 1000,
                     seed: int = 12345) -> dict:
    """Koehn (2004) paired bootstrap: resample sentences with replacement n times.

    Returns observed deltas (b - a) and p-values = share of resamples in which the sign of
    the delta is NOT the observed sign (two-sided: x2, capped at 1).
    """
    a, b, r = _lc(hyp_a), _lc(hyp_b), _lc(refs)
    assert len(a) == len(b) == len(r)
    bleu, chrf = sacrebleu.BLEU(), sacrebleu.CHRF()
    # sufficient statistics per sentence make each resample cheap
    sa = np.array([bleu._extract_corpus_statistics([x], [[y]])[0] for x, y in zip(a, r)])
    sb = np.array([bleu._extract_corpus_statistics([x], [[y]])[0] for x, y in zip(b, r)])
    ca = np.array([chrf._extract_corpus_statistics([x], [[y]])[0] for x, y in zip(a, r)])
    cb = np.array([chrf._extract_corpus_statistics([x], [[y]])[0] for x, y in zip(b, r)])

    def bleu_from(stats):
        return bleu._compute_score_from_stats(list(stats.sum(0))).score

    def chrf_from(stats):
        return chrf._compute_score_from_stats(list(stats.sum(0))).score

    obs_b = bleu_from(sb) - bleu_from(sa)
    obs_c = chrf_from(cb) - chrf_from(ca)
    rng = np.random.default_rng(seed)
    N = len(r)
    flips_b = flips_c = 0
    for _ in range(n):
        idx = rng.integers(0, N, N)
        db = bleu_from(sb[idx]) - bleu_from(sa[idx])
        dc = chrf_from(cb[idx]) - chrf_from(ca[idx])
        flips_b += (np.sign(db) != np.sign(obs_b)) or obs_b == 0
        flips_c += (np.sign(dc) != np.sign(obs_c)) or obs_c == 0
    return {"delta_bleu": float(obs_b), "p_bleu": float(min(1.0, 2 * flips_b / n)),
            "delta_chrf": float(obs_c), "p_chrf": float(min(1.0, 2 * flips_c / n)), "n_boot": n}
