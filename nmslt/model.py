"""Encoders, fusion modules and the translation model.

Streams (each its own encoder, trained from scratch):
    x_s (B,T,D_s) -> Linear -> Conv1d(k5) -> Conv1d(k5, stride 2) -> Transformer -> (B,T',d)
Fusion:
    none    : manual stream only (baseline C0)
    concat  : concatenate stream encodings, Linear back to d (baseline C4, C10)
    gated   : proposed cue-gated cross-attention (C1-C3, C5-C9)
              f_t = m_t + sum_c g_{c,t} * a_{c,t},  a_{c,t} = Attn(q=m_t, k=v=c_{1:T'}),
              g_{c,t} = sigmoid(w_c^T [m_t; a_{c,t}] + b_c)
Then a temporal Transformer encoder and a Transformer decoder over German words,
trained with label-smoothed cross-entropy (no glosses used).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d: int, max_len: int = 2000):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].unsqueeze(0)


def _tf_encoder(d, heads, ff, dropout, layers):
    layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True,
                                       activation="gelu")
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


def downsampled_lengths(lengths: torch.Tensor) -> torch.Tensor:
    return (lengths + 1) // 2  # ceil(L/2) for kernel 5, padding 2, stride 2


def padding_mask(lengths: torch.Tensor, T: int) -> torch.Tensor:
    """True where padded."""
    return torch.arange(T, device=lengths.device)[None, :] >= lengths[:, None]


class StreamEncoder(nn.Module):
    def __init__(self, in_dim: int, d: int, layers: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        self.conv1 = nn.Conv1d(d, d, 5, padding=2)
        self.conv2 = nn.Conv1d(d, d, 5, stride=2, padding=2)
        self.norm = nn.LayerNorm(d)
        self.pos = PositionalEncoding(d)
        self.tf = _tf_encoder(d, heads, ff, dropout, layers)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        h = self.inp(x).transpose(1, 2)                       # (B,d,T)
        h = F.gelu(self.conv1(h))
        h = F.gelu(self.conv2(h)).transpose(1, 2)              # (B,T',d)
        lens = downsampled_lengths(lengths)
        pad = padding_mask(lens, h.size(1))
        h = self.tf(self.pos(self.norm(h)), src_key_padding_mask=pad)
        return h, pad


class ConcatFusion(nn.Module):
    def __init__(self, d: int, n_streams: int):
        super().__init__()
        self.proj = nn.Linear(d * n_streams, d)

    def forward(self, enc: dict, order: list[str], keep: dict | None = None):
        parts = []
        for k in order:
            h = enc[k]
            if keep is not None and k in keep:
                h = h * keep[k][:, None, None]
            parts.append(h)
        return self.proj(torch.cat(parts, dim=-1)), {}


class CueGatedFusion(nn.Module):
    """Proposed: the manual sequence queries each non-manual cue; a per-frame gate decides how much to add."""

    def __init__(self, d: int, cues: list[str], heads: int, dropout: float):
        super().__init__()
        self.cues = list(cues)
        self.att = nn.ModuleDict({c: nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
                                  for c in self.cues})
        self.gate = nn.ModuleDict({c: nn.Linear(2 * d, 1) for c in self.cues})

    def forward(self, enc: dict, pads: dict, keep: dict | None = None, force_zero: bool = False):
        m = enc["M"]
        f = m
        gates = {}
        for c in self.cues:
            a, _ = self.att[c](m, enc[c], enc[c], key_padding_mask=pads[c], need_weights=False)
            g = torch.sigmoid(self.gate[c](torch.cat([m, a], dim=-1)))   # (B,T',1)
            if force_zero:
                g = torch.zeros_like(g)
            if keep is not None and c in keep:                            # cue dropout
                g = g * keep[c][:, None, None]
            gates[c] = g
            f = f + g * a
        return f, gates   # residual form: all gates 0 -> exactly the manual stream (test T-06)


class SLTModel(nn.Module):
    def __init__(self, cfg: dict, stream_dims: dict[str, int], vocab_size: int, pad_id: int):
        super().__init__()
        d, heads, ff, drop = cfg["d_model"], cfg["heads"], cfg["ff_dim"], cfg["dropout"]
        self.streams = list(cfg["streams"])
        self.fusion_type = cfg["fusion"]
        self.cue_dropout = float(cfg.get("cue_dropout", 0.0))
        self.pad_id = pad_id
        layers = cfg["encoder_layers"]
        self.encoders = nn.ModuleDict({
            s: StreamEncoder(stream_dims[s], d, layers["M"] if s == "M" else layers["other"], heads, ff, drop)
            for s in self.streams
        })
        cues = [s for s in self.streams if s != "M"]
        if self.fusion_type == "none":
            assert self.streams == ["M"] or len(self.streams) == 1, "fusion 'none' needs exactly one stream"
            self.fusion = None
        elif self.fusion_type == "concat":
            self.fusion = ConcatFusion(d, len(self.streams))
        elif self.fusion_type == "gated":
            assert "M" in self.streams and cues, "gated fusion needs M plus at least one cue"
            self.fusion = CueGatedFusion(d, cues, heads, drop)
        else:
            raise ValueError(f"unknown fusion {self.fusion_type}")
        self.temporal = _tf_encoder(d, heads, ff, drop, cfg["temporal_layers"])
        self.temporal_pos = PositionalEncoding(d)
        self.embed = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.tgt_pos = PositionalEncoding(d)
        dec_layer = nn.TransformerDecoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True,
                                               activation="gelu")
        self.decoder = nn.TransformerDecoder(dec_layer, cfg["decoder_layers"])
        self.dec_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab_size)
        self.out.weight = self.embed.weight          # weight tying
        nn.init.normal_(self.embed.weight, mean=0.0, std=d ** -0.5)   # keeps tied logits small at start
        with torch.no_grad():
            self.embed.weight[pad_id].zero_()
        self.d = d

    # encoder side
    def encode(self, streams: dict, lengths: torch.Tensor, force_zero_gates: bool = False):
        enc, pads = {}, {}
        for s in self.streams:
            enc[s], pads[s] = self.encoders[s](streams[s], lengths)
        keep = None
        if self.training and self.cue_dropout > 0:
            B = lengths.size(0)
            keep = {s: (torch.rand(B, device=lengths.device) >= self.cue_dropout).float()
                    for s in self.streams if s != "M"}
        pad = pads[self.streams[0]]
        if self.fusion is None:
            fused, gates = enc[self.streams[0]], {}
        elif self.fusion_type == "concat":
            fused, gates = self.fusion(enc, self.streams, keep)
        else:
            fused, gates = self.fusion(enc, pads, keep, force_zero=force_zero_gates)
        mem = self.temporal(self.temporal_pos(fused), src_key_padding_mask=pad)
        return mem, pad, gates

    # decoder side
    def decode_step(self, ys: torch.Tensor, mem: torch.Tensor, mem_pad: torch.Tensor) -> torch.Tensor:
        L = ys.size(1)
        causal = torch.triu(torch.ones(L, L, device=ys.device, dtype=torch.bool), 1)
        h = self.tgt_pos(self.embed(ys) * math.sqrt(self.d))
        h = self.decoder(h, mem, tgt_mask=causal, tgt_key_padding_mask=(ys == self.pad_id),
                         memory_key_padding_mask=mem_pad)
        return self.out(self.dec_norm(h))

    def forward(self, batch: dict):
        mem, pad, gates = self.encode(batch["streams"], batch["lengths"])
        tgt_in = batch["tgt"][:, :-1]
        logits = self.decode_step(tgt_in, mem, pad)
        return logits, gates, pad

    # inference
    @torch.no_grad()
    def greedy(self, streams, lengths, bos: int, eos: int, max_len: int = 60):
        mem, pad, gates = self.encode(streams, lengths)
        B = lengths.size(0)
        ys = torch.full((B, 1), bos, dtype=torch.long, device=lengths.device)
        done = torch.zeros(B, dtype=torch.bool, device=lengths.device)
        for _ in range(max_len):
            nxt = self.decode_step(ys, mem, pad)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == eos
            if done.all():
                break
        return ys[:, 1:], gates, pad

    @torch.no_grad()
    def beam_search(self, streams, lengths, bos: int, eos: int, beam: int = 4, max_len: int = 60,
                    alpha: float = 1.0):
        mem, pad, gates = self.encode(streams, lengths)
        results = []
        for b in range(lengths.size(0)):
            m, p = mem[b:b + 1], pad[b:b + 1]
            beams = [([bos], 0.0)]
            finished = []
            for _ in range(max_len):
                cand = []
                ys = torch.tensor([s for s, _ in beams], device=mem.device)
                logp = F.log_softmax(self.decode_step(ys, m.expand(len(beams), -1, -1),
                                                      p.expand(len(beams), -1))[:, -1], -1)
                top_v, top_i = logp.topk(beam, -1)
                for k, (seq, score) in enumerate(beams):
                    for v, i in zip(top_v[k].tolist(), top_i[k].tolist()):
                        cand.append((seq + [i], score + v))
                cand.sort(key=lambda x: x[1], reverse=True)
                beams = []
                for seq, score in cand:
                    if seq[-1] == eos:
                        finished.append((seq, score / ((len(seq) - 1) ** alpha)))
                    else:
                        beams.append((seq, score))
                    if len(beams) == beam:
                        break
                if len(finished) >= beam or not beams:
                    break
            if not finished:
                finished = [(s, sc / (len(s) ** alpha)) for s, sc in beams]
            best = max(finished, key=lambda x: x[1])[0]
            results.append(best[1:])
        return results, gates, pad


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
