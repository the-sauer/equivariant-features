# Affine Equivariant Features, the main implementation of my master thesis.
# Copyright (C) 2026 Hendrik Sauer
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""gluefactory's LightGlue, made to accept padded batches.

gluefactory batches by giving every image the same number of keypoints, so its
``LightGlue.forward`` never passes a padding mask to its transformer layers (they accept
one, ``TransformerLayer.masked_forward``, but nothing calls it). Our sequences differ in
length, so a batch is zero-padded, and without a mask the padded tokens would
  * receive and send attention (self and cross), changing every real token's update, and
  * sit in the denominators of the dual softmax, diluting every real row/column.

``MaskedLightGlue`` takes ``mask0``/``mask1`` (``(B, M)``/``(B, N)`` bool, True = real
point) in its data dict and keeps padded points out of both. Padded rows/columns must also
be kept out of the loss: label them ``gt_matches* = -2`` (gluefactory's "ignore" label,
which ``NLLLoss`` and ``matcher_metrics`` already skip) and keep ``gt_assignment`` False
there; ``loss`` masks the token-confidence term, which has no such label.

Without masks (and without ``add_scale``), ``forward`` is upstream's (including pruning / early stopping, which assume
``B == 1``) and ``loss`` is numerically the same as upstream's.
"""

import torch
import torch.nn.functional as F
from gluefactory.models.matchers.lightglue import (LearnableFourierPositionalEncoding, LightGlue, filter_matches,
                                                   normalize_keypoints, sigmoid_log_double_softmax)
from gluefactory.models.utils.metrics import matcher_metrics

__all__ = ["MaskedLightGlue"]

# Fill for padded logits. Finite, so a fully padded row stays finite through the
# log-softmax and `log_assignment * 0` in gluefactory's `weight_loss` is 0 rather than NaN;
# exp() of it is exactly 0, so real rows are normalized over real columns only. Small
# enough to survive fp16 (mixed precision) twice over (scores0 + scores1).
_NEG = -1e4


def _valid_masks(data, b, m, n, device):
    mask0, mask1 = data.get("mask0"), data.get("mask1")
    if mask0 is None:
        mask0 = torch.ones(b, m, dtype=torch.bool, device=device)
    if mask1 is None:
        mask1 = torch.ones(b, n, dtype=torch.bool, device=device)
    return mask0.to(device=device, dtype=torch.bool), mask1.to(device=device, dtype=torch.bool)


def _masked_cross(block, x0, x1, mask):
    """``CrossBlock.forward`` with a padding mask, both directions through SDPA.

    Upstream's non-flash branch fills masked logits with -inf and softmaxes; a padded row
    has no valid key, so it turns NaN, and the ``nan_to_num`` after it only repairs the
    forward pass -- the backward stays NaN and poisons every gradient. SDPA returns 0 for
    fully masked rows with finite gradients. Same math as upstream otherwise: the
    non-flash branch scales q and k by ``scale**0.5`` each, i.e. SDPA's default scale.
    """
    qk0, qk1 = block.to_qk(x0), block.to_qk(x1)
    v0, v1 = block.to_v(x0), block.to_v(x1)
    qk0, qk1, v0, v1 = (t.unflatten(-1, (block.heads, -1)).transpose(1, 2) for t in (qk0, qk1, v0, v1))
    m0 = F.scaled_dot_product_attention(qk0, qk1, v1, attn_mask=mask)
    m1 = F.scaled_dot_product_attention(qk1, qk0, v0, attn_mask=mask.transpose(-1, -2))
    m0, m1 = (block.to_out(t.transpose(1, 2).flatten(start_dim=-2)) for t in (m0, m1))
    x0 = x0 + block.ffn(torch.cat([x0, m0], -1))
    x1 = x1 + block.ffn(torch.cat([x1, m1], -1))
    return x0, x1


def _masked_layer(layer, desc0, desc1, encoding0, encoding1, mask0, mask1):
    """``TransformerLayer.masked_forward`` with the NaN-safe cross block.

    ``mask0``/``mask1`` are ``(B, 1, M, 1)``/``(B, 1, N, 1)``; the singleton broadcasts
    over heads. Self-attention goes through upstream's ``Attention`` (SDPA, fine).
    """
    desc0 = layer.self_attn(desc0, encoding0, mask0 & mask0.transpose(-1, -2))
    desc1 = layer.self_attn(desc1, encoding1, mask1 & mask1.transpose(-1, -2))
    return _masked_cross(layer.cross_attn, desc0, desc1, mask0 & mask1.transpose(-1, -2))


def _as_col(t):
    return t if t.dim() == 3 else t[..., None]


class MaskedLightGlue(LightGlue):
    """See the module docstring. Adds one option to upstream's conf:

    ``add_scale`` -- append the keypoint scale (``data["scales0"/"scales1"]``, ``(B, N)``)
    to the positional encoding's input, *without* an orientation (``add_scale_ori`` appends
    both). Mutually exclusive with ``add_scale_ori``. The value is fed to the Fourier
    encoding as-is, so pass something O(1) such as a log-scale.
    """
    default_conf = {**LightGlue.default_conf, "add_scale": False}

    def __init__(self, conf) -> None:
        super().__init__(conf)
        if self.conf.add_scale:
            if self.conf.add_scale_ori:
                raise ValueError("add_scale and add_scale_ori are mutually exclusive")
            # Upstream sized the encoding for (x, y); widen it to (x, y, scale), keeping
            # whatever (x, y) weights it was initialized / loaded with.
            old = self.posenc.Wr.weight.data
            head_dim = self.conf.descriptor_dim // self.conf.num_heads
            self.posenc = LearnableFourierPositionalEncoding(3, head_dim, head_dim, gamma=self.posenc.gamma)
            self.posenc.Wr.weight.data[:, :2] = old

    def _position_features(self, kpts, data, v):
        """Normalized keypoints plus the scale (and orientation) columns the conf asks for."""
        if self.conf.add_scale:
            return torch.cat([kpts, _as_col(data[f"scales{v}"]).to(kpts)], -1)
        if self.conf.add_scale_ori:
            return torch.cat([kpts, _as_col(data[f"scales{v}"]).to(kpts), _as_col(data[f"oris{v}"]).to(kpts)], -1)
        return kpts

    def masked_log_assignment(self, i, desc0, desc1, mask0, mask1):
        """``self.log_assignment[i](desc0, desc1)`` with padded rows/columns excluded."""
        assign = self.log_assignment[i]
        mdesc0, mdesc1 = assign.final_proj(desc0), assign.final_proj(desc1)
        d = mdesc0.shape[-1]
        mdesc0, mdesc1 = mdesc0 / d**0.25, mdesc1 / d**0.25
        sim = torch.einsum("bmd,bnd->bmn", mdesc0, mdesc1)
        valid = mask0[:, :, None] & mask1[:, None, :]
        sim = sim.masked_fill(~valid, _NEG)
        z0, z1 = assign.matchability(desc0), assign.matchability(desc1)
        scores = sigmoid_log_double_softmax(sim, z0, z1)
        # Padded rows/columns, dustbin entries included, carry no probability mass.
        pad_rows = torch.cat([~mask0, mask0.new_zeros(mask0.shape[0], 1)], 1)
        pad_cols = torch.cat([~mask1, mask1.new_zeros(mask1.shape[0], 1)], 1)
        scores = scores.masked_fill(pad_rows[:, :, None] | pad_cols[:, None, :], _NEG)
        return scores, sim

    def forward(self, data: dict) -> dict:
        # Upstream's forward knows nothing of `add_scale`; with it, take the masked path
        # (all-True masks) even for an unpadded batch.
        if data.get("mask0") is None and data.get("mask1") is None and not self.conf.add_scale:
            return super().forward(data)

        for key in self.required_data_keys:
            assert key in data, f"Missing key {key} in data"

        kpts0, kpts1 = data["keypoints0"], data["keypoints1"]
        b, m, _ = kpts0.shape
        _, n, _ = kpts1.shape
        mask0, mask1 = _valid_masks(data, b, m, n, kpts0.device)

        size0 = size1 = None
        if "view0" in data and "view1" in data:
            size0 = data["view0"].get("image_size")
            size1 = data["view1"].get("image_size")
        kpts0 = normalize_keypoints(kpts0, size0).clone()
        kpts1 = normalize_keypoints(kpts1, size1).clone()
        kpts0 = self._position_features(kpts0, data, "0")
        kpts1 = self._position_features(kpts1, data, "1")

        desc0 = data["descriptors0"].contiguous()
        desc1 = data["descriptors1"].contiguous()
        assert desc0.shape[-1] == self.conf.input_dim
        assert desc1.shape[-1] == self.conf.input_dim
        if torch.is_autocast_enabled():
            desc0, desc1 = desc0.half(), desc1.half()
        desc0, desc1 = self.input_proj(desc0), self.input_proj(desc1)
        encoding0, encoding1 = self.posenc(kpts0), self.posenc(kpts1)

        # Fully masked (padded) query rows come out of SDPA as 0 (torch >= 2.5) and are never read by a real token.
        attn_mask0, attn_mask1 = mask0[:, None, :, None], mask1[:, None, :, None]

        # Point pruning and early stopping are inference features that assume B == 1;
        # the masked (batched) path always runs every layer on every point.
        all_desc0, all_desc1 = [], []
        for i in range(self.conf.n_layers):
            args = (self.transformers[i], desc0, desc1, encoding0, encoding1, attn_mask0, attn_mask1)
            if self.conf.checkpointed and self.training:
                desc0, desc1 = torch.utils.checkpoint.checkpoint(_masked_layer, *args, use_reentrant=False)
            else:
                desc0, desc1 = _masked_layer(*args)
            all_desc0.append(desc0)
            all_desc1.append(desc1)

        scores, _ = self.masked_log_assignment(self.conf.n_layers - 1, desc0, desc1, mask0, mask1)
        m0, m1, mscores0, mscores1 = filter_matches(scores, self.conf.filter_threshold)
        m0 = torch.where(mask0, m0, -1)
        m1 = torch.where(mask1, m1, -1)
        mscores0 = torch.where(mask0, mscores0, 0)
        mscores1 = torch.where(mask1, mscores1, 0)

        if not self.training:
            # Inference callers only need the last layer.
            all_desc0, all_desc1 = all_desc0[-1:], all_desc1[-1:]

        prune0 = torch.full_like(mscores0, self.conf.n_layers)
        prune1 = torch.full_like(mscores1, self.conf.n_layers)
        return {
            "matches0": m0,
            "matches1": m1,
            "matching_scores0": mscores0,
            "matching_scores1": mscores1,
            "ref_descriptors0": torch.stack(all_desc0, 1),
            "ref_descriptors1": torch.stack(all_desc1, 1),
            "log_assignment": scores,
            "prune0": prune0,
            "prune1": prune1,
        }

    def loss(self, pred, data):
        """Upstream ``LightGlue.loss`` with padded points excluded.

        The NLL terms rely on the ``-2`` / False labels on padded points (see the module
        docstring); here the per-layer assignments are recomputed with the masks, and the
        token-confidence BCE and the logged ``row_norm`` average over real points only.
        """
        b, n_layers, m, _ = pred["ref_descriptors0"].shape
        n = pred["ref_descriptors1"].shape[2]
        mask0, mask1 = _valid_masks(data, b, m, n, pred["ref_descriptors0"].device)
        f0, f1 = mask0.float(), mask1.float()

        def log_assignment(i):
            la, _ = self.masked_log_assignment(
                i, pred["ref_descriptors0"][:, i], pred["ref_descriptors1"][:, i], mask0, mask1)
            return la

        sum_weights = 1.0
        nll, gt_weights, loss_metrics = self.loss_fn({"log_assignment": log_assignment(-1)}, data)
        losses = {"total": nll, "last": nll.clone().detach(), **loss_metrics}

        if self.training:
            losses["confidence"] = 0.0

        row_mass = pred["log_assignment"].exp()[:, :-1].sum(2)
        losses["row_norm"] = (row_mass * f0).sum(1) / f0.sum(1).clamp(min=1)

        for i in range(n_layers - 1):
            la_i = log_assignment(i)
            nll, _, _ = self.loss_fn({"log_assignment": la_i}, data, weights=gt_weights)

            if self.conf.loss.gamma > 0.0:
                weight = self.conf.loss.gamma ** (n_layers - i - 1)
            else:
                weight = i + 1
            sum_weights += weight
            losses["total"] = losses["total"] + nll * weight

            if self.training:
                losses["confidence"] += self._masked_confidence_loss(
                    i, pred["ref_descriptors0"][:, i], pred["ref_descriptors1"][:, i],
                    la_i, pred["log_assignment"], f0, f1) / (n_layers - 1)
            del la_i
        losses["total"] /= sum_weights

        if self.training:
            losses["total"] = losses["total"] + losses["confidence"]
            metrics = {}
        else:
            metrics = matcher_metrics(pred, data)
        return losses, metrics

    def _masked_confidence_loss(self, i, desc0, desc1, la_now, la_final, f0, f1):
        """``TokenConfidence.loss`` averaged over real tokens only."""
        tc = self.token_confidence[i]
        logit0 = tc.token[0](desc0.detach()).squeeze(-1)
        logit1 = tc.token[0](desc1.detach()).squeeze(-1)
        la_now, la_final = la_now.detach(), la_final.detach()
        correct0 = la_final[:, :-1, :].max(-1).indices == la_now[:, :-1, :].max(-1).indices
        correct1 = la_final[:, :, :-1].max(-2).indices == la_now[:, :, :-1].max(-2).indices
        l0 = (tc.loss_fn(logit0, correct0.float()) * f0).sum(-1) / f0.sum(-1).clamp(min=1)
        l1 = (tc.loss_fn(logit1, correct1.float()) * f1).sum(-1) / f1.sum(-1).clamp(min=1)
        return (l0 + l1) / 2.0
