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

import torch


def process_batch_blobs_graph(model, data, _criterion, _augmentation, device, _cfg, validation=False, **_):
    """One LightGlue step on a (possibly padded) batch of ``BlobTrackDataSequenced`` pairs.

    Padded points (``mask0``/``mask1`` False, see ``BlobTrackDataSequenced.get_collate_func``)
    are never described, never matched in the ground truth, labelled -2 ("ignore") in
    ``gt_matches*`` so neither the NLL nor the metrics count them, and handed to
    ``MaskedLightGlue`` as attention/assignment masks. Without masks every point is real.
    """
    ids0, ids1 = data["ids0"].to(device), data["ids1"].to(device)
    b, m = ids0.shape
    n = ids1.shape[1]
    mask0 = data["mask0"].to(device) if "mask0" in data else torch.ones(b, m, dtype=torch.bool, device=device)
    mask1 = data["mask1"].to(device) if "mask1" in data else torch.ones(b, n, dtype=torch.bool, device=device)

    eq = (ids0[:, :, None] == ids1[:, None, :]) & mask0[:, :, None] & mask1[:, None, :]
    gt = {
        "ids0": ids0,
        "ids1": ids1,
        "keypoints0": data["keypoints0"].to(device),
        "keypoints1": data["keypoints1"].to(device),
        "mask0": mask0,
        "mask1": mask1,
        "gt_assignment": eq,
        "gt_matches0": torch.where(mask0, torch.where(eq.any(2), eq.int().argmax(2), -1), -2),
        "gt_matches1": torch.where(mask1, torch.where(eq.any(1), eq.int().argmax(1), -1), -2),
    }

    def describe(patches, mask, chunk=512):
        """Descriptors of the real patches, scattered back into a zero-padded (B, N, D)."""
        flat = patches[mask.to(patches.device)]
        out_flat = torch.cat([model.descriptor(flat[i:i + chunk].to(device)) for i in range(0, flat.shape[0], chunk)])
        out = out_flat.new_zeros((*mask.shape, out_flat.shape[-1]))
        out[mask] = out_flat
        return out

    with torch.no_grad():
        try:
            desc0 = describe(data["patches0"], mask0)
            desc1 = describe(data["patches1"], mask1)
        except ValueError:
            return {"void": (torch.tensor([0]), 0, False)}

    pred = model.graph({
        "descriptors0": desc0,
        "keypoints0": gt["keypoints0"],
        "mask0": mask0,
        "descriptors1": desc1,
        "keypoints1": gt["keypoints1"],
        "mask1": mask1,
        "scales0": data["scales0"].to(device),
        "scales1": data["scales1"].to(device),
        "view0": {
            "image_size": (1, 1)
        },
        "view1": {
            "image_size": (1, 1)
        },
    })

    losses, metrics = model.graph.loss(pred, gt)

    if validation:
        # gluefactory reports one value per pair; the loop wants scalars (it calls
        # .item()), so average over the batch -- the loop weights it by batch size.
        return {
            k: (v.float().mean(), -1.0, True) for (k, v) in metrics.items()
        }
    else:
        return {"loss": (losses["total"].mean(), 1.0, True)}
