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
    data["ids0"] = data["ids0"].to(device)
    data["keypoints0"] = data["keypoints0"].to(device)
    data["ids1"] = data["ids1"].to(device)
    data["keypoints1"] = data["keypoints1"].to(device)

    eq = data["ids0"][:, :, None] == data["ids1"][:, None, :]
    data["gt_assignment"] = eq
    data["gt_matches0"] = torch.where(eq.any(2), eq.int().argmax(2), -1)
    data["gt_matches1"] = torch.where(eq.any(1), eq.int().argmax(1), -1)

    def describe(patches, chunk=512, n_max=None):
        B, N = patches.shape[:2]
        if n_max is None:
            n_max = torch.tensor([N] * B)
        flat = torch.empty((sum(n_max), *patches.shape[2:]), dtype=patches.dtype, device=patches.device)
        for n in range(n_max.shape[0]):
            flat[n_max[:n].sum():n_max[:n + 1].sum()] = patches[n, :n_max[n]]
        out_flat = torch.cat([model.descriptor(flat[i:i + chunk].to(device)) for i in range(0, flat.shape[0], chunk)])
        out = torch.empty((B, N, 128), dtype=patches.dtype, device=device)
        for n in range(n_max.shape[0]):
            out[n, :n_max[n]] = out_flat[sum(n_max[:n]):sum(n_max[:n+1])]
        return out

    with torch.no_grad():
        try:
            desc0 = describe(data["patches0"], n_max=data.get("n0", None))
            desc1 = describe(data["patches1"], n_max=data.get("n1", None))
        except ValueError:
            return {"void": (torch.tensor([0]), 0, False)}

    pred = model.graph({
        "descriptors0": desc0,
        "keypoints0": data["keypoints0"],
        "descriptors1": desc1,
        "keypoints1": data["keypoints1"],
        "view0": {
            "image_size": (1, 1)
        },
        "view1": {
            "image_size": (1, 1)
        },
    })

    losses, metrics = model.graph.loss(pred, data)

    if validation:
        return {
            k: (v, -1.0, True) for (k, v) in metrics.items()
        }
    else:
        return {"loss": (losses["total"].mean(), 1.0, True)}
