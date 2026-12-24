"""
Multimodal Graph Transformer for Individual Cortical Parcellation
=================================================================
PyTorch 2.x  |  torch-geometric  |  HCP 32k surface

Architecture
------------
1. Graph construction     -- surface mesh + top-k RSFC long-range edges
2. Cross-modal attention  -- fMRI × dMRI × sMRI per vertex
3. Graph transformer      -- sparse attention over cortical graph
4. Confidence mask        -- subject-specific vertex weighting
5. Classification head    -- softmax over N parcels

Loss
----
L = L_atlas (confidence-weighted CE) + λ * L_homog (intra-parcel RSFC variance)
"""

# ── Dependencies ─────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Any, Dict, Optional
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, add_self_loops, softmax
from torch_geometric.loader import DataLoader
from torch.optim import AdamW
from torch_geometric.nn import global_add_pool, GraphNorm
from torch_geometric.nn import GINConv, GPSConv
from torch_geometric.nn.attention import PerformerAttention
import torch_geometric.transforms as T
from torch_geometric.data import Dataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_scatter from pandora import scatter_softmax
from scipy.sparse import csr_matrix

from pandora.core import inout
from pandora.core import config
from pandora.core import helpers
import time
import os
from soma import aims  # type: ignore


# ══════════════════════════════════════════════════════════════════════════════
# 1.  GRAPH CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════
def build_surface_edges(mesh) -> torch.Tensor:
    """Convert triangular face list to COO edge_index (undirected + self-loops)."""
    n_vertices = len(mesh.vertex())
    edges = []
    for tri in mesh.polygon():
        a, b, c = tri
        edges += [(a, b), (b, c), (a, c)]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_index = to_undirected(edge_index, num_nodes=n_vertices)
    edge_index, _ = add_self_loops(edge_index, num_nodes=n_vertices)
    return edge_index  # [2, E]


class GraphDataset(Dataset):
    def __init__(self, conf, phenotypes_dict, subjects, pre_transform=None,
                 transform=None):
        self.conf = conf
        self.phenotypes_dict = phenotypes_dict
        self.subjects = [s for s in subjects if self.is_valid(s)]
        atlas = inout.load_parcellation(conf, 'default')
        self.atlas_labels = torch.tensor(atlas, dtype=torch.long)
        super().__init__(pre_transform, transform)

    def is_valid(self, subject):
        c1 = os.path.exists(self.conf['mesh'].format(subject=subject))
        c = [c1]
        for key in phenotypes_dict:
            phenotype = helpers.get_name(self.phenotypes_dict[key])
            c2 = os.path.exists(helpers.get_matrix_filename(conf, phenotype,
                                                            subject,
                                                            '_profiles',
                                                            False))
            c.append(c2)
        return np.all(c)

    def len(self):
        return len(self.subjects)

    def get(self, idx):
        # Load atlas
        # Load mesh and build edges
        subject = self.subjects[idx]
        mesh = inout.load_mesh(conf, subject)
        # Load profiles
        archi_pheno = helpers.get_name(phenotypes_dict['architecture'])
        archi_profiles = inout.read_matrix(conf, archi_pheno, subject,
                                           '_profiles')
        sc_profiles = inout.read_matrix(conf, phenotypes_dict['sc'],
                                        subject, '_profiles')
        fc_profiles = inout.read_matrix(conf, phenotypes_dict['fc'],
                                        subject, '_profiles')
        # All profiles need to be loaded
        # if not (inout.is_empty(archi_profiles) or inout.is_empty(sc_profiles)
        #         or inout.is_empty(fc_profiles) or inout.is_empty(mesh)):
        edge_index = build_surface_edges(mesh)
        return Data(
            archi=torch.tensor(archi_profiles, dtype=torch.float32),
            sc=torch.tensor(sc_profiles, dtype=torch.float32),
            fc=torch.tensor(fc_profiles, dtype=torch.float32),
            edge_index=edge_index,
            num_nodes=len(mesh.vertex()),
            atlas_labels=self.atlas_labels
        )

# ══════════════════════════════════════════════════════════════════════════════
# 2.  CROSS-MODAL ATTENTION
# ══════════════════════════════════════════════════════════════════════════════

# class CrossModalAttention(nn.Module):
#     """
#     Per-vertex cross-attention: Q = source modality, K/V = target modality.
#     Lets fMRI tokens selectively draw on structural (dMRI/sMRI) context.
#     Input/output shape: [B, V, d_model]
#     """
#     def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
#         super().__init__()
#         self.attn   = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
#         self.norm_q  = nn.LayerNorm(d_model)
#         self.norm_kv = nn.LayerNorm(d_model)
#         self.norm_ff = nn.LayerNorm(d_model)
#         self.ff = nn.Sequential(
#             nn.Linear(d_model, d_model * 2),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(d_model * 2, d_model),
#         )

#     def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
#         attn_out, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv))
#         q += attn_out
#         q += self.ff(self.norm_ff(q))
#         return q  # [B, V, d]


# class TriModalFusion(nn.Module):
#     """
#     Fuse rsfMRI, dMRI, sMRI with two cascaded cross-attention steps:
#       Step 1: fMRI attends to SC  (structural constrains functional)
#       Step 2: fused token attends to architecture
#     Returns single fused vertex embedding [B, V, d_model].
#     """
#     def __init__(self, d_archi: int, d_sc: int, d_fc: int, d_model: int, n_heads: int = 4):
#         super().__init__()
#         self.proj_archi = nn.Linear(d_archi, d_model)
#         self.proj_sc    = nn.Linear(d_sc,    d_model)
#         self.proj_fc  = nn.Linear(d_fc,  d_model)
#         self.cross_fc_sc   = CrossModalAttention(d_model, n_heads)
#         self.cross_fused_m = CrossModalAttention(d_model, n_heads)
#         self.out_proj = nn.Linear(d_model, d_model)

#     def forward(
#         self,
#         archi: torch.Tensor,  # [B, V, d_morph]
#         sc:    torch.Tensor,  # [B, V, d_sc]
#         fc:  torch.Tensor,  # [B, V, d_rsfc]
#     ) -> torch.Tensor:
#         q     = self.proj_fc(fc)
#         k_archi   = self.proj_archi(archi)
#         k_sc  = self.proj_sc(sc)
#         fused = self.cross_fc_sc(q, k_sc)
#         fused = self.cross_fused_m(fused, k_archi)
#         return self.out_proj(fused)  # [B, V, d_model]


def expand_edge_index_sparse(
    edge_index: torch.Tensor,   # [2, E]
    n_nodes:    int,
    n_hops:     int = 1,
) -> torch.Tensor:
    """
    Memory-efficient version using scipy sparse matrix powers.
    Use this for large graphs (V > 5000).
    """

    if n_hops == 1:
        return edge_index

    row = edge_index[0].numpy()
    col = edge_index[1].numpy()
    data = np.ones(len(row), dtype=np.float32)

    A = csr_matrix((data, (row, col)), shape=(n_nodes, n_nodes))

    reachable = A.copy()
    power = A.copy()
    for _ in range(n_hops - 1):
        power = power @ A
        reachable = reachable + power

    # Convert nonzeros back to edge_index
    reachable = reachable.tocoo()
    src = torch.tensor(reachable.row, dtype=torch.long)
    dst = torch.tensor(reachable.col, dtype=torch.long)
    return torch.stack([src, dst], dim=0)    # [2, E_expanded]


class LocalCrossmodalAttention(nn.Module):
    """
    Bidirectional sparse multi-head cross-attention between two modalities.
    Attention restricted to n_hops neighborhood of each vertex.
    edge_index is expanded once at first forward call and cached.
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_hops:  int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % n_heads == 0

        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.scale = self.d_k ** -0.5
        self.n_hops = n_hops

        self.W_q_a = nn.Linear(d_model, d_model, bias=False)
        self.W_k_a = nn.Linear(d_model, d_model, bias=False)
        self.W_v_a = nn.Linear(d_model, d_model, bias=False)
        self.W_q_b = nn.Linear(d_model, d_model, bias=False)
        self.W_k_b = nn.Linear(d_model, d_model, bias=False)
        self.W_v_b = nn.Linear(d_model, d_model, bias=False)

        self.out_a = nn.Linear(d_model, d_model)
        self.out_b = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm_a = nn.LayerNorm(d_model)
        self.norm_b = nn.LayerNorm(d_model)
        self.norm_ffa = nn.LayerNorm(d_model)
        self.norm_ffb = nn.LayerNorm(d_model)
        self.ff_a = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
        )
        self.ff_b = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
        )

        # Cache expanded edge_index — recomputed only if graph changes
        self._edge_cache: dict = {}

    def _get_edge_index(self,
                        edge_index: torch.Tensor,
                        n_nodes: int
    ) -> torch.Tensor:
        """Return k-hop expanded edge_index, computed once then cached."""
        key = (edge_index.data_ptr(), n_nodes, self.n_hops)
        if key not in self._edge_cache:
            expanded = expand_edge_index_sparse(edge_index, n_nodes,
                                                self.n_hops)
            self._edge_cache[key] = expanded.to(edge_index.device)
        return self._edge_cache[key]

    def _attn(
        self,
        Q_src: torch.Tensor,   # [B, E, n_heads, d_k]
        K_dst: torch.Tensor,   # [B, E, n_heads, d_k]
        V_dst: torch.Tensor,   # [B, E, n_heads, d_k]
        dst:   torch.Tensor,   # [E]
        B:     int,
        V:     int,
    ) -> torch.Tensor:
        E = dst.shape[0]

        scores = (Q_src * K_dst).sum(dim=-1) * self.scale        # [B, E, n_heads]

        dst_exp = dst.view(1, E, 1).expand(B, E, self.n_heads)
        weights = scatter_softmax(scores, dst_exp, dim=1)          # [B, E, n_heads]
        # weights = softmax(scores, dst_exp, dim=1)
        weights = self.drop(weights)

        weighted = weights.unsqueeze(-1) * V_dst                   # [B, E, n_heads, d_k]
        out = torch.zeros(B, V, self.n_heads, self.d_k,
                          device=Q_src.device, dtype=Q_src.dtype)
        dst_exp2 = dst.view(1, E, 1, 1).expand(B, E, self.n_heads, self.d_k)
        out.scatter_add_(1, dst_exp2, weighted)

        return out.reshape(B, V, self.n_heads * self.d_k)          # [B, V, d_model]

    def forward(
        self,
        a:          torch.Tensor,   # [B, V, d_model]
        b:          torch.Tensor,   # [B, V, d_model]
        edge_index: torch.Tensor,   # [2, E]  original 1-hop edges
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, V, _ = a.shape

        # Expand edge_index to n_hops neighborhood (cached after first call)
        edge_index = self._get_edge_index(edge_index, V)
        src, dst = edge_index[0], edge_index[1]

        # Project into heads
        split = lambda x: x.view(B, V, self.n_heads, self.d_k)
        Q_a = split(self.W_q_a(self.norm_a(a)))
        K_a = split(self.W_k_a(self.norm_a(a)))
        V_a = split(self.W_v_a(self.norm_a(a)))
        Q_b = split(self.W_q_b(self.norm_b(b)))
        K_b = split(self.W_k_b(self.norm_b(b)))
        V_b = split(self.W_v_b(self.norm_b(b)))

        # Gather per-edge features
        Q_a_src = Q_a[:, src]
        K_b_dst = K_b[:, dst]
        V_b_dst = V_b[:, dst]
        Q_b_src = Q_b[:, src]
        K_a_dst = K_a[:, dst]
        V_a_dst = V_a[:, dst]

        # Both directions
        out_a = self._attn(Q_a_src, K_b_dst, V_b_dst, dst, B, V)
        out_b = self._attn(Q_b_src, K_a_dst, V_a_dst, dst, B, V)

        # Residual + FF
        a = a + self.drop(self.out_a(out_a))
        a = a + self.drop(self.ff_a(self.norm_ffa(a)))
        b = b + self.drop(self.out_b(out_b))
        b = b + self.drop(self.ff_b(self.norm_ffb(b)))

        return a, b


class AttentionModalityFusion(nn.Module):
    def __init__(
        self,
        d_input: int,
        d_pe: int,
        d_model: int,
        n_heads: int = 2,
        n_hops: int = 1,  # neighborhood radius for attention
        dropout: float = 0.1,
    ):
        super().__init__()
        # Modalities
        self.proj_archi = nn.Linear(d_input, d_model)
        self.proj_sc = nn.Linear(d_input, d_model)
        self.proj_fc = nn.Linear(d_input, d_model)

        # Both cross-attention layers now restricted to neighbors
        self.cross_sc_fc = LocalCrossmodalAttention(d_model, n_heads,
                                                    n_hops, dropout)
        self.cross_sc_archi = LocalCrossmodalAttention(d_model, n_heads,
                                                       n_hops, dropout)
        self.cross_fc_archi = LocalCrossmodalAttention(d_model, n_heads,
                                                       n_hops, dropout)
        # Positional encoding
        self.pe_lin = nn.Linear(d_pe, d_pe)
        self.pe_norm = GraphNorm(d_pe)  # TODO use layer norm ?
        # Output projectio
        self.out_proj = nn.Linear(d_model * 3 + d_pe, d_model)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(
        self,
        data: Data,
    ) -> torch.Tensor:
        archi = self.proj_archi(data.archi.unsqueeze(0))
        sc = self.proj_sc(data.sc.unsqueeze(0))
        fc = self.proj_fc(data.fc.unsqueeze(0))
        x_pe = self.pe_norm(data.pe, data.batch)
        pe = self.pe_lin(x_pe).unsqueeze(0)
        edge_index = data.edge_index

        # All three pairs attend symmetrically and simultaneously
        sc1, fc1 = self.cross_sc_fc(sc, fc, edge_index)
        sc2, archi1 = self.cross_sc_archi(sc, archi, edge_index)
        fc2, archi2 = self.cross_fc_archi(fc, archi, edge_index)

        # Each modality accumulates updates from both its partners
        archi_out = archi1 + archi2
        sc_out = sc1 + sc2
        fc_out = fc1 + fc2

        # Concatenate all three and project to d_model
        fused = torch.cat([archi_out, sc_out, fc_out, pe], dim=-1)  # [B, V, d_model*3]
        return self.norm_out(self.out_proj(fused))               # [B, V, d_model]


class ModalityFusion(nn.Module):
    def __init__(
        self,
        d_input: int,
        d_pe: int,
        d_model: int,
    ):
        super().__init__()
        # Modalities
        self.proj_archi = nn.Linear(d_input, d_model)
        self.proj_sc = nn.Linear(d_input, d_model)
        self.proj_fc = nn.Linear(d_input, d_model)
        # Positional encoding
        self.pe_lin = nn.Linear(d_pe, d_pe)
        self.pe_norm = GraphNorm(d_pe)  # TODO use layer norm ?
        # Output projection
        self.out_proj = nn.Linear(d_model * 3 + d_pe, d_model)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(
        self,
        # archi:      torch.Tensor,   # [B, V, d_archi]
        # sc:         torch.Tensor,   # [B, V, d_sc]
        # fc:         torch.Tensor,   # [B, V, d_fc]
        data: Data,
    ) -> torch.Tensor:
        archi = self.proj_archi(data.archi.unsqueeze(0))
        sc = self.proj_sc(data.sc.unsqueeze(0))
        fc = self.proj_fc(data.fc.unsqueeze(0))
        x_pe = self.pe_norm(data.pe, data.batch)
        pe = self.pe_lin(x_pe).unsqueeze(0)

        # Concatenate all three and project to d_model
        fused = torch.cat([archi, sc, fc, pe], dim=-1)  # [B, V, d_model*3]
        return self.norm_out(self.out_proj(fused))               # [B, V, d_model]


# ══════════════════════════════════════════════════════════════════════════════
# 3.  GRAPH TRANSFORMER (GPS)
# ══════════════════════════════════════════════════════════════════════════════
# From PyG
class RedrawProjection:
    def __init__(self, model: torch.nn.Module,
                 redraw_interval: Optional[int] = None):
        self.model = model
        self.redraw_interval = redraw_interval
        self.num_last_redraw = 0

    def redraw_projections(self):
        if not self.model.training or self.redraw_interval is None:
            return
        if self.num_last_redraw >= self.redraw_interval:
            fast_attentions = [
                module for module in self.model.modules()
                if isinstance(module, PerformerAttention)
            ]
            for fast_attention in fast_attentions:
                fast_attention.redraw_projection_matrix()
            self.num_last_redraw = 0
            return
        self.num_last_redraw += 1


class GPS(nn.Module):
    """
    https://doi.org/10.48550/arXiv.2205.12454
    """
    def __init__(self, channels: int, num_layers: int,
                 n_heads: int, dropout: float,
                 attn_type: str, attn_kwargs: Dict[str, Any]):
        super().__init__()

        # self.node_emb = nn.Embedding(d_input, channels - pe_dim)
        # self.pe_lin = nn.Linear(pe_dim, pe_dim)
        # self.pe_norm = GraphNorm(pe_dim)  # TODO use layer norm ?
        # self.edge_emb = nn.Embedding(4, channels)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            block = nn.Sequential(
                    nn.Linear(channels, channels),
                    nn.ReLU(),
                    nn.Linear(channels, channels),
            )
            conv = GPSConv(channels, GINConv(block), heads=n_heads,
                           dropout=dropout, act='relu', norm='layer_norm',
                           attn_type=attn_type,
                           attn_kwargs=attn_kwargs)
            self.convs.append(conv)
        self.redraw_projection = RedrawProjection(
            self.convs,
            redraw_interval=1000 if attn_type == 'performer' else None)

    def forward(self, x, edge_index, batch):
        # x_pe = self.pe_norm(pe, batch)
        # x = torch.cat((self.node_emb(x.squeeze(-1)), self.pe_lin(x_pe)), 1)
        # edge_attr = self.edge_emb(edge_attr)
        for conv in self.convs:
            # x = conv(x, edge_index, edge_attr, batch)
            x = conv(x, edge_index, batch)
        # x = global_add_pool(x, batch) ??
        return x


# ══════════════════════════════════════════════════════════════════════════════
# 4.  CONFIDENCE MASK
# ══════════════════════════════════════════════════════════════════════════════
class ConfidenceMask(nn.Module):
    """
    Per-vertex scalar confidence in (0, 1).
    High  → vertex is topographically stable; loss weighted heavily toward atlas.
    Low   → vertex is variable (association cortex); model is free to deviate.
    The mask is predicted from the vertex embedding, so it is subject-specific.
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)  # [V, 1]


# ══════════════════════════════════════════════════════════════════════════════
# 5.  FULL MODEL
# ══════════════════════════════════════════════════════════════════════════════

class MultimodalGTParc(nn.Module):
    """
    Multimodal Graph Transformer for Individual Cortical Parcellation.

    Parameters
    ----------
    n_parcels : parcels in reference atlas (360 = HCP-MMP, 180/hemisphere)
    d_input  : common input feature dim
    d_model   : shared embedding dimension
    n_layers  : graph transformer depth
    n_heads   : attention heads
    """
    def __init__(
        self,
        n_parcels: int = 362,
        d_input: int = 362,
        d_model: int = 64,
        d_pe: int = 8,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.fusion = AttentionModalityFusion(d_input, d_pe, d_model,
                                              n_heads, 1, dropout)
        # self.fusion = ModalityFusion(d_input, d_pe, d_model)
        # self.gtr = GraphTransformer(d_model, n_layers, n_heads,
        #                             dropout)
        self.gps = GPS(d_model, n_layers,
                       n_heads, dropout,
                       attn_type='performer', attn_kwargs={'dropout': 0.5})
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, n_parcels),
        )
        self.confidence = ConfidenceMask(d_model)
        # self.confidence = nn.Sigmoid()
        # self.head = nn.Linear(d_model, n_parcels)

    def forward(self, data) -> dict:
        # Step 1: fusion of modalities with positional encoding
        fused = self.fusion(data).squeeze(0)
        # Step 2: graph transformer
        # h = self.gtr(fused, batch.edge_index, batch.lap_pe, batch.coords)
        h = self.gps(fused, data.edge_index, data.batch)
        # Step 3: confidence mask + logits
        conf = self.confidence(h)   # [V, 1]
        logits = self.mlp(h)         # [V, n_parcels]

        return {
            "logits": logits,  # [V, n_parcels]
            "confidence": conf,    # [V, 1]
            "embeddings": h,       # [V, d]  for downstream analysis
        }


# ══════════════════════════════════════════════════════════════════════════════
# 6.  LOSS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def atlas_consistency_loss(
    logits:       torch.Tensor,  # [V, P]
    atlas_labels: torch.Tensor,  # [V]   reference parcel indices
    confidence:   torch.Tensor,  # [V, 1]
) -> torch.Tensor:
    """
    Confidence-weighted cross-entropy.
    Central parcel vertices (high confidence) contribute more to the loss,
    while boundary / topographically variable vertices contribute less.
    """
    ce = F.cross_entropy(logits, atlas_labels, reduction='none')  # [V]
    w = confidence.squeeze(-1).detach()                          # [V]
    return (w * ce).mean()


def intraparcel_homogeneity_loss(
    archi:  torch.Tensor,
    sc:     torch.Tensor,
    fc:     torch.Tensor,  # [V, C]
    logits: torch.Tensor,  # [V, P]
) -> torch.Tensor:
    """
    Soft intra-parcel feature loss.
    For each parcel, compute the soft-weighted mean feature profile,
    then penalise the average squared deviation from that mean.
    Minimising this encourages feature homogeneity within parcels.
    """
    features = [archi, sc, fc]
    loss = 0
    soft = F.softmax(logits, dim=-1)                            # [V, P]
    w_norm = soft.sum(0, keepdim=True).t() + 1e-8               # [P, 1]
    for feature in features:
        w_sum = soft.t() @ feature                                       # [P, C]
        parcel_mean = w_sum / w_norm                               # [P, C]
        assigned_mean = soft @ parcel_mean                          # [V, C]
        # assigned_mean = processing.normalization(assigned_mean,
        #                                          'l2')
        # loss += ((feature - assigned_mean) ** 2).mean()
        loss += F.mse_loss(feature, assigned_mean, reduction='mean')
    return loss / len(features)


class ParcellationLoss(nn.Module):
    """Combined loss: atlas consistency + intra-parcel homogeneity."""
    def __init__(self, lambda_homog: float = 100):
        super().__init__()
        self.lam = lambda_homog

    def forward(
            self, out: dict, atlas_labels: torch.Tensor, data: Data
    ) -> dict:
        archi = data.archi
        sc = data.sc
        fc = data.fc
        batch = data.batch
        L_atlas = atlas_consistency_loss(out["logits"],
                                         atlas_labels,
                                         out["confidence"])
        # L_homog = intraparcel_homogeneity_loss(archi, sc, fc, out["logits"])
        L_homog = 0.
        total = L_atlas + self.lam * L_homog
        return {"total": total, "atlas": L_atlas, "homog": L_homog}


# ══════════════════════════════════════════════════════════════════════════════
# 7.  TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════

def train(model: MultimodalGTParc, loader: DataLoader,
          n_epochs: int = 30, lr: float = 1e-3) -> MultimodalGTParc:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    model.to(device)
    criterion = ParcellationLoss(lambda_homog=0.)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                  patience=20,
                                  min_lr=0.00001)

    model.train()
    for epoch in range(n_epochs):
        t = time.time()
        total_loss = 0.
        acc = 0.
        for data in loader:
            data.to(device)
            optimizer.zero_grad()
            model.gps.redraw_projection.redraw_projections()
            out = model(data)
            loss = atlas_consistency_loss(out['logits'],
                                          data.atlas_labels,
                                          out['confidence'])
            loss.backward()
            total_loss += loss
            acc += (out['logits'].argmax(1) == data.atlas_labels).float().mean()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            # scheduler.step()
        acc /= len(loader.dataset)
        total_loss /= len(loader.dataset)

        if epoch % 1 == 0:
            ti = time.time() - t
            print(f"epoch {epoch:03d} | "
                  f"total={total_loss:.4f} | "
                  f"acc={acc:.4f} | "
                  f"time={ti:.4f}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# 8.  PRE-TRAINING
# ══════════════════════════════════════════════════════════════════════════════
# Pre-training loop
# def pretrain(
#     model: MultimodalGTParc,             # fusion + encoder
#     dataset,           # list of Data objects, one per subject
#     atlas_labels: torch.Tensor,
#     strategy: str = 'masked',   # 'masked' | 'contrastive' | 'crossmodal'
#     n_epochs: int = 50,
#     lr: float = 1e-3,
# ) -> MultimodalGTParc:
#     criterion = ParcellationLoss(lambda_homog=0.)
#     objective = AtlasPrediction(model.fusion, model.encoder)
#     opt = AdamW(objective.parameters(), lr=lr, weight_decay=1e-4)
#     sched = CosineAnnealingLR(opt, T_max=n_epochs * len(dataset))

#     for epoch in range(n_epochs):
#         total_loss = 0.0
#         for data in loader:                     # one subject at a time
#             opt.zero_grad()
#             loss = objective(data)
#             loss.backward()
#             nn.utils.clip_grad_norm_(objective.parameters(), 1.0)
#             opt.step()
#             sched.step()
#             total_loss += loss.item()

#         print(f"epoch {epoch:03d} | loss {total_loss/len(dataset):.4f}")

#     # After pretraining: discard the objective heads,
#     # keep only the encoder and fusion weights
#     return model
# ══════════════════════════════════════════════════════════════════════════════
# 9.  TEST
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    conf = config.load_conf('glasser')
    confs = config.load_confs('constellation-mrtrix', 'constellation-mrtrix-atlas')
    multimodal = ['thicknesscorr', 'myelin',
                  'ndi', 'odi', 'fa', 'md']
    phenotypes_dict = {'architecture': multimodal,
                       'sc': 'sc_mrtrix', 'fc': 'rs'}
    # Load dataset
    subjects = helpers.read_subjects(conf)
    # Positional encoding
    d_pe = 8
    transform = T.AddLaplacianEigenvectorPE(d_pe, attr_name='pe',
                                            is_undirected=True)
    dataset = GraphDataset(conf, phenotypes_dict, subjects[:100],
                           transform=transform)
    # TODO add structural encoding ?
    # Create batch loader
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True
    )

    # Init model
    model = MultimodalGTParc(
        n_parcels=363, d_input=362, d_pe=d_pe,
        d_model=64, n_layers=8, n_heads=4
    )
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    model = train(model, loader, n_epochs=30)


    # Inference mode
    # model.eval()
    # with torch.inference_mode():
    #     out = model(data)
    # parcellation = out["logits"].argmax(dim=-1)   # [V] individual parcel map
    # confidence = out["confidence"].squeeze(-1)  # [V] per-vertex confidence
    # print(f"\nParcellation shape: {parcellation.shape}")
    # print(f"Mean confidence: {confidence.mean():.3f}")
    # array = parcellation.detach().cpu().numpy().astype(np.int16)
    # tex = aims.TimeTexture_S16()
    # tex[0].assign(array)
    # nom = helpers.get_nomenclature(conf)
    # if nom is not None:
    #     tex.header()['GIFTI_labels_table'] = nom
    # aims.write(tex, '/neurospin/hbp/Users/clanglet/scratch/mgtparc_100.gii')