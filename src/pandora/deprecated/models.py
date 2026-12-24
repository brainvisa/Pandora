import os
import time
import numpy as np
import pandas as pd
import random
# import optuna
import json
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch_geometric.data import Data
from torch_geometric.data import Dataset as pygDataset
from torch_geometric.loader import DataLoader as pygDataLoader
from sklearn.metrics import calinski_harabasz_score
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted

from multiprocessing import Pool

from pandora.core import helpers
from pandora.core import inout
from pandora.core import config


NB_THREADS = int(os.environ.get("OMP_NUM_THREADS", 6))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class SphericalKMeans(BaseEstimator,
                      ClusterMixin,
                      TransformerMixin):
    """
    Spherical K-Means clustering.

    Spherical K-Means clusters samples based on cosine similarity.
    Samples and centroids are constrained to the unit hypersphere.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters.

    max_iter : int, default=300
        Maximum number of iterations.

    tol : float, default=1e-4
        Convergence tolerance on the change in the centroids.

    n_init : int, default=10
        Number of independent initializations.

    random_state : int or None, default=None
        Random seed.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Cluster centroids. Each centroid has unit L2 norm.

    labels_ : ndarray of shape (n_samples,)
        Labels of each sample.

    inertia_ : float
        Sum of cosine distances to the assigned centroid.

    n_iter_ : int
        Number of iterations performed by the best initialization.
    """

    def __init__(
        self,
        n_clusters=8,
        max_iter=300,
        tol=1e-4,
        n_init=10,
        random_state=None,
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state

    @staticmethod
    def _normalize(X):
        norms = np.linalg.norm(X, axis=1, keepdims=True)

        if np.any(norms == 0):
            raise ValueError(
                "Spherical K-Means does not support zero vectors."
            )

        return X / norms

    def _init_centroids(self, X, rng):
        """Initialize centroids by sampling observations."""
        indices = rng.choice(
            X.shape[0],
            size=self.n_clusters,
            replace=False,
        )

        return X[indices].copy()

    def _fit_single(self, X, rng):
        centroids = self._init_centroids(X, rng)

        for iteration in range(1, self.max_iter + 1):
            # Cosine similarity because both X and centroids are normalized.
            similarities = X @ centroids.T

            labels = np.argmax(similarities, axis=1)

            new_centroids = np.zeros_like(centroids)

            for k in range(self.n_clusters):
                mask = labels == k

                if np.any(mask):
                    centroid = X[mask].sum(axis=0)
                    norm = np.linalg.norm(centroid)

                    if norm > 0:
                        new_centroids[k] = centroid / norm
                    else:
                        # Empty/degenerate cluster: reinitialize it.
                        new_centroids[k] = X[
                            rng.integers(X.shape[0])
                        ]
                else:
                    # Empty cluster: reinitialize it.
                    new_centroids[k] = X[
                        rng.integers(X.shape[0])
                    ]

            # Centroid convergence.
            shift = np.max(
                np.linalg.norm(
                    new_centroids - centroids,
                    axis=1,
                )
            )

            centroids = new_centroids

            if shift <= self.tol:
                break

        # Final assignment using the final centroids.
        similarities = X @ centroids.T
        labels = np.argmax(similarities, axis=1)

        # Cosine distance = 1 - cosine similarity.
        inertia = np.sum(
            1.0 - similarities[np.arange(X.shape[0]), labels]
        )

        return centroids, labels, inertia, iteration

    def fit(self, X, y=None):
        """
        Fit spherical K-Means to X.
        """
        X = check_array(
            X,
            accept_sparse=False,
            ensure_2d=True,
            dtype=np.float64,
        )

        if self.n_clusters > X.shape[0]:
            raise ValueError(
                "n_clusters cannot be greater than n_samples."
            )

        if self.n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")

        if self.n_init < 1:
            raise ValueError("n_init must be >= 1.")

        X = self._normalize(X)

        rng = np.random.default_rng(self.random_state)

        best_inertia = np.inf
        best_centroids = None
        best_labels = None
        best_n_iter = None

        for _ in range(self.n_init):
            centroids, labels, inertia, n_iter = (
                self._fit_single(X, rng)
            )

            if inertia < best_inertia:
                best_inertia = inertia
                best_centroids = centroids
                best_labels = labels
                best_n_iter = n_iter

        self.cluster_centers_ = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter
        self.n_features_in_ = X.shape[1]

        return self

    def predict(self, X):
        """
        Predict the closest cluster for each sample.
        """
        check_is_fitted(self, "cluster_centers_")

        X = check_array(
            X,
            accept_sparse=False,
            ensure_2d=True,
            dtype=np.float64,
        )

        X = self._normalize(X)

        similarities = X @ self.cluster_centers_.T

        return np.argmax(similarities, axis=1)

    def transform(self, X):
        """
        Return cosine distances to each cluster center.

        Returns
        -------
        distances : ndarray of shape (n_samples, n_clusters)
        """
        check_is_fitted(self, "cluster_centers_")

        X = check_array(
            X,
            accept_sparse=False,
            ensure_2d=True,
            dtype=np.float64,
        )

        X = self._normalize(X)

        similarities = X @ self.cluster_centers_.T

        return 1.0 - similarities

    def fit_predict(self, X, y=None):
        """
        Fit the model and return cluster labels.
        """
        return self.fit(X, y).labels_

    def score(self, X, y=None):
        """
        Return the negative spherical K-Means objective.

        Higher is better, following scikit-learn's estimator
        convention.
        """
        distances = self.transform(X)
        return -np.sum(np.min(distances, axis=1))


# Deep models
class LinearClassifier(nn.Module):
    def __init__(self, dim, nclasses):
        super().__init__()
        self.classifier = nn.Linear(dim, nclasses)

    def forward(self, x):
        logits = self.classifier(x)
        return logits


class MLPClassifier(nn.Module):
    def __init__(self, dim, nclasses):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(dim // 2, nclasses)
        )

    def forward(self, x):
        logits = self.classifier(x)
        return logits


class Classifier(nn.Module):
    def __init__(self, n_features, n_classes, model_type,
                 hidden_dim=512, dropout=0.2):
        # Keep params
        self.n_features = n_features
        self.n_classes = n_classes
        self.model_type = model_type
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        super().__init__()

        if model_type == "linear":
            self.model = nn.Linear(n_features, n_classes)

        elif model_type == "mlp":
            self.model = nn.Sequential(
                nn.Linear(n_features, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_classes)
            )

        elif model_type == "mlp2":
            self.model = nn.Sequential(
                nn.Linear(n_features, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),

                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),

                nn.Linear(hidden_dim, n_classes)
            )

    def forward(self, x):
        # x: [batch, vertices, features]
        # Same network applied independently to every vertex.
        logits = self.model(x)
        return logits


class SphericalEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, out_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        z = self.net(x)
        z = F.normalize(z, p=2, dim=-1)   # Project onto hypersphere
        return z


class SharedEncoder(nn.Module):
    # Siamese encoder -- outputs unit-norm latents (hypersphere)
    def __init__(self, input_dim=2030, hidden=512, latent=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(hidden, latent),
            nn.LayerNorm(latent),
            nn.GELU()
        )

    # def forward(self, x):
    #     return self.net(x)
    def forward(self, x, debug=False):
        for i, layer in enumerate(self.net):
            x = layer(x)
            if debug:
                print(
                    i,
                    layer.__class__.__name__,
                    torch.isnan(x).any().item(),
                    x.min().item(),
                    x.max().item()
                )
        return x
        # return F.normalize(z, p=2, dim=-1)


class ModalityEncoder(nn.Module):
    def __init__(self, input_dim=2030, hidden=512, latent=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, latent),
        )

    def forward(self, z):
        return self.net(z)


class ModalityDecoder(nn.Module):
    # decodes a modality's raw features back out of the fused embedding
    def __init__(self, output_dim=2030, hidden=512, latent=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, z):
        return self.net(z)


class VertexFusion(nn.Module):
    def __init__(
        self,
        input_dim=2030,
        latent_dim=256,
        output_dim=128,
    ):
        super().__init__()

        # # Encode each modality independantly
        # self.encoders = nn.ModuleList([
        #     ModalityEncoder(input_dim=input_dim, hidden=1024,
        #                     latent=512)
        #     for _ in range(3)
        # ])
        # self.encoder = SharedEncoder(
        #     input_dim=512,
        #     hidden=2*latent_dim,
        #     latent=latent_dim,
        # )

        self.encoder = SharedEncoder(
            input_dim=input_dim,
            hidden=2*latent_dim,
            latent=latent_dim,
        )

        # modality reliability
        self.gate = nn.Sequential(
            nn.Linear(3 * latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 3)
        )

        # interaction projector
        self.interaction = nn.Sequential(
            nn.Linear(6 * latent_dim, 2 * latent_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(2 * latent_dim, output_dim)
        )

        self.residual = nn.Linear(latent_dim, output_dim)

        # ---------- reconstruction heads (auxiliary, off pre-norm embedding) ----------
        self.decoders = nn.ModuleList([
            ModalityDecoder(output_dim=input_dim, hidden=2*latent_dim,
                            latent=output_dim)
            for _ in range(3)
        ])

        self.pair_decoder = nn.Sequential(
            nn.Linear(output_dim, 2 * latent_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(2 * latent_dim, 3 * latent_dim)
        )

    def forward(self, x, return_recon=False, debug=False):
        """
        x : (N, 3, input_dim), each x[:, i] assumed unit-norm (on hypersphere)
        N can be batch_size * num_vertices
        """
        [z1, z2, z3] = [x[:, i] for i in range(3)]
        # [z1, z2, z3] = [enc(x[:, i]) for i, enc in enumerate(self.encoders)]

        h1 = self.encoder(z1)
        h2 = self.encoder(z2)
        h3 = self.encoder(z3)

        # h1 = self.encoder(x[:, 0])
        # h2 = self.encoder(x[:, 1])
        # h3 = self.encoder(x[:, 2])
        if debug:
            print(torch.isnan(h1).any(), torch.isinf(h1).any())
            print(torch.isnan(h2).any(), torch.isinf(h2).any())
            print(torch.isnan(h3).any(), torch.isinf(h3).any())

        # ---------- gating ----------
        gate = self.gate(torch.cat([h1, h2, h3], dim=-1))
        if debug:
            print("gate logits", gate)
        gate = F.softmax(gate, dim=-1)
        if debug:
            print("gate", gate)

        fused = (gate[:, 0:1]*h1 + gate[:, 1:2]*h2 + gate[:, 2:3]*h3)
        if debug:
            print("fused", fused)
        # ---------- complementary interactions ----------
        p12 = h1*h2
        p13 = h1*h3
        p23 = h2*h3

        interaction = torch.cat(
            [h1, h2, h3, p12, p13, p23],
            dim=-1,
        )
        interaction = self.interaction(interaction)
        residual = self.residual(fused)
        embedding = interaction + residual
        if debug:
            print("interaction", interaction)
            print("residual", self.residual)
            print("embedding", embedding)
        # embedding = F.normalize(pre_norm, p=2, dim=-1)

        if not return_recon:
            return embedding

        # ---------- reconstruction (auxiliary, training-time only) ----------
        # decode from embedding (post-normalize) — the actual deployed representation,
        # so gradients only shape direction, never the discarded magnitude of pre_norm
        recons = [dec(embedding) for dec in self.decoders]

        pair_recon = self.pair_decoder(embedding)
        # pair_recon = F.normalize(pair_recon, p=2, dim=-1)

        pair_target = torch.cat([p12, p13, p23], dim=-1).detach()
        # pair_target = F.normalize(pair_target, p=2, dim=-1)

        recon_out = {
            "recons": recons,
            "targets": [x[:, 0], x[:, 1], x[:, 2]],
            "pair_recon": pair_recon,
            "pair_target": pair_target,
            "gate": gate,
        }
        return embedding, recon_out


class MLPFusion(nn.Module):
    def __init__(
        self,
        input_dim=2030,
        latent_dim=256,
        output_dim=128,
    ):
        super().__init__()

        # self.modality_encoders = nn.ModuleList([
        #     ModalityEncoder(input_dim=input_dim, hidden=2*latent_dim,
        #                     latent=latent_dim)
        #     for _ in range(3)
        # ])

        # self.encoder = ModalityEncoder(
        #             input_dim=3*latent_dim,
        #             hidden=2*output_dim,
        #             latent=output_dim,
        #         )

        self.encoder = ModalityEncoder(
            input_dim=3*input_dim,
            hidden=latent_dim,
            latent=output_dim,
        )

        # ---------- reconstruction heads (auxiliary, off pre-norm embedding) ----------
        self.decoders = nn.ModuleList([
            ModalityDecoder(output_dim=input_dim, hidden=latent_dim,
                            latent=output_dim)
            for _ in range(3)
        ])

    def forward(self, x):
        """
        x : (N, 3, input_dim), each x[:, i] assumed unit-norm (on hypersphere)
        N can be batch_size * num_vertices
        """
        z = x.flatten(start_dim=1)  # (K*M, 3*D)

        # z1, z2, z3 = [enc(x[:, i]) for i, enc in
        #               enumerate(self.modality_encoders)]
        # z = torch.cat([z1, z2, z3], dim=-1)

        embedding = self.encoder(z)

        # ---------- reconstruction (auxiliary, training-time only) ----------
        # decode from embedding (post-normalize) — the actual deployed representation,
        # so gradients only shape direction, never the discarded magnitude of pre_norm
        recons = [dec(embedding) for dec in self.decoders]

        out = {
            "embedding": embedding,
            # "latents": [z1, z2, z3],
            "recons": recons,
            "targets": [x[:, 0], x[:, 1], x[:, 2]],
        }
        return out


# Utils
def batch_to_device(batch, device, keys=("x",)):
    return {
        k: (v.to(device, non_blocking=True) if k in keys and torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


# Dataset
def make_subject_paths(conf, phenotypes_dict, subjects):
    subject_paths = []
    for subject in subjects:
        valid = True
        paths = []
        for key in phenotypes_dict:
            phenotype = helpers.get_name(phenotypes_dict[key])
            filename = helpers.get_matrix_filename(conf, phenotype,
                                                   subject, append='_profiles_standard',
                                                   create_dir=False,
                                                   template=True, ext='npy')
            if not os.path.exists(filename):
                valid = False
                break
            paths.append(filename)
        if valid:
            subject_paths.append(paths)
    return subject_paths


def make_subject_paths_multimodal(conf, phenotype, subjects,
                                  validation_dict={}):
    subject_paths, validation_paths = [], []
    for subject in subjects:
        valid = True
        filename = helpers.get_matrix_filename(conf, phenotype,
                                               subject, append='_profiles',
                                               create_dir=False,
                                               template=True, ext='npy')
        if not os.path.exists(filename):
            valid = False
        # val_paths = []
        # for key in validation_dict:  # If different from {}
        #     phenotype = helpers.get_name(validation_dict[key])
        #     filename = helpers.get_matrix_filename(conf, phenotype,
        #                                            subject, append='_profiles_standard',
        #                                            create_dir=False,
        #                                            template=True, ext='npy')
        #     if not os.path.exists(filename):
        #         valid = False
        #         break
        #     val_paths.append(filename)
        if valid:
            subject_paths.append(filename)
            # validation_paths.append(val_paths)
    return subject_paths


class VertexDataset(Dataset):
    """
    Each subject's data lives in THREE separate .npy files, one per modality,
    each shaped (V, input_dim), float32, mmap-loaded.
    Row v must correspond to the same vertex across all three files.

    subject_paths: list of tuples/lists, one per subject:
        [(mod1_path, mod2_path, mod3_path), ...]
    """

    def __init__(self, subject_paths):
        self.subject_paths = subject_paths   # list of (path_m1, path_m2, path_m3)
        self._mmaps = {}   # subject_idx -> tuple of 3 memmap handles
        self.subject_sizes = [self._peek_num_vertices(paths[0]) for paths in subject_paths]

        # sanity check: all three modality files agree on vertex count
        for subj_idx, paths in enumerate(subject_paths):
            sizes = [self._peek_num_vertices(p) for p in paths]
            assert len(set(sizes)) == 1, (
                f"subject {subj_idx}: modality vertex counts don't match {sizes} "
                f"({paths})"
            )

    def _peek_num_vertices(self, path):
        with open(path, 'rb') as f:
            version = np.lib.format.read_magic(f)
            shape, _, _ = np.lib.format._read_array_header(f, version)
        return shape[0]

    def _get_mmaps(self, subject_idx):
        if subject_idx not in self._mmaps:
            paths = self.subject_paths[subject_idx]
            self._mmaps[subject_idx] = tuple(
                np.load(p, mmap_mode='r') for p in paths
            )
        return self._mmaps[subject_idx]

    def __len__(self):
        return sum(self.subject_sizes)

    def __getitem__(self, index):
        subject_idx, vertex_idx = index
        mm1, mm2, mm3 = self._get_mmaps(subject_idx)

        x1 = torch.as_tensor(mm1[vertex_idx], dtype=torch.float32)
        x2 = torch.as_tensor(mm2[vertex_idx], dtype=torch.float32)
        x3 = torch.as_tensor(mm3[vertex_idx], dtype=torch.float32)
        x = torch.stack([x1, x2, x3], dim=1)  # shape: (vertex_idx.size, 3, input_dim)

        return {"x": x, "subject_idx": subject_idx, "vertex_idx": vertex_idx}


class StratifiedSubjectBatchSampler(Sampler):
    def __init__(
        self,
        subject_sizes,
        subjects_per_batch,
        vertices_per_subject,
        excluded_indices=None,
        seed=None,
    ):
        self.subject_sizes = subject_sizes
        self.n_subjects = len(subject_sizes)
        self.K = subjects_per_batch
        self.M = vertices_per_subject
        self.rng = random.Random(seed)

        excluded = set(excluded_indices) if excluded_indices is not None else set()

        self.valid_indices = [
            [v for v in range(V) if v not in excluded]
            for V in subject_sizes
        ]

    def __iter__(self):
        # Shuffle subjects once each epoch
        subjects = list(range(self.n_subjects))
        self.rng.shuffle(subjects)

        # Yield batches of K subjects
        for i in range(0, self.n_subjects, self.K):
            batch = []

            for subj_idx in subjects[i:i + self.K]:
                valid = self.valid_indices[subj_idx]
                m = min(self.M, len(valid))
                vertex_choices = self.rng.sample(valid, m)
                # start = self.rng.randint(0, len(valid) - m)
                # vertex_choices = valid[start:start + m]

                batch.append((subj_idx, vertex_choices))

            yield batch

    def __len__(self):
        return (self.n_subjects + self.K - 1) // self.K


def collate_fn(batch):
    # batch: list of K subjects
    x = torch.cat([b["x"] for b in batch], dim=0)          # (K*M, 3, D)
    subject_idx = torch.cat([
        torch.full((len(b["vertex_idx"]),), b["subject_idx"], dtype=torch.long)
        for b in batch
    ])
    vertex_idx = torch.cat([
        torch.as_tensor(b["vertex_idx"], dtype=torch.long)
        for b in batch
    ])

    perm = torch.randperm(x.size(0))

    return {
        "x": x[perm],
        "subject_idx": subject_idx[perm],
        "vertex_idx": vertex_idx[perm],
    }


def make_dataloader(
    subject_paths,
    subjects_per_batch=8,
    vertices_per_subject=32,
    num_workers=8,
    excluded_indices=None,
    seed=None,
):
    dataset = VertexDataset(subject_paths)
    sampler = StratifiedSubjectBatchSampler(
        subject_sizes=dataset.subject_sizes,
        subjects_per_batch=subjects_per_batch,
        vertices_per_subject=vertices_per_subject,
        excluded_indices=excluded_indices,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )


def get_similarity(conf, phenotypes_dict, subject, mask=None):
    similarities = []
    for key in phenotypes_dict:
        phenotype = helpers.get_name(phenotypes_dict[key])
        sim = inout.read_matrix(conf, phenotype, subject,
                                append='_similarity')
        if mask is not None:
            sim = sim[mask, :]
        similarities.append(sim)
    sim_matrix = torch.tensor(np.concatenate(similarities, axis=1),
                              dtype=torch.float32)
    sim_matrix = torch.nan_to_num(sim_matrix)
    return sim_matrix


def get_profiles(conf, phenotypes_dict, subject, mask=None, format='dict'):
    if format not in ['dict', 'tensor']:
        raise Exception(f'Format `{format}` not supported')
    profiles_dict = {}
    profiles_list = []
    for key in phenotypes_dict:
        phenotype = helpers.get_name(phenotypes_dict[key])
        profiles = inout.read_matrix(conf, phenotype, subject,
                                     append='_profiles', template=True,
                                     ext='npy')
        # profiles = profiles.astype(np.float32, copy=False)
        print(profiles[np.isnan(profiles)].shape)
        if mask is not None:
            profiles = profiles[mask, :]
        torch_profiles = torch.as_tensor(profiles, dtype=torch.float32)
        if format == 'dict':
            profiles_dict[key] = torch_profiles
        elif format == 'tensor':
            profiles_list.append(torch_profiles)
    if format == 'dict':
        return profiles_dict
    elif format == 'tensor':
        # shape: (vertex_idx.size, 3, input_dim)
        profiles_tensor = torch.stack(profiles_list, dim=1)
        return profiles_tensor


def is_valid(conf, phenotypes_dict, subject):
    c = []
    for key in phenotypes_dict:
        phenotype = helpers.get_name(phenotypes_dict[key])
        c2 = os.path.exists(helpers.get_matrix_filename(conf,
                                                        phenotype,
                                                        subject,
                                                        '_similarity',
                                                        False))
        c.append(c2)
    return np.all(c)


def subsample(labels, percentage=0.2):
    """
    Keep specified percentage of each label
    """
    indices = []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        nb = int(percentage * idx.size)
        ridx = list(np.random.choice(idx, nb))
        indices.extend(ridx)
    return indices


class SimilarityDataset(pygDataset):
    def __init__(self, conf, phenotypes_dict, subjects, labels, percentage=1.,
                 exclude=[], validation=False):
        self.conf = conf
        self.phenotypes_dict = phenotypes_dict
        self.subjects = [s for s in subjects if is_valid(conf,
                                                         phenotypes_dict, s)]
        self.percentage = percentage
        self.validation = validation
        if exclude != []:
            self.mask = ~np.isin(labels, exclude)
            self.labels = torch.tensor(labels[self.mask], dtype=torch.long)
        else:
            self.mask = None
            self.labels = torch.tensor(labels, dtype=torch.long)
        super().__init__(self)

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, idx):
        subject = self.subjects[idx]
        # Load data
        sim_matrix = get_similarity(self.conf, self.phenotypes_dict, subject,
                                    self.mask)
        # Subsample
        if self.percentage != 1.:
            indices = subsample(self.labels, self.percentage)
            sim_matrix = sim_matrix[indices, :]
            self.labels = self.labels[indices]
        # Return data according to dataset type
        if self.validation:
            profiles_dict = get_profiles(self.conf, self.phenotypes_dict,
                                         subject, self.mask)
            return Data(id=subject,
                        sim=sim_matrix,
                        labels=self.labels,
                        profiles=profiles_dict)
        return Data(id=subject,
                    sim=sim_matrix,
                    labels=self.labels)


class ProfilesDataset(pygDataset):
    """

    subject_paths: list of paths
    """

    def __init__(self, subject_paths, mask=None, use_cache=False,
                 validation_dict={}):
        self.subject_paths = subject_paths   # list of paths
        self.mask = mask
        self.validation_dict = validation_dict
        self.use_cache = use_cache
        self.cache = {}
        self._mmaps = {}
        super().__init__(self)

    def _get_data(self, subject_idx):
        if subject_idx in self.cache:
            profiles = self.cache[subject_idx]
        else:
            path = self.subject_paths[subject_idx]
            profiles = np.load(path)
            if self.mask is not None:
                profiles = profiles[self.mask == 1]
            if self.use_cache:
                self.cache[subject_idx] = profiles
        return profiles

    def _get_mmaps(self, subject_idx):
        if subject_idx not in self._mmaps:
            path = self.subject_paths[subject_idx]
            self._mmaps[subject_idx] = np.load(path, mmap_mode='r')
        return self._mmaps[subject_idx]

    def __len__(self):
        return len(self.subject_paths)

    def __getitem__(self, index):
        mm = self._get_mmaps(index)
        if self.mask is not None:
            data = mm[self.mask == 1]
        else:
            data = mm

        x = torch.from_numpy(data)

        # return {"x": x, "subject_idx": subject_idx}
        # Return data according to dataset type
        # if self.validation_dict != {}:

        #     return Data(id=subject,
        #                 sim=sim_matrix,
        #                 labels=self.labels,
        #                 profiles=profiles_dict)
        return Data(x=x)


# Losses
def cosine_recon_loss(pred, target):
    # pred, target assumed unit-norm (or normalized internally)
    # 1 - cos_sim, averaged over batch. Range [0, 2], 0 = perfect match.
    return (1 - F.cosine_similarity(pred, target, dim=-1)).mean()


def reconstruction_loss(pred, target):
    return F.mse_loss(pred, target, reduction="mean")


def compute_recon_loss(recon_out, lambda_recon=0.2, lambda_pair=0.2):
    # Per-modality reconstruction losses (tensors)
    modality_losses = [
        # cosine_recon_loss(r, t)
        reconstruction_loss(r, t)
        for r, t in zip(recon_out["recons"], recon_out["targets"])
    ]

    # Mean reconstruction loss (tensor)
    recon_loss = sum(modality_losses) / len(modality_losses)

    if lambda_pair != 0.:
        # pair_recon_loss = cosine_recon_loss(recon_out["pair_recon"],
        #                                     recon_out["pair_target"])
        pair_recon_loss = reconstruction_loss(recon_out["pair_recon"],
                                              recon_out["pair_target"])
    else:
        pair_recon_loss = 0.

    total = lambda_recon * recon_loss + lambda_pair * pair_recon_loss
    logs = {"recon_loss": recon_loss.item()}
    if lambda_pair != 0.:
        logs["pair_recon_loss"] = pair_recon_loss.item()
    for i, loss in enumerate(modality_losses, start=1):
        logs[f'recon_loss_{i}'] = loss.item()
    return total, logs


class ReconLoss(nn.Module):
    def __init__(self, lambda_recon=1., lambda_pair=0.):
        super().__init__()
        self.lambda_recon = lambda_recon
        self.lambda_pair = lambda_pair

    def forward(self, out):
        # Per-modality reconstruction losses
        modality_losses = [
            reconstruction_loss(r, t)
            for r, t in zip(out["recons"], out["targets"])
        ]

        # Mean reconstruction loss
        recon_loss = sum(modality_losses) / len(modality_losses)

        # Pair reconstruction loss
        if self.lambda_pair != 0.0:
            pair_recon_loss = reconstruction_loss(
                out["pair_recon"],
                out["pair_target"],
            )
        else:
            pair_recon_loss = recon_loss.new_tensor(0.0)

        total = (
            self.lambda_recon * recon_loss
            + self.lambda_pair * pair_recon_loss
        )

        logs = {
            "total_loss": total.item(),
        }

        if self.lambda_pair != 0.0:
            logs["recon_loss"] = recon_loss.item()
            logs["pair_recon_loss"] = pair_recon_loss.item()

        for i, loss in enumerate(modality_losses, start=1):
            logs[f"recon_loss_{i}"] = loss.item()

        return total, logs


class PairwiseContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def pair_loss(self, z_a, z_b):
        """
        z_a, z_b: (N, D)

        Positive pair:
            z_a[i] <-> z_b[i]

        Negatives:
            z_a[i] <-> z_b[j], j != i
        """
        z_a = F.normalize(z_a, dim=-1)
        z_b = F.normalize(z_b, dim=-1)

        # (N, N): cosine similarities between every pair
        logits = z_a @ z_b.T
        logits = logits / self.temperature

        labels = torch.arange(
            z_a.size(0),
            device=z_a.device
        )

        # Symmetric: a -> b and b -> a
        loss_ab = F.cross_entropy(logits, labels)
        loss_ba = F.cross_entropy(logits.T, labels)

        return 0.5 * (loss_ab + loss_ba)

    def forward(self, out):
        [z1, z2, z3] = out["latents"]
        loss_12 = self.pair_loss(z1, z2)
        loss_13 = self.pair_loss(z1, z3)
        loss_23 = self.pair_loss(z2, z3)

        loss = (loss_12 + loss_13 + loss_23) / 3.0

        return loss, {
            "contrastive_loss_12": loss_12.detach(),
            "contrastive_loss_13": loss_13.detach(),
            "contrastive_loss_23": loss_23.detach(),
        }


def fusion_loss(out, temperature=0.07, lambda_recon=1.):
    contrastive = PairwiseContrastiveLoss(temperature=temperature)
    contrastive_loss, contrastive_logs = contrastive(out)
    recon_loss, recon_logs = compute_recon_loss(out, lambda_recon=lambda_recon,
                                                lambda_pair=0.)
    loss = contrastive_loss + lambda_recon * recon_loss
    contrastive_logs['total_loss'] = loss
    for (k, v) in recon_logs.items():
        contrastive_logs[k] = v
    return loss, contrastive_logs


def individualization_loss(logits, data):
    # CE loss
    CE = nn.CrossEntropyLoss()
    ce_loss = CE(logits, data.labels)
    # FH loss
    fh_loss = 0.
    profiles_dict = data.profiles
    for key in profiles_dict:
        fh_loss += feature_homogeneity_loss(logits, profiles_dict[key])
    fh_loss /= len(profiles_dict)
    # Return separate losses
    loss = {'ce': ce_loss, 'fh': fh_loss}
    return loss


def feature_homogeneity_loss(logits, features, eps=1e-8):
    """
    Soft feature homogeneity loss using MSE.

    Args:
        logits:   (N, K) tensor
                  model outputs
        features: (N, D) tensor
                  feature vector

    Returns:
        scalar loss
    """
    # Note: this is different from TSAI where they compute the predicted
    # parcel mean and compute a difference, but this should not be used,
    # e.g. when the vertex is hesitating between two classes with the same
    # probability and is equally distant from the two classes vectors.
    probs = torch.softmax(logits, dim=1)  # (N, K)

    # --------------------------------------------------
    # Soft centroids
    # --------------------------------------------------
    # (K, D)
    parcel_mass = probs.sum(dim=0).clamp_min(eps)
    centroids = (probs.T @ features) / parcel_mass[:, None]

    # --------------------------------------------------
    # Distance of every sample to every centroid
    # --------------------------------------------------
    # ||x||^2: (N,1)
    x2 = (features ** 2).sum(dim=1, keepdim=True)
    # ||mu||^2: (1,K)
    c2 = (centroids ** 2).sum(dim=1).unsqueeze(0)
    # x.mu: (N,K)
    mse = x2 + c2 - 2 * features @ centroids.T
    # Equal to ||x - mu||^2

    # Normalize by feature dimension
    mse = mse / features.size(1)

    # --------------------------------------------------
    # Weight distance by parcel probability
    # --------------------------------------------------
    loss = (probs * mse).sum() / probs.sum()
    return loss


def feature_homogeneity_corr_loss(logits, features, eps=1e-8):
    """
    Feature homogeneity loss based on Pearson correlation.

    Encourages each feature vector to be highly correlated with
    the soft centroid(s) associated with its predicted parcel.

    Args:
        logits:   (N, K) tensor
        features: (N, D) tensor

    Returns:
        scalar loss, minimized when correlation is maximized
    """
    probs = F.softmax(logits, dim=1)  # (N, K)

    # --------------------------------------------------
    # Soft centroids
    # --------------------------------------------------
    parcel_mass = probs.sum(dim=0).clamp_min(eps)  # (K,)

    centroids = (probs.T @ features) / parcel_mass[:, None]  # (K, D)

    # --------------------------------------------------
    # Pearson correlation between every feature vector
    # and every centroid
    # --------------------------------------------------
    # Center each vector over feature dimensions
    x = features - features.mean(dim=1, keepdim=True)       # (N, D)
    c = centroids - centroids.mean(dim=1, keepdim=True)     # (K, D)

    # Normalize
    x_norm = torch.sqrt((x ** 2).sum(dim=1, keepdim=True).clamp_min(eps))
    c_norm = torch.sqrt((c ** 2).sum(dim=1, keepdim=True).clamp_min(eps))

    x = x / x_norm
    c = c / c_norm

    # Pearson correlation = cosine similarity after centering
    corr = x @ c.T  # (N, K)

    # --------------------------------------------------
    # Weight correlation by parcel probability
    # --------------------------------------------------
    # Maximize correlation => minimize negative correlation
    loss = 1 - (probs * corr).sum() / probs.sum()

    return loss


def pairwise_feature_homogeneity_loss(
    logits,
    features,
    pairs_per_class=30,
    eps=1e-8,
):
    """
    Balanced pairwise feature-homogeneity loss.

    Each vertex is assigned to one class using argmax(logits).
    For each of the K classes, `pairs_per_class` pairs are sampled
    from vertices predicted to belong to that class.

    The loss minimizes:
        1 - Pearson correlation(x_i, x_j)

    over the sampled within-class pairs.

    This is O(K * pairs_per_class * D), not O(N^2).

    Args:
        logits:
            (N, K) tensor.
            N ~ 60000, K ~ 360.

        features:
            (N, D) tensor.

        pairs_per_class:
            Number of positive pairs sampled per class.
            10-15 is a good starting point for 360 classes.

        eps:
            Numerical stability constant.

    Returns:
        scalar loss
    """

    N, K = logits.shape
    device = features.device

    # --------------------------------------------------
    # Hard predicted classes
    # --------------------------------------------------
    labels = logits.argmax(dim=1)  # (N,)

    # --------------------------------------------------
    # Store sampled pairs
    # --------------------------------------------------
    pair_i = []
    pair_j = []

    # --------------------------------------------------
    # Sample pairs independently for each class
    # --------------------------------------------------
    for k in range(K):

        idx = torch.where(labels == k)[0]

        # Need at least two vertices
        if idx.numel() < 2:
            continue

        # --------------------------------------------------
        # Randomly sample 2 * pairs_per_class vertices
        #
        # Sampling with replacement is allowed here.
        # --------------------------------------------------
        n_pairs = pairs_per_class

        a = idx[
            torch.randint(
                0,
                idx.numel(),
                (n_pairs,),
                device=device,
            )
        ]

        b = idx[
            torch.randint(
                0,
                idx.numel(),
                (n_pairs,),
                device=device,
            )
        ]

        # Avoid self-pairs
        same = a == b

        while same.any():
            b[same] = idx[
                torch.randint(
                    0,
                    idx.numel(),
                    (same.sum(),),
                    device=device,
                )
            ]
            same = a == b

        pair_i.append(a)
        pair_j.append(b)

    # --------------------------------------------------
    # No valid pairs
    # --------------------------------------------------
    if len(pair_i) == 0:
        return features.sum() * 0.0

    pair_i = torch.cat(pair_i)
    pair_j = torch.cat(pair_j)

    # --------------------------------------------------
    # Gather feature pairs
    # --------------------------------------------------
    x = features[pair_i]  # (P, D)
    y = features[pair_j]  # (P, D)

    # --------------------------------------------------
    # Center each feature vector
    # Pearson correlation = cosine similarity
    # after centering
    # --------------------------------------------------
    x = x - x.mean(dim=1, keepdim=True)
    y = y - y.mean(dim=1, keepdim=True)

    # --------------------------------------------------
    # Pearson correlation
    # --------------------------------------------------
    numerator = (x * y).sum(dim=1)

    x_norm = torch.sqrt(
        (x ** 2).sum(dim=1).clamp_min(eps)
    )

    y_norm = torch.sqrt(
        (y ** 2).sum(dim=1).clamp_min(eps)
    )

    corr = numerator / (x_norm * y_norm).clamp_min(eps)

    # --------------------------------------------------
    # Maximize correlation
    # --------------------------------------------------
    loss = 1.0 - corr.mean()

    return loss


class ParcellationLoss(nn.Module):
    def __init__(self, atlas, lambda_fh=10., pairs_per_class=30):
        super().__init__()

        self.atlas = atlas  # Same for everyone
        self.ce_loss = nn.CrossEntropyLoss()
        self.lambda_fh = lambda_fh
        self.pairs_per_class = pairs_per_class

    def forward(self, logits, x):
        # Cross-entropy loss
        ce_loss = self.ce_loss(logits, self.atlas)

        # Feature homogeneity loss
        # fh_loss = feature_homogeneity_corr_loss(logits, x)
        fh_loss = pairwise_feature_homogeneity_loss(logits, x,
                                                    self.pairs_per_class)

        # Total loss
        total_loss = ce_loss + self.lambda_fh * fh_loss
        return total_loss, {
            "total_loss": total_loss.item(),
            "ce_loss": ce_loss.item(),
            "fh_loss": fh_loss.item(),
        }


# Scores
def feature_homogeneity(profiles, parcellation):
    h = 0.
    labels = np.unique(parcellation)
    for label in labels:
        idx = np.where(parcellation == label)[0]
        data = profiles[idx, :]
        mean = np.nanmean(data, axis=0).reshape(1, -1)
        sim = 1 - pairwise_distances(data, mean, metric='correlation')
        h += np.nanmean(sim)
    return h / labels.size


def feature_homogeneity_gpu(profiles, labels, eps=1e-8):
    """
    Vectorized GPU implementation of feature homogeneity.

    Args:
        profiles : (N, D) float tensor (CUDA)
        labels   : (N,) integer tensor (CUDA)

    Returns:
        scalar tensor
    """
    device = profiles.device
    N, D = profiles.shape

    # Remap labels to 0...K-1
    unique_labels, inverse = torch.unique(labels, sorted=True,
                                          return_inverse=True)
    K = unique_labels.numel()

    # ------------------------------------------------------------------
    # Compute cluster means (nanmean)
    # ------------------------------------------------------------------

    valid = ~torch.isnan(profiles)
    values = torch.where(valid, profiles, torch.zeros_like(profiles))

    sums = torch.zeros(K, D, device=device, dtype=profiles.dtype)
    counts = torch.zeros(K, D, device=device, dtype=profiles.dtype)

    sums.index_add_(0, inverse, values)
    counts.index_add_(0, inverse, valid.float())

    means = sums / counts.clamp_min(1)

    # Mean corresponding to each sample
    sample_means = means[inverse]

    # ------------------------------------------------------------------
    # Correlation similarity
    # ------------------------------------------------------------------

    # Sample means (ignore NaNs)
    x_mean = torch.nanmean(profiles, dim=1, keepdim=True)
    y_mean = torch.nanmean(sample_means, dim=1, keepdim=True)

    x = torch.where(valid, profiles - x_mean, torch.zeros_like(profiles))
    y = torch.where(valid, sample_means - y_mean, torch.zeros_like(sample_means))

    numerator = (x * y).sum(dim=1)

    x_norm = torch.linalg.norm(x, dim=1)
    y_norm = torch.linalg.norm(y, dim=1)

    similarity = numerator / (x_norm * y_norm).clamp_min(eps)

    # Ignore samples whose correlation is undefined
    similarity = torch.nan_to_num(similarity, nan=0.0)

    # ------------------------------------------------------------------
    # Mean similarity per cluster
    # ------------------------------------------------------------------

    cluster_sum = torch.zeros(K, device=device, dtype=profiles.dtype)
    cluster_count = torch.zeros(K, device=device, dtype=profiles.dtype)

    cluster_sum.index_add_(0, inverse, similarity)
    cluster_count.index_add_(0, inverse, torch.ones_like(similarity))

    cluster_mean = cluster_sum / cluster_count.clamp_min(1)

    return cluster_mean.mean()


def calinski_harabasz_score_gpu(X, labels):
    """
    X: (N, D) float tensor on GPU
    labels: (N,) int tensor on GPU
    """
    unique = torch.unique(labels)
    k = len(unique)
    n = X.shape[0]

    overall_mean = X.mean(0)

    between = X.new_tensor(0.)
    within = X.new_tensor(0.)

    for c in unique:
        mask = labels == c
        Xc = X[mask]
        nc = Xc.shape[0]

        if nc <= 1:
            continue

        mean = Xc.mean(0)

        between += nc * ((mean - overall_mean) ** 2).sum()
        within += ((Xc - mean) ** 2).sum()

    return (between / (k - 1)) / (within / (n - k))


# Running functions
def init(dim, nclasses, kind='linear'):
    """
    Linear, MLP
    """
    if kind == 'linear':
        model = LinearClassifier(dim, nclasses)
    elif kind == 'mlp':
        model = MLPClassifier(dim, nclasses)
    else:
        raise Exception('Classifier type not implemented')
    return model


def get_loaders(conf, phenotypes_dict, subjects, labels, percentage=1,
                exclude=[]):
    loaders = {}
    train_subjects, val_subjects = train_test_split(subjects,
                                                    test_size=0.1,
                                                    shuffle=True)
    train_dataset = SimilarityDataset(conf, phenotypes_dict, train_subjects,
                                      labels, percentage, exclude,
                                      validation=True)
    loaders['train'] = pygDataLoader(train_dataset, batch_size=1, shuffle=True,
                                     num_workers=NB_THREADS)
    val_dataset = SimilarityDataset(conf, phenotypes_dict, val_subjects,
                                    labels, percentage, exclude,
                                    validation=True)
    loaders['val'] = pygDataLoader(val_dataset, batch_size=1, shuffle=False,
                                   num_workers=NB_THREADS)
    return loaders


def update(results, epoch, time, train_logs, val_logs, scores=None,
           verbose=False):
    results['epoch'].append(epoch)
    results['time'].append(time)
    for key in train_logs:
        train_key = 'train_' + key
        if train_key not in results:
            results[train_key] = []
        results[train_key].append(train_logs[key])
    for key in val_logs:
        val_key = 'val_' + key
        if val_key not in results:
            results[val_key] = []
        results[val_key].append(val_logs[key])
    if scores is not None:
        for key in scores:
            results[key].append(scores[key])
    if verbose:
        if scores is None:
            print(f"epoch {epoch:03d} | "
                  f"time={time:.4f} | "
                  f"{' | '.join(f'train_{k}={v:.4f}' for k, v in train_logs.items())} | "
                  f"{' | '.join(f'val_{k}={v:.4f}' for k, v in val_logs.items())}")
        else:
            print(f"epoch {epoch:03d} | "
                  f"time={time:.4f} | "
                  f"{' | '.join(f'{k}={v:.4f}' for k, v in train_logs.items())} | "
                  f"{' | '.join(f'{k}={v:.4f}' for k, v in val_logs.items())} | "
                  f"{' | '.join(f'{k}={v:.4f}' for k, v in scores.items())}")


def train_classifier_old(model, loaders, nepoch=20, verbose=False, savelog=''):
    train_loader = loaders['train']
    val_loader = loaders['val']
    if verbose:
        print('Device:', DEVICE)
        print('Number of training subjects:', len(train_loader))
        print('Number of validation subjects:', len(val_loader))
        print('Number of epoch:', nepoch)
    model.to(DEVICE)
    # criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    results = {'epoch': [], 'time': []}
    first = True
    first2 = True
    lamb = 3
    for epoch in range(nepoch):
        t = time.time()
        train_loss = {'total_loss': 0.,
                      'ce_loss': 0.,
                      'fh_loss': 0.}
        # train_loss, ce_loss, fh_loss = 0., 0., 0.
        # Training
        model.train()
        for data in train_loader:
            optimizer.zero_grad()
            data.to(DEVICE)
            if first:
                print(data.sim.shape)
                first = False
            logits = model(data.sim)
            # Loss
            loss = individualization_loss(logits, data)
            train_loss['ce_loss'] += loss['ce']
            train_loss['fh_loss'] += loss['fh']
            total_loss = loss['ce'] + lamb * loss['fh']
            train_loss['total_loss'] += total_loss
            total_loss.backward()
            optimizer.step()
        n = len(train_loader.dataset)
        train_loss['total_loss'] /= n
        train_loss['ce_loss'] /= n
        train_loss['fh_loss'] /= n
        # Validation
        scores = {}
        val_loss = {'total_loss': 0.,
                    'ce_loss': 0.,
                    'fh_loss': 0.}
        model.eval()
        with torch.no_grad():
            for data in val_loader:
                data.to(DEVICE)
                logits = model(data.sim)
                # Validation loss
                loss = individualization_loss(logits, data)
                val_loss['ce_loss'] += loss['ce']
                val_loss['fh_loss'] += loss['fh']
                total_loss = loss['ce'] + lamb * loss['fh']
                val_loss['total_loss'] += total_loss
                # Validation score
                # TODO use GPU implementations of FH and CH to avoid cpu usage
                parcellation = logits.argmax(1).cpu().numpy().astype('int16')
                for key in data.profiles.keys():
                    X = data.profiles[key].detach().cpu().numpy()
                    if first2:
                        print(X.shape)
                        first2 = False
                    # CH
                    score = calinski_harabasz_score(X, parcellation)
                    score_key = 'CH_' + key
                    if score_key not in scores:
                        scores[score_key] = score
                    else:
                        scores[score_key] += score
                    if score_key not in results:
                        results[score_key] = []
                    # FH
                    score = feature_homogeneity(X, parcellation)
                    score_key = 'FH_' + key
                    if score_key not in scores:
                        scores[score_key] = score
                    else:
                        scores[score_key] += score
                    if score_key not in results:
                        results[score_key] = []
            n = len(val_loader)
            for key in scores.keys():
                scores[key] /= n
            val_loss['total_loss'] /= n
            val_loss['ce_loss'] /= n
            val_loss['fh_loss'] /= n
        ti = time.time() - t
        # Update logs and print
        update(results, epoch, ti, train_loss, val_loss, scores, verbose)
    # torch.cuda.memory_summary(device=DEVICE)
    if savelog != '':
        # Assume path is good
        df = pd.DataFrame(results)
        df.to_csv(savelog, index=False)
    return model


def apply(conf, phenotypes_dict, model, subject, mask=None, device=DEVICE):
    data = get_similarity(conf, phenotypes_dict, subject, mask)
    model = model.to(device)
    data = data.to(device)
    with torch.inference_mode():
        logits = model(data)
    parcellation = logits.argmax(1).cpu().numpy().astype('int16')
    return parcellation


def apply_multimodal(conf, phenotype, model, subject,
                     device=DEVICE):
    data = inout.read_matrix(conf, phenotype, subject, '_profiles',
                             template=True, ext='npy')
    if not inout.is_empty(data):
        model = model.to(device)
        data = data.to(device)
        with torch.inference_mode():
            logits = model(data)
        parcellation = logits.argmax(1).cpu().numpy().astype('int16')
        return parcellation


def apply_fusion(conf, phenotypes_dict, model, subject, mask=None,
                 device=DEVICE):
    data = get_profiles(conf, phenotypes_dict, subject, mask, format="tensor")
    print(data, data.shape)
    for i in range(3):
        x = data
        print(f"Modality {i}")
        print("  has_nan :", torch.isnan(x[:, i]).any())
        print("  has_inf :", torch.isinf(x[:, i]).any())
        print("  min     :", x[:, i].min())
        print("  max     :", x[:, i].max())
    model = model.to(device)
    data = data.to(device)
    with torch.inference_mode():
        embeddings = model(data, return_recon=False)
        print(embeddings, embeddings.shape)
    # TODO de-apply mask
    return embeddings.cpu()


def save(model, path):
    state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    checkpoint = {"config": {"n_features": model.n_features,
                             "n_classes": model.n_classes,
                             "model_type": model.model_type,
                             "hidden_dim": model.hidden_dim,
                             "dropout": model.dropout},
                  "state_dict": state_dict}
    torch.save(checkpoint, path)


def load(path, device=DEVICE):
    checkpoint = torch.load(path, weights_only=False, map_location=torch.device(device))
    model = Classifier(**checkpoint["config"])
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    model.eval()
    return model


def load_fusion(path, latent_dim, output_dim, device=DEVICE):
    model = VertexFusion(2030, latent_dim=latent_dim, output_dim=output_dim)
    model.load_state_dict(torch.load(path, map_location=torch.device(device)))
    model.eval()
    return model


def make_loaders(conf, phenotypes_dict, subjects_per_batch=8,
                 vertices_per_subject=32):
    train_subjects = helpers.read_subjects(conf, 'train')
    val_subjects = helpers.read_subjects(conf, 'val')
    # train_subjects, val_subjects = train_test_split(subjects, test_size=0.1,
    #                                                 shuffle=True)


    # atlas = inout.load_parcellation(conf, 'default')
    # exclude = helpers.get_exclude_labels(conf)
    # excluded_indices = list(np.where(np.isin(atlas, exclude))[0])
    mask = inout.load_mask(conf)
    excluded_indices = list(np.where(mask == 0)[0])

    train_loader = make_dataloader(make_subject_paths(conf,
                                                      phenotypes_dict,
                                                      train_subjects),
                                   subjects_per_batch=subjects_per_batch,
                                   vertices_per_subject=vertices_per_subject,
                                   excluded_indices=excluded_indices)
    val_loader = make_dataloader(make_subject_paths(conf,
                                                    phenotypes_dict,
                                                    val_subjects),
                                 subjects_per_batch=subjects_per_batch,
                                 vertices_per_subject=vertices_per_subject,
                                 excluded_indices=excluded_indices)
    return train_loader, val_loader


def make_classifier_loaders(conf, phenotype, num_workers=NB_THREADS):
    train_subjects = helpers.read_subjects(conf, 'train')
    val_subjects = helpers.read_subjects(conf, 'val')
    mask = inout.load_mask(conf)
    train_dataset = ProfilesDataset(make_subject_paths_multimodal(conf,
                                                                  phenotype,
                                                                  train_subjects),
                                    mask)
    train_loader = pygDataLoader(train_dataset, batch_size=1, shuffle=True,
                                 num_workers=num_workers)
    val_dataset = ProfilesDataset(make_subject_paths_multimodal(conf,
                                                                phenotype,
                                                                val_subjects),
                                  mask,
                                  validation_dict={})
    val_loader = pygDataLoader(val_dataset, batch_size=1, shuffle=True,
                               num_workers=num_workers)
    return train_loader, val_loader


def update_loss(total_loss, loss):
    if total_loss == {}:
        total_loss = loss
    for k in loss:
        total_loss[k] += loss[k]
    return total_loss


def div_loss(loss, n):
    for k in loss:
        loss[k] /= n
    return loss


def train(model, loader, criterion, optimizer, device=DEVICE):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_logs = {}
    model.train()
    for batch in loader:
        batch = batch_to_device(batch, device, keys=("x",))
        x = batch["x"]
        out = model(x)
        loss, logs = criterion(out, x)
        train_logs = update_loss(train_logs, logs)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    train_logs = div_loss(train_logs, len(loader))
    return train_logs


def test(model, loader, criterion, device=DEVICE, return_gate=False):
    val_logs = {}
    all_gate = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = batch_to_device(batch, device, keys=("x",))
            x = batch["x"]
            out = model(x)
            loss, logs = criterion(out, x)
            val_logs = update_loss(val_logs, logs)
            if return_gate:
                g = out["gate"]
                all_gate.append(g.cpu())
    val_logs = div_loss(val_logs, len(loader))
    if return_gate:
        return val_logs, all_gate
    else:
        return val_logs


def train_classifier(conf, phenotype, nepoch=20,
                     model_type='linear',
                     verbose=False,
                     save_model=True,
                     lr=1e-4,
                     weight_decay=0.0034,
                     hidden_dim=512,
                     dropout=0.22,
                     lambda_fh=5.,
                     trial=None,):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_classifier_loaders(conf,
                                                       phenotype,
                                                       num_workers=4)

    atlas = inout.load_parcellation(conf, 'default')
    n_classes = max(atlas) + 1
    if verbose:
        print('Device:', device)
        print('Number of training subjects:', len(train_loader))
        print('Number of validation subjects:', len(val_loader))
        print('Parcellation: ', conf['name'])
        print('Phenotype:', phenotype)
        print('Model type:', model_type)
        print('Number of epoch:', nepoch)


    # if kind == 'linear':
    #     model = LinearClassifier(dim=2030,
    #                              nclasses=n_classes)
    # elif kind == 'mlp':
    #     model = MLPClassifier(dim=2030,
    #                           nclasses=n_classes)
    # else:
    #     raise ValueError(f"Unknown kind: {kind}")

    model = Classifier(n_features=2030,
                       n_classes=n_classes,
                       model_type=model_type,
                       hidden_dim=hidden_dim,
                       dropout=dropout)

    atlas = inout.load_parcellation(conf)
    mask = inout.load_mask(conf)
    atlas = torch.as_tensor(atlas[mask == 1], dtype=torch.long).to(device)
    criterion = ParcellationLoss(atlas, lambda_fh).to(device)
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    results = {'epoch': [], 'time': []}
    best_val = float("inf")
    for epoch in range(nepoch):
        t = time.time()
        train_logs = train(model, train_loader, criterion, optimizer, device)
        val_logs = test(model, val_loader, criterion, device)
        current_val = val_logs["total_loss"]
        best_val = min(best_val, current_val)
        ti = time.time() - t
        # Update logs and print
        update(results, epoch, ti, train_logs, val_logs, scores=None,
               verbose=verbose)
        # --------------------------------------------------
        # OPTUNA PRUNING
        # --------------------------------------------------
        if trial is not None:
            trial.report(current_val, epoch)

            if trial.should_prune():
                raise optuna.TrialPruned()
    if save_model:
        # os.makedirs(savedir, exist_ok=True)
        # os.path.join(savedir, f'{model_type}_{phenotype}.pth')
        filename = helpers.get_classifier_filename(conf, model_type,
                                                   phenotype+'_pairwisecorrelationloss',
                                                   create_dir=True)
        csv_filename = os.path.splitext(filename)[0] + '.csv'
        save(model, filename)
        df = pd.DataFrame(results)
        df.to_csv(csv_filename, index=False)
    return best_val


def train_classifiers(confs, phenotype,
                      nepoch=20,
                      model_type='linear',
                      verbose=False,
                      save_model=True,
                      lr=1e-4,
                      weight_decay=0.0034,
                      hidden_dim=512,
                      dropout=0.22,
                      lambda_fh=5.,):
    for conf in confs:
        train_classifier(conf, phenotype,
                         nepoch=nepoch,
                         model_type=model_type,
                         verbose=verbose,
                         save_model=save_model,
                         lr=lr,
                         weight_decay=weight_decay,
                         hidden_dim=hidden_dim,
                         dropout=dropout,
                         lambda_fh=lambda_fh)


def train_fusion(conf, phenotypes_dict, nepoch=30,
                 kind='siamese', verbose=False, savedir='',
                 lr=1e-4,
                 weight_decay=1e-4,
                 output_dim=1024,
                 latent_dim=1024,
                 lambda_recon=1.0,
                 lambda_pair=0.,
                 nsubjects=8,
                 nvertices=1024,
                 trial=None,):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # output_dim = 4096
    # latent_dim = 2048

    if kind == 'siamese':
        model = VertexFusion(input_dim=2030,
                             latent_dim=latent_dim,
                             output_dim=output_dim)
        criterion = ReconLoss(lambda_recon, lambda_pair)
        return_gate = True
    elif kind == 'mlp':
        model = MLPFusion(input_dim=2030,
                          latent_dim=latent_dim,
                          output_dim=output_dim)
        criterion = ReconLoss(lambda_recon=1., lambda_pair=0.)
        return_gate = False
    else:
        raise ValueError(f"Unknown kind: {kind}")

    model = model.to(device)
    train_loader, val_loader = make_loaders(conf, phenotypes_dict,
                                            subjects_per_batch=nsubjects,
                                            vertices_per_subject=nvertices)
    print(f'Length train/val loaders: {len(train_loader)}/{len(val_loader)}')

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    results = {'epoch': [], 'time': []}
    best_val = float("inf")
    for epoch in range(nepoch):
        t = time.time()
        # train_loss, val_loss = {}, {}
        # model.train()
        # for batch in train_loader:

        #     batch = batch_to_device(batch, device, keys=("x",))
        #     x = batch["x"]
        #     # embedding, recons = model(x, return_recon=True, debug=False)
        #     out = model(x)
        #     loss, logs = compute_recon_loss(out,
        #                                     lambda_recon=lambda_recon,
        #                                     lambda_pair=lambda_pair)
        #     # loss, logs = fusion_loss(out, temperature, lambda_recon)
        #     train_loss = update_loss(train_loss, logs)

        #     optimizer.zero_grad(set_to_none=True)
        #     loss.backward()
        #     optimizer.step()
        # train_loss = div_loss(train_loss, len(train_loader))

        train_logs = train(model, train_loader, criterion, optimizer, device)

        # model.eval()
        # all_gate = []
        # with torch.no_grad():
        #     for batch in val_loader:
        #         batch = batch_to_device(batch, device, keys=("x",))
        #         x = batch["x"]
        #         # embedding, recons = model(x, return_recon=True)
        #         out = model(x)
        #         loss, val_logs = compute_recon_loss(out,
        #                                             lambda_recon,
        #                                             lambda_pair)
        #         # loss, val_logs = fusion_loss(out, temperature, lambda_recon)
        #         val_loss = update_loss(val_loss, val_logs)
        #         if model == 'siamese':
        #             g = out["gate"]
        #             all_gate.append(g.cpu())
        # val_loss = div_loss(val_loss, len(val_loader))
        if return_gate:
            val_logs, all_gate = test(model, val_loader, criterion, device, return_gate)
            all_gate = torch.cat(all_gate, dim=0)
            winner = all_gate.argmax(dim=1)
            counts = torch.bincount(winner, minlength=3).float()
            counts /= counts.sum()
            entropy = -(all_gate * all_gate.clamp_min(1e-8).log()).sum(1).mean()
            print('Gate mean:', all_gate.mean(0), '| Gate std:', all_gate.std(0),
                  '| Gate argmax:', counts, ' | Gate entropy:', entropy)
        else:
            val_logs = test(model, val_loader, criterion, device, return_gate)
        current_val = val_logs["total_loss"]
        best_val = min(best_val, current_val)
        tim = time.time() - t
        update(results, epoch, tim, train_logs, val_logs, None, verbose)
        # --------------------------------------------------
        # OPTUNA PRUNING
        # --------------------------------------------------
        if trial is not None:
            trial.report(current_val, epoch)

            if trial.should_prune():
                raise optuna.TrialPruned()
        # if verbose:
        #     print(f"epoch {epoch:03d} | "
        #           f"time={tim:.4f} | ",
        #           logs, ' | ',
        #           val_logs)
    if savedir != '':
        os.makedirs(savedir, exist_ok=True)
        save(model, os.path.join(savedir, f'fusion_{kind}_{output_dim}.pth'))
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(savedir, f'fusion_{kind}_{output_dim}.csv'),
                  index=False)
    return best_val


def objective(trial):

    lr = trial.suggest_float(
        "lr",
        1e-5,
        5e-4,
        log=True,
    )

    weight_decay = trial.suggest_float(
        "weight_decay",
        1e-6,
        1e-2,
        log=True,
    )

    output_dim = trial.suggest_categorical(
            "output_dim",
            [128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096],
        )

    latent_dim = trial.suggest_categorical(
        "latent_dim",
        [128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096]
    )

    # lambda_recon = trial.suggest_float(
    #     "lambda_recon",
    #     0.01,
    #     10.0,
    #     log=True,
    # )

    nsubjects = trial.suggest_int("nsubjects", 2, 12)

    nvertices = trial.suggest_categorical("nvertices",
                                          [128, 256, 512, 1024, 1536, 2048,
                                           8192])

    return train_fusion(
        conf=conf,
        phenotypes_dict=phenotypes_dict,
        nepoch=30,
        kind="mlp",
        verbose=False,

        lr=lr,
        weight_decay=weight_decay,
        output_dim=output_dim,
        latent_dim=latent_dim,
        # lambda_recon=lambda_recon,
        lambda_pair=0.,

        nsubjects=nsubjects,
        nvertices=nvertices,

        trial=trial,
    )


def objective_classification(trial):

    model_type = trial.suggest_categorical(
        "model_type",
        ["linear", "mlp", "mlp2"]
    )

    if model_type == "linear":
        hidden_dim = None
        dropout = 0.0
    else:
        hidden_dim = trial.suggest_categorical(
            "hidden_dim",
            [32, 64, 128, 256, 512, 1024, 1536]
        )
        dropout = trial.suggest_float(
            "dropout",
            0.0,
            0.5
        )

    lr = trial.suggest_float(
        "lr",
        1e-5,
        1e-2,
        log=True
    )

    weight_decay = trial.suggest_float(
        "weight_decay",
        1e-7,
        1e-2,
        log=True
    )

    lambda_fh = trial.suggest_float(
        "lambda_fh",
        1.,
        15.,
        log=False,
    )

    return train_classifier(
        conf=conf,
        phenotype=phenotype,
        nepoch=20,
        model_type=model_type,
        verbose=False,
        save_model=False,

        lr=lr,
        weight_decay=weight_decay,
        hidden_dim=hidden_dim,
        dropout=dropout,
        lambda_fh=lambda_fh,
        trial=trial,
    )


if __name__ == "__main__":
    conf = config.load_conf('glasser')
    confs = config.load_confs(['pandora', 'glasser', 'constellation-mrtrix-atlas', 'schaefer400'])
    archi = ['thicknesscorr', 'myelin', 'ndi', 'odi', 'fa', 'md']
    phenotypes_dict = {'architecture': archi,
                       'sc': 'sc_mrtrix', 'fc': 'rs'}
    phenotype = 'multimodal'
    # convertion(conf, phenotypes_dict)
    # train_fusion(conf, phenotypes_dict, 30, kind='mlp', verbose=True,
    #              savedir='/neurospin/hbp/Users/clanglet/scratch/models/')

    train_classifier(conf, phenotype,
                     nepoch=20, model_type='mlp2',
                     verbose=True, save_model=True)
    
    # # Optuna parameters search
    # study_name = 'classification'
    # storage = f"sqlite:////neurospin/hbp/Users/clanglet/scratch/models/optuna/{study_name}.db"
    # study = optuna.create_study(
    #     study_name=study_name,
    #     storage=storage,
    #     load_if_exists=True,
    #     direction="minimize",
    #     sampler=optuna.samplers.TPESampler(
    #         seed=None,
    #     ),
    #     pruner=optuna.pruners.MedianPruner(
    #         n_startup_trials=5,
    #         n_warmup_steps=5,
    #     ),
    # )

    # study.optimize(
    #     objective_classification,
    #     n_trials=100,
    #     n_jobs=10
    # )

    # print("Best value:", study.best_value)
    # print("Best params:")
    # for k, v in study.best_params.items():
    #     print(f"  {k}: {v}")

    # df = study.trials_dataframe()

    # df.to_csv(
    #     f"/neurospin/hbp/Users/clanglet/scratch/models/optuna/{study_name}_optuna_trials.csv",
    #     index=False,
    # )

    # with open(f"/neurospin/hbp/Users/clanglet/scratch/models/optuna/{study_name}_optuna_best.json", "w") as f:
    #     json.dump(
    #         {
    #             "value": study.best_value,
    #             "params": study.best_params,
    #         },
    #         f,
    #         indent=2,
    #     )
    