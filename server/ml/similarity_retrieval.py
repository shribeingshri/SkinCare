"""
similarity_retrieval.py — Real Vector Embedding & Similar Case Retrieval
========================================================================
Extracts L2-normalized penultimate feature embeddings from the trained CNN,
builds a stratified training reference index (.npz), and performs cosine
similarity retrieval against genuine training samples and class centroids.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from augmentation import get_val_transform


def extract_embeddings(model: nn.Module, input_tensor: torch.Tensor) -> np.ndarray:
    """
    Extract an L2-normalized penultimate feature embedding from CNN backbones
    (EfficientNet, MobileNetV3, DenseNet, ResNet).
    """
    model.eval()
    with torch.no_grad():
        if hasattr(model, "features"):
            features = model.features(input_tensor)
            if features.ndim == 4:
                pooled = F.adaptive_avg_pool2d(features, (1, 1))
                embedding = torch.flatten(pooled, 1)
            else:
                embedding = torch.flatten(features, 1)
        elif hasattr(model, "layer4") and hasattr(model, "avgpool"):
            x = model.conv1(input_tensor)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            pooled = model.avgpool(x)
            embedding = torch.flatten(pooled, 1)
        else:
            raise ValueError("Unsupported model architecture for embedding extraction.")

        norm_emb = F.normalize(embedding, p=2, dim=1).cpu().numpy()[0]
    return norm_emb.astype(np.float32)


def extract_embeddings_batch(model: nn.Module, batch_tensor: torch.Tensor) -> np.ndarray:
    """Batch version of extract_embeddings returning [B, D] float32 unit vectors."""
    model.eval()
    with torch.no_grad():
        if hasattr(model, "features"):
            features = model.features(batch_tensor)
            if features.ndim == 4:
                pooled = F.adaptive_avg_pool2d(features, (1, 1))
                embedding = torch.flatten(pooled, 1)
            else:
                embedding = torch.flatten(features, 1)
        elif hasattr(model, "layer4") and hasattr(model, "avgpool"):
            x = model.conv1(batch_tensor)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            pooled = model.avgpool(x)
            embedding = torch.flatten(pooled, 1)
        else:
            raise ValueError("Unsupported model architecture for batch embedding extraction.")

        norm_emb = F.normalize(embedding, p=2, dim=1).cpu().numpy()
    return norm_emb.astype(np.float32)


def build_reference_index(
    model: nn.Module,
    train_dir: str = config.TRAIN_DIR,
    idx_to_class: dict | None = None,
    device: torch.device | None = None,
    samples_per_class: int = 25,
    output_path: str = config.REFERENCE_EMBEDDINGS_PATH,
) -> dict:
    """
    Build a compact cosine-similarity reference index from stratified training
    images (real feature embeddings + per-class L2-normalized centroids).
    """
    if device is None:
        from utils import get_device
        device = get_device()

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    ds = datasets.ImageFolder(train_dir, transform=get_val_transform())
    if idx_to_class is None:
        idx_to_class = {v: k for k, v in ds.class_to_idx.items()}

    # Deterministically pick up to samples_per_class per class evenly across dataset
    by_class = {}
    for sample_idx, (path, label) in enumerate(ds.samples):
        by_class.setdefault(label, []).append((sample_idx, path))

    selected_indices = []
    selected_labels = []
    selected_ids = []

    for label in sorted(by_class.keys()):
        items = by_class[label]
        step = max(1, len(items) // samples_per_class)
        chosen = items[::step][:samples_per_class]
        cls_name = idx_to_class[label]
        for sample_idx, path in chosen:
            selected_indices.append(sample_idx)
            selected_labels.append(cls_name)
            selected_ids.append(os.path.splitext(os.path.basename(path))[0])

    # Extract embeddings in batches
    model.eval()
    embeddings = []
    batch_size = 32
    for start in range(0, len(selected_indices), batch_size):
        idxs = selected_indices[start:start + batch_size]
        tensors = torch.stack([ds[i][0] for i in idxs]).to(device)
        embs = extract_embeddings_batch(model, tensors)
        embeddings.append(embs)

    all_embeddings = np.vstack(embeddings).astype(np.float16)

    # Compute per-class L2-normalized centroids
    classes_ordered = [idx_to_class[i] for i in sorted(idx_to_class.keys())]
    centroids = []
    selected_labels_arr = np.array(selected_labels)
    for cls_name in classes_ordered:
        mask = selected_labels_arr == cls_name
        cls_embs = all_embeddings[mask].astype(np.float32)
        centroid = cls_embs.mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        centroids.append(centroid.astype(np.float16))

    centroid_matrix = np.vstack(centroids)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(
        output_path,
        embeddings=all_embeddings,
        labels=selected_labels_arr,
        case_ids=np.array(selected_ids),
        classes=np.array(classes_ordered),
        centroids=centroid_matrix,
    )

    return {
        "path": output_path,
        "num_cases": int(all_embeddings.shape[0]),
        "embedding_dim": int(all_embeddings.shape[1]),
        "num_classes": len(classes_ordered),
    }


def retrieve_similar_cases(
    query_embedding: np.ndarray,
    k: int = 5,
    index_path: str = config.REFERENCE_EMBEDDINGS_PATH,
) -> dict:
    """
    Compute exact cosine similarity against the reference embedding index and
    return top-k matching training cases plus per-class centroid similarities.
    """
    if not os.path.exists(index_path):
        return {
            "top_matches": [],
            "centroid_similarities": {},
            "max_similarity": 0.0,
            "k": 0,
            "available": False,
        }

    data = np.load(index_path, allow_pickle=False)
    ref_embs = data["embeddings"].astype(np.float32)
    ref_labels = data["labels"]
    ref_ids = data["case_ids"]
    classes = data["classes"]
    centroids = data["centroids"].astype(np.float32)

    q = query_embedding.astype(np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm > 0:
        q = q / q_norm

    sims = np.clip(ref_embs @ q, -1.0, 1.0)
    top_indices = np.argsort(sims)[::-1][:k]

    top_matches = []
    for idx in top_indices:
        cls_name = str(ref_labels[idx])
        sim_score = float(sims[idx])
        sim_clamped = max(0.0, min(1.0, sim_score))
        top_matches.append({
            "id": str(ref_ids[idx]),
            "class": cls_name,
            "disease": cls_name.replace("_", " ").title(),
            "similarity_score": round(sim_clamped, 4),
            "similarity_pct": round(sim_clamped * 100.0, 1),
        })

    centroid_sims_arr = np.clip(centroids @ q, -1.0, 1.0)
    centroid_similarities = {
        str(cls_name): round(float(max(0.0, min(1.0, s))), 4)
        for cls_name, s in zip(classes, centroid_sims_arr)
    }

    max_sim = top_matches[0]["similarity_score"] if top_matches else 0.0
    return {
        "top_matches": top_matches,
        "centroid_similarities": centroid_similarities,
        "max_similarity": max_sim,
        "k": len(top_matches),
        "available": True,
    }
