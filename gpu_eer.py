"""GPU-native Equal Error Rate evaluation for speaker embedding models."""

import torch
import random


# Computes Equal Error Rate (EER) fully on GPU

@torch.no_grad()
def gpu_eer(model, val_loader, device, num_speakers=32, num_utts_per_spk=8,
            coarse_steps=200, fine_steps=400, fine_radius=0.05):
    """
    Estimate Equal Error Rate by sweeping cosine-similarity thresholds on GPU.

    The function samples speaker utterances from `val_loader`, embeds them with the
    provided model, forms all upper-triangular similarity pairs, and performs a coarse
    and fine threshold search to find the point where FAR and FRR are closest.

    Returns:
        tuple[float, float, torch.Tensor, torch.Tensor]: EER value, selected threshold,
        pairwise similarity scores, and same-speaker labels for those scores.
    """
    model.eval()

    
    # Sample speakers and utterances, compute embeddings
    
    speakers = list(val_loader.dataset.speaker_map.keys())
    if len(speakers) < num_speakers:
        raise ValueError(f"Not enough speakers: requested {num_speakers}, found {len(speakers)}")
    chosen_spks = random.sample(speakers, num_speakers)

    embeddings = []
    spk_ids = []

    for spk in chosen_spks:
        idxs = val_loader.dataset.speaker_map[spk]
        chosen_utts = random.sample(idxs, k=min(num_utts_per_spk, len(idxs)))

        for idx in chosen_utts:
            spec, spk_id = val_loader.dataset[idx]
            spec = spec.unsqueeze(0).unsqueeze(0).to(device)
            emb = model(spec)
            emb = emb.squeeze(0)   # shape (D,)
            embeddings.append(emb)
            spk_ids.append(spk_id)

    # Stack embeddings: (N, D) on GPU
    emb_matrix = torch.stack(embeddings)  
    # emb_matrix = F.normalize(emb_matrix, dim=1)   L2-normalize

    N = emb_matrix.shape[0]

    
    # Compute pairwise cosine similarity matrix (GPU)
    
    sim_matrix = emb_matrix @ emb_matrix.T  # shape (N, N), values in [-1,1]

    # Upper triangle indices to avoid duplicates/self-pairs
    triu_idx = torch.triu_indices(N, N, offset=1)
    sim_scores = sim_matrix[triu_idx[0], triu_idx[1]]  # 1D tensor

    
    # Generate same/different speaker labels (GPU)
    
    spk_tensor = torch.tensor(spk_ids, device=device)
    same_labels = (spk_tensor[triu_idx[0]] == spk_tensor[triu_idx[1]]).float()  # 1 = same, 0 = different

    
    # Coarse threshold sweep (GPU)
    
    thresholds_coarse = torch.linspace(-1.0, 1.0, coarse_steps, device=device)
    sims_expand = sim_scores.unsqueeze(1)  # shape (M, 1)
    thresh_expand = thresholds_coarse.unsqueeze(0)  # shape (1, T)
    preds = sims_expand > thresh_expand  # (M, T), bool

    # Compute FAR and FRR vectorized
    pos_mask = same_labels.unsqueeze(1)  # (M,1)
    neg_mask = 1.0 - pos_mask

    TA = (preds & (pos_mask.bool())).sum(dim=0).float()
    FA = (preds & (neg_mask.bool())).sum(dim=0).float()
    FR = ((~preds) & (pos_mask.bool())).sum(dim=0).float()
    TR = ((~preds) & (neg_mask.bool())).sum(dim=0).float()

    FAR_coarse = FA / (FA + TR + 1e-12)
    FRR_coarse = FR / (FR + TA + 1e-12)

    # Coarse EER index
    diff_coarse = torch.abs(FAR_coarse - FRR_coarse)
    best_idx = torch.argmin(diff_coarse)
    coarse_eer = (FAR_coarse[best_idx] + FRR_coarse[best_idx]) / 2
    coarse_thr = thresholds_coarse[best_idx]

    
    # Fine threshold sweep around coarse threshold (GPU)
    
    low = max(-1.0, coarse_thr.item() - fine_radius)
    high = min(1.0, coarse_thr.item() + fine_radius)
    thresholds_fine = torch.linspace(low, high, fine_steps, device=device)

    preds_f = sims_expand > thresholds_fine.unsqueeze(0)  # (M, fine_steps)

    TA_f = (preds_f & (pos_mask.bool())).sum(dim=0).float()
    FA_f = (preds_f & (neg_mask.bool())).sum(dim=0).float()
    FR_f = ((~preds_f) & (pos_mask.bool())).sum(dim=0).float()
    TR_f = ((~preds_f) & (neg_mask.bool())).sum(dim=0).float()

    FAR_f = FA_f / (FA_f + TR_f + 1e-12)
    FRR_f = FR_f / (FR_f + TA_f + 1e-12)

    diff_f = torch.abs(FAR_f - FRR_f)
    best_idx_f = torch.argmin(diff_f)

    EER = (FAR_f[best_idx_f] + FRR_f[best_idx_f]) / 2
    EER_threshold = thresholds_fine[best_idx_f].item()

    print(f"[GPU EER] {EER.item()*100:.2f}% @ threshold {EER_threshold:.3f}")

    return EER.item(), EER_threshold, sim_scores, same_labels
