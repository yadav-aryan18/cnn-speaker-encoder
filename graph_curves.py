"""Evaluation plots and embedding visualizations for training diagnostics."""

import os
import torch
import random
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


# Evaluation / Visualization

@torch.no_grad()
def evaluate_separation(model, val_loader, device, num_speakers=10, num_pairs=25):
    """Measure mean cosine similarity for same-speaker and different-speaker pairs."""
    model.eval()
    same_sims, diff_sims = [], []
    speakers = random.sample(list(val_loader.dataset.speaker_map.keys()), num_speakers)

    # Same-speaker pairs
    for spk in speakers:
        idxs = val_loader.dataset.speaker_map[spk]
        if len(idxs) < 2:
            continue
        for _ in range(num_pairs):
            i, j = random.sample(idxs, 2)
            spec_i, _ = val_loader.dataset[i]
            spec_j, _ = val_loader.dataset[j]
            spec_i = spec_i.unsqueeze(0).unsqueeze(0).to(device)
            spec_j = spec_j.unsqueeze(0).unsqueeze(0).to(device)
            emb_i = model(spec_i)
            emb_j = model(spec_j)
            sim = F.cosine_similarity(emb_i, emb_j)
            same_sims.append(sim.item())

    # Different-speaker pairs
    all_speakers = list(val_loader.dataset.speaker_map.keys())
    for _ in range(num_pairs * num_speakers):
        spk_a, spk_b = random.sample(all_speakers, 2)
        i = random.choice(val_loader.dataset.speaker_map[spk_a])
        j = random.choice(val_loader.dataset.speaker_map[spk_b])
        spec_i, _ = val_loader.dataset[i]
        spec_j, _ = val_loader.dataset[j]
        spec_i = spec_i.unsqueeze(0).unsqueeze(0).to(device)
        spec_j = spec_j.unsqueeze(0).unsqueeze(0).to(device)
        emb_i = model(spec_i)
        emb_j = model(spec_j)
        sim = F.cosine_similarity(emb_i, emb_j)
        diff_sims.append(sim.item())

    return np.mean(same_sims), np.mean(diff_sims)



# Visulaizing Embeddings with t-SNE

@torch.no_grad()
def visualize_embeddings(model, loader, device, epoch, num_batches=5):
    """Project a sample of embeddings to 2-D with t-SNE and save the scatter plot."""
    model.eval()
    all_embs, all_labels = [], []
    count = 0
    for batch, labels in loader:
        batch = batch.to(device)
        emb = model(batch).detach().cpu().numpy()
        all_embs.append(emb)
        all_labels.extend(labels.cpu().numpy())
        count += 1
        if count >= num_batches:
            break

    all_embs = np.vstack(all_embs)
    X_embedded = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(all_embs)

    plt.figure(figsize=(8,6))
    scatter = plt.scatter(X_embedded[:,0], X_embedded[:,1], c=all_labels, cmap='tab10', s=10)
    plt.title("t-SNE of Speaker Embeddings")
    
    save_path = "./Plots/ScatterPlots"
    os.makedirs(save_path, exist_ok=True)

    save_file = os.path.join(save_path, f"t-SNE of Speaker Embeddings Epoch {epoch+1}.png")
    plt.savefig(save_file)

    plt.show()
    plt.close()

    print(f"t-SNE plot saved: {save_file}")



# Plotting Loss and Learning Rate vs Epoch Curve

def loss_lrate_vs_epoch_curve(loss_history, lr_history, epoch):
    """Plot loss and learning-rate histories against epoch and save the figure."""

    fig, ax1 = plt.subplots(figsize=(12, 6))

    epoch_range = list(range(epoch+1 - len(loss_history), epoch+1))

    # Plotting Loss (first Y-axis) vs Epochs (X-axis)
    ax1.plot(epoch_range, loss_history, color="tab:red", label="Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    # Plotting Learning Rate (Second Y-axis) vs Epochs (X-axis)
    ax2 = ax1.twinx()
    ax2.plot(epoch_range, lr_history, color="tab:blue", label="Learning Rate")
    ax2.set_ylabel("Learning Rate", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    # Combine legends
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right")
    
    # Title
    fig.suptitle("Loss and Learning Rate VS Epoch")

    # Saving figure
    save_path = "./Plots/Loss and Learning Rate VS Epoch Graphs"
    os.makedirs(save_path, exist_ok=True)

    fig.savefig(os.path.join(save_path, f"Loss and Learning Rate VS Epoch {epoch+1}.png"))

    plt.close(fig)
