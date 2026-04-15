"""Model evaluation entry point for checkpoint-based EER testing."""

import torch
from gpu_eer import gpu_eer
from torch.utils.data import DataLoader
from config_loader import config_loader
from cnn_fc_model import CNN_speaker_encoder
from custom_dataset import SpectrogramDataset, BatchSampler, collate_fn


def model_test(saved_checkpoint_path):
    """Load a trained checkpoint and report Equal Error Rate on the test split."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: ", device)
    
    config = config_loader()
    test_path = config["paths"]["test_path"]

    test_dataset = SpectrogramDataset(test_path)
    print("Test DATASET retrieved")
    test_sampler = BatchSampler(test_dataset)
    print("Test Sampler Started")
    test_loader = DataLoader(test_dataset, batch_sampler=test_sampler, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    print("Test Loader functioning")

    print("Initializing CNN Model")
    test_model = CNN_speaker_encoder(embedding_size=256).to(device)

    checkpoint = torch.load(saved_checkpoint_path, map_location=device)
    saved_state = checkpoint["model_state"]
    saved_state = {k.replace("module.", ""): v for k, v in saved_state.items()}
    test_model.load_state_dict(saved_state)
    test_model.eval()

    print("Computing EER now")
    EER, threshold, _, _ = gpu_eer(test_model, test_loader, device)
    print(f"EER: {EER*100:.2f}% @ threshold {threshold:.3f}")
    

    return

if __name__ == "__main__":
    config = config_loader()
    saved_checkpoint_path = config["paths"]["saved_checkpoint_path"]
    model_test(saved_checkpoint_path)
