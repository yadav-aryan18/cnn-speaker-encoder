"""End-to-end training script for the CNN speaker encoder and GE2E objective."""


import os
import torch
import numpy as np

from time import time
from ge2e import GE2ELoss
from gpu_eer import gpu_eer
from datetime import datetime
from config_loader import config_loader
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from cnn_fc_model import CNN_speaker_encoder
from torch.optim.lr_scheduler import ReduceLROnPlateau
from custom_dataset import SpectrogramDataset, BatchSampler, collate_fn
from graph_curves import evaluate_separation, visualize_embeddings, loss_lrate_vs_epoch_curve



if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: ", device)

    # Loading configuration from config file
    config = config_loader()

    #---------------------------------------------------------Loading paths from config file---------------------------------------------------------------------------------
    base_path = config["paths"]["train_path"]
    val_path = config["paths"]["val_path"]

    saved_checkpoint_path = config["paths"]["saved_checkpoint_path"]
    
    loss_history_path = config["paths"]["loss_history_path"]
    lr_history_path = config["paths"]["lr_history_path"]

    same_spk_eval_hist_path = config["paths"]["same_spk_eval_hist_path"]
    diff_spk_eval_hist_path = config["paths"]["diff_spk_eval_hist_path"]

    #---------------------------------------------------------Loading Training Hyperparameters from the config file------------------------------------------------------------
    num_epochs = config["train_hyperparams"]["num_epochs"]
    learning_rate = config["train_hyperparams"]["learning_rate"]
    clipping_value = config["train_hyperparams"]["clipping_value"]      # Example value for gradient clipping
    N = config["train_hyperparams"]["num_spks"]                         # Number of speakers per batch
    M = config["train_hyperparams"]["num_utts"]                         # Number of utterances per speaker per batch

    #---------------------------------------------------------Training Dataset, Sampler and DataLoader-------------------------------------------------------------------------
    dataset = SpectrogramDataset(base_path)
    print("DATASET retrieved")
    sampler = BatchSampler(dataset)
    print("Sampler Started")
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    print("Training Loader functioning")

    #---------------------------------------------------------Validation Dataset, Sampler and DataLoader------------------------------------------------------------------------
    val_dataset = SpectrogramDataset(val_path)
    print("Validation DATASET retrieved")
    val_sampler = BatchSampler(val_dataset)
    print("Validation Sampler Started")
    val_loader = DataLoader(val_dataset, batch_sampler=val_sampler, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    print("Validation Loader functioning")

    
    print("Initializing CNN Model")
    
    cnn_model = CNN_speaker_encoder(embedding_size=256).to(device)
    print("CNN Model Initialized")

    #---------------------------------------------------------Wrapping in DataParallel if multiple GPUs are available-----------------------------------------------------------------
    num_gpus = torch.cuda.device_count()
    if num_gpus > 1:
        print(f"Using {num_gpus} GPUs via DataParallel")
        cnn_model = torch.nn.DataParallel(cnn_model)


    # loss func code starts here
    criterion = GE2ELoss(init_w=1.0, init_b=0.0, loss_method='softmax')                             #for softmax loss
    optimizer = torch.optim.AdamW(cnn_model.parameters(), lr=learning_rate, weight_decay=1e-5)      # AdamW Optimizer
    scheduler = ReduceLROnPlateau(optimizer, factor=0.7, patience=3.0)                              # T_max = total steps or epochs

    # Mixed Precision Scaler
    scaler = GradScaler(enabled=(device.type =="cuda"))
    print("Starting Training\n")

    start_epoch = 0
    #---------------------------------------------------------Check for existing checkpoint to resume training----------------------------------------------------------------------
    if os.path.exists(saved_checkpoint_path):
        print(f"Found checkpoint at {saved_checkpoint_path}. Resuming training...")
        checkpoint = torch.load(saved_checkpoint_path)
        if num_gpus > 1:
            cnn_model.module.load_state_dict(checkpoint["model_state"])
        else:
            cnn_model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming from epoch {start_epoch}")


    # Optionally override learning rate (Uncomment this block to override the LR)
    # new_lr = 5e-4
    # for param_group in optimizer.param_groups:
    #     param_group['lr'] = new_lr
    # print(f"Learning rate manually reset to {new_lr}")

    # print(optimizer.param_groups[0]['lr'])

    #---------------------------------------------------------Checking for existing histories to resume training---------------------------------------------------------------------

    # Same Speaker Evaluation History Check
    if os.path.exists(same_spk_eval_hist_path):
        same_spk_eval_history = np.load(same_spk_eval_hist_path).tolist()
        print("Same Speaker Evaluation History Found and Loaded.")
    else:
        same_spk_eval_history = []
    
    # Different Speaker Evaluation History Check
    if os.path.exists(diff_spk_eval_hist_path):
        diff_spk_eval_history = np.load(diff_spk_eval_hist_path).tolist()
        print("Different Speaker Evaluation History Found and Loaded.")
    else:
        diff_spk_eval_history = []
                
    # Loss History Check
    if os.path.exists(loss_history_path):
        loss_history = np.load(loss_history_path).tolist()
        print("Loss History Found and Loaded.")
    else:
        loss_history = []

    # Learning Rate History Check
    if os.path.exists(lr_history_path):
        lr_history = np.load(lr_history_path).tolist()
        print("Learning Rate History Found and Loaded.")
    else:
        lr_history = []
    
    #-----------------------------------------------------------Training Loop------------------------------------------------------------------------------------------------------

    try:
        for epoch in range(start_epoch, num_epochs):
            total_epoch_loss = 0
            batch_num = 0
            start = time()
            
            for batch_tensor, speaker_labels in loader:

                cnn_model.train()
                
                batch_tensor = batch_tensor.to(device, non_blocking=True)
                speaker_labels = speaker_labels.to(device, non_blocking=True)
                batch_num += 1

                # Optimizer preventing gradient accumulation
                optimizer.zero_grad()

                # Forward pass with mixed precision
                with autocast(device_type="cuda" if device.type=="cuda" else "cpu"):
                    embeddings = cnn_model(batch_tensor)
                    embeddings = embeddings.view(N, M, -1)
                    loss = criterion(embeddings)
                
                # Backward pass
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(cnn_model.parameters(), clipping_value)
                scaler.step(optimizer)
                scaler.update()

                total_epoch_loss += loss.item()


            avg_epoch_loss = total_epoch_loss / len(loader)
            
            # Saving Loss History to a file
            loss_history.append(avg_epoch_loss)
            np.save(loss_history_path, np.array(loss_history))

            # Saving Learning Rate (lr) history to a file
            lr_history.append(optimizer.param_groups[0]['lr'])
            np.save(lr_history_path, np.array(lr_history))

            # print("Scheduler stepping")
            scheduler.step(avg_epoch_loss)

            current_time = datetime.now()
            current_time = current_time.strftime("%H:%M:%S")

            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_epoch_loss}")

            end = time()
            epoch_time = end - start

            print(f"Epoch {epoch+1} processed {batch_num} batches in {epoch_time} seconds completed at {current_time}")

            
            # Evaluate separation and EER every 5 epochs
            if (epoch + 1) % 5 == 0:
                same_val, diff_val = evaluate_separation(cnn_model, val_loader, device)

                # Append to histories
                same_spk_eval_history.append(same_val)
                diff_spk_eval_history.append(diff_val)

                # Save histories to disk (resumption-friendly)
                np.save(same_spk_eval_hist_path, np.array(same_spk_eval_history))
                np.save(diff_spk_eval_hist_path, np.array(diff_spk_eval_history))
                
                print(f"[Val Separation] Same-speaker sim={same_val:.3f}, Diff-speaker sim={diff_val:.3f}")

                # Computing Equal Error Rate and Threshold
                EER, threshold, _, _ = gpu_eer(cnn_model, val_loader, device)
                print(f"[Epoch {epoch+1}] EER: {EER*100:.2f}% @ threshold {threshold:.3f}")
                
                cnn_model.train()
            
            # Visualize embeddings every 10 epochs
            if (epoch + 1) % 10 == 0:
                visualize_embeddings(cnn_model, loader, device, epoch)
                loss_lrate_vs_epoch_curve(loss_history, lr_history, epoch)
            
            model_to_save = cnn_model.module if isinstance(cnn_model, torch.nn.DataParallel) else cnn_model
            # Save checkpoint at the end of the epoch only
            checkpoint = {
                "epoch": epoch,
                "model_state": model_to_save.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict()
                }
            torch.save(checkpoint, saved_checkpoint_path)
            print(f"Epoch checkpoint saved to {saved_checkpoint_path}")

    except KeyboardInterrupt:
        # Save on manual interruption
        model_to_save = cnn_model.module if isinstance(cnn_model, torch.nn.DataParallel) else cnn_model
        
        checkpoint = {
            "epoch": epoch,
            "model_state": model_to_save.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict()
            }
        torch.save(checkpoint, saved_checkpoint_path)
        print(f"\nTraining interrupted! Model saved at {saved_checkpoint_path}")

