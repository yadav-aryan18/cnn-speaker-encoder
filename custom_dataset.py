"""Dataset and sampler utilities for speaker-encoder training batches."""

import os
import torch
from torch.utils.data import Dataset, Sampler
import numpy as np
import random
from config_loader import config_loader


class SpectrogramDataset(Dataset):
    """Load preprocessed mel-spectrogram chunks stored as compressed `.npz` files."""

    def __init__(self, base_path):
        """
        Index every available chunk and build speaker-to-index lookup tables.

        Args:
            base_path: Root directory that contains one subdirectory per speaker.
        """
        super().__init__()
        self.base_path = base_path

        self.speaker_list = sorted([d for d in os.listdir(self.base_path) if os.path.isdir(os.path.join(self.base_path, d))])

        self.spk_to_id = {spk: idx for idx, spk in enumerate(sorted(self.speaker_list))}

        self.samples = []   # list of tuples (path to chunk, speaker_id)


        for speaker_id in self.speaker_list:
            path = [p for p in os.listdir(os.path.join(base_path, speaker_id)) if p.lower().endswith(".npz")]
            
            for file_name in path:
                self.samples.append((os.path.join(base_path, speaker_id, file_name), speaker_id))

        self.speaker_map = {}       # {Speaker ID : [Index of chunks (path to chunk,  Speaker ID) in self.samples]}
        for idx, (_, spk) in enumerate(self.samples):
            self.speaker_map.setdefault(spk, []).append(idx)
    
    
    def __len__(self):
        """Return the total number of indexed chunk files."""
        return len(self.samples)
    
    def __getitem__(self, index):
        """
        Load one chunk and return it together with its integer speaker label.

        Args:
            index: Dataset index into `self.samples`.

        Returns:
            tuple[torch.Tensor, int]: Spectrogram chunk with shape `(F, T)` and the
            corresponding speaker label.
        """
        path, spk_id = self.samples[index]
        chunk = np.load(path)["log_mel_spectrogram"]
        return torch.tensor(chunk, dtype=torch.float32), self.spk_to_id[spk_id]




class BatchSampler(Sampler):
    """Sample GE2E-style batches with a fixed number of speakers and utterances."""
    
    def __init__(self, dataset, num_speakers=None, utterances_per_spk=None):
        """
        Configure the speaker-balanced batching strategy.

        Args:
            dataset: `SpectrogramDataset` instance that exposes `speaker_map`.
            num_speakers: Number of distinct speakers per batch.
            utterances_per_spk: Number of utterance chunks sampled for each speaker.
        """

        if num_speakers is None or utterances_per_spk is None:
            config = config_loader()
            num_speakers = config["train_hyperparams"]["num_spks"]
            utterances_per_spk = config["train_hyperparams"]["num_utts"]
        
        self.dataset = dataset  
        self.num_speakers = num_speakers
        self.utterances_per_spk = utterances_per_spk

        self.total_files = len(dataset.samples)


    def __iter__(self):
        """Yield lists of dataset indices shaped for `(N speakers) x (M utterances)`."""
        
        
        for i in range(self.total_files//(self.num_speakers * self.utterances_per_spk)):

            speakers = random.sample(list(self.dataset.speaker_map.keys()), k=self.num_speakers)

            batch = []
            for spk in speakers:
                spk_utterances = list(self.dataset.speaker_map[spk])
                if len(spk_utterances) >= self.utterances_per_spk:
                    utt_chunk = random.sample(spk_utterances, k=self.utterances_per_spk)
                else:
                    utt_chunk = random.choices(spk_utterances, k=self.utterances_per_spk)
                batch.extend(utt_chunk)
        
            yield batch
        
        

    def __len__(self):
        """Return the number of full batches that can be drawn from the dataset."""
        return self.total_files//(self.num_speakers * self.utterances_per_spk)
    


def collate_fn(batch):
    """
    Stack sampled chunks into the channel-first tensor layout expected by the model.

    Args:
        batch: Sequence of `(chunk, speaker_id)` pairs from `SpectrogramDataset`.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Batch tensor with shape `(B, 1, F, T)` and
        a tensor of speaker labels with shape `(B,)`.
    """

    chunks, chunk_spk_ids = zip(*batch)

    batch_tensor = torch.stack(chunks, dim=0)       # Shape (B=N*M, F, T)
    batch_tensor = batch_tensor.unsqueeze(1)        # Shape (B=N*M, 1, F, T)
    speakers_tensor = torch.tensor(chunk_spk_ids, dtype=torch.long)
        
    return batch_tensor, speakers_tensor




# Test Code for Usage

if __name__ == "__main__":
    # base_path = "./Datasets/Pre_Processed_NPZ_Chunks"

    config = config_loader()
    base_path = config["paths"]["train_path"]
    dataset = SpectrogramDataset(base_path)
    print(dataset)
    print(len(dataset[0]), len(dataset[1]))


