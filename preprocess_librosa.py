"""Librosa-based preprocessing for training chunks and inference spectrogram views."""

import os
import torch
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm
from time import time
import multiprocessing
import matplotlib.pyplot as plt
from config_loader import config_loader
from concurrent.futures import ProcessPoolExecutor, as_completed


# Function which takes the speaker_id (folder) as input 
# and processes the audio files as frames, saving them into npz file format
# and outputs (returns) the speaker metadata

def preprocess_dataset(speaker_id, base_path, out_root, frame_length, hop_length, n_mels, frames_per_chunk):
    """
    Convert one speaker's waveform files into normalized mel chunk archives.

    Args:
        speaker_id: Speaker directory to process inside `base_path`.
        base_path: Root directory that stores raw speaker/chapter/audio folders.
        out_root: Output directory for compressed chunk files and metadata.
        frame_length: FFT window size in samples.
        hop_length: Frame advance in samples.
        n_mels: Number of mel bins for the spectrogram representation.
        frames_per_chunk: Fixed time width of each saved training chunk.

    Returns:
        list[dict]: Metadata rows describing every chunk produced for the speaker.
    """

    # Speaker metadata list
    speaker_metadata = []
    
    # Joining the Base path and the speaker ID folder to move inside the speaker id folder
    speaker_path = os.path.join(base_path, speaker_id)
    
    # Getting the chapters folder list for the speaker id folder
    chapters = [d for d in os.listdir(speaker_path) if os.path.isdir(os.path.join(speaker_path, d))]

    
    # Iterating over the chapter folders inside speaker id
    for chapter_id in chapters:
        # Files inside the chapter folder
        files = os.listdir(os.path.join(speaker_path, chapter_id))
        
        # output folder for the processed npz files
        output_folder = os.path.join(out_root, speaker_id)
        os.makedirs(output_folder, exist_ok=True)


        # Iterating over files
        for file in files:
            name, extension = os.path.splitext(file)

            # Checking whether the file is a .wav (audio) file or not
            if extension.lower() == ".wav":
                
                # Getting the path of the file
                file_path = os.path.join(speaker_path, chapter_id, file)
                
                try:
                    y, sr = librosa.load(file_path, sr=24000, mono=True)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
                    continue
                
                y, _ = librosa.effects.trim(y, top_db=30)

                """
                if np.mean(np.abs(y)) < 0.01:
                    print(f"Skipping silent file: {file_path}")
                    continue
                """
                
                mel_spec = librosa.feature.melspectrogram(y=y,
                                                    sr=sr,
                                                    n_fft=frame_length,
                                                    hop_length=hop_length,
                                                    n_mels=n_mels,
                                                    power=2.0)

                log_db_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

                num_total_frames = log_db_mel_spec.shape[1]

                if num_total_frames < frames_per_chunk:
                    continue


                slide_window = int(frames_per_chunk * 0.25)
                chunk_hop = frames_per_chunk - slide_window
                num_chunks = ((num_total_frames-frames_per_chunk)// chunk_hop) + 1

                count = 0

                for i in range(num_chunks):
                    start = i * chunk_hop
                    end = start + frames_per_chunk
                    chunk = log_db_mel_spec[:, start:end]

                    chunk = (chunk - np.mean(chunk)) / (np.std(chunk) + 1e-6)

                    chunk_frames = chunk.shape[1]


                    count += 1
                    out_path = os.path.join(output_folder, f"{name}_{count}.npz")
                    np.savez_compressed(out_path, log_mel_spectrogram=chunk)

                    speaker_metadata.append({
                    "utterance_id": name,
                    "chunk_id": f"{name}_{count}",
                    "speaker_id": speaker_id,
                    "chapter_id": chapter_id,
                    "chunk_frames": chunk_frames,
                    "num_frames": num_total_frames,
                    "npz_path": out_path
                })

    return speaker_metadata


def main():
    """Preprocess the entire raw dataset in parallel and write metadata to disk."""

    config = config_loader()

    # Path for the .wav audio files
    base_path = config["dataset"]["raw_path"]

    # Path for saving the preprocessed files
    out_root = config["dataset"]["out_path"]
    os.makedirs(out_root, exist_ok=True)

    # Length of each frame
    frame_length = config["dataset"]["frame_length"]

    # Length of each window
    hop_length = int(0.25 * frame_length)

    # Number of Mel Bins
    n_mels = config["dataset"]["n_mels"]

    # Chunk Size
    frames_per_chunk = config["dataset"]["frames_per_chunk"]

    # List for metadata storage
    metadata = []


    start_time = time()
    speakers = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
    
    # Multi-processing
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(preprocess_dataset, speaker_id, base_path, out_root, frame_length, hop_length, n_mels, frames_per_chunk) for speaker_id in speakers]

        # Fetching the results as they are completed and updating the metadata list with the results 
        # from each speaker process in parallel using tqdm for progress bar display
        for future in tqdm(as_completed(futures), total=len(speakers), desc="Processing speakers"):
            metadata.extend(future.result())

    pd.DataFrame(metadata).to_csv(os.path.join(out_root, "metadata.csv"), index=False)
    end_time = time()
    total_time = end_time - start_time
    print(f"Total processing time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")



# Test Code
if __name__ == "__main__":

    multiprocessing.set_start_method("spawn", force=True)
    main()





# ------------------------------------------------------------------------Inference Mode Processing--------------------------------------------------------------------



def inference_mel_spec():
    """Prepare inference-time mel chunks for utterance-level embedding extraction."""

    config = config_loader()

    frame_length = config["dataset"]["frame_length"]

    hop_length = int(0.25 * frame_length)

    n_mels = config["dataset"]["n_mels"]

    frames_per_chunk = config["dataset"]["frames_per_chunk"]

    infer_path = config["paths"]["infer_in_path"]

    processed_infer_tensors = []

    for file in sorted(os.listdir(infer_path)):
            if file.lower().endswith(".wav"):
                file_path = os.path.join(infer_path, file)
                
                try:
                    y, sr = librosa.load(file_path, sr=24000, mono=True)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
                    continue

                y, _ = librosa.effects.trim(y, top_db=30)

                if len(y) == 0:
                    continue
                
                infer_mel_spec = librosa.feature.melspectrogram(y=y,
                                                                sr=sr,
                                                                n_fft=frame_length,
                                                                hop_length=hop_length,
                                                                n_mels=n_mels,
                                                                power=2.0)
                
                infer_log_db_mel_spec = librosa.power_to_db(infer_mel_spec, ref=np.max)

                num_infer_frames = infer_log_db_mel_spec.shape[1]

                # Tiling frames so that a full chunk can be formed
                if num_infer_frames < frames_per_chunk:
                    repeat_factor = int(np.ceil(frames_per_chunk / num_infer_frames))
                    infer_log_db_mel_spec = np.tile(infer_log_db_mel_spec, (1, repeat_factor))[:, :frames_per_chunk]
                    num_infer_frames = frames_per_chunk

                slide_window = int(frames_per_chunk * 0.25)
                chunk_hop = frames_per_chunk - slide_window
                num_chunks = ((num_infer_frames - frames_per_chunk)// chunk_hop) + 1

                chunks_list = []

                for i in range(num_chunks):
                    start = i * chunk_hop
                    end = start + frames_per_chunk
                    chunk = infer_log_db_mel_spec[:, start:end]
                    chunk = (chunk - np.mean(chunk)) / (np.std(chunk) + 1e-6)

                    infer_chunk_tensor = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # Shape (1, 1, F, T)

                    chunks_list.append(infer_chunk_tensor)
                processed_infer_tensors.append((file, chunks_list))

    return processed_infer_tensors


    
