"""Offline inference utilities for extracting and exporting speaker embeddings."""


import os
import torch
from cnn_fc_model import CNN_speaker_encoder
from config_loader import config_loader
from preprocess_librosa import inference_mel_spec


def inference_mode(saved_checkpoint_path):
    """Load a checkpoint and compute one normalized embedding per inference file."""

    output_embeddings = {}
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    cnn_model = CNN_speaker_encoder(embedding_size=256).to(device)
    checkpoint = torch.load(saved_checkpoint_path, map_location=device)
    saved_state = checkpoint["model_state"]
    saved_state = {k.replace("module.", ""): v for k, v in saved_state.items()}
    cnn_model.load_state_dict(saved_state)
    cnn_model.eval()
    
    processed_infer_tensors = inference_mel_spec()

    with torch.no_grad():
        for file, chunks_list in processed_infer_tensors:
            if len(chunks_list) == 0:
                continue
            chunk_embeddings = []
            for infer_tensor in chunks_list:

                infer_tensor = infer_tensor.to(device)  # Shape (1, 1, F, T)

                infer_embedding = cnn_model(infer_tensor)  # Shape (1, embedding_size)
                chunk_embeddings.append(infer_embedding)
            
            final_embedding = torch.mean(torch.stack(chunk_embeddings), dim=0)

            final_embedding = torch.nn.functional.normalize(final_embedding, p=2, dim=1)
            
            output_embeddings[file] = final_embedding.detach().cpu().numpy()

    return output_embeddings

# Function for writing the generated embeddings to a .txt file

def write_embeddings_to_file(embeddings, out_file):
    """Persist computed speaker embeddings in pipe-delimited text form."""

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    
    with open(out_file, "w") as f:
        for file, embedding in embeddings.items():
            embedding_str = ",".join(map(str, embedding.flatten()))
            f.write(f"{file}|{embedding_str}\n")

    
if __name__ == "__main__":
    
    # Loading configuration
    config = config_loader()
    saved_checkpoint_path = config["paths"]["saved_checkpoint_path"]
    out_file = config["paths"]["infer_out_path"]
    
    # Performing inference to get speaker embeddings
    embeddings = inference_mode(saved_checkpoint_path)

    for key, value in embeddings.items():
        print(f"File: {key}, Embedding shape: {value.shape}", f"\n Embedding: {value} \n")
        
    
    # Writing embeddings to a file
    write_embeddings_to_file(embeddings, out_file)
    print(f"Embeddings written to {out_file}")



