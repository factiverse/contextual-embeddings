import argparse
import json
import os
import shutil
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import chromadb
from contextual_embeddings import LongContextEmbeddingModel
from sentence_transformers import SentenceTransformer
import logging
logging.getLogger("chromadb").setLevel(logging.WARNING)

def load_claim_entries(split_path: str):
    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    claims = []
    for idx, item in enumerate(data):
        claim_id = item.get("claim_id", item.get("id", idx))
        claims.append({
            "claim_id": claim_id,
            "claim_text": item.get("claim_text", "").strip()
        })
    return claims

def chunk_text(text: str, max_chars: int = 2048) -> List[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    chunks: List[str] = []
    max_chars = max(max_chars, int(len(text)/20)) # Max 20 chunks per document.
    for start in range(0, len(cleaned), max_chars):
        chunk = cleaned[start:start + max_chars].strip()
        if chunk:
            chunks.append(chunk)
    return chunks

def load_claim_docs(knowledge_store_path: str, split: str, claim_id) -> Tuple[List[List[str]], List[List[str]]]:
    store_file = Path(knowledge_store_path) / f"{split}/text_related/text_related_store_text_{split}" / f"{claim_id}.json"
    print(store_file)
    if not store_file.exists():
        return [], []
    all_chunks: List[List[str]] = []
    urls: List[List[str]] = []
    with open(store_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Error decoding JSON line in {store_file}: {e}")
                continue
            raw_chunks = entry.get("url2text", [])
            full_text = " ".join(raw_chunks) if isinstance(raw_chunks, list) else raw_chunks
            chunk_texts: List[str] = chunk_text(full_text.strip())
            if len(chunk_texts) == 0:
                continue
            # print(len(chunk_texts))
            all_chunks.append(chunk_texts)
            base_url = entry.get("url", "")
            this_doc_urls = []
            for i in range(len(chunk_texts)):
                this_doc_urls.append(f"{base_url}#{i}")
            urls.append(this_doc_urls)
    return all_chunks, urls

def load_embedding_model(model_name: str):
    base_model = SentenceTransformer(model_name)
    return LongContextEmbeddingModel(base_model=base_model, add_prefix=True)

def embed_claim_chunks(model, docs: List[List[str]]) -> List[List[List[float]]]:
    # docs is a list of documents, where each document is a list of chunk strings
    embeddings = model.embed_documents(docs)
    # embeddings is a list of documents, where each document is a list of tensors (one per chunk)
    
    all_doc_vectors = []
    for doc_embs in embeddings:
        doc_vectors = []
        for chunk_emb in doc_embs:
            # Handle both Tensor and numpy array cases
            if torch.is_tensor(chunk_emb):
                vec = chunk_emb.detach().cpu().numpy()
            else:
                vec = np.asarray(chunk_emb)
            doc_vectors.append(vec.astype("float32").tolist())
        all_doc_vectors.append(doc_vectors)
    return all_doc_vectors

def build_claim_chroma_index(claim_id, chunks: List[str], urls: List[str], vectors: List[List[float]], base_dir: Path):
    if not chunks:
        return
    claim_dir = base_dir / f"claim_{claim_id}"
    if claim_dir.exists():
        shutil.rmtree(claim_dir)
    claim_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(claim_dir))
    collection = client.get_or_create_collection(name="chunks")

    ids = [f"{claim_id}_{idx}" for idx in range(len(chunks))]
    
    # Ensure urls match chunks length
    if len(urls) != len(chunks):
        print(f"Warning: URL count {len(urls)} != chunk count {len(chunks)} for claim {claim_id}")
        # Pad or truncate urls to match
        urls = urls[:len(chunks)] + [""] * (len(chunks) - len(urls))

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=vectors,
        metadatas=[
            {"claim_id": claim_id, "chunk_id": idx, "url": urls[idx]}
            for idx in range(len(chunks))
        ],
    )
    collection.persist()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--root_path", default="/data/vsetty/AVerImaTeC")
    parser.add_argument("--knowledge-store-path", default="/data/vsetty/AVerImaTeC/AVerImaTeC_Shared_Task/Knowledge_Store/")
    parser.add_argument("--model", default="illuin-conteb/modernbert-large-insent")
    parser.add_argument("--output-dir", default="late_chunk_chroma")
    args = parser.parse_args()

    split_path = os.path.join(args.root_path, "data", "data_clean", "split_data", f"{args.split}.json")
    knowledge_store_path = args.knowledge_store_path
    output_dir = Path(args.root_path) / args.output_dir / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    claims = load_claim_entries(split_path)
    embedding_model = load_embedding_model(args.model)

    built_indexes = 0
    total_chunks = 0

    for claim in claims:
        claim_id = claim["claim_id"]
        docs, urls = load_claim_docs(knowledge_store_path, args.split, claim_id)
        print(f"Loaded {len(docs)} docs for claim {claim_id} from knowledge store.")
       
        if not docs:
            print(f"Warning: no text found for claim {claim_id}, skipping.")
            continue
   
        # docs is List[List[str]]
        vectors = embed_claim_chunks(embedding_model, docs)
        # vectors is List[List[List[float]]]

        # Flatten everything
        flat_docs = [chunk for doc in docs for chunk in doc]
        flat_urls = [url for doc_urls in urls for url in doc_urls]
        flat_vectors = [vec for doc_vecs in vectors for vec in doc_vecs]

        print(f"Flattened counts: Docs={len(flat_docs)}, URLs={len(flat_urls)}, Vectors={len(flat_vectors)}")
        
        if len(flat_vectors) != len(flat_docs):
             print(f"Error: Mismatch in chunks vs embeddings for claim {claim_id}. Skipping.")
             continue

        build_claim_chroma_index(claim_id, flat_docs, flat_urls, flat_vectors, output_dir)
        built_indexes += 1
        total_chunks += len(flat_docs)
        print(f"✓ Built Chroma index for claim {claim_id} with {len(flat_docs)} chunks.")
        # break # Remove break if you want to process all claims
    print(f"Finished building {built_indexes} Chroma indexes with {total_chunks} chunks.")

if __name__ == "__main__":
    main()