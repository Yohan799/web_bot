# embeddings/create_index.py
import json, faiss, numpy as np
from sentence_transformers import SentenceTransformer

MODEL = SentenceTransformer('all-MiniLM-L6-v2')

with open('../data/qa_data.json', 'r', encoding='utf-8') as f:
    qa_pairs = json.load(f)

questions = [item['question'] for item in qa_pairs]
answers = [item['answer'] for item in qa_pairs]

embeddings = MODEL.encode(questions, convert_to_numpy=True)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

faiss.write_index(index, "qa_index.faiss")
np.save("answers.npy", np.array(answers))
np.save("questions.npy", np.array(questions))
