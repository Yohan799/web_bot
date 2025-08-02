# embeddings/search_utils.py
import faiss, numpy as np, re
from sentence_transformers import SentenceTransformer

MODEL = SentenceTransformer('all-MiniLM-L6-v2')
INDEX = faiss.read_index("embeddings/qa_index.faiss")
ANSWERS = np.load("embeddings/answers.npy", allow_pickle=True)
QUESTIONS = np.load("embeddings/questions.npy", allow_pickle=True)

def semantic_search(query, threshold=0.6, top_k=1):
    """Find best match using FAISS, fallback to keyword search if low similarity."""
    vec = MODEL.encode([query])
    D, I = INDEX.search(vec, top_k)
    
    # FAISS returns L2 distances, lower is better
    score = 1 / (1 + D[0][0])  
    if score < threshold:  
        return keyword_fallback(query)
    
    return ANSWERS[I[0][0]]

def keyword_fallback(query):
    """Fallback search: looks for keyword overlaps in Q&A dataset."""
    query_words = set(re.findall(r'\w+', query.lower()))
    max_overlap, best_answer = 0, "Sorry, I couldn't find an answer."
    for q, a in zip(QUESTIONS, ANSWERS):
        overlap = len(query_words.intersection(set(q.lower().split())))
        if overlap > max_overlap:
            max_overlap, best_answer = overlap, a
    return best_answer
