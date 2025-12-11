import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# -----------------------------
# Hard-coded settings
JSON_PATH = "recommendations.json"
TOP_K = 5
TEXT_FIELD = "description"
ID_FIELD = "id"
# -----------------------------

class SearchEngine:
    def __init__(self, json_path=JSON_PATH):
        self.json_path = json_path
        self.docs = []
        self.vectorizer = None
        self.tfidf_matrix = None
        self._load_and_train()

    def _load_and_train(self):
        # Load JSON file
        with open(self.json_path, "r", encoding="utf-8") as f:
            self.docs = json.load(f)
        
        # Extract texts
        texts = [doc[TEXT_FIELD] for doc in self.docs]
        
        # Build TF-IDF index
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

    def get_recommendations(self, query, top_k=TOP_K):
        if not query:
            return []

        # Convert query to TF-IDF vector
        query_vector = self.vectorizer.transform([query])

        # Cosine similarity = dot product for L2-normalized TF-IDF
        scores = (self.tfidf_matrix @ query_vector.T).toarray().ravel()

        # Get top K results
        top_indices = np.argsort(-scores)[:top_k]

        results = []
        for idx in top_indices:
            score = scores[idx]
            doc = self.docs[idx]
            results.append({
                "doc": doc,
                "score": float(score)
            })
            
        return results

if __name__ == "__main__":
    engine = SearchEngine()
    while True:
        query = input("\nEnter your search query (or empty to quit): ").strip()
        if not query:
            break
        
        results = engine.get_recommendations(query)
        print(f"\nTop {TOP_K} results for: {query!r}\n")
        
        for res in results:
            doc = res["doc"]
            score = res["score"]
            snippet = doc[TEXT_FIELD][:200] + ("…" if len(doc[TEXT_FIELD]) > 200 else "")
            print(f"- id={doc.get(ID_FIELD, idx)} | score={score:.4f}")
            print(f"  {snippet}\n")
