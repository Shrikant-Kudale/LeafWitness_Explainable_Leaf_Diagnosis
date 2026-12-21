from ..core.retrieval import LsaIndex, bm25_scores, rrf, tokenize
from ..schemas.domain import Passage


class Retriever:
    def __init__(self, notes: list[dict], dim: int):
        self.notes = notes
        self.docs = [tokenize(f"{n['title']} {n['text']}") for n in notes]
        self.dense = LsaIndex(self.docs, dim)

    def rank(self, query: str, method: str, class_name: str | None = None) -> list[tuple[int, float, float, float]]:
        lex, sem = bm25_scores(query, self.docs), self.dense.scores(query)
        fused = {"bm25": lex, "lsa": sem, "hybrid": rrf([lex, sem])}[method]
        idx = [i for i, n in enumerate(self.notes) if class_name is None or n["class"] == class_name]
        idx.sort(key=lambda i: (-fused[i], i))
        return [(i, float(lex[i]), float(sem[i]), float(fused[i])) for i in idx]

    def search(self, query: str, class_name: str, k: int = 3) -> list[Passage]:
        # The class filter is applied BEFORE top-k, so another crop's notes can never be cited.
        return [Passage(id=self.notes[i]["id"], title=self.notes[i]["title"], text=self.notes[i]["text"],
                        bm25=round(a, 4), dense=round(b, 4), fused=round(c, 5))
                for i, a, b, c in self.rank(query, "hybrid", class_name)[:k]]
