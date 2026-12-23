import io, re
from datetime import date
import pdfplumber
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# canonical skill -> extra spellings. Add your company's skills here.
SKILLS = {
 "python":[], "java":[], "javascript":["js"], "typescript":[], "c++":[], "c#":[], "sql":[],
 "mysql":[], "postgresql":["postgres"], "mongodb":[], "html":[], "css":[],
 "react":["react.js","reactjs"], "angular":[], "node.js":["nodejs","node js"],
 "django":[], "flask":[], "fastapi":[], "spring boot":["springboot"],
 "rest api":["rest apis","restful"], "git":[], "docker":[], "kubernetes":["k8s"],
 "aws":["amazon web services"], "azure":[], "gcp":["google cloud"], "linux":[], "ci/cd":["jenkins"],
 "machine learning":["ml"], "deep learning":[], "nlp":["natural language processing"],
 "computer vision":[], "tensorflow":[], "pytorch":[], "scikit-learn":["sklearn"],
 "pandas":[], "numpy":[], "power bi":["powerbi"], "tableau":[], "excel":[],
 "data analysis":["data analytics"], "statistics":[], "agile":["scrum"],
 "communication":[], "leadership":[], "selenium":[], "manual testing":[],
}
DEGREES = [
 (4,"Doctorate",r"\bph\.?\s?d\b|\bdoctorate\b"),
 (3,"Master's",r"\bmaster(?:'s|s)?\s+(?:of|in|degree)\b|\bm\.?\s?tech\b|\bmca\b|\bmba\b|\bm\.?sc\b|\bm\.e\.?\b"),
 (2,"Bachelor's",r"\bbachelor(?:'s|s)?\b|\bb\.?\s?tech\b|\bbca\b|\bb\.?sc\b|\bb\.?com\b|\bb\.e\.?\b"),
 (1,"Diploma",r"\bdiploma\b"),
]
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()

def extract_text(name, data):
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)
    if ext == "docx":
        doc = Document(io.BytesIO(data))
        cells = [c.text for t in doc.tables for r in t.rows for c in r.cells]
        return "\n".join([p.text for p in doc.paragraphs] + cells)
    return data.decode("utf-8", errors="ignore")

def find_skills(text):
    t = text.lower()
    return {s for s, alts in SKILLS.items()
            if any(re.search(rf"(?<![\w+#]){re.escape(a)}(?![\w+#])", t) for a in [s, *alts])}

def education(text):
    for level, label, pattern in DEGREES:
        if re.search(pattern, text.lower()):
            return level, label
    return 0, "Not found"

def experience_years(text):
    """Larger of: years stated in words, or merged job date ranges."""
    low = text.lower()
    stated = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)(?:\s+of)?[\w\s]{0,20}?experience", low)]
    spans, in_edu = [], False
    point = r"(?:(%s)[a-z]*\.?\s+)?((?:19|20)\d{2})" % "|".join(MONTHS)
    rng = point + r"\s*(?:-|–|—|to)\s*(?:" + point + r"|(present|current|now|till date))"
    for line in low.splitlines():
        head = line.strip().rstrip(":")
        if len(head) < 40 and re.search(r"education|academic", head): in_edu = True
        elif len(head) < 40 and re.search(r"experience|employment|work history", head): in_edu = False
        if in_edu: continue
        for m1, y1, m2, y2, now in re.findall(rng, line):
            start = int(y1) * 12 + (MONTHS.index(m1) if m1 else 0)
            end = (date.today().year * 12 + date.today().month - 1) if now else int(y2) * 12 + (MONTHS.index(m2) if m2 else 0)
            if end > start: spans.append((start, end))
    total, last = 0, 0
    for s, e in sorted(spans):
        total += max(0, e - max(s, last)); last = max(last, e)
    return round(max([total / 12, *stated]), 1)

_model = None
def _load_model():
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            _model = False
    return _model

def _chunks(text, size=150):
    w = text.split()
    return [" ".join(w[i:i+size]) for i in range(0, len(w), size)] or [""]

def similarity(jd, resumes):
    """Returns (scores 0..1, method name)."""
    model = _load_model()
    if model:
        q = model.encode(_chunks(jd), normalize_embeddings=True)
        out = []
        for r in resumes:
            d = model.encode(_chunks(r), normalize_embeddings=True)
            out.append(float(max(0, (q @ d.T).max(axis=1).mean())))
        return out, "Sentence-BERT"
    m = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit_transform([jd, *resumes])
    return [float(x) for x in cosine_similarity(m[0:1], m[1:])[0]], "TF-IDF"

def screen(jd, files, weights, min_years=0.0):
    """files: list of (name, bytes). Returns (ranked rows, unreadable names, method, required skills)."""
    docs, failed = [], []
    for name, data in files:
        try: text = extract_text(name, data)
        except Exception: text = ""
        if len(text.split()) < 20: failed.append(name)
        else: docs.append((name, text))
    need = find_skills(jd)
    need_edu = min((l for l, _, p in DEGREES if re.search(p, jd.lower())), default=0)
    if not docs:
        return [], failed, "-", need
    sims, method = similarity(jd, [t for _, t in docs])
    rows = []
    for (name, text), sim in zip(docs, sims):
        have, years, (lvl, degree) = find_skills(text), experience_years(text), education(text)
        parts = {"semantic": sim}
        if need: parts["skills"] = len(need & have) / len(need)
        if min_years: parts["experience"] = min(years / min_years, 1)
        if need_edu: parts["education"] = min(lvl / need_edu, 1)
        total = sum(weights[k] for k in parts) or 1
        score = 100 * sum(weights[k] * v for k, v in parts.items()) / total
        rows.append({"Candidate": name, "Score": round(score, 1),
            "Skills matched": ", ".join(sorted(need & have)),
            "Skills missing": ", ".join(sorted(need - have)),
            "Experience (years)": years, "Education": degree, "Text similarity": round(sim * 100, 1)})
    rows.sort(key=lambda r: r["Score"], reverse=True)
    return rows, failed, method, need