# 🧠 AI-Powered Talent Intelligence System

> **Skill Signal Extraction & Verification** — verifies real candidate skills from GitHub and matches them against a job description with full explainability.

---

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.10+
- (Optional) A GitHub Personal Access Token — [create one here](https://github.com/settings/tokens)
- (Optional) A Gemini API Key — [get one here](https://aistudio.google.com/app/apikey)

### 2. Install Dependencies

```bash
cd project
pip install -r requirements.txt
```

### 3. Run the App

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 📁 Project Structure

```
project/
├── github_parser.py    # GitHub API signal extraction
├── skill_extractor.py  # Job description skill parsing
├── matcher.py          # Embedding-based matching + explainability
├── app.py              # Streamlit UI
├── requirements.txt
└── README.md
```

---

## 🧪 Sample Test Input

**GitHub Username**: `karpathy`

**Sample Job Description**:
```
We are looking for a Senior AI/ML Engineer with strong Python skills.
The ideal candidate should be experienced in:
- Machine Learning and Deep Learning frameworks (PyTorch, TensorFlow)
- Natural Language Processing (NLP) and transformers
- Python and data science libraries (NumPy, Pandas, scikit-learn)
- REST API development
- Docker and container orchestration
- Git version control
- Experience with LLMs and fine-tuning models is a strong plus
```

---

## ⚙️ Optional Configuration

### GitHub Token (Recommended)

Without a token, GitHub's API allows 60 requests/hour. With a token: **5,000 req/hr**.

Set via environment variable:
```bash
export GITHUB_TOKEN=your_token_here    # Linux/Mac
$env:GITHUB_TOKEN="your_token_here"   # Windows PowerShell
```

Or paste directly into the sidebar's "GitHub Token" field.

### Gemini API Key

Enables LLM-based skill extraction from job descriptions (more accurate than keyword matching).

```bash
export GEMINI_API_KEY=your_key_here
```

Or paste into the sidebar's "Gemini API Key" field.

---

## 🔍 How It Works

| Step | Module | Description |
|------|--------|-------------|
| 1 | `github_parser.py` | Fetches repos, aggregates languages, computes activity & complexity scores |
| 2 | `skill_extractor.py` | Extracts skills from JD via LLM or keyword matching |
| 3 | `matcher.py` | Embeds skills with `all-MiniLM-L6-v2`, computes cosine similarity |
| 4 | `app.py` | Renders score, skill badges, evidence, and charts |

---

## 📊 Scoring

| Score | Label |
|-------|-------|
| 75–100% | 🟢 Excellent Match |
| 55–74% | 🟡 Good Match |
| 35–54% | 🟠 Partial Match |
| 0–34% | 🔴 Weak Match |

**Overall score** = 80% skill match + 20% activity score

---

## ⚠️ Limitations

- Only analyses **public** GitHub repositories
- Commit count is capped at 200 per repo to stay within API rate limits
- Forked repositories are excluded (not original work)
