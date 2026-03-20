"""
skill_extractor.py
------------------
Extracts required skills from a raw job description.

Strategy (tiered):
  1. LLM-based extraction via Google Gemini (if GEMINI_API_KEY is set)
  2. Keyword-matching fallback against a comprehensive skill vocabulary

Also handles skill normalization so canonical names are used throughout.
"""

from __future__ import annotations

import json
import os
import re
from typing import List, Optional


# ---------------------------------------------------------------------------
# Skill Vocabulary — canonical_name: [aliases / variants]
# ---------------------------------------------------------------------------

SKILL_VOCAB: dict[str, list[str]] = {
    # Languages
    "Python": ["python", "py", "python3", "python2"],
    "JavaScript": ["javascript", "js", "ecmascript", "es6", "es2015"],
    "TypeScript": ["typescript", "ts"],
    "Java": ["java", "java8", "java11", "java17"],
    "C++": ["c++", "cpp", "c plus plus"],
    "C": ["c language", "c programming"],
    "C#": ["c#", "csharp", "c sharp", ".net"],
    "Go": ["golang", "go lang"],
    "Rust": ["rust", "rust-lang"],
    "Ruby": ["ruby", "ruby on rails", "rails"],
    "PHP": ["php"],
    "Swift": ["swift"],
    "Kotlin": ["kotlin"],
    "Scala": ["scala"],
    "R": [r"\bR\b", "r programming", "r language"],
    "MATLAB": ["matlab"],
    "Shell": ["bash", "shell", "zsh", "sh script", "bash scripting"],
    "SQL": ["sql", "mysql", "postgresql", "postgres", "sqlite", "t-sql", "plsql", "pl/sql"],

    # Web Frontend
    "React": ["react", "reactjs", "react.js"],
    "Vue.js": ["vue", "vuejs", "vue.js"],
    "Angular": ["angular", "angularjs"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3", "sass", "scss", "less"],
    "Next.js": ["nextjs", "next.js"],
    "Svelte": ["svelte"],
    "Redux": ["redux"],
    "jQuery": ["jquery"],

    # Web Backend
    "Node.js": ["node", "nodejs", "node.js", "express", "expressjs"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "Spring Boot": ["spring", "spring boot", "springboot"],
    "Laravel": ["laravel"],
    "ASP.NET": ["asp.net", "aspnet"],
    "REST API": ["rest", "rest api", "restful", "restful api", "api design"],
    "GraphQL": ["graphql"],

    # Databases
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "Elasticsearch": ["elasticsearch", "elastic search"],
    "DynamoDB": ["dynamodb"],
    "Cassandra": ["cassandra"],

    # ML / AI
    "Machine Learning": ["machine learning", "ml", "supervised learning", "unsupervised learning"],
    "Deep Learning": ["deep learning", "dl", "neural network", "neural networks"],
    "NLP": ["nlp", "natural language processing", "text processing"],
    "Computer Vision": ["computer vision", "cv", "image recognition"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Keras": ["keras"],
    "LangChain": ["langchain"],
    "Hugging Face": ["huggingface", "hugging face", "transformers"],
    "Data Science": ["data science", "data scientist", "data analytics", "analytics"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],

    # DevOps / Cloud
    "Docker": ["docker", "containerization", "containers"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services", "s3", "ec2", "lambda", "ecs", "eks"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Azure": ["azure", "microsoft azure"],
    "CI/CD": ["ci/cd", "cicd", "ci cd", "github actions", "jenkins", "gitlab ci", "circleci", "travis ci"],
    "Terraform": ["terraform", "iac", "infrastructure as code"],
    "Linux": ["linux", "unix"],

    # Tools
    "Git": ["git", "github", "gitlab", "version control"],
    "Microservices": ["microservices", "microservice architecture"],
    "Agile": ["agile", "scrum", "sprint", "kanban"],
    "System Design": ["system design", "distributed systems"],

    # Mobile
    "Android": ["android"],
    "iOS": ["ios"],
    "React Native": ["react native", "reactnative"],
    "Flutter": ["flutter"],
}


# Pre-compiled patterns for fast matching
_PATTERNS: list[tuple[str, re.Pattern]] = []
for _canonical, _aliases in SKILL_VOCAB.items():
    for _alias in _aliases:
        try:
            _PATTERNS.append((_canonical, re.compile(rf"(?i)\b{re.escape(_alias)}\b")))
        except re.error:
            # Handle raw regex patterns like `\bR\b`
            _PATTERNS.append((_canonical, re.compile(rf"(?i){_alias}")))


# ---------------------------------------------------------------------------
# Normalizer
# ---------------------------------------------------------------------------

ALIAS_MAP: dict[str, str] = {}
for canonical, aliases in SKILL_VOCAB.items():
    for alias in aliases:
        ALIAS_MAP[alias.lower()] = canonical


def normalize_skill(skill: str) -> str:
    """
    Map a skill string to its canonical name.
    e.g. 'py' → 'Python', 'nodejs' → 'Node.js'
    """
    return ALIAS_MAP.get(skill.strip().lower(), skill.strip())


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class SkillExtractor:
    """
    Extracts a clean, deduplicated, canonical list of skills from a JD.
    """

    def __init__(self, gemini_api_key: Optional[str] = None):
        self._api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")

    def extract(self, job_description: str) -> List[str]:
        """
        Returns a list of canonical skill names from the job description.
        """
        if self._api_key:
            try:
                skills = self._llm_extract(job_description)
                if skills:
                    return skills
            except Exception:
                pass  # fall through to keyword matching

        return self._keyword_extract(job_description)

    # ------------------------------------------------------------------
    # LLM extraction (Gemini)
    # ------------------------------------------------------------------

    def _llm_extract(self, text: str) -> List[str]:
        import google.generativeai as genai

        genai.configure(api_key=self._api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")

        prompt = f"""
You are a technical recruiter. Extract ALL technical skills, tools, programming languages,
frameworks, and technologies required from the job description below.

Return ONLY a JSON array of skill strings, nothing else.
Example: ["Python", "Docker", "Machine Learning", "REST API"]

Job Description:
{text}
"""
        response = model.generate_content(prompt)
        raw = response.text.strip()

        # Strip markdown code blocks if present
        raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("```").strip()

        skills_raw: List[str] = json.loads(raw)
        return [normalize_skill(s) for s in skills_raw if isinstance(s, str)]

    # ------------------------------------------------------------------
    # Keyword extraction (fallback)
    # ------------------------------------------------------------------

    def _keyword_extract(self, text: str) -> List[str]:
        found: dict[str, bool] = {}
        for canonical, pattern in _PATTERNS:
            if pattern.search(text):
                found[canonical] = True

        return list(found.keys())
