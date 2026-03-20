"""
github_parser.py
----------------
Extracts real code signals from a GitHub user's public profile.
Uses PyGithub to pull repos, languages, commits, stars, topics, and
derives aggregated skill signals with activity and complexity scores.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from github import Github, GithubException


# ---------------------------------------------------------------------------
# Data Model
# ---------------------------------------------------------------------------

@dataclass
class RepoSignal:
    name: str
    description: str
    stars: int
    forks: int
    size_kb: int
    topics: List[str]
    languages: Dict[str, int]      # language -> bytes
    commit_count: int
    last_pushed: Optional[datetime]
    url: str


@dataclass
class CandidateProfile:
    username: str
    name: str
    bio: str
    public_repos: int
    followers: int
    repos: List[RepoSignal] = field(default_factory=list)

    # Derived
    top_languages: Dict[str, float] = field(default_factory=dict)   # lang -> % of total bytes
    top_skills: List[str] = field(default_factory=list)
    total_stars: int = 0
    total_forks: int = 0
    total_commits: int = 0
    activity_score: float = 0.0      # 0–100
    complexity_score: float = 0.0    # 0–100

    # Evidence map: skill -> list of repo names that demonstrate it
    skill_evidence: Dict[str, List[str]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Skill aliases derived from topics (curated list)
# ---------------------------------------------------------------------------

TOPIC_TO_SKILL: Dict[str, str] = {
    "machine-learning": "Machine Learning",
    "deep-learning": "Deep Learning",
    "nlp": "NLP",
    "natural-language-processing": "NLP",
    "computer-vision": "Computer Vision",
    "data-science": "Data Science",
    "data-analysis": "Data Analysis",
    "web-scraping": "Web Scraping",
    "rest-api": "REST API",
    "restful-api": "REST API",
    "graphql": "GraphQL",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "ci-cd": "CI/CD",
    "devops": "DevOps",
    "microservices": "Microservices",
    "react": "React",
    "reactjs": "React",
    "vue": "Vue.js",
    "vuejs": "Vue.js",
    "angular": "Angular",
    "nodejs": "Node.js",
    "node-js": "Node.js",
    "flask": "Flask",
    "django": "Django",
    "fastapi": "FastAPI",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "keras": "Keras",
    "scikit-learn": "scikit-learn",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "aws": "AWS",
    "gcp": "GCP",
    "azure": "Azure",
    "blockchain": "Blockchain",
    "solidity": "Solidity",
    "android": "Android",
    "ios": "iOS",
    "swift": "Swift",
    "linux": "Linux",
    "bash": "Bash",
    "shell": "Bash",
    "cli": "CLI Tools",
    "api": "REST API",
    "game-dev": "Game Development",
    "unity": "Unity",
    "unreal": "Unreal Engine",
}


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class GitHubParser:
    """
    Fetch and analyse a GitHub user's public repositories to derive
    skill signals and activity metrics.
    """

    MAX_REPOS = 30          # Cap to avoid rate-limit exhaustion
    MAX_COMMITS_PER_REPO = 200  # Cap per repo commit fetch

    def __init__(self, token: Optional[str] = None):
        """
        Parameters
        ----------
        token : str, optional
            GitHub personal access token. Falls back to GITHUB_TOKEN env var.
            Without a token the rate limit is 60 req/hr — enough for demos.
        """
        tok = token or os.getenv("GITHUB_TOKEN")
        self._gh = Github(tok) if tok else Github()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, username: str) -> CandidateProfile:
        """Return a fully populated CandidateProfile for *username*."""
        try:
            user = self._gh.get_user(username)
        except GithubException as exc:
            raise ValueError(f"GitHub user '{username}' not found: {exc}") from exc

        profile = CandidateProfile(
            username=username,
            name=user.name or username,
            bio=user.bio or "",
            public_repos=user.public_repos,
            followers=user.followers,
        )

        repos = self._fetch_repos(user)
        profile.repos = repos

        self._aggregate_languages(profile)
        self._aggregate_topics(profile)
        self._compute_totals(profile)
        profile.activity_score = self._activity_score(profile)
        profile.complexity_score = self._complexity_score(profile)
        self._build_skill_evidence(profile)

        return profile

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_repos(self, user) -> List[RepoSignal]:
        signals: List[RepoSignal] = []

        repos = sorted(
            user.get_repos(),
            key=lambda r: r.stargazers_count,
            reverse=True,
        )[:self.MAX_REPOS]

        for repo in repos:
            if repo.fork:
                continue  # skip forked repos (not original work)

            try:
                langs = repo.get_languages()
            except GithubException:
                langs = {}

            commit_count = self._count_commits(repo)

            last_pushed: Optional[datetime] = None
            if repo.pushed_at:
                last_pushed = repo.pushed_at.replace(tzinfo=timezone.utc) \
                    if repo.pushed_at.tzinfo is None else repo.pushed_at

            signals.append(RepoSignal(
                name=repo.name,
                description=repo.description or "",
                stars=repo.stargazers_count,
                forks=repo.forks_count,
                size_kb=repo.size,
                topics=list(repo.get_topics()),
                languages=langs,
                commit_count=commit_count,
                last_pushed=last_pushed,
                url=repo.html_url,
            ))

        return signals

    def _count_commits(self, repo) -> int:
        """Best-effort commit count, capped to avoid API exhaustion."""
        try:
            commits = repo.get_commits()
            # PyGithub's totalCount may not be set; walk a limited page
            count = 0
            for _ in commits[:self.MAX_COMMITS_PER_REPO]:
                count += 1
            return count
        except GithubException:
            return 0

    def _aggregate_languages(self, profile: CandidateProfile) -> None:
        total_bytes = 0
        lang_bytes: Dict[str, int] = {}

        for repo in profile.repos:
            for lang, b in repo.languages.items():
                lang_bytes[lang] = lang_bytes.get(lang, 0) + b
                total_bytes += b

        if total_bytes == 0:
            return

        profile.top_languages = {
            lang: round(b / total_bytes * 100, 1)
            for lang, b in sorted(lang_bytes.items(), key=lambda x: -x[1])
        }

    def _aggregate_topics(self, profile: CandidateProfile) -> None:
        topic_set: set = set()
        for repo in profile.repos:
            for t in repo.topics:
                normalized = TOPIC_TO_SKILL.get(t.lower(), _title_case_topic(t))
                topic_set.add(normalized)

        # Merge languages + topics into top_skills
        lang_skills = list(profile.top_languages.keys())
        topic_skills = [t for t in topic_set if t not in lang_skills]
        profile.top_skills = lang_skills + topic_skills

    def _compute_totals(self, profile: CandidateProfile) -> None:
        profile.total_stars = sum(r.stars for r in profile.repos)
        profile.total_forks = sum(r.forks for r in profile.repos)
        profile.total_commits = sum(r.commit_count for r in profile.repos)

    def _activity_score(self, profile: CandidateProfile) -> float:
        """
        Score 0–100 based on:
        - Commit density (total commits / num repos)
        - Recency (how recently was last repo pushed)
        """
        if not profile.repos:
            return 0.0

        now = datetime.now(timezone.utc)

        # Recency: days since most recent push
        pushed_dates = [r.last_pushed for r in profile.repos if r.last_pushed]
        if pushed_dates:
            most_recent = max(pushed_dates)
            days_old = (now - most_recent).days
            recency = max(0, 100 - days_old * 0.5)   # -0.5 per day, min 0
        else:
            recency = 0.0

        # Commit density
        avg_commits = profile.total_commits / len(profile.repos)
        commit_score = min(100, avg_commits * 2)

        return round((recency * 0.6 + commit_score * 0.4), 1)

    def _complexity_score(self, profile: CandidateProfile) -> float:
        """
        Score 0–100 based on:
        - Stars earned
        - Number of diverse languages
        - Average repo size
        """
        if not profile.repos:
            return 0.0

        star_score = min(100, profile.total_stars * 2)
        lang_diversity = min(100, len(profile.top_languages) * 10)
        avg_size = sum(r.size_kb for r in profile.repos) / len(profile.repos)
        size_score = min(100, avg_size / 50)   # 5000 KB → 100

        return round((star_score * 0.4 + lang_diversity * 0.3 + size_score * 0.3), 1)

    def _build_skill_evidence(self, profile: CandidateProfile) -> None:
        """
        For each skill, record which repos demonstrate it (via language or topic).
        """
        evidence: Dict[str, List[str]] = {}

        for repo in profile.repos:
            # Language evidence
            for lang in repo.languages:
                evidence.setdefault(lang, []).append(repo.name)

            # Topic evidence
            for t in repo.topics:
                skill = TOPIC_TO_SKILL.get(t.lower(), _title_case_topic(t))
                evidence.setdefault(skill, []).append(repo.name)

        # Deduplicate
        profile.skill_evidence = {k: list(dict.fromkeys(v)) for k, v in evidence.items()}


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _title_case_topic(topic: str) -> str:
    """Convert 'machine-learning' → 'Machine Learning'."""
    return " ".join(word.capitalize() for word in topic.replace("-", " ").split())
