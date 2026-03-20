"""
matcher.py
----------
Matches candidate skills against job-required skills using sentence embeddings
and produces a fully explainable match report.

Steps:
  1. Embed all candidate + job skills with all-MiniLM-L6-v2
  2. Compute pairwise cosine similarity
  3. Greedily assign best job↔candidate matches above threshold
  4. Build human-readable evidence sentences
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class SkillMatch:
    job_skill: str
    candidate_skill: str
    similarity: float          # 0.0 – 1.0
    evidence_repos: List[str]  # repo names demonstrating this skill
    evidence_sentence: str     # Human-readable explanation


@dataclass
class MatchReport:
    overall_score: float                     # 0–100
    matched_skills: List[SkillMatch] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    partial_matches: List[SkillMatch] = field(default_factory=list)  # 0.5–0.65
    activity_score: float = 0.0
    complexity_score: float = 0.0
    evidence_summary: str = ""


# ---------------------------------------------------------------------------
# Skill Matcher
# ---------------------------------------------------------------------------

class SkillMatcher:
    """
    Uses sentence-transformer embeddings to semantically match
    candidate skills to job skills and produce an explainable report.
    """

    MATCH_THRESHOLD = 0.65     # High confidence match
    PARTIAL_THRESHOLD = 0.50   # Partial match (shown separately)
    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self):
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model (cached after first call)."""
        if self._model is None:
            self._model = SentenceTransformer(self.MODEL_NAME)
        return self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def match(
        self,
        candidate_skills: List[str],
        job_skills: List[str],
        skill_evidence: Optional[Dict[str, List[str]]] = None,
        language_percentages: Optional[Dict[str, float]] = None,
        activity_score: float = 0.0,
        complexity_score: float = 0.0,
        total_commits: int = 0,
    ) -> MatchReport:
        """
        Parameters
        ----------
        candidate_skills    : skills derived from GitHub (languages + topics)
        job_skills          : skills extracted from the job description
        skill_evidence      : {skill: [repo names]} from CandidateProfile
        language_percentages: {lang: % of total bytes} for richer explanations
        activity_score      : pre-computed from GitHubParser
        complexity_score    : pre-computed from GitHubParser
        total_commits       : total commits across all repos

        Returns
        -------
        MatchReport with matched, partial, and missing skills + overall score
        """
        if not candidate_skills or not job_skills:
            return MatchReport(
                overall_score=0.0,
                missing_skills=job_skills,
                activity_score=activity_score,
                complexity_score=complexity_score,
            )

        skill_evidence = skill_evidence or {}
        language_percentages = language_percentages or {}

        # 1. Embed all skills
        all_skills = list(set(candidate_skills + job_skills))
        embeddings = self.model.encode(all_skills, convert_to_numpy=True, show_progress_bar=False)

        emb_map: Dict[str, np.ndarray] = {
            skill: embeddings[i] for i, skill in enumerate(all_skills)
        }

        candidate_embs = np.array([emb_map[s] for s in candidate_skills])
        job_embs = np.array([emb_map[s] for s in job_skills])

        # 2. Cosine similarity matrix (job_skills × candidate_skills)
        sim_matrix: np.ndarray = cosine_similarity(job_embs, candidate_embs)

        # 3. Greedy matching
        matched: List[SkillMatch] = []
        partial: List[SkillMatch] = []
        missing: List[str] = []

        used_candidate_indices: set = set()

        for j_idx, j_skill in enumerate(job_skills):
            sims = sim_matrix[j_idx]

            # Get sorted candidate indices by similarity (excluding already used)
            ranked = sorted(
                [(i, float(sims[i])) for i in range(len(candidate_skills))
                 if i not in used_candidate_indices],
                key=lambda x: -x[1],
            )

            if not ranked:
                missing.append(j_skill)
                continue

            best_idx, best_sim = ranked[0]
            best_candidate = candidate_skills[best_idx]

            if best_sim >= self.MATCH_THRESHOLD:
                used_candidate_indices.add(best_idx)
                repos = skill_evidence.get(best_candidate, [])
                sentence = self._build_evidence_sentence(
                    best_candidate, repos, language_percentages, total_commits
                )
                matched.append(SkillMatch(
                    job_skill=j_skill,
                    candidate_skill=best_candidate,
                    similarity=best_sim,
                    evidence_repos=repos[:5],
                    evidence_sentence=sentence,
                ))

            elif best_sim >= self.PARTIAL_THRESHOLD:
                repos = skill_evidence.get(best_candidate, [])
                sentence = self._build_evidence_sentence(
                    best_candidate, repos, language_percentages, total_commits,
                    partial=True
                )
                partial.append(SkillMatch(
                    job_skill=j_skill,
                    candidate_skill=best_candidate,
                    similarity=best_sim,
                    evidence_repos=repos[:5],
                    evidence_sentence=sentence,
                ))
            else:
                missing.append(j_skill)

        # 4. Overall score
        overall = self._compute_overall_score(matched, partial, job_skills, activity_score)

        # 5. Summary paragraph
        summary = self._build_summary(matched, missing, activity_score, complexity_score, total_commits)

        return MatchReport(
            overall_score=overall,
            matched_skills=matched,
            missing_skills=missing,
            partial_matches=partial,
            activity_score=activity_score,
            complexity_score=complexity_score,
            evidence_summary=summary,
        )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _compute_overall_score(
        self,
        matched: List[SkillMatch],
        partial: List[SkillMatch],
        all_job_skills: List[str],
        activity_score: float,
    ) -> float:
        n = len(all_job_skills)
        if n == 0:
            return 0.0

        skill_score = (
            sum(m.similarity for m in matched) +
            sum(p.similarity * 0.5 for p in partial)
        ) / n * 100

        # Weight: 80% skill match, 20% activity
        combined = skill_score * 0.80 + activity_score * 0.20
        return round(min(combined, 100), 1)

    # ------------------------------------------------------------------
    # Evidence generation
    # ------------------------------------------------------------------

    def _build_evidence_sentence(
        self,
        candidate_skill: str,
        repos: List[str],
        lang_pct: Dict[str, float],
        total_commits: int,
        partial: bool = False,
    ) -> str:
        qualifier = "likely has" if partial else "demonstrates"
        pct = lang_pct.get(candidate_skill, 0)

        parts = [f"Candidate {qualifier} **{candidate_skill}**"]

        if pct > 0:
            parts.append(f"({pct:.1f}% of total code)")
        if repos:
            repo_str = ", ".join(f"`{r}`" for r in repos[:3])
            parts.append(f"used in {repo_str}")
            if len(repos) > 3:
                parts.append(f"and {len(repos) - 3} more repo(s)")
        if total_commits and candidate_skill in lang_pct:
            estimated = int(total_commits * (pct / 100))
            if estimated > 0:
                parts.append(f"with ~{estimated} related commits")

        return " ".join(parts) + "."

    def _build_summary(
        self,
        matched: List[SkillMatch],
        missing: List[str],
        activity: float,
        complexity: float,
        total_commits: int,
    ) -> str:
        lines = []

        if matched:
            skill_names = ", ".join(m.job_skill for m in matched[:5])
            lines.append(
                f"✅ The candidate strongly matches **{len(matched)} required skills** "
                f"including {skill_names}."
            )

        if missing:
            miss_names = ", ".join(missing[:4])
            suffix = f" (+{len(missing)-4} more)" if len(missing) > 4 else ""
            lines.append(
                f"⚠️ **{len(missing)} skills appear missing** from their GitHub activity: "
                f"{miss_names}{suffix}."
            )

        lines.append(
            f"📊 **Activity score**: {activity}/100 | "
            f"**Complexity score**: {complexity}/100 | "
            f"**Total commits analysed**: {total_commits}"
        )

        return "\n\n".join(lines)
