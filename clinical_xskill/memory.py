from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from clinical_xskill.state import EncounterState, EncounterStateBuilder


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _read_json(path: str, default: Any) -> Any:
    if not os.path.isfile(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


@dataclass
class MemoryConfig:
    use_skill: bool = True
    use_experience: bool = True
    use_task_decomposition: bool = True
    use_dynamic_state_refresh: bool = True
    top_k_experience: int = 3
    top_k_skill: int = 3


class ClinicalExperienceBank:
    def __init__(
        self,
        persist_dir: str,
        embeddings: HuggingFaceEmbeddings,
    ) -> None:
        self.persist_dir = persist_dir
        self.embeddings = embeddings
        self.json_path = os.path.join(self.persist_dir, "experience_bank.json")
        self.faiss_dir = os.path.join(self.persist_dir, "experience_bank_faiss")
        _ensure_dir(self.persist_dir)
        self.entries: List[Dict[str, Any]] = _read_json(self.json_path, [])
        self.vs: Optional[FAISS] = None
        if os.path.isdir(self.faiss_dir):
            try:
                self.vs = FAISS.load_local(
                    self.faiss_dir,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
            except Exception:
                self.vs = None
        elif self.entries:
            self._rebuild_index()

    def _entry_text(self, entry: Dict[str, Any]) -> str:
        parts = [
            entry.get("trigger", ""),
            entry.get("diagnostic_rule", ""),
            entry.get("pitfall", ""),
        ]
        return "\n".join([_safe_text(p) for p in parts if _safe_text(p)])

    def _rebuild_index(self) -> None:
        texts = [self._entry_text(entry) for entry in self.entries if self._entry_text(entry)]
        metadatas = [entry for entry in self.entries if self._entry_text(entry)]
        if not texts:
            self.vs = None
            return
        self.vs = FAISS.from_texts(texts, self.embeddings, metadatas=metadatas)

    def add_entries(self, entries: List[Dict[str, Any]]) -> None:
        if not entries:
            return
        for entry in entries:
            if "experience_id" not in entry:
                entry["experience_id"] = f"EXP-{len(self.entries) + 1:05d}"
            self.entries.append(entry)
            text = self._entry_text(entry)
            if not text:
                continue
            if self.vs is None:
                self.vs = FAISS.from_texts([text], self.embeddings, metadatas=[entry])
            else:
                self.vs.add_texts([text], metadatas=[entry])
        self.save()

    def search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        if not query or self.vs is None:
            return []
        hits = self.vs.similarity_search_with_score(query, k=k)
        results: List[Dict[str, Any]] = []
        for doc, score in hits:
            item = dict(doc.metadata or {})
            item["score"] = float(score)
            results.append(item)
        return results

    def save(self) -> None:
        _write_json(self.json_path, self.entries)
        if self.vs is not None:
            self.vs.save_local(self.faiss_dir)


class ClinicalSkillLibrary:
    def __init__(
        self,
        persist_dir: str,
        embeddings: HuggingFaceEmbeddings,
    ) -> None:
        self.persist_dir = persist_dir
        self.embeddings = embeddings
        self.fragments_path = os.path.join(self.persist_dir, "skill_fragments.json")
        self.markdown_path = os.path.join(self.persist_dir, "SKILL.md")
        self.faiss_dir = os.path.join(self.persist_dir, "skill_faiss")
        _ensure_dir(self.persist_dir)
        self.fragments: List[Dict[str, Any]] = _read_json(self.fragments_path, [])
        self.vs: Optional[FAISS] = None
        if os.path.isdir(self.faiss_dir):
            try:
                self.vs = FAISS.load_local(
                    self.faiss_dir,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
            except Exception:
                self.vs = None
        elif self.fragments:
            self._rebuild_index()
        self.materialize_markdown()

    def _fragment_text(self, fragment: Dict[str, Any]) -> str:
        return _safe_text(fragment.get("content", ""))

    def _rebuild_index(self) -> None:
        texts = [self._fragment_text(fragment) for fragment in self.fragments if self._fragment_text(fragment)]
        metadatas = [fragment for fragment in self.fragments if self._fragment_text(fragment)]
        if not texts:
            self.vs = None
            return
        self.vs = FAISS.from_texts(texts, self.embeddings, metadatas=metadatas)

    def add_fragment(self, fragment: Dict[str, Any]) -> None:
        if "skill_id" not in fragment:
            fragment["skill_id"] = f"SKILL-{len(self.fragments) + 1:05d}"
        self.fragments.append(fragment)
        text = self._fragment_text(fragment)
        if text:
            if self.vs is None:
                self.vs = FAISS.from_texts([text], self.embeddings, metadatas=[fragment])
            else:
                self.vs.add_texts([text], metadatas=[fragment])
        self.save()

    def search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        if not query or self.vs is None:
            return []
        hits = self.vs.similarity_search_with_score(query, k=k)
        results: List[Dict[str, Any]] = []
        for doc, score in hits:
            item = dict(doc.metadata or {})
            item["score"] = float(score)
            results.append(item)
        return results

    def materialize_markdown(self) -> None:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for fragment in self.fragments:
            patho = fragment.get("pathology", "general")
            grouped.setdefault(patho, []).append(fragment)
        lines = [
            "# Clinical Skill Library",
            "",
            "This file is generated from accumulated skill fragments.",
            "",
        ]
        for pathology in sorted(grouped):
            lines.append(f"## {pathology}")
            lines.append("")
            for fragment in grouped[pathology][-20:]:
                lines.append(f"- [{fragment.get('skill_id', 'SKILL')}] {_safe_text(fragment.get('content', ''))}")
            lines.append("")
        with open(self.markdown_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines).strip() + "\n")

    def save(self) -> None:
        _write_json(self.fragments_path, self.fragments)
        self.materialize_markdown()
        if self.vs is not None:
            self.vs.save_local(self.faiss_dir)


class ClinicalMemoryController:
    def __init__(
        self,
        config: MemoryConfig,
        llm: Any,
        tags: Dict[str, str],
        state_builder: EncounterStateBuilder,
        embeddings: HuggingFaceEmbeddings,
        persist_dir: str,
    ) -> None:
        self.config = config
        self.llm = llm
        self.tags = tags
        self.state_builder = state_builder
        self.embeddings = embeddings
        self.persist_dir = persist_dir
        _ensure_dir(self.persist_dir)
        self.experience_bank = ClinicalExperienceBank(
            persist_dir=os.path.join(self.persist_dir, "experience_bank"),
            embeddings=self.embeddings,
        )
        self.skill_library = ClinicalSkillLibrary(
            persist_dir=os.path.join(self.persist_dir, "skill_library"),
            embeddings=self.embeddings,
        )
        self.case_sessions: Dict[str, Dict[str, Any]] = {}

    def start_case(self, case_id: str, patient_history: str, patient: Dict[str, Any]) -> None:
        session_dir = os.path.join(self.persist_dir, "cases", str(case_id))
        _ensure_dir(session_dir)
        _ensure_dir(os.path.join(session_dir, "state_cards"))
        self.case_sessions[str(case_id)] = {
            "patient_history": patient_history,
            "patient": patient,
            "session_dir": session_dir,
            "current_memory_text": "",
            "last_refresh_round": None,
            "retrieval_events": [],
            "state_cards": [],
        }

    def _decompose_queries(self, state: EncounterState) -> List[str]:
        base = f"Acute abdominal diagnosis. History: {state.history_excerpt}"
        if not self.config.use_task_decomposition:
            return [base + f" Recent findings: {' | '.join(state.last_observations)}"]

        queries = [base]
        if state.missing_core_actions:
            queries.append(
                "Missing high-yield workup. Core actions still missing: "
                + ", ".join(state.missing_core_actions)
            )
        if state.ordered_labs:
            queries.append(
                "Laboratory interpretation and next workup after: "
                + ", ".join(state.ordered_labs[:8])
            )
        if state.ordered_imaging:
            queries.append(
                "Imaging decision support after: " + ", ".join(state.ordered_imaging[:4])
            )
        return queries[:4]

    def _rewrite_experiences(
        self,
        state: EncounterState,
        experiences: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not experiences:
            return {"text": "", "recommended_action_types": []}
        lines = ["Experience Guidance:"]
        recommended: List[str] = []
        for index, item in enumerate(experiences, 1):
            action_types = []
            for action in item.get("recommended_actions", []):
                tool = _safe_text(action.get("tool"))
                if tool:
                    action_types.append(tool)
            recommended.extend(action_types)
            lines.append(
                f"{index}. Trigger: {_safe_text(item.get('trigger'))} | "
                f"Decision Insight: {_safe_text(item.get('diagnostic_rule'))}"
            )
            if action_types:
                lines.append(f"   Recommended actions: {', '.join(action_types)}")
            pitfall = _safe_text(item.get("pitfall"))
            if pitfall:
                lines.append(f"   Pitfall: {pitfall}")
        return {
            "text": "\n".join(lines),
            "recommended_action_types": list(dict.fromkeys(recommended)),
        }

    def _adapt_skills(
        self,
        state: EncounterState,
        skill_fragments: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not skill_fragments:
            return {"text": "", "workflow_action_types": []}
        workflow: List[str] = []
        lines = ["Skill Guidance:"]
        for index, fragment in enumerate(skill_fragments, 1):
            content = _safe_text(fragment.get("content"))
            lines.append(f"{index}. {content}")
            for tool in ("Physical Examination", "Laboratory Tests", "Imaging"):
                if tool.lower() in content.lower():
                    workflow.append(tool)
        return {
            "text": "\n".join(lines),
            "workflow_action_types": list(dict.fromkeys(workflow)),
        }

    def _save_state_card(self, case_id: str, state: EncounterState) -> None:
        session = self.case_sessions[str(case_id)]
        card_id = f"round_{state.round_count:02d}"
        json_path = os.path.join(session["session_dir"], "state_cards", f"{card_id}.json")
        md_path = os.path.join(session["session_dir"], "state_cards", f"{card_id}.md")
        _write_json(json_path, state.to_dict())
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(state.to_card() + "\n")
        session["state_cards"].append({"round": state.round_count, "json": json_path, "md": md_path})

    def build_dynamic_context(
        self,
        case_id: str,
        input_text: str,
        intermediate_steps: List[Any],
    ) -> str:
        session = self.case_sessions[str(case_id)]
        state = self.state_builder.build(
            case_id=str(case_id),
            patient_history=input_text,
            intermediate_steps=intermediate_steps,
        )

        last_round = session["last_refresh_round"]
        if (
            session["current_memory_text"]
            and last_round == state.round_count
        ):
            return session["current_memory_text"]

        if (
            session["current_memory_text"]
            and not self.config.use_dynamic_state_refresh
        ):
            return session["current_memory_text"]

        self._save_state_card(case_id, state)
        queries = self._decompose_queries(state)

        experiences: List[Dict[str, Any]] = []
        if self.config.use_experience:
            for query in queries:
                experiences.extend(
                    self.experience_bank.search(
                        query=query,
                        k=self.config.top_k_experience,
                    )
                )
            unique_exp: Dict[str, Dict[str, Any]] = {}
            for item in experiences:
                unique_exp[item.get("experience_id", str(len(unique_exp)))] = item
            experiences = list(unique_exp.values())[: self.config.top_k_experience]

        skills: List[Dict[str, Any]] = []
        if self.config.use_skill:
            skill_query = queries[0] if queries else state.history_excerpt
            skills = self.skill_library.search(
                query=skill_query,
                k=self.config.top_k_skill,
            )

        experience_view = self._rewrite_experiences(state, experiences)
        skill_view = self._adapt_skills(state, skills)

        context_lines = ["Current Patient State:", state.to_card()]
        if skill_view["text"]:
            context_lines.append(skill_view["text"])
        if experience_view["text"]:
            context_lines.append(experience_view["text"])
        context_lines.append(
            "Use the guidance above only when it is consistent with this patient's objective findings."
        )
        context = "\n\n".join([line for line in context_lines if line.strip()])

        session["current_memory_text"] = context
        session["last_refresh_round"] = state.round_count
        session["retrieval_events"].append(
            {
                "round_index": state.round_count,
                "queries": queries,
                "recommended_action_types": experience_view["recommended_action_types"],
                "skill_action_types": skill_view["workflow_action_types"],
                "experience_ids": [item.get("experience_id") for item in experiences],
                "skill_ids": [item.get("skill_id") for item in skills],
                "state": state.to_dict(),
            }
        )
        return context

    def finalize_case(self, case_id: str) -> Dict[str, Any]:
        session = self.case_sessions.get(str(case_id), {})
        payload = {
            "retrieval_events": session.get("retrieval_events", []),
            "state_cards": session.get("state_cards", []),
            "memory_dir": session.get("session_dir"),
        }
        if session.get("session_dir"):
            _write_json(
                os.path.join(session["session_dir"], "memory_session.json"),
                payload,
            )
        return payload

    def save(self) -> None:
        self.experience_bank.save()
        self.skill_library.save()
