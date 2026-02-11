from typing import Dict, List


class InMemoryChatStore:

    def __init__(self):
        self.messages: Dict[str, List[dict]] = {}
        self.summaries: Dict[str, List[str]] = {}

    # ------------------------------------------------------------------
    # Message handling
    # ------------------------------------------------------------------

    def add_message(self, session_id: str, role: str, content: str) -> None:
        self.messages.setdefault(session_id, []).append({
            "role": role,
            "content": content
        })

    def get_messages(self, session_id: str) -> List[dict]:
        return self.messages.get(session_id, [])

    def drop_old_messages(self, session_id: str, count: int) -> None:
        if session_id in self.messages:
            self.messages[session_id] = self.messages[session_id][count:]

    # ------------------------------------------------------------------
    # Summary handling (rolling summaries)
    # ------------------------------------------------------------------

    def add_summary(self, session_id: str, summary: str) -> None:
        self.summaries.setdefault(session_id, []).append(summary)

    def get_summaries(self, session_id: str) -> List[str]:
        return self.summaries.get(session_id, [])

    def replace_summaries(self, session_id: str, new_summary: str) -> None:
        """
        Keep a single rolling summary.
        """
        self.summaries[session_id] = [new_summary]
