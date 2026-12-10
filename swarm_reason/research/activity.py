"""Search request/response events for the run journal."""

from uuid import uuid4


class SearchRequest:
    def __init__(self, on_activity, query, purpose, *, question_ids=(), recorded=False, **metadata):
        self.emit = on_activity
        self.query = query
        self.recorded = recorded
        self.id = uuid4().hex if on_activity else None
        if on_activity:
            on_activity(stage="search", query_id=self.id, query=query, purpose=purpose,
                        writer_question_ids=list(question_ids), recorded=recorded, **metadata)

    def finish(self, hits=(), *, error="", note=""):
        if self.emit:
            results = [{"title": hit.title, "url": hit.url, "snippet": hit.snippet} for hit in hits]
            self.emit(stage="search_response", query_id=self.id, query=self.query, results=results,
                      error=error, note=note, recorded=self.recorded)
            self.emit = None
