import os
import json
import httpx

BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


class LegalRAGClient:

    def __init__(self):
        self.client = httpx.Client(
            base_url=BASE_URL, timeout=httpx.Timeout(120.0, connect=5.0)
        )

    def health_check(self) -> bool:
        try:
            response = self.client.get("/health", timeout=3.0)
            response.raise_for_status()

            return response.json().get("status") == "healthy"

        except (httpx.HTTPError, ValueError):
            return False

    def ask(self, question: str) -> dict:

        response = self.client.post("/api/v1/ask/advanced", json={"question": question})

        response.raise_for_status()

        return response.json()

    def ask_stream(self, question: str):

        with self.client.stream(
            "POST", "/api/v1/ask/stream", json={"question": question}
        ) as response:

            response.raise_for_status()

            event_type = "message"
            data_lines = []

            for line in response.iter_lines():

                if line.startswith("event:"):
                    event_type = line[6:].strip()

                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())

                elif line == "":

                    if data_lines:
                        yield {
                            "event": event_type,
                            "data": json.loads("\n".join(data_lines)),
                        }

                    event_type = "message"
                    data_lines = []

    def close(self):
        self.client.close()
