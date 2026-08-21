import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import scrolledtext

import requests

SUMMARY_DIR = Path(__file__).resolve().parent.parent / "summary"
sys.path.insert(0, str(SUMMARY_DIR))
from audio_to_txt import audio_worker, TRANSCRIPT_PATH  # noqa: E402

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "gemma4:e4b"
OLLAMA_TIMEOUT_S = 120


def generate_action_items(transcript_text):
    """Ask the local Ollama model to extract action items from a meeting transcript."""
    system_prompt = (
        "You are a meeting assistant. Read the meeting transcript below and "
        "extract a concise list of action items: concrete tasks, owners (if "
        "mentioned), and deadlines (if mentioned). Reply with a bullet list "
        "only. If there are no clear action items, say so plainly."
    )
    response = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": transcript_text},
            ],
            "stream": False,
        },
        timeout=OLLAMA_TIMEOUT_S,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


class ActionAgentWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Meeting Action Agent")
        self.geometry("480x520")

        self.status_label = tk.Label(self, text="Recording...", font=("Segoe UI", 11, "bold"), fg="#c0392b")
        self.status_label.pack(side="top", fill="x", padx=10, pady=(10, 0))

        self.output_box = scrolledtext.ScrolledText(self, wrap="word", font=("Segoe UI", 11))
        self.output_box.pack(side="top", fill="both", expand=True, padx=10, pady=10)
        self._set_output('Listening for this meeting. Press "End Meeting" to generate action items.')

        self.end_button = tk.Button(
            self, text="End Meeting", font=("Segoe UI", 12, "bold"), command=self._on_end_meeting
        )
        self.end_button.pack(side="bottom", fill="x", padx=10, pady=10)

        self._result_queue = queue.Queue()
        self.after(100, self._poll_result)

        # fresh transcript for this meeting: mic pipeline appends to it as it transcribes
        TRANSCRIPT_PATH.write_text("", encoding="utf-8")
        self._stop_event = threading.Event()
        threading.Thread(target=audio_worker, args=(self._stop_event,), daemon=True).start()

    def _on_end_meeting(self):
        self._stop_event.set()
        self.status_label.configure(text="Meeting ended - generating action items...", fg="#2c3e50")
        self.end_button.configure(state="disabled", text="Generating...")
        self._set_output("Reading transcript and generating action items...")
        threading.Thread(target=self._run_generation, daemon=True).start()

    def _run_generation(self):
        if not TRANSCRIPT_PATH.exists():
            self._result_queue.put(f"No transcript found at {TRANSCRIPT_PATH}")
            return

        transcript_text = TRANSCRIPT_PATH.read_text(encoding="utf-8").strip()
        if not transcript_text:
            self._result_queue.put("Transcript is empty - nothing to summarize.")
            return

        try:
            self._result_queue.put(generate_action_items(transcript_text))
        except requests.exceptions.RequestException as exc:
            self._result_queue.put(f"Ollama request failed: {exc}")

    def _poll_result(self):
        try:
            result = self._result_queue.get_nowait()
        except queue.Empty:
            pass
        else:
            self._set_output(result)
            self.status_label.configure(text="Done", fg="#27ae60")
            self.end_button.configure(state="normal", text="End Meeting")
        self.after(100, self._poll_result)

    def _set_output(self, text):
        self.output_box.configure(state="normal")
        self.output_box.delete("1.0", "end")
        self.output_box.insert("1.0", text)
        self.output_box.configure(state="disabled")


if __name__ == "__main__":
    app = ActionAgentWindow()
    app.mainloop()
