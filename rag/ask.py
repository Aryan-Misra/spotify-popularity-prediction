"""Ask questions about the project and the dataset; answers are grounded in retrieved text.

Usage:
    python rag/ask.py "What test ROC-AUC did the best model reach?"
    python rag/ask.py            # interactive mode
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kb import KnowledgeBase

LLM = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM = (
    "You answer questions about a Spotify song-popularity project and its dataset. "
    "Use ONLY the numbered context passages. Cite the passages you use, like [R2] or [S1]. "
    "Copy numbers exactly as written. If the context does not contain the answer, reply exactly: "
    "\"I don't know based on the project data.\" Keep answers to 1-3 sentences."
)


class Assistant:
    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.kb = KnowledgeBase(device=device)
        self.tok = AutoTokenizer.from_pretrained(LLM)
        self.llm = AutoModelForCausalLM.from_pretrained(
            LLM, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
        self.device = device

    def context(self, question, k_report=6, k_songs=5, song_min_score=0.4):
        reports, songs = self.kb.search(question, k_report, k_songs)
        # Song cards only help when the question is actually about a song; otherwise they
        # distract the model, so they are kept only if the best match is a strong one.
        if not songs or songs[0][1] < song_min_score:
            songs = []
        lines = [f"[R{n}] {text}" for n, (_, _, text) in enumerate(reports, 1)]
        lines += [f"[S{n}] {text}" for n, (_, _, text) in enumerate(songs, 1)]
        return "\n".join(lines), reports, songs

    @torch.no_grad()
    def ask(self, question):
        ctx, reports, songs = self.context(question)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"},
        ]
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                           return_tensors="pt").to(self.device)
        out = self.llm.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=160,
                                do_sample=False, pad_token_id=self.tok.eos_token_id)
        answer = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        return answer, reports, songs


def main():
    bot = Assistant()
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else None
    while True:
        q = questions.pop() if questions else input("\nQuestion (blank to quit): ").strip()
        if not q:
            break
        answer, reports, songs = bot.ask(q)
        print("\n" + answer)
        print("\nSources:")
        for n, (_, score, text) in enumerate(reports, 1):
            print(f"  [R{n}] ({score:.2f}) {text[:110]}...")
        for n, (_, score, text) in enumerate(songs, 1):
            print(f"  [S{n}] ({score:.2f}) {text[:110]}...")
        if questions is not None and not questions:
            break


if __name__ == "__main__":
    main()
