#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phone_chat.py: chat with the MyModel / XDP model on a phone (Android via Termux, or any Linux/ARM).

Runs a quantized GGUF file with llama.cpp (llama-cpp-python). PyTorch is not needed on the phone.
The GGUF file is produced once on Colab (see PHONE.md), then copied to the phone.

  python3 phone_chat.py                      # uses ./xdp-q4.gguf
  python3 phone_chat.py --model xdp-q4.gguf --threads 4 --ctx 2048
Commands inside the chat: /reset (clear history), /exit (quit).
"""
import argparse
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="XDP chat on phone")
    ap.add_argument("--model", default="xdp-q4.gguf")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--ctx", type=int, default=2048, help="context tokens (lower = less RAM)")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--system", default="You are XDP, a helpful assistant. Answer clearly and honestly.")
    a = ap.parse_args()

    path = Path(a.model)
    if not path.exists():
        sys.exit(f"model not found: {path}\nCopy the .gguf file from Colab next to this script.")
    try:
        from llama_cpp import Llama
    except ImportError:
        sys.exit("llama-cpp-python is not installed. See PHONE.md (pip install llama-cpp-python).")

    llm = Llama(model_path=str(path), n_ctx=a.ctx, n_threads=a.threads,
                chat_format="chatml", verbose=False)
    history = [{"role": "system", "content": a.system}]
    print("XDP ready. Type your message. /reset to clear, /exit to quit.")
    while True:
        try:
            msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        if msg == "/exit":
            break
        if msg == "/reset":
            history = [history[0]]
            print("(history cleared)")
            continue
        history.append({"role": "user", "content": msg})
        out = llm.create_chat_completion(messages=history, max_tokens=a.max_new,
                                         temperature=0.3, top_p=0.9, repeat_penalty=1.1)
        reply = out["choices"][0]["message"]["content"].strip()
        history.append({"role": "assistant", "content": reply})
        print("xdp>", reply, "\n")
        # keep memory bounded: drop the oldest exchange when history grows too long
        while sum(len(m["content"]) for m in history) > a.ctx * 3 and len(history) > 3:
            del history[1:3]


if __name__ == "__main__":
    main()
