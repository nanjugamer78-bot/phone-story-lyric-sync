#!/usr/bin/env python3
"""
Force-align romanized lyrics to the sung vocals.

Steps:
  1. Separate vocals from the song with Demucs (htdemucs, two stems).
  2. Force-align every word to the vocal track with torchaudio's MMS_FA model.
  3. Write timing.json in the format the lyric renderer reads.

Install once:   pip install demucs torchaudio
Run:            python3 align_lyrics.py song.mp3
Output:         timing.json (same folder)
"""
import json, os, re, subprocess, sys

import torch
import torchaudio
from torchaudio.functional import forced_align, merge_tokens
from torchaudio.pipelines import MMS_FA as bundle

# Lyrics exactly as sung. Lines in brackets in the original are sung repeats.
LINES = [
    "Raat aaya mere ghar ik chor",
    "Aake bola de de mujhe jo bhi tera hai",
    "Maine bola",
    "Meri jeet bhi le ja",
    "Meri haar bhi le ja",
    "Mera dar bhi le ja",
    "Mera ghar bhi le ja",
    "Mere khwaab bhi le ja",
    "Mere raaz bhi le ja",
    "Mera gham bhi le ja",
    "Har zakhm bhi le ja",
    "Meri zaat bhi le ja",
    "Auqaat bhi le ja",
    "Meri baat bhi le ja",
    "Halaat bhi le ja",
]
REPEAT = {4, 6, 8, 10, 12, 14}  # 0-based indexes of bracketed repeat lines


def normalise(word):
    # MMS_FA's alphabet is lowercase a-z plus apostrophe.
    return re.sub(r"[^a-z']", "", word.lower())


def main():
    song = sys.argv[1] if len(sys.argv) > 1 else "song.mp3"
    stem_name = os.path.splitext(os.path.basename(song))[0]

    # 1. Vocal separation
    subprocess.run(["demucs", "-n", "htdemucs", "--two-stems", "vocals", song], check=True)
    vocals = os.path.join("separated", "htdemucs", stem_name, "vocals.wav")

    # 2. Load vocals at the model's sample rate, mono
    wav, sr = torchaudio.load(vocals)
    duration = wav.shape[1] / sr
    wav = torchaudio.functional.resample(wav, sr, bundle.sample_rate).mean(0, keepdim=True)

    model = bundle.get_model().eval()
    with torch.inference_mode():
        emission, _ = model(wav)  # (1, frames, labels)

    labels = bundle.get_labels()
    dictionary = bundle.get_dict()

    # 3. Build the transcript: words separated by '|', one '|' per word gap
    words = []  # (line_index, original_word, normalised_word)
    for li, line in enumerate(LINES):
        for w in line.split():
            n = normalise(w)
            if n:
                words.append((li, w, n))
    transcript = "|".join(n for _, _, n in words)
    targets = torch.tensor([[dictionary[c] for c in transcript]], dtype=torch.int32)

    aligned, scores = forced_align(emission, targets, blank=0)
    spans = merge_tokens(aligned[0], scores[0].exp())  # one span per transcript character

    # seconds per model frame
    sec_per_frame = (wav.shape[1] / emission.shape[1]) / bundle.sample_rate

    # 4. Map character spans back to words
    word_times = []
    idx = 0
    for _, _, n in words:
        start = spans[idx].start * sec_per_frame
        end = spans[idx + len(n) - 1].end * sec_per_frame
        word_times.append((start, end))
        idx += len(n) + 1  # skip the '|' separator

    # 5. Assemble the JSON the renderer reads
    out_lines = []
    k = 0
    for li, line in enumerate(LINES):
        line_words = []
        for w in line.split():
            if not normalise(w):
                continue
            s, e = word_times[k]
            line_words.append({"w": w, "start": round(s, 3), "end": round(e, 3)})
            k += 1
        if line_words:
            out_lines.append({
                "i": li, "text": line, "repeat": li in REPEAT,
                "start": line_words[0]["start"], "end": line_words[-1]["end"],
                "words": line_words,
            })

    result = {
        "duration": round(duration, 3),
        "method": "MMS_FA forced alignment on Demucs vocals",
        "lines": out_lines,
    }
    with open("timing.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    for l in out_lines:
        print(f"{l['i'] + 1:2d} {l['start']:6.2f}-{l['end']:6.2f} {'[rep]' if l['repeat'] else '     '} {l['text']}")
    print("wrote timing.json")


if __name__ == "__main__":
    main()
