# maatu

**A streaming voice agent for code-mixed Kannada, Hindi and English, built from open models
and measured on a laptop: a 4 GB GTX 1650 and a 6-core i7.**

*Maatu* (ಮಾತು) is Kannada for speech. You talk to it in the browser, in Kannada or Hindi with
English mixed in the way people in Bengaluru actually talk. It answers out loud and shows where
every millisecond of the reply went.

```
browser mic ─WebSocket─▶ VAD + endpointing ─▶ speech-to-text ─▶ LLM ─▶ text-to-speech ─WebSocket─▶ speaker
                         Silero, 32 ms        IndicConformer    nanoserve   MMS-TTS, streamed
```

![The demo page: a recorded call drawn as two waveforms, the caller reading Hindi-English and Kannada test-set sentences and maatu replying, with the pause before each reply measured](docs/demo.png)

**[Play the recorded call in your browser](https://9shrey.github.io/maatu/)** (no install; the
page replays it with its original audio and timings).

*A real call recorded on the GTX 1650 (`scripts/record_session.py`). The caller's lines are
sentences read from the test sets, not questions, and the 0.5B model mostly echoes them back:
this shows the pipeline and its timing, not the model's conversation skills (see
[below](#the-language-model-is-the-weak-link)).*

**In short**
- **Code-mixed speech recognition, measured honestly.** On real Hindi-English read speech
  (CS-FLEURS), plain word error rate is **35%**, but most of that is script, not hearing: the
  model writes "train" as "ट्रेन". Counting a word as right when it is the same word in another
  script gives **14.1%**, and Hindi words alone are **6.0%** wrong. The cross-script matcher accepts
  an unrelated word pair **0.2%** of the time, measured, so the gap is not luck.
- **Latency: median 1.9 s from the end of speech to the first reply audio (p95 2.6 s) on a
  GTX 1650. Under 1 s was the target, and it is not met**; the breakdown shows where the time
  goes. The turn starts speculatively at a 160 ms pause and is thrown away if you keep talking
  (worth 450 ms); the reply is cut into chunks of 3, 6, 12… words as the LLM writes (worth
  0.7-1.9 s); the vocoder streams *inside* a sentence, output identical to one pass; barge-in
  cancels generation mid-reply. Each technique's share is measured by turning it off.
- **Where it loses, also measured.** Qwen2.5's tokenizer spends **11.6 tokens per Kannada word**
  against 1.3 per English word, so a Kannada reply costs ~9x the decoding of the same reply in
  English; and a 0.5B model cannot hold a conversation in Kannada. Both are in the tables below.

## Contents
- [How a turn works](#how-a-turn-works)
- [Results](#results): [latency](#end-to-end-latency), [per stage](#cost-per-stage),
  [memory](#what-fits-in-4-gb), [speech recognition](#speech-recognition-on-code-mixed-speech),
  [the language model](#the-language-model-is-the-weak-link)
- [Run it](#run-it) and [reproduce every number](#reproduce)
- [What I'd do next](#what-id-do-next)

## How a turn works

```mermaid
flowchart LR
  subgraph browser
    MIC["mic: AudioWorklet<br/>48 kHz → 16 kHz PCM16<br/>20 ms frames"]
    SPK["speaker: AudioBuffers<br/>scheduled back to back"]
  end
  subgraph server["maatu server (asyncio)"]
    VAD["Silero VAD<br/>32 ms windows"] --> EP["endpointer<br/>PAUSE 160 ms, END 480 ms"]
    EP -- "speaking: partials" --> STT
    EP -- "PAUSE: start turn" --> STT["IndicConformer-600M<br/>int8, CPU"]
    STT --> LLM["OpenAI-compatible<br/>token stream"]
    LLM --> SEG["segmenter: chunks of<br/>3, 6, 12… words"]
    SEG --> TTS["MMS-TTS VITS<br/>chunked vocoder"]
    TTS --> HOLD{"END<br/>confirmed?"}
  end
  NS["nanoserve<br/>Qwen2.5-0.5B"]
  MIC -- "binary frames" --> VAD
  LLM <--> NS
  HOLD -- "yes: turn id + PCM16" --> SPK
  EP -. "speech resumes: cancel" .-> HOLD
```

1. **Endpointing.** Silero VAD scores each 32 ms window. Speech for 96 ms opens a turn (with
   256 ms of pre-roll). 160 ms of silence is a **PAUSE**; 480 ms is the **END** of the turn.
   Hysteresis (0.5 to enter speech, 0.35 to leave it) stops dips mid-word from counting as silence.
2. **Speculative start.** At PAUSE the whole turn starts: final transcript, LLM, TTS. Audio is
   held until END is confirmed; if the caller resumes speaking first, the turn is cancelled
   (the LLM stream is closed, which nanoserve treats as an abort). Transcription, the slowest CPU
   stage, runs during the hangover instead of after it.
3. **Partial transcripts** run every 640 ms while the caller speaks (after the first second:
   language ID on less audio is unreliable). A partial still running at PAUSE is aborted mid-pass
   through ONNX Runtime's terminate flag, so the final transcript never queues behind it.
4. **Language ID for free.** The 600M model has one CTC head over a joint vocabulary of 22
   languages. The encoder runs once; each candidate language is scored by the probability mass the
   head puts on that language's tokens (frames where blank dominates are ignored), then decoded
   under its own vocabulary mask.
5. **Chunking the reply.** The segmenter cuts at sentence ends (`.`, `?`, `!`, `।`); the first
   chunk may also end at a comma, and any chunk is cut after a word limit that starts at
   **3 words and doubles** (3, 6, 12…). The first chunk is what the caller waits for; each later
   chunk is generated while the previous one plays, so it can be longer. With a fixed 3-word
   first chunk followed by whole sentences, 2 of 3 Hindi replies in a probe had a 0.2-0.7 s gap
   mid-reply; with doubling, none did.
6. **Streaming inside a sentence.** VITS's HiFi-GAN vocoder is ~95% of its compute. The text
   encoder, duration predictor and flow run once (~70 ms); the latent is then vocoded in
   chunks, each widened by 16 latent frames of context on both sides and trimmed. The
   concatenated chunks equal a single pass to 4e-6 (tested; with no context they click). The
   first chunk is 24 frames (384 ms of audio). On CPU, first audio comes after ~0.2 s instead of
   0.8-1.6 s for the whole sentence.
7. **Code-mixed speech out.** Each chunk is cut into script runs; Kannada, Devanagari and Latin
   runs go to the matching MMS voice, numbers are spelled in the run's language
   ("6:30" → "छह तीस").
8. **Barge-in.** Speech that starts while the reply is still playing cancels the turn; the
   client is told to drop audio for that turn id, which every audio frame carries.

The browser client is plain JavaScript: an AudioWorklet downsamples the microphone to 16 kHz,
replies are scheduled as AudioBuffers, and the page draws each turn's latency, stage by stage,
from the server's timestamps.

## Results

Hardware: Intel i7-9750H (6 cores; this machine caps it at 2.6 GHz), 15 GB RAM, GTX 1650 Mobile
(4 GB, no tensor cores). Every number below comes from `results/` and is regenerated into this
file by `scripts/make_tables.py`.

### End-to-end latency

Real speech, streamed in real time: 2-7 s utterances (conversational turn length) from
CS-FLEURS Hindi-English and FLEURS Kannada, alternating, fixed seed, each in a fresh session.
**Latency = from the moment the caller sent the last voiced audio sample** (found by running the
VAD on the clean file beforehand) **to the first byte of reply audio arriving back**, timed by the
caller. The server only treats the turn as over after 480 ms of silence; whether that wait adds
to the latency depends on what runs during it (see speculative start below).

<!-- table:latency -->
| configuration | turns | p50 ms | p95 ms | under 1 s | STT | LLM to first chunk | TTS first audio | held for endpoint | replies with a gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default**: LLM + TTS on GPU, STT on CPU, speculative start, first chunk after 3 words, streamed vocoder | 40 | 1,878 | 2,635 | 0.0% | 635 | 1,056 | 89 | 0 | 0.0% |
| no speculative start (turn starts at the endpoint) | 40 | 2,324 | 3,082 | 0.0% | 749 | 1,022 | 86 | 0 | 5.0% |
| first chunk after 6 words instead of 3 | 40 | 2,600 | 3,793 | 0.0% | 623 | 1,682 | 88 | 0 | 2.5% |
| no eager first chunk (wait for a full sentence) | 40 | 3,789 | 4,350 | 0.0% | 618 | 2,944 | 103 | 0 | 0.0% |
| no streamed vocoder (synthesise each chunk whole) | 40 | 2,043 | 2,884 | 0.0% | 622 | 1,065 | 134 | 0 | 12.5% |
| TTS on CPU instead of GPU | 40 | 2,094 | 2,875 | 0.0% | 624 | 1,093 | 205 | 0 | 82.5% |
| endpoint after 320 ms of silence instead of 480 | 40 | 1,960 | 2,684 | 0.0% | 612 | 1,107 | 85 | 0 | 2.5% |
| everything on CPU (nanoserve fp32 on 4 threads) | 40 | 4,130 | 6,337 | 0.0% | 608 | 3,001 | 326 | 0 | 100.0% |
<!-- /table:latency -->

**The default answers in 1.9 s at the median (2.6 s p95). It never gets under 1 s on this
hardware**, and the breakdown says why: a turn starts at the 160 ms pause, transcription on CPU
takes ~635 ms, the LLM needs ~1,050 ms to produce the first 3 words (190 ms to its first token,
the rest decoding at 27 tokens/s on batch 1), and TTS makes the first audio in ~90 ms. Those
medians add up to about the end-to-end median (1.9 s); no stage waits on another.

What each piece is worth, from the rows above (each row turns one thing off):
- **Speculative start: 450 ms.** Transcription runs during the end-of-turn wait instead of
  after it. "Held for endpoint" is 0 in every row: the reply was never ready before the 480 ms
  endpoint, so the wait is entirely hidden.
- **Which is why a shorter endpoint (320 ms) buys nothing** (1,960 vs 1,878 ms, within noise)
  while cutting off more people who pause mid-sentence. It would start to matter only once
  transcription is faster than the hangover.
- **Small first chunk: 0.7-1.9 s.** Waiting for a whole sentence costs 1.9 s; a 6-word first chunk
  0.7 s. The growing chunk sizes (3, 6, 12… words) keep later chunks ready before the previous
  one finishes playing: 0 of 40 replies had a gap.
- **Streamed vocoder: 165 ms**, and without it 12.5% of replies had an audible gap mid-reply.
- **TTS on the GPU: 216 ms, and gap-free playback.** On CPU, TTS competes with transcription and
  the LLM for 6 cores, and 82.5% of replies stalled mid-reply. On the GPU it makes first audio in
  65 ms and a whole sentence in 110-190 ms.
- **The GPU itself: 2.2 s.** Everything on CPU (nanoserve in fp32, 12 tokens/s) gives a 4.1 s
  median and every reply has gaps.

<!-- table:bylang -->
| language | turns | p50 ms | p95 ms | under 1 s | LLM first token | LLM to first chunk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hindi-English | 20 | 1,666 | 1,994 | 0.0% | 192 | 730 |
| Kannada | 20 | 2,265 | 2,713 | 0.0% | 191 | 1,392 |
<!-- /table:bylang -->

Kannada is 600 ms slower than Hindi-English with the same model and the same GPU, and almost all
of it is the LLM: 3 Kannada words cost ~35 tokens against ~12 for Hindi (see
[the tokenizer table](#the-language-model-is-the-weak-link)).

### Cost per stage

Each stage measured alone, warm, back to back (`scripts/bench_stages.py`).

<!-- table:stages -->
| stage | device | cost | real-time factor |
| --- | --- | --- | --- |
| STT (IndicConformer-600M int8, ONNX Runtime) | CPU, 4 threads | 677 ms per 6.2 s utterance | 0.115 |
| TTS (MMS-TTS VITS, kn) | CPU, 4 threads | first audio 211 ms, whole sentence 1605 ms | 0.264 |
| TTS (MMS-TTS VITS, hi) | CPU, 4 threads | first audio 195 ms, whole sentence 1077 ms | 0.261 |
| TTS (MMS-TTS VITS, en) | CPU, 4 threads | first audio 206 ms, whole sentence 803 ms | 0.259 |
| LLM (Qwen2.5-0.5B on nanoserve, kn prompt) | CPU fp32, 4 threads | first token 554 ms, 12 tok/s | – |
| LLM (Qwen2.5-0.5B on nanoserve, hi prompt) | CPU fp32, 4 threads | first token 494 ms, 12 tok/s | – |
| LLM (Qwen2.5-0.5B on nanoserve, en prompt) | CPU fp32, 4 threads | first token 390 ms, 12 tok/s | – |
| VAD (Silero, ONNX) | CPU, 1 thread | 0.20 ms per 32 ms window | 0.006 |
| TTS (MMS-TTS VITS, kn) | GPU | first audio 65 ms, whole sentence 177 ms | 0.036 |
| TTS (MMS-TTS VITS, hi) | GPU | first audio 65 ms, whole sentence 187 ms | 0.046 |
| TTS (MMS-TTS VITS, en) | GPU | first audio 67 ms, whole sentence 113 ms | 0.036 |
| LLM (Qwen2.5-0.5B on nanoserve, kn prompt) | GPU, fp16 | first token 182 ms, 27 tok/s | – |
| LLM (Qwen2.5-0.5B on nanoserve, hi prompt) | GPU, fp16 | first token 178 ms, 27 tok/s | – |
| LLM (Qwen2.5-0.5B on nanoserve, en prompt) | GPU, fp16 | first token 109 ms, 26 tok/s | – |
<!-- /table:stages -->

### What fits in 4 GB

`nvidia-smi` per process (it includes each process's CUDA context, ~300 MiB, so it is larger
than PyTorch's own allocation count):

<!-- table:vram -->
| process | MiB at start | MiB after 240 turns |
| --- | ---: | ---: |
| nanoserve: Qwen2.5-0.5B fp16 weights, 4,096-token KV pool (48 MiB), CUDA context | 1,170 | 1,206 |
| maatu server: MMS-TTS x3 languages (fp32) on GPU, CUDA context | 546 | 624 |
| desktop (compositor, browser, editor) | 207 | 220 |
| not attributed to any process (driver) | 366 | 358 |
| **GPU total in use** (of 4,096) | 2,289 | 2,408 |
<!-- /table:vram -->

**Speech-to-text runs on CPU, by measurement.** The only ungated copy of IndicConformer-600M is
an int8 ONNX export (its fp32 original is 2.4 GB on its own). On ONNX Runtime's CUDA provider
the int8 graph is *slower* than on 4 CPU threads (600-850 ms vs ~550 ms for 5 s of audio, same
transcript): its quantised ops have no CUDA kernels, so ONNX Runtime inserts 742 host-device
copies (`results/stt_cuda_ep.json`).

### Speech recognition on code-mixed speech

Greedy CTC, decoded with the set's language; language ID is scored from the same encoder pass.

<!-- table:wer -->
| test set | speech | size | hours | WER | translit-aware WER | Indic-script words wrong | English words wrong (exact) | English words wrong (translit-aware) | language ID (kn vs hi) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MUCS 2021 Hindi-English test, per segment | real lectures | 3,136 | 5.18 | 60.4% | 44.5% | 26.8% | 100.0% | 34.2% | – |
| MUCS 2021 Hindi-English test, per recording | real lectures | 30 recordings | 5.18 | 41.9% | 24.2% | 13.3% | 100.0% | 26.9% | – |
| CS-FLEURS Hindi-English read | real, read | 233 | 0.73 | 35.0% | 14.1% | 6.0% | 100.0% | 25.9% | 100.0% |
| FLEURS Kannada (monolingual) | real, read | 838 | 3.18 | 21.6% | 21.4% | 16.3% | 100.0% | 76.7% | 99.9% |
| CS-FLEURS Kannada-English | **synthetic** (MMS-TTS) | 344 | 1.58 | 53.3% | 50.1% | 31.6% | 100.0% | 88.0% | 99.4% |
<!-- /table:wer -->

**Why three numbers.** Reference transcripts of Hindi-English speech write most English words
in Latin script and some in Devanagari; IndicConformer writes all of them in Devanagari:

> reference: इसने हमें **train**, **car** और इसी प्रकार के कई अन्य **transportation devices** दिए हैं।
> model:     इसने हमें **ट्रेन कार** और इसी प्रकार के कई अन्य **ट्रांसपोर्टेशन डिवाइसेज** दिए हैं

Exact-match WER counts every bold word wrong. The **transliteration-aware WER** also accepts two
words in *different* scripts when their phonetic skeletons agree (romanise, fold diacritics,
normalise English spelling such as `tion`→`shan` and `ph`→`f`, drop vowels: "train" and "ट्रेन"
are both `trn`). Two words in the *same* script must still match exactly, so the skeleton never
forgives "की" for "के". An early version applied the skeleton everywhere and did forgive such
errors; that is why it is restricted to cross-script pairs. The matcher's leniency is measured:
on unrelated (English reference word, Devanagari hypothesis word) pairs drawn from different
utterances it says "same word" 0.2-0.4% of the time.

**MUCS per segment vs per recording.** MUCS 2021's test segments have whole-second timestamps
that drift, so a segment's audio often begins with the end of the previous sentence and stops
before its own last words (the model, correctly, transcribes what is in the audio). Scoring
each recording as one long transcript removes that effect: 60.4% → 41.9% WER. The
recording-level numbers still include words split across segment boundaries.

Digits count as errors by construction: references write "06:30", the model says
"सिक्स थर्टी". They are under 1% of reference words and reported separately in `results/`.

**Kannada.** On FLEURS Kannada (read Wikipedia sentences, monolingual) 16.3% of Kannada words
are wrong, but the character error rate is only 5.5%: Kannada is agglutinative, so one wrong
case ending or vowel sign makes a long word wrong. Language ID from the shared encoder pass
chose Kannada over Hindi for 837 of 838 of these utterances, and Hindi for all 233 CS-FLEURS
Hindi-English ones. I found no public *real-speech* Kannada-English code-switched test set;
CS-FLEURS's is synthetic: MMS-TTS voices concatenated over LLM-generated code-switched text,
some of it ungrammatical ("[w]hile nor … was not present involved accident"). The model misses
most of its English words (88%, mostly deletions). It is reported for completeness, labelled
synthetic, and used in no headline number.

### The language model is the weak link

<!-- table:tokens -->
| words from the test references | words | Qwen2.5 tokens per word | vs English |
| --- | ---: | ---: | ---: |
| English | 1,724 | 1.29 | 1.0x |
| Hindi | 4,080 | 4.14 | 3.2x |
| Kannada | 13,286 | 11.61 | 9.0x |
<!-- /table:tokens -->

Qwen2.5's byte-level BPE was trained mostly on English and Chinese: a Kannada word costs 11.6
tokens. At the same decode speed a Kannada reply takes ~9x longer than the English one, and
a 3-word first chunk is ~35 tokens in Kannada against ~4 in English, about 1.3 s of decoding at
this GPU's batch-1 speed (27 tok/s) before any audio can be made.

Quality, from a probe of five prompts per model (`scripts/dev/llm_quality_probe.py`, CPU,
greedy): Qwen2.5-0.5B and Qwen3-0.6B answer Hindi incoherently (one loops "बार बार बार…") and
mostly echo Kannada questions back. Qwen3-1.7B answers Hindi sensibly ("आपके फोन बार बार हैंग
हो रहा है, तो आपको…") but still not Kannada, and needs 4-bit weights to share 4 GB with
anything else. The pipeline talks to any OpenAI-compatible server, so a larger or hosted
Indic model is a configuration change (`--llm-url`).

## Run it

```bash
git clone https://github.com/9shrey/maatu && cd maatu
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
git clone https://github.com/9shrey/nanoserve ../nanoserve   # the LLM server
NANOSERVE_DIR=../nanoserve python scripts/stack.py start --llm-device cuda --tts-device cuda
# open http://127.0.0.1:8765, press "Start talking" (headphones, so it does not hear itself)
python scripts/stack.py stop
```

No GPU: `--llm-device cpu --tts-device cpu` runs everything on CPU (slowly: see the table).
Any other OpenAI-compatible server works too: `--llm external --llm-url <url> --llm-model <name>`.

## Reproduce

```bash
scripts/reproduce.sh     # data, WER, per-stage and latency benchmarks (GPU part if CUDA works), tables
pytest -q                # 61 tests, no model downloads
```

`reproduce.sh` runs, in order: `fetch_data.py` (~1.6 GB of public test sets into `data/`),
`eval_wer.py` and `score_hyps.py` (speech recognition), `bench_stages.py` (each stage alone),
`stack.py` + `bench_latency.py` for each configuration in the latency table, `vram.py`, and
`make_tables.py`, which rewrites the tables in this file from `results/`.

## What I'd do next

- **An Indic-efficient LLM.** A tokenizer built for Indic scripts (Sarvam-1 reports
  ~1.4-2 tokens per word) would cut Kannada decode work by roughly 5x before any model change.
- **Speech-to-text on the GPU, and cache-aware streaming.** The encoder re-reads the whole
  utterance for every partial and for the final pass. A chunked-attention (cache-aware)
  conformer would make the final transcript cost one chunk, not one utterance.
- **One voice for code-mixed replies.** MMS has a different speaker per language, so a Hindi
  reply with an English word switches voice mid-sentence. A multilingual TTS (Indic Parler-TTS,
  IndicF5) or transliterating English words into the reply's script would fix that.
- **Semantic endpointing.** 480 ms of silence is a blunt end-of-turn rule; a small model that
  reads the partial transcript ("…और फिर" is not finished) would allow a shorter hangover
  without cutting people off.

## Data, models and licences

| | what | licence |
|---|---|---|
| speech-to-text | AI4Bharat IndicConformer-600M multilingual, int8 ONNX re-export (`yashwork-byte/indic-conformer-600m-int8-onnx`) of `ai4bharat/indic-conformer-600m-multilingual` | MIT |
| text-to-speech | Meta MMS-TTS `facebook/mms-tts-{kan,hin,eng}` | CC BY-NC 4.0 (non-commercial) |
| VAD | Silero VAD v5 (ONNX file from the `silero-vad` package) | MIT |
| LLM | Qwen2.5-0.5B-Instruct served by [nanoserve](https://github.com/9shrey/nanoserve) | Apache 2.0 |
| test set | MUCS 2021 sub-task 2, Hindi-English test (OpenSLR 104) | CC BY-SA 4.0 |
| test set | CS-FLEURS (`byan/cs-fleurs`): read Hindi-English; synthetic Kannada-English | CC BY-NC 4.0 |
| test set | FLEURS Kannada (`google/fleurs`) | CC BY 4.0 |

Test sets are not committed; `scripts/fetch_data.py` downloads them. The one exception is the
recorded call in `web/replay/session.json`: three utterances (CS-FLEURS `hin_1791_AD` and
`hin_1889_AD`, CC BY-NC 4.0; FLEURS Kannada `1941`, CC BY 4.0) with the replies maatu produced. The model
repository's own loading code is not used: the log-mel frontend is re-implemented in numpy and
checked against the model's TorchScript preprocessor (max difference 5e-5; the reference output
is a test fixture).
