# Native VoxCPM reference-aligned dubbing

The native engine supports `voxcpm-reference-aligned-v2`. It derives both
rolling subtitles and speech from one frozen Chinese master script. It does
not run speaker recognition, person numbering, emotion recognition, voice
casting, or system voice assignment.

## Runtime path

1. Align source-language and Chinese-master cues by exact cue ID and semantic
   sentence boundaries. Before planning, compare cue end times with the actual
   media duration and exclude stale caption tails that extend past the audio
   and video; record them as `outside_media_duration`.
2. Run `MiniMaxSpokenTextPlanner` once over the frozen Chinese units. It may
   convert written notation into an equivalent natural pronunciation and omit
   parenthetical display text, but it may not translate, paraphrase, compress,
   move content between IDs, or change numbers, variables, operators, logic,
   facts, or cue ownership.
3. Extract each sentence's original isolated speech as its local voice
   reference.
4. Use direct `VoxCPM.generate(..., reference_wav_path=...)` for a sentence
   with its own eligible reference.
5. For a short/quiet reference or a validation failure, select the temporally
   nearest eligible reference. These shared fallback references use a bounded
   LRU Prompt Cache.
6. Validate every generated sentence with local ASR, forced alignment, tail
   margin, clipping, silence, protected terms, and Chinese phonetic CER.
7. Schedule complete speech without cropping, create rolling subtitles, mix
   the preserved background, and render the final video.

Each synthesis request carries the scheduled source-sentence duration. The
server derives a bounded audio-token budget from that duration (25
tokens/second, 2.5x headroom, capped at 1024) and generates one candidate.
The pipeline alone owns ASR validation, same-reference retry, and reference
fallback, so a pathological inference cannot multiply across nested retry
layers.

The server starts without loading VoxCPM. The first synthesis request loads the
model, after which the process and model remain resident. `/v1/release` is the
explicit release boundary.

## Recovery and cache boundaries

- Extracted references have input-hash sidecars.
- The MiniMax pronunciation plan is versioned and checkpointed by semantic
  batch. Each batch has one model pass that both selects the reading and
  attests semantic conservation; there is no second rewrite/review stage. A
  completed plan is reused without another model call. Pronunciation batches
  contain only the frozen Chinese units and adjacent Chinese context; they do
  not repeatedly attach or reinterpret the full English transcript.
- Synthesized WAV files have input/output hash receipts.
- Speech validation has per-sentence checkpoints.
- A completed run is skipped only when the run hash and every required output
  match.
- Failed sentences retry independently and may switch reference evidence;
  passed sentences, the master script, source separation, and render inputs
  are not regenerated.

The master-script protocol rejects rare Han glyphs outside the common GB2312
reading inventory before the script is frozen. The affected semantic batch is
regenerated with a common, semantically equivalent display form. The frozen
subtitle remains unchanged after that point; only the separately audited
pronunciation plan may differ in written representation. VoiceCPM contains no
language-specific pronunciation rewrite rules. Phonetic CER may approve
homographic ASR variants
such as `它们`/`他们` only when CER is the sole failure; missing terms,
truncation, tail, silence, or clipping failures remain blocking.
