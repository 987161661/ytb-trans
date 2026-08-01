# Recoverable parallel semantic subtitle translation

## Selectable engine seam

The production default is the quality-first parallel semantic path:

```toml
[subtitle_translation]
strategy = "parallel-semantic"
batch_tokens = 8000
max_parallel = 4
```

`parallel-semantic` evenly samples at most 80 source cues for one compact
`MiniMax-M2.7-highspeed` summary/terminology/style plan. Deterministic code
owns cue coverage and sentence boundaries. It then translates at most 32 cues
per batch with `MiniMax-M3`, runs up to `max_parallel` batches concurrently,
and persists every batch independently. The fast planner is optional: a
single failed or truncated planning call immediately falls back to a
deterministic plan instead of blocking translation.

After merging, the global gate rejects missing, extra, duplicate or empty cue
IDs, unjustified adjacent Chinese repetition, and TTS-unsafe rare characters.
If repetition exists only across a parallel batch boundary, the workflow
retranslates that two-cue boundary with English overlap context and persists a
sparse repair receipt; completed batches are not regenerated.

Set `strategy = "recoverable-semantic"` to retain the legacy sequential
workflow. `token-segment-parallel` remains available as the cue-locked speed
experiment, but it is not the production default because regression found
semantic drift across neighboring cues.

The selected strategy, token budget, and parallelism are part of the durable
translation input hash and receipt. A strategy change therefore starts a new
translation run instead of reusing an incompatible cached SRT.

The production parallel protocol is
`parallel-semantic-m3-v3-32cue-recoverable`.

The workflow separates semantic model work from deterministic orchestration:

1. The sampled fast plan supplies shared summary, terminology, tone and style.
2. Deterministic code continuously covers every cue, caps semantic sentences
   at 12 cues and translation batches at 32 cues.
3. Every M3 batch receives the shared plan plus three English cues before and
   after its core range; overlap cues are context only.
4. Four batches run concurrently by default. Each result and failure is saved
   under `subtitle-comparison/parallel_semantic/` for exact-hash recovery.
5. Results merge by source cue ID and pass the global quality gate. Only a
   detected cross-boundary overlap triggers a sparse two-cue M3 repair.
6. A parallel-strategy failure is recorded and falls back to the established
   sequential recoverable semantic workflow.

Legacy whole-response output is never resent as another whole request. When an
unclosed legacy JSON response also lacks the final expected cue ID, the final
receipt records:

```text
legacy_whole_response_truncated_missing_tail
```

and the workflow proceeds through semantic batches.

The global plan is intentionally a short structured output. Translation text
is never requested as an arbitrarily long single JSON object.

## Frozen Chinese master script

After the semantic batches merge successfully, the complete Chinese result is
frozen as `chinese_master_script.json` using protocol
`chinese-master-script-v1`.

- `target_language_srt.srt` is rendered from this master.
- Dubbing may join or split text only at deterministic timing boundaries.
- The dubbing stage uses `master-script-spoken-text-v1`, makes zero model calls,
  and records identical source/output text hashes.
- ASR and semantic adjudication are validation only; they cannot rewrite the
  master text.

The former MiniMax spoken-text draft and review workflow is not part of the
production path.
