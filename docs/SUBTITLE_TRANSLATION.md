# Recoverable semantic-batch subtitle translation

Native localization uses protocol
`semantic-batched-m3-master-script-v5-16k-fallback`.

The workflow separates semantic model work from deterministic orchestration:

1. MiniMax reads the complete source subtitle and returns a compact global
   plan: full-video summary, terminology, speaker tone, shared style rules,
   and contiguous semantic section boundaries.
2. Deterministic code validates that the sections cover every source cue ID
   exactly once. A primary semantic section may contain at most 48 cues.
3. Adjacent semantic sections are packed into bounded batches without
   splitting a section. Each batch receives the global plan, three preceding
   context cues, and three following context cues. Confirmed preceding Chinese
   translations are included as context.
4. Each primary batch gets `max_completion_tokens=16384` and returns only its
   core cue IDs. The batch is validated and saved
   independently under `subtitle-comparison/semantic_batches/`.
5. A failed batch is retried alone at the same 16384 limit. Only when both
   attempts terminate with `finish_reason=length` is that failed parent batch
   split into at most 32-cue parts. The split occurs at subtitle cue boundaries
   and prefers sentence-ending cues; it is not a fixed-character cut.
6. Fallback parts are validated and persisted independently, so an interrupted
   task resumes at the first unfinished part. Successful primary batches are
   never converted to the smaller strategy.
7. Completed plan, primary batch, and fallback-part receipts are
   reused after task or process interruption when their input hashes match.
8. The final merge is deterministic and fails unless the result contains the
   exact source ID set, in source order, with the exact source cue count.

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
