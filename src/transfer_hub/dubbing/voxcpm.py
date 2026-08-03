from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import wave
from array import array
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence
from urllib.parse import urlparse

import httpx
from pypinyin import Style, lazy_pinyin

from ..config import Settings
from .analysis import LocalAudioAnalysisClient
from .contracts import (
    DubbingScript,
    DubbingUtterance,
    DUBBING_SCRIPT_PROTOCOL,
    QUALITY_GATE_VERSION,
    SEMANTIC_SEGMENTATION_VERSION,
    ScheduledUtterance,
    SourceAudioAnalysis,
    SpeechValidation,
    SubtitleCue,
    SynthesisResult,
    stable_hash,
)
from .core import DubbingScheduler, DubbingTimingError, SpeechValidator
from .master_script import (
    load_chinese_master_script,
    load_chinese_master_semantic_sentences,
)
from .semantic_speech import (
    SEMANTIC_SPEECH_PLAN_PROTOCOL,
    SemanticSpeechPlanner,
    build_reference_sentences_from_model_boundaries,
    is_sentence_final,
)
from .spoken_text import (
    IdentitySpokenTextPlanner,
    RejectingSpeechEquivalenceReviewer,
    SpeechEquivalenceReviewer,
    SpokenTextPlanner,
)
from .subtitles import (
    is_display_only_annotation,
    is_non_speech_caption,
    parse_srt,
    write_aligned_srt,
)
from .track import TrackAssembler
from .wav import append_silence, trim_validated_edge_silence

from .voxcpm_contracts import *
from .voxcpm_contracts import _CREDIT_ANNOTATION, _SENTENCE_END, _SOURCE_TURN_START

from .voxcpm_client import VoxCPMServiceClient
from .voxcpm_pipeline import VoxCPMReferencePipeline
from .voxcpm_planning import *
from .voxcpm_validation import (
    _pcm16_mono_integrity,
    _phonetic_cer,
    _phonetic_contains,
    _phonetic_tokens,
    _protected_term_equivalent,
    _sha256,
    _speech_validation,
    _valid_cached_file,
    _wav_metrics,
    _write_json,
)
