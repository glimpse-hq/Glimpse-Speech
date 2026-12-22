# Changelog

## 4.0.0

### Changed

- Updated transcribe.cpp to upstream 0.6.0. In our tests on Apple silicon, Parakeet takes about 10% less time on short clips.
- Voice detection uses about half the CPU time.
- Faster WAV decoding, and faster stereo downmixing for every format.
- Less work before each transcription starts: the model is looked up once, without measuring its files.

### Removed

- Unused API: `SpeechService::model_status`, `SpeechService::streaming_get_transcript`, `SharedSpeechService`, `ModelInstallManager::with_client`, `RemoteUpstream::new`, `engines::apple::locale_status`, `audio::read_wav_samples`, and `transcribe_file` and `unload_model` on `TranscriptionEngine`. Use `audio::read_audio_samples` with `transcribe_samples` to transcribe a file with an engine directly.
- The `all` feature, an alias for `whisper`.

## 3.2.1

### Changed

- Faster audio resampling, voice detection and missing speech checks for Parakeet.
- Updated transcribe.cpp to 0d9d4f40 for faster audio processing and faster Cohere Transcribe 2 decoding with dictionary terms on Windows.
- Reduced Parakeet startup time on Apple silicon by deferring optional Core ML functions and skipping unnecessary GPU checks.

## 3.2.0

### Added

- Cohere Transcribe 2 models (`cohere_v2`) run through the transcribe.cpp engine, in 14 languages, with clean transcripts (fillers and false starts removed) and word timestamps. The dictionary boosts its terms while decoding, and a word spelled close to a dictionary term is swapped for it when the model scores the swap higher. The language hint is passed when the model supports it, auto otherwise.

### Changed

- transcribe.cpp is pinned to 6f600695 (glimpse-hq main), which adds Cohere Transcribe 2 with its Core ML encoder and dictionary respelling, and updates ggml to 1.2.0.
- Dependencies are updated to their latest compatible versions.

## 3.1.0

### Added

- `SpeechService::transcribe_cancellable` with a `CancelToken` stops a transcription when the token is cancelled. transcribe.cpp models stop within a decode step, so the engine is free again in milliseconds instead of finishing the recording. The call returns `service::Cancelled`.

### Changed

- The minimum supported Rust version is 1.100.
- transcribe.cpp is pinned to b6003b90 (glimpse-hq main), which merges upstream ggml 1.0.0 and a Windows DLL lookup fix for Cargo's new build-dir layout. Transcripts are unchanged, and Parakeet keeps its dictionary boosting.

### Fixed

- Apple Speech long-form transcription works in the languages only DictationTranscriber supports, such as Dutch, Polish, Russian and Turkish, by using DictationTranscriber for them.
- MP3, M4A, AAC, FLAC, Ogg Vorbis, MKV, MP4 and MOV audio decode in-process with Symphonia, so they no longer fail when ffmpeg is not on PATH, as in an app opened from Finder.
- ffmpeg, still used for formats Symphonia can't decode such as Opus, reads only the uploaded file. A playlist or concat file can no longer make it read other local files or URLs, or hang waiting on one.
- `vad::speech_regions` raises quiet recordings the way `vad::analyze` does, so very quiet speech is no longer reported as silence.
- Deleting a model over the API no longer stalls other requests while a transcription runs.
- Whisper no longer writes text such as "Thank you." for a 28 s window of a longer recording that has almost no speech (under 5% of Silero frames): the window is skipped.

## 3.0.5

### Added

- `use_cpu_only()` keeps transcribe.cpp's GPU backends out of the process, so models load on the CPU without touching a GPU driver. Call it before the first model load.

### Changed

- transcribe.cpp is pinned to 14a4fc94 (glimpse-hq `engine-1.5`), which merges upstream 0.4.2. Parakeet and Nemotron Unified drop the padding mel frame before the encoder as NeMo does, so a few transcripts change by a word or punctuation.
- Short clips on Vulkan take less than half the time on Parakeet and Nemotron Unified models, and about a quarter less on Whisper: the graph scheduler is kept between runs while its buffers stay under 64 MiB.
- On Intel graphics without cooperative matrices (Iris Xe), Parakeet on Vulkan is about 40% faster.
- The Vulkan build compiles only the shader variants the models use, which halves the shader count.

### Fixed

- A logger that panics while transcribe.cpp logs no longer aborts the process. The log line is dropped instead.

## 3.0.4

### Added

- `Transcription::compute` says what ran the model: `coreml`, `metal`, `vulkan_discrete`, `vulkan_integrated`, `cpu`, `apple` or `other`. It is not serialized.

## 3.0.3

### Added

- Nemotron Unified ASR 0.6B (`nemotron-labs-unified-asr-0.6b`) in 25 languages, offline with an optional Core ML encoder and live through buffered streaming. transcribe.cpp is pinned to 652cef81 (glimpse-hq `nemotron-unified`), which passes the language to the model while streaming and after the Core ML encoder.

### Changed

- Only Nemotron's cache-aware streaming variants (`nemotron-*-streaming`) stream on the CPU with a second copy on the GPU. Other `nemotron-` variants load like any other transcribe.cpp model.

### Fixed

- A transcription request during live dictation no longer ends the stream and drops what was dictated so far. It runs on a second copy of the model.
- `SpeechService::streaming_finalize` ends the stream, so the next chunk starts a new one. On transcribe.cpp models every chunk after it failed until `streaming_reset`.
- When Apple Speech fails to finish a stream, `streaming_finalize` returns the text heard so far instead of an empty string.
- A remote endpoint that rejects both `verbose_json` and diarization no longer gets a third request with `verbose_json`.

## 3.0.2

### Added

- `SpeechService::preload` loads a model without the warm-up transcription `preload_and_warm` runs, so a caller can report loading separately from transcribing.

## 3.0.1

### Fixed

- `ModelInstallManager::install` copies a finished download into place when the rename fails with a cross-device error, which MSIX file virtualization can return for two paths in one folder. On some Microsoft Store installs of Glimpse every model download failed this way.

## 3.0.0

### Breaking

- `SpeechService::new` no longer loads a model id its resolver doesn't know as a file path. It returns `Unknown model: <id>`, a 400 from the API, so a request's `model` field can't point the engine at any file on disk. `SpeechConfig::loose` and `SpeechService::new_loose_with_engine` still resolve paths.
- `SpeechConfig` has a new `loose_paths` field, set by `SpeechConfig::loose`. A service resolves ids outside its catalog as paths only when it is true, so configs built as struct literals need `loose_paths: false`.
- `SpeechService::streaming_configure` returns `Result<()>`. When the model fails to load it returns the error, where it used to drop it and leave the next stream unconfigured.
- `SpeechService::delete` (and `DELETE /v1/models/{id}`) looks the id up first: a catalog service deletes only catalog models, a service with `only_cached_models` only model directories in the cache. Anything else is `Unknown model`, where it used to remove any directory in the models dir with a valid name.
- `ApiEvent` replaces `model_id` with `kind`, an `ApiEventKind`, and is `#[non_exhaustive]`.

### Added

- `SpeechService::only_cached_models(pinned)`: request ids must name a model file or directory directly inside the cache; only `pinned` may be a path. `glimpse-speech serve` uses it, so requests can't load paths and only its `--model` may be one.
- `ModelInstallManager::resolve_cached` and `ModelInstallManager::is_cached_model_dir`.
- `api::ApiLimits` and `api::serve_with_limits`, and `serve`'s `--max-upload-mib`, `--max-queued` and `--request-timeout`.
- `SpeechService::transcribe_before` and `SpeechProvider::transcribe_before`: a transcription still waiting for the engine when its deadline passes fails instead of starting.
- `models::ModelError`, returned (inside the `anyhow::Error`) when a model id names no usable model: `UnknownModel`, `InvalidModelId`, `NotInstalled` and `NotGguf`. The messages are unchanged.
- `api::ApiEventKind` (`Listening`, `Request`, `Transcribed`, `Busy`) and `api::ApiRoute`, so API event consumers don't have to match log text.

### Changed

- transcribe.cpp is pinned to `352b27fb` (glimpse-hq main: upstream 0.4.1 with decoder-only Whisper GGUFs). Model weights are memory-mapped on macOS, so loaded models use less memory.
- `models::infer_engine` only takes `apple` and `apple_speech` as Apple Speech. Other names containing "apple" used to resolve to the OS model without a cache lookup; now they are files like any other, and `resolve_cached` rejects them unless the cache has them.
- Parakeet TDT's dropped-speech check runs Silero once over the whole recording, reading the samples in place, instead of a minute at a time through a 16-bit copy. Silero no longer restarts every minute, where it missed the first few hundred milliseconds of speech after each minute mark; on two 10 minute recordings the regions changed by 1.2 and 2.3 seconds in total, mostly there, at the same speed.

### Removed

- The `cleanup-apple` feature, the `cleanup` module and its Swift shim. Apple's on-device model moved to [Glimpse Language](https://github.com/glimpse-hq/Glimpse-Language) with the same API: enable its `apple` feature and use `glimpse_language::apple` instead of `glimpse_speech::cleanup`. Glimpse Speech no longer weak-links FoundationModels.

### Fixed

- The transcription endpoint limits what a request can take. Audio uploads stop at 768 MiB (an hour of 48 kHz stereo 16-bit WAV is about 660 MiB) instead of 1 GiB, each text field (`prompt`, `dictionary`, ...) at 64 KiB and all of them at 256 KiB, each a 413. At most 4 transcriptions are accepted at once, uploads included, and more get a 429. A request has 15 minutes: 408 while uploading, 504 after. `serve` and `serve_with_shutdown` use these defaults.
- A transcription request naming an invalid model id, a catalog model that isn't fully installed or a transcribe.cpp model that isn't a GGUF got a 500. Like `Unknown model`, these are now a 400 `invalid_request_error`, decided by the error's type rather than its text.
- `ModelInstallManager::new` downloads with a 30 second connect timeout and a 60 second read timeout, so a stalled connection retries and resumes instead of hanging for up to 24 hours.
- A download that keeps failing reports "Network interrupted while downloading <file>" with the network error as its cause; the readable message used to be buried under the network error.
- Whole Nemotron recordings decide between the CPU engine and the GPU copy by the decoded audio's length, so long MP3, M4A, Ogg and FLAC uploads (decoded by ffmpeg) use the GPU copy like WAV does. The audio is decoded once instead of opening a WAV a second time, and PCM with a sample rate of 0 no longer counts as long.
- A transcription on Nemotron's GPU copy no longer marks the CPU engine as warmed, so `preload_and_warm` still warms it.
- `vad::analyze` sets its level boost from the loudest 100 ms windows after skipping the top tenth, instead of from the single loudest one. A few clicks or bumps in a quiet recording no longer hold back the gain, so Silero hears quiet speech around them.

## 2.0.6

### Added

- Whisper runs from a decoder-only GGUF next to its Core ML encoder, like Parakeet TDT V3 and Qwen3-ASR: `whisper-<family>-<quant>-decoder.gguf` finds `whisper-<family>-encoder.mlmodelc` beside it (Distil-Whisper finds its teacher's). The GGUF leaves out the encoder weights the Neural Engine path never used: Whisper Large V3 Turbo Q8_0 is 187 MB instead of 886 MB, and stays at about 410 MB resident instead of 1.1 GB. Decoder tensors are byte for byte the full GGUF's, and transcripts match.

### Changed

- transcribe.cpp is pinned to `95e3eff8` (glimpse-hq main: decoder-only Whisper GGUFs on top of upstream 0.4.0).

## 2.0.5

### Added

- `vad::analyze` runs Silero over a whole recording: the share of speech frames, per-frame decisions on any frame size, and padded speech regions (speech starts at 0.5, lasts until below 0.35, widened by about half a second) for cutting audio. It first raises a quiet recording so its loudest 100 ms sits near -20 dBFS, by at most 30 dB. In model-bench's replay of Glimpse's recorder check, single words cut from real speech pass 92.3% instead of 66.7% at -20 dB and 96.7% instead of 86.3% at -10 dB, while room tone and typing pass 0 to 22.5% (WebRTC VAD: 62.5 to 100%).
- `vad::SpeechStream` runs Silero on live audio as it arrives, with the same padded regions. It does not raise quiet audio, so it matches `vad::analyze` on recordings whose loudest 100 ms reaches -20 dBFS.

### Changed

- `cleanup-apple` runs on a small Swift shim (swift/apple_cleanup.swift) instead of the `fm-rs` crate. fm-rs builds its Swift for macOS 26, which hard-linked Foundation symbols missing on older systems, so apps using the feature crashed at launch on macOS 14 and 15. The shim builds for macOS 14 with `#available` checks.
- The on-device model uses Apple's permissive guardrails for text transformations, and temperature 0 samples greedily.
- `apple_generate` takes a timeout and cancels the request when it passes, and returns an `AppleError` whose `kind` separates input problems (too long for the context window, refused, unsupported language) from the model being unavailable or busy.
- transcribe.cpp is pinned to upstream 0.4.0: ggml 0.26.0, plus language ID (ECAPA-TDNN) and Silero VAD sessions in the C API. Glimpse Speech does not use the new language ID or VAD sessions yet.

### Removed

- `CleanupProvider` and its built-in cleanup prompt. Use `apple_availability`, `apple_prewarm` and `apple_generate`.

## 2.0.4

### Changed

- transcribe.cpp is pinned to `ec5f294d` (glimpse-hq main: the decoder speed work plus upstream main through 95d82e51), and the dependency now points at github.com/glimpse-hq/transcribe.cpp.
- Parakeet recordings longer than two windows are cut in the middle of the latest pause of at least 0.2 s in each window's back half, so no word straddles a cut. Shorter audio keeps the quietest-point cut. On an M2 Pro, Parakeet TDT V3 on the Neural Engine transcribes a 554 s file in 1.50 s instead of 1.76 s, with long-form WER 3.26% instead of 3.47% and 5.50% instead of 6.19%. On Windows (Vulkan) the same file takes 4.82 s instead of 5.21 s.
- Dictionary words a model spells another way can be boosted again (transcribe.cpp boost floor 1e-5 to 1e-7). Parakeet TDT V3 dictionary recall is 95.1% instead of 91.0% on the Neural Engine and 89.3% instead of 85.2% on Windows, with false insertions unchanged or up by 1 of 797 control clips. Parakeet Ultra writes "Tauri" again.
- Diarization runs through transcribe.cpp's diarize sessions; live diarization rows are unchanged.
- Nemotron streaming on Metal handles short clips in 186 ms instead of 266 ms.
- Parakeet token confidence is vectorized on Apple, about 4% faster on short clips on the Neural Engine.

### Fixed

- Parakeet no longer prints `<unk>`, `<pad>` or `<|...|>` pieces.

## 2.0.3

### Changed

- Parakeet with a Core ML encoder decodes a recording's chunks, and its dropped-speech retries, as one transcribe.cpp batch, so the Neural Engine encodes the next chunk while the current one decodes. On an M2 Pro, Parakeet TDT V3 with the same model files transcribes a 554 s file in 2.26 s instead of 4.21 s, and short clips in 47 ms instead of 68 ms.
- Silero VAD computes its spectrum with an FFT.
- transcribe.cpp is pinned to the Parakeet speed work: quantized decoder step weights for Parakeet (Nemotron keeps fp32), smaller Core ML encoder functions for short audio when the encoder has them (macOS 15), and int8 weights in the Core ML converter.
- Inference uses one thread per performance core, up to 24, instead of a flat 8 (Windows and Intel Macs included). With a GPU or Core ML encoder doing the heavy work the CPU side keeps 8. On a 24-core Xeon, Parakeet TDT V3 on the CPU transcribes a 554 s file in 24 s instead of 119 s together with the 60 second windows below.
- Parakeet-family models without a Core ML encoder transcribe long recordings in 60 second windows. Faster on the CPU and Metal (Parakeet TDT V3 on Metal: 7.5 s instead of 19.8 s for 554 s) and a lower long-form error rate.
- Whole Nemotron recordings of 30 seconds or more run on a GPU copy of the model, loaded on the first such transcription, while live streaming and shorter audio (including dictation that falls back from streaming) stay on the CPU. On an RTX 4000 Ada, Nemotron EN transcribes a 554 s file in 2.8 s instead of 92 s. Nemotron 3.5 keeps whole recordings on the CPU on Metal.
- transcribe.cpp's mel fallback without BLAS (Windows) is about 4x faster with identical output.

### Fixed

- Parakeet Unified returned an empty transcript for long recordings passed in one piece without a Core ML encoder. The 60 second windows fix it.
- On Windows, loading any local model crashed (MSVCP140.dll+0x12c10) when an older MSVCP140.dll was the one loaded, for example another app's copy on PATH. transcribe.cpp now builds with `_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR`, like whisper.cpp did before 2.0.0.

## 2.0.2

### Fixed

- A full Parakeet model with a Core ML encoder (Parakeet Unified) now loads on `Backend::Auto` instead of the CPU. Its streaming still runs the ggml encoder, and on an M2 Pro the CPU made release latency about three times slower (about 255 ms against 90 ms). Whole-file transcription with the Core ML encoder is as fast either way. Decoder-only files (Parakeet TDT V3) keep the CPU.

## 2.0.1

### Fixed

- A service now skips any still-compiling Core ML encoder when the model file can run without it, not only Whisper's. Parakeet Unified keeps its full GGUF, so loading it no longer waits minutes on a first Neural Engine compile. Decoder-only files still load their encoder.

## 2.0.0

Every local model now runs on [transcribe.cpp](https://github.com/LegendarySpy/transcribe.cpp) (our fork). whisper-rs, parakeet-rs and ONNX Runtime are gone, so there is one native engine to build and ship.

### Breaking

- whisper-rs, parakeet-rs and `ort` are removed. Whisper, Qwen3-ASR, Parakeet and Nemotron all run through `engines::transcribe::TranscribeEngine`.
- The `nvidia` and `parakeet` features are removed. `whisper` now implies `transcribe`, and `all` is `whisper` + `transcribe`.
- The `vad` module is only built with `transcribe`.
- `engines::whisper`, `engines::parakeet`, `engines::nemotron` and `take_coreml_log()` are removed.
- `ModelEngine::Parakeet` and `ModelEngine::Nemotron` are removed. The old names still deserialize as `ModelEngine::Transcribe` and are written back as `"transcribe"`.
- `ModelLayout`, `InstallSpec.layout` and `ResolvedModel.layout` are removed. Every model is a single file, optionally with a Core ML companion beside it.
- `TranscribeInferenceParams` gains `prompt` and `word_timestamps`.
- `ModelInstallManager::install()` returns an error when expected files are missing after the download.
- Parakeet and Nemotron ONNX model directories from 1.x no longer load.

### Added

- `diarization::LiveDiarizer` and `LiveTurns`: speaker detection while audio is recorded (Nemotron-3 Diarization).
- `SpeechService::loading_compiling_encoders()`, `TranscribeEngine::is_compiling()` and `TranscribeEngine::companion_for()`. A service skips a Whisper Core ML encoder that the app is still compiling, so loading never waits minutes on a first Neural Engine compile.
- Streaming for Nemotron and Parakeet Unified through `TranscribeEngine`.
- Whisper word timestamps, computed by an alignment pass only when word granularity is requested.
- Dictionary boosting on Parakeet and Nemotron: up to 64 entries, newest first, whole words only, default weight 3.0. Parakeet TDT uses a 4-wide beam search when words are set; Nemotron and streaming stay greedy. On the maintainer's own dictations, dictionary-word recall went from 44% to 86% with no changes on control clips.

### Changed

- Silero VAD runs in pure Rust and now works on Intel Macs too.
- Whisper decodes long audio in 28 second chunks.
- distil-Whisper models use their teacher's Core ML encoder.
- Nemotron runs on the CPU, which was faster and steadier for its 560 ms stream chunks.

### Fixed

- Parakeet TDT re-decodes speech it skipped after long pauses.
- Cancelling a download stops it immediately, including during the initial request.
- Cancelling a fresh install deletes only the files that install created.
- Whisper falls back to its ggml encoder when the Core ML encoder is rejected.

### Removed

- The ONNX Parakeet and Nemotron engines and their model layouts.

### Migrating from 1.x

- Features: replace `nvidia` or `parakeet` with `transcribe`. `whisper` already pulls in `transcribe`.
- Engines: match on `ModelEngine::Transcribe` instead of `Parakeet` or `Nemotron`. Stored settings with the old names keep working.
- Model specs: drop the `layout` field from `InstallSpec` and stop reading `ResolvedModel.layout`.
- Installs: handle the new `install()` error for incomplete downloads, and offer the GGUF model to users who still have an ONNX Parakeet or Nemotron directory.
- `TranscribeInferenceParams`: set `prompt` and `word_timestamps` (or use `..Default::default()`).
