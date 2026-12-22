//! Speaker diarization through transcribe.cpp with NVIDIA Streaming Sortformer:
//! Nemotron-3 Diarization (up to 8 speakers) or Sortformer v2.1 (up to 4).
//! Produces who-spoke-when turns, no text.

use std::path::Path;

use crate::{io_error, transcribe_error};
use transcribe_cpp::{
    Backend, DiarizeExtension, DiarizeOptions, DiarizeSession, DiarizeSessionOptions, Model,
    ModelOptions, Nemotron3DiarDiarizeOptions, Nemotron3DiarPreset, OwnedDiarizeStream,
    SortformerDiarizeOptions, SortformerPreset, SpeakerSegment,
};

type Error = Box<dyn std::error::Error + Send + Sync>;

const SAMPLE_RATE: u32 = 16_000;
const NEMOTRON3_ARCH: &str = "nemotron3_diar";

/// Longest input accepted. transcribe.cpp holds the whole clip and its
/// spectrogram in memory, measured at about 1.5 GB peak per hour of audio.
/// A live stream keeps only per-frame speaker activity but shares the cap.
const MAX_AUDIO_SECONDS: u64 = 3 * 60 * 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeakerTurn {
    pub start_ms: u64,
    pub end_ms: u64,
    /// 1-based, in order of first appearance, at most 8 (4 for Sortformer v2.1).
    pub speaker: u32,
}

/// Runs the diarizer over a whole clip of mono samples at any rate, resampled to 16 kHz internally.
pub fn diarize(
    model_path: &Path,
    samples: &[i16],
    sample_rate: u32,
    use_gpu: bool,
) -> Result<Vec<SpeakerTurn>, Error> {
    if sample_rate == 0 {
        return Err(io_error("sample rate must be greater than zero").into());
    }
    if sample_rate > crate::audio::MAX_SAMPLE_RATE {
        return Err(io_error(format!("unsupported sample rate {sample_rate} Hz")).into());
    }
    if samples.len() as u64 / u64::from(sample_rate) > MAX_AUDIO_SECONDS {
        return Err(too_long().into());
    }
    let audio = crate::audio::resample_i16_to_f32(samples, sample_rate, SAMPLE_RATE);
    if audio.is_empty() {
        return Ok(Vec::new());
    }

    let (mut session, arch) = open_session(model_path, use_gpu)?;
    let segments = session
        .run(
            &audio,
            &DiarizeOptions {
                // The published offline-file operating point.
                family: Some(if arch == NEMOTRON3_ARCH {
                    DiarizeExtension::Nemotron3Diar(Nemotron3DiarDiarizeOptions {
                        preset: Some(Nemotron3DiarPreset::VeryHighLatency),
                    })
                } else {
                    DiarizeExtension::Sortformer(SortformerDiarizeOptions {
                        preset: Some(SortformerPreset::VeryHighLatency),
                    })
                }),
            },
        )
        .map_err(transcribe_error)?;
    let duration_ms = audio.len() as u64 * 1000 / u64::from(SAMPLE_RATE);
    Ok(to_turns(&segments, duration_ms))
}

/// Turns so far from [`LiveDiarizer::feed`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveTurns {
    pub turns: Vec<SpeakerTurn>,
    /// Turns ending after this can still grow or close; the rest are final.
    pub settled_ms: u64,
}

/// Diarizes 16 kHz mono audio pushed while it is recorded. Nemotron-3
/// Diarization only; Sortformer v2.1 has no live path.
pub struct LiveDiarizer {
    stream: OwnedDiarizeStream,
    received: u64,
    latest: LiveTurns,
}

impl LiveDiarizer {
    pub fn new(model_path: &Path, use_gpu: bool) -> Result<Self, Error> {
        let (session, arch) = open_session(model_path, use_gpu)?;
        if arch != NEMOTRON3_ARCH {
            return Err(io_error(
                "live diarization needs Nemotron-3 Diarization, not Sortformer v2.1",
            )
            .into());
        }
        let stream = session
            .into_stream(&DiarizeOptions {
                family: Some(DiarizeExtension::Nemotron3Diar(
                    Nemotron3DiarDiarizeOptions {
                        preset: Some(Nemotron3DiarPreset::LowLatency),
                    },
                )),
            })
            .map_err(transcribe_error)?;
        Ok(Self {
            stream,
            received: 0,
            latest: LiveTurns::default(),
        })
    }

    /// Takes 16 kHz mono samples of any length and returns all turns so far.
    pub fn feed(&mut self, samples: &[f32]) -> Result<LiveTurns, Error> {
        if !samples.is_empty() {
            let received = self.received + samples.len() as u64;
            if received / u64::from(SAMPLE_RATE) > MAX_AUDIO_SECONDS {
                return Err(too_long().into());
            }
            self.received = received;
            let update = self.stream.feed(samples).map_err(transcribe_error)?;
            self.latest = LiveTurns {
                turns: to_turns(&update.segments, u64::MAX),
                // Open rows end exactly at the processed frontier; settling 1 ms
                // before it keeps them provisional.
                settled_ms: (update.processed_ms.max(0) as u64).saturating_sub(1),
            };
        }
        Ok(self.latest.clone())
    }

    /// Flushes buffered audio and returns the final turns.
    pub fn finish(mut self) -> Result<Vec<SpeakerTurn>, Error> {
        let update = self.stream.flush().map_err(transcribe_error)?;
        Ok(to_turns(
            &update.segments,
            self.received * 1000 / u64::from(SAMPLE_RATE),
        ))
    }
}

fn open_session(model_path: &Path, use_gpu: bool) -> Result<(DiarizeSession, String), Error> {
    if !model_path.is_file() {
        return Err(io_error(format!(
            "diarization model file not found: {}",
            model_path.display()
        ))
        .into());
    }
    crate::silence_transcribe_cpp_logs();
    let model = Model::load_with(
        model_path,
        &ModelOptions {
            backend: if use_gpu { Backend::Auto } else { Backend::Cpu },
            device: None,
            no_mmap: cfg!(windows), // Windows can't delete a mapped model file
            ..Default::default()
        },
    )
    .map_err(transcribe_error)?;
    let arch = model.arch();
    if !matches!(arch.as_str(), "sortformer" | NEMOTRON3_ARCH) {
        return Err(io_error(format!(
            "{} is not a Sortformer diarization model",
            model_path.display()
        ))
        .into());
    }
    let session = model
        .diarize_session_with(&DiarizeSessionOptions {
            n_threads: crate::engines::inference_threads() as i32,
        })
        .map_err(transcribe_error)?;
    Ok((session, arch))
}

fn to_turns(segments: &[SpeakerSegment], duration_ms: u64) -> Vec<SpeakerTurn> {
    let mut turns: Vec<SpeakerTurn> = segments
        .iter()
        .filter(|segment| segment.speaker_id >= 1)
        .map(|segment| SpeakerTurn {
            start_ms: (segment.t0_ms.max(0) as u64).min(duration_ms),
            end_ms: (segment.t1_ms.max(0) as u64).min(duration_ms),
            speaker: segment.speaker_id as u32,
        })
        .filter(|turn| turn.end_ms > turn.start_ms)
        .collect();
    turns.sort_by_key(|turn| (turn.start_ms, turn.end_ms, turn.speaker));
    turns
}

fn too_long() -> std::io::Error {
    io_error(format!(
        "audio is too long to diarize: the limit is {} hours",
        MAX_AUDIO_SECONDS / 3600
    ))
}
