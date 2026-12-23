// Silero neural VAD: a std-only forward pass of the bundled ONNX model. Only
// the model's weights are read from the file; the graph is reimplemented here
// and matches onnxruntime to float rounding.

use std::sync::OnceLock;

// silero-vad v6.2, sha256 7ed98ddbad84ccac4cd0aeb3099049280713df825c610a8ed34543318f1b2c49.
const MODEL: &[u8] = include_bytes!("silero_vad_16k_op15.onnx");
const WINDOW: usize = 512;
const CONTEXT: usize = 64;
const N_FFT: usize = 256;
const HOP: usize = 128;
const BINS: usize = N_FFT / 2 + 1;
const HIDDEN: usize = 128;
const GATES: usize = 4 * HIDDEN; // LSTM gates i, f, g, o
const FRAMES: usize = (2 * CONTEXT + WINDOW - N_FFT) / HOP + 1; // STFT frames per window
const LANES: usize = 32;
const SPEECH_THRESHOLD: f32 = 0.5;
const FRAME_S: f32 = WINDOW as f32 / 16_000.0; // 32 ms
const BRIDGE_FRAMES: usize = 4; // merge speech across silence gaps up to ~128 ms
const PAD_S: f32 = 0.25; // widen each region so words adjacent to speech survive
const MAX_THREADS: usize = 8;
const MIN_FRAMES_PER_THREAD: usize = 32;
const BLOCK_FRAMES: usize = if cfg!(test) { 64 } else { 4_096 }; // 131 s of encoder gates, 8 MB
// A gate usually has its answer after a few seconds of audio.
const GATE_BLOCK_FRAMES: usize = MAX_THREADS * MIN_FRAMES_PER_THREAD; // 8 s

// A matrix stored in blocks of `LANES` outputs, one row per input, so a product
// vectorizes across outputs with its sums in registers.
struct Matrix {
    rows: Vec<[f32; LANES]>, // [outputs / LANES][inputs]
    inputs: usize,
}

impl Matrix {
    fn new(outputs: usize, inputs: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        let rows = (0..outputs / LANES * inputs)
            .map(|row| {
                let (block, input) = (row / inputs, row % inputs);
                std::array::from_fn(|lane| at(block * LANES + lane, input))
            })
            .collect();
        Self { rows, inputs }
    }

    // Adds the product with `x` to `out`. `x` starts at input `first`; the
    // inputs around it count as zero.
    fn add_product(&self, first: usize, x: &[f32], out: &mut [f32]) {
        let (blocks, _) = out.as_chunks_mut::<LANES>();
        for (rows, out) in self.rows.chunks_exact(self.inputs).zip(blocks) {
            let mut sums = *out;
            for (row, &x) in rows[first..].iter().zip(x) {
                for (sum, weight) in sums.iter_mut().zip(row) {
                    *sum = multiply_add(*weight, x, *sum);
                }
            }
            *out = sums;
        }
    }
}

// Fused only where that is one instruction; elsewhere `mul_add` calls libm.
#[inline(always)]
fn multiply_add(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

// Conv1d with kernel 3, padding 1 and ReLU over time-major input [t][inputs].
struct Conv {
    weight: Matrix, // kernel step k, input i is column k * inputs + i
    bias: Vec<f32>,
    inputs: usize,
    stride: usize,
}

impl Conv {
    fn new(weight: &[f32], bias: Vec<f32>, inputs: usize, stride: usize) -> Self {
        Self {
            weight: Matrix::new(bias.len(), 3 * inputs, |o, column| {
                weight[(o * inputs + column % inputs) * 3 + column / inputs]
            }),
            bias,
            inputs,
            stride,
        }
    }

    fn run(&self, input: &[f32], output: &mut Vec<f32>) {
        let n = self.inputs;
        let steps = input.len() / n;
        output.clear();
        for center in (0..steps).step_by(self.stride) {
            let first = usize::from(center == 0);
            let end = (steps - center + 1).min(3);
            let row = output.len();
            output.extend_from_slice(&self.bias);
            self.weight.add_product(
                first * n,
                &input[(center + first - 1) * n..(center + end - 1) * n],
                &mut output[row..],
            );
        }
        for value in output {
            *value = value.max(0.0);
        }
    }
}

// The ONNX STFT basis is a periodic-Hann-windowed DFT, so the magnitudes come
// from an FFT of the windowed frame. Row 0 of the basis (frequency 0) is the
// window itself.
struct Stft {
    window: Vec<f32>,
    twiddles: Vec<(f32, f32)>, // exp(-2 pi i k / N_FFT), k < N_FFT / 2
    bit_reversed: Vec<usize>,
}

impl Stft {
    fn new(basis: &[f32]) -> Self {
        let bits = N_FFT.trailing_zeros();
        Self {
            window: basis[..N_FFT].to_vec(),
            twiddles: (0..N_FFT / 2)
                .map(|k| {
                    let angle = -2.0 * std::f64::consts::PI * k as f64 / N_FFT as f64;
                    (angle.cos() as f32, angle.sin() as f32)
                })
                .collect(),
            bit_reversed: (0..N_FFT)
                .map(|i| i.reverse_bits() >> (usize::BITS - bits))
                .collect(),
        }
    }

    // |X_k| for k in 0..BINS of each frame of `x`, time-major. The frames go
    // through the FFT together, one per SIMD lane.
    fn magnitudes(&self, x: &[f32; CONTEXT + WINDOW + CONTEXT], out: &mut Vec<f32>) {
        let mut re = [[0.0f32; FRAMES]; N_FFT];
        let mut im = [[0.0f32; FRAMES]; N_FFT];
        for (i, &j) in self.bit_reversed.iter().enumerate() {
            re[j] = std::array::from_fn(|frame| x[frame * HOP + i] * self.window[i]);
        }
        let mut half = 1;
        while half < N_FFT {
            let stride = N_FFT / (2 * half);
            for (re, im) in re
                .chunks_exact_mut(2 * half)
                .zip(im.chunks_exact_mut(2 * half))
            {
                let (re_a, re_b) = re.split_at_mut(half);
                let (im_a, im_b) = im.split_at_mut(half);
                for k in 0..half {
                    let (wr, wi) = self.twiddles[k * stride];
                    for frame in 0..FRAMES {
                        let tr = re_b[k][frame] * wr - im_b[k][frame] * wi;
                        let ti = re_b[k][frame] * wi + im_b[k][frame] * wr;
                        re_b[k][frame] = re_a[k][frame] - tr;
                        im_b[k][frame] = im_a[k][frame] - ti;
                        re_a[k][frame] += tr;
                        im_a[k][frame] += ti;
                    }
                }
            }
            half *= 2;
        }
        out.clear();
        for frame in 0..FRAMES {
            out.extend(
                (re[..BINS].iter().zip(&im))
                    .map(|(re, im)| (re[frame] * re[frame] + im[frame] * im[frame]).sqrt()),
            );
        }
    }
}

struct Silero {
    stft: Stft,
    encoder: [Conv; 4],
    w_ih: Matrix, // LSTM gates i, f, g, o
    w_hh: Matrix,
    b_gates: Vec<f32>,
    w_out: Vec<f32>,
    b_out: f32,
}

impl Silero {
    fn load() -> Option<Self> {
        let tensors = initializers(MODEL)?;
        let tensor = |name: &str, len: usize| -> Option<Vec<f32>> {
            let raw = tensors
                .iter()
                .find(|(tensor, _)| *tensor == name.as_bytes())?
                .1;
            (raw.len() == len * 4).then(|| {
                raw.as_chunks()
                    .0
                    .iter()
                    .map(|&bytes| f32::from_le_bytes(bytes))
                    .collect()
            })
        };
        let conv = |layer: usize, inputs: usize, outputs: usize, stride: usize| {
            let prefix = format!("model.encoder.{layer}.reparam_conv");
            let weight = tensor(&format!("{prefix}.weight"), outputs * inputs * 3)?;
            let bias = tensor(&format!("{prefix}.bias"), outputs)?;
            Some(Conv::new(&weight, bias, inputs, stride))
        };
        let gates = |name: &str| {
            let weight = tensor(name, GATES * HIDDEN)?;
            Some(Matrix::new(GATES, HIDDEN, |o, i| weight[o * HIDDEN + i]))
        };
        let b_ih = tensor("model.decoder.rnn.bias_ih", GATES)?;
        let b_hh = tensor("model.decoder.rnn.bias_hh", GATES)?;
        Some(Self {
            stft: Stft::new(&tensor(
                "model.stft.forward_basis_buffer",
                2 * BINS * N_FFT,
            )?),
            encoder: [
                conv(0, BINS, 128, 1)?,
                conv(1, 128, 64, 2)?,
                conv(2, 64, 64, 2)?,
                conv(3, 64, HIDDEN, 1)?,
            ],
            w_ih: gates("model.decoder.rnn.weight_ih")?,
            w_hh: gates("model.decoder.rnn.weight_hh")?,
            b_gates: b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect(),
            w_out: tensor("model.decoder.decoder.2.weight", HIDDEN)?,
            b_out: tensor("model.decoder.decoder.2.bias", 1)?[0],
        })
    }

    // Speech probability per 512-sample frame of 16 kHz mono audio in [-1, 1].
    // A trailing partial frame is dropped. `stop` is checked between blocks;
    // once it returns true the probabilities end there.
    fn frame_probs(&self, samples: &[f32], stop: &dyn Fn() -> bool) -> Vec<f32> {
        let mut probs = Vec::with_capacity(samples.len() / WINDOW);
        self.scan(samples, BLOCK_FRAMES, stop, |p| {
            probs.push(p);
            false
        });
        probs
    }

    // Calls `done` with each frame's probability until it returns true, encoding
    // `block_frames` ahead.
    fn scan(
        &self,
        samples: &[f32],
        block_frames: usize,
        stop: &dyn Fn() -> bool,
        mut done: impl FnMut(f32) -> bool,
    ) {
        let frames = samples.len() / WINDOW;
        if frames == 0 {
            return;
        }
        let cores = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(MAX_THREADS);
        let mut inputs = vec![0.0f32; frames.min(block_frames) * GATES];
        let (mut h, mut c) = ([0.0f32; HIDDEN], [0.0f32; HIDDEN]);
        let silence = OnceLock::new();
        for block in (0..frames).step_by(block_frames) {
            if stop() {
                break;
            }
            let count = block_frames.min(frames - block);
            let inputs = &mut inputs[..count * GATES];
            let threads = cores.min(count.div_ceil(MIN_FRAMES_PER_THREAD));
            let per_thread = count.div_ceil(threads);
            std::thread::scope(|scope| {
                let encode = |t: usize, out: &mut [f32]| {
                    let mut x = [0.0f32; CONTEXT + WINDOW + CONTEXT];
                    let (mut a, mut b) = (Vec::new(), Vec::new());
                    for (k, gates) in out.as_chunks_mut::<GATES>().0.iter_mut().enumerate() {
                        let start = (block + t * per_thread + k) * WINDOW;
                        if start >= CONTEXT {
                            x[..CONTEXT].copy_from_slice(&samples[start - CONTEXT..start]);
                        }
                        x[CONTEXT..CONTEXT + WINDOW]
                            .copy_from_slice(&samples[start..start + WINDOW]);
                        if x[..CONTEXT + WINDOW].iter().all(|&v| v == 0.0) {
                            let cached = silence.get_or_init(|| {
                                let mut zeros = [0.0; GATES];
                                self.input_gates(&mut x, &mut a, &mut b, &mut zeros);
                                zeros
                            });
                            gates.copy_from_slice(cached);
                        } else {
                            self.input_gates(&mut x, &mut a, &mut b, gates);
                        }
                    }
                };
                let mut chunks = inputs.chunks_mut(per_thread * GATES).enumerate();
                let (_, first) = chunks.next().unwrap();
                for (t, out) in chunks {
                    scope.spawn(move || encode(t, out));
                }
                encode(0, first);
            });
            for gates in inputs.as_chunks_mut::<GATES>().0 {
                if done(self.recur(&mut h, &mut c, gates)) {
                    return;
                }
            }
        }
    }

    fn step(&self, state: &mut State, chunk: &[f32]) -> f32 {
        let State { h, c, x, a, b } = state;
        x.copy_within(WINDOW..WINDOW + CONTEXT, 0);
        x[CONTEXT..CONTEXT + WINDOW].copy_from_slice(chunk);
        let mut gates = [0.0f32; GATES];
        self.input_gates(x, a, b, &mut gates);
        self.recur(h, c, &mut gates)
    }

    // `x` holds the previous frame's last 64 samples, then the frame; a 64-sample
    // right reflection pad completes the STFT input, as the ONNX graph builds it.
    fn input_gates(
        &self,
        x: &mut [f32; CONTEXT + WINDOW + CONTEXT],
        a: &mut Vec<f32>,
        b: &mut Vec<f32>,
        gates: &mut [f32],
    ) {
        let end = CONTEXT + WINDOW;
        for i in 0..CONTEXT {
            x[end + i] = x[end - 2 - i];
        }
        self.stft.magnitudes(x, a);
        for conv in &self.encoder {
            conv.run(a, b);
            std::mem::swap(a, b);
        }
        gates.copy_from_slice(&self.b_gates);
        self.w_ih.add_product(0, a, gates);
    }

    // Overwrites `gates`, the input half of the LSTM gates.
    fn recur(&self, h: &mut [f32; HIDDEN], c: &mut [f32; HIDDEN], gates: &mut [f32]) -> f32 {
        self.w_hh.add_product(0, h, gates);
        let (input, rest) = gates.split_at(HIDDEN);
        let (forget, rest) = rest.split_at(HIDDEN);
        let (cell, output) = rest.split_at(HIDDEN);
        for j in 0..HIDDEN {
            c[j] = sigmoid(forget[j]) * c[j] + sigmoid(input[j]) * tanh(cell[j]);
        }
        for j in 0..HIDDEN {
            h[j] = sigmoid(output[j]) * tanh(c[j]);
        }
        let logit = self
            .w_out
            .iter()
            .zip(h.iter())
            .fold(self.b_out, |acc, (w, v)| acc + w * v.max(0.0));
        sigmoid(logit)
    }
}

struct State {
    h: [f32; HIDDEN],
    c: [f32; HIDDEN],
    x: [f32; CONTEXT + WINDOW + CONTEXT],
    a: Vec<f32>,
    b: Vec<f32>,
}

impl State {
    fn new() -> Self {
        Self {
            h: [0.0; HIDDEN],
            c: [0.0; HIDDEN],
            x: [0.0; CONTEXT + WINDOW + CONTEXT],
            a: Vec::new(),
            b: Vec::new(),
        }
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline(always)]
fn tanh(x: f32) -> f32 {
    2.0 * sigmoid(2.0 * x) - 1.0
}

// Cephes expf without branches or libm calls, so loops over it vectorize.
// Within 2 ulp for inputs in [-87, 87], which others clamp to.
#[inline(always)]
fn exp(x: f32) -> f32 {
    const ROUND: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to an integer
    let x = x.clamp(-87.0, 87.0);
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_5e-1;
    let p = p * r + 0.5;
    let y = p * r * r + r + 1.0;
    let exponent = shifted.to_bits().wrapping_sub(ROUND.to_bits()) << 23;
    f32::from_bits(y.to_bits().wrapping_add(exponent))
}

// Name and raw little-endian data of each tensor in an ONNX file's top-level
// graph, read straight from the protobuf: ModelProto.graph (7) ->
// GraphProto.initializer (5) -> TensorProto name (8), raw_data (9).
fn initializers(model: &[u8]) -> Option<Vec<(&[u8], &[u8])>> {
    let graph = fields(model).find_map(|(field, value)| (field == 7).then_some(value))?;
    let tensors = fields(graph)
        .filter(|(field, _)| *field == 5)
        .filter_map(|(_, tensor)| {
            let mut name = None;
            let mut raw = None;
            for (field, value) in fields(tensor) {
                match field {
                    8 => name = Some(value),
                    9 => raw = Some(value),
                    _ => {}
                }
            }
            Some((name?, raw?))
        })
        .collect();
    Some(tensors)
}

// Protobuf (field number, payload) pairs; varint values are skipped and yield
// an empty payload. Stops at the first malformed field.
fn fields(mut buf: &[u8]) -> impl Iterator<Item = (u64, &[u8])> {
    std::iter::from_fn(move || {
        let key = varint(&mut buf)?;
        let len = match key & 7 {
            0 => {
                varint(&mut buf)?;
                0
            }
            1 => 8,
            2 => usize::try_from(varint(&mut buf)?).ok()?,
            5 => 4,
            _ => return None,
        };
        let payload = buf.get(..len)?;
        buf = &buf[len..];
        Some((key >> 3, payload))
    })
}

fn varint(buf: &mut &[u8]) -> Option<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let (&byte, rest) = buf.split_first()?;
        *buf = rest;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

fn mask_to_regions(mask: &[bool]) -> Vec<(f32, f32)> {
    let mut regions: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    let mut gap = 0usize;
    for (i, &speech) in mask.iter().enumerate() {
        if speech {
            start.get_or_insert(i);
            gap = 0;
        } else if let Some(s) = start {
            gap += 1;
            if gap > BRIDGE_FRAMES {
                regions.push((s, i - gap + 1));
                start = None;
                gap = 0;
            }
        }
    }
    if let Some(s) = start {
        regions.push((s, mask.len() - gap));
    }
    regions
        .into_iter()
        .map(|(s, e)| {
            (
                (s as f32 * FRAME_S - PAD_S).max(0.0),
                e as f32 * FRAME_S + PAD_S,
            )
        })
        .collect()
}

static VAD: OnceLock<Option<Silero>> = OnceLock::new();

/// Speech regions in seconds (padded), detected by the Silero neural VAD.
/// Returns `None` if the model is unavailable so callers can fall back
/// without dropping transcript text. Empty `Vec` means no speech.
pub fn speech_regions(samples: &[i16], sample_rate: u32) -> Option<Vec<(f32, f32)>> {
    if sample_rate > crate::audio::MAX_SAMPLE_RATE {
        return None;
    }
    let mut audio = crate::audio::resample_i16_to_f32(samples, sample_rate, 16_000);
    even_out(&mut audio);
    speech_regions_16k(&audio, &|| false)
}

/// [`speech_regions`] for 16 kHz mono samples in [-1, 1], without a copy.
/// `None` also when `stop` ends the scan early.
pub(crate) fn speech_regions_16k(
    audio: &[f32],
    stop: &dyn Fn() -> bool,
) -> Option<Vec<(f32, f32)>> {
    if audio.len() < WINDOW {
        return Some(Vec::new());
    }
    let vad = VAD.get_or_init(Silero::load).as_ref()?;
    let probs = vad.frame_probs(audio, stop);
    if stop() {
        return None;
    }
    let mask: Vec<bool> = probs.into_iter().map(|p| p >= SPEECH_THRESHOLD).collect();
    Some(mask_to_regions(&mask))
}

const REGION_EXIT: f32 = 0.35;
const REGION_PAD_FRAMES: usize = 16; // 512 ms
const STREAM_HISTORY_FRAMES: usize = 64;
const LOUDNESS_WINDOW: usize = 1_600; // 100 ms
const GAIN_TARGET: f32 = 0.1; // -20 dBFS
const MAX_GAIN: f32 = 31.62; // +30 dB
const LOUD_SKIP: f64 = 0.1;

/// Silero's speech probability for each 32 ms frame of a recording.
pub struct Speech {
    probs: Vec<f32>,
    samples: usize,
}

/// Runs Silero over a whole recording. `None` if the model is unavailable.
pub fn analyze(samples: &[i16], sample_rate: u32) -> Option<Speech> {
    if sample_rate > crate::audio::MAX_SAMPLE_RATE {
        return None;
    }
    analyze_16k(crate::audio::resample_i16_to_f32(
        samples,
        sample_rate,
        16_000,
    ))
}

/// [`analyze`] for 16 kHz mono samples in [-1, 1].
pub(crate) fn analyze_16k(mut audio: Vec<f32>) -> Option<Speech> {
    even_out(&mut audio);
    let vad = VAD.get_or_init(Silero::load).as_ref()?;
    Some(Speech {
        probs: vad.frame_probs(&audio, &|| false),
        samples: audio.len(),
    })
}

/// Raises a quiet recording so its loud 100 ms windows sit near -20 dBFS, by
/// at most 30 dB. Silero misses quiet single words at their recorded level.
/// The level skips the loudest tenth of windows, so a few clicks or bumps do
/// not hold back the gain for the speech around it.
fn even_out(audio: &mut [f32]) {
    let mut energies: Vec<f64> = audio
        .chunks(LOUDNESS_WINDOW)
        .map(|w| w.iter().map(|&s| f64::from(s * s)).sum::<f64>() / w.len() as f64)
        .collect();
    if energies.is_empty() {
        return;
    }
    energies.sort_by(f64::total_cmp);
    let index = energies.len() - 1 - (energies.len() as f64 * LOUD_SKIP) as usize;
    let rms = energies[index].max(0.0).sqrt() as f32;
    if rms <= 0.0 {
        return;
    }
    let gain = (GAIN_TARGET / rms).clamp(1.0, MAX_GAIN);
    if gain > 1.0 {
        for sample in audio.iter_mut() {
            *sample = (*sample * gain).clamp(-1.0, 1.0);
        }
    }
}

#[cfg(transcribe_engine)]
pub(crate) fn below_speech_threshold(mut audio: Vec<f32>, threshold: f32) -> Option<bool> {
    let vad = VAD.get_or_init(Silero::load).as_ref()?;
    even_out(&mut audio);
    let frames = audio.len() / WINDOW;
    let mut speech = 0;
    let mut share = 0.0;
    // The denominator includes unprocessed frames, so this share can only increase.
    vad.scan(&audio, GATE_BLOCK_FRAMES, &|| false, |p| {
        if p >= SPEECH_THRESHOLD {
            speech += 1;
            share = speech as f32 * 100.0 / frames as f32;
        }
        share >= threshold
    });
    Some(share < threshold)
}

impl Speech {
    /// Share of 32 ms frames that are speech, 0 to 100.
    pub fn percentage(&self) -> f32 {
        if self.probs.is_empty() {
            return 0.0;
        }
        let speech = self
            .probs
            .iter()
            .filter(|&&p| p >= SPEECH_THRESHOLD)
            .count();
        speech as f32 * 100.0 / self.probs.len() as f32
    }

    /// Whether each whole frame of `frame` 16 kHz samples is speech.
    pub fn frames(&self, frame: usize) -> Vec<bool> {
        let mask: Vec<bool> = self.probs.iter().map(|&p| p >= SPEECH_THRESHOLD).collect();
        on_frames(&mask, 0, 0, frame, self.samples / frame)
    }

    /// Speech for cutting audio: starts at 0.5, ends below 0.35, padded by
    /// about half a second on both sides.
    pub fn regions(&self, frame: usize) -> Vec<bool> {
        on_frames(
            &regions_mask(&self.probs, false),
            0,
            0,
            frame,
            self.samples / frame,
        )
    }
}

/// Silero over live 16 kHz audio. Positions count samples since the stream
/// was created or last reset.
pub struct SpeechStream {
    vad: &'static Silero,
    state: State,
    pending: Vec<f32>,
    probs: Vec<f32>,
    first: usize,
    speech_before_first: bool,
}

impl SpeechStream {
    pub fn new() -> Option<Self> {
        Some(Self {
            vad: VAD.get_or_init(Silero::load).as_ref()?,
            state: State::new(),
            pending: Vec::new(),
            probs: Vec::new(),
            first: 0,
            speech_before_first: false,
        })
    }

    pub fn push(&mut self, samples: &[f32]) {
        self.pending.extend_from_slice(samples);
        let whole = self.pending.len() / WINDOW * WINDOW;
        for chunk in self.pending.as_chunks::<WINDOW>().0 {
            self.probs.push(self.vad.step(&mut self.state, chunk));
        }
        self.pending.drain(..whole);
    }

    /// [`Speech::regions`] from sample `from` on, as far as audio has arrived.
    /// Earlier frames can turn into speech as later audio arrives.
    pub fn regions(&self, from: u64, frame: usize) -> Vec<bool> {
        let end = (self.first + self.probs.len()) * WINDOW;
        let count = (end as u64).saturating_sub(from) as usize / frame;
        on_frames(
            &regions_mask(&self.probs, self.speech_before_first),
            self.first,
            from,
            frame,
            count,
        )
    }

    /// Drops analysis no longer needed for frames from `sample` on.
    pub fn forget_before(&mut self, sample: u64) {
        let keep_from = (sample as usize / WINDOW).saturating_sub(STREAM_HISTORY_FRAMES);
        let drop = keep_from.saturating_sub(self.first).min(self.probs.len());
        for &p in &self.probs[..drop] {
            self.speech_before_first = still_speech(self.speech_before_first, p);
        }
        self.probs.drain(..drop);
        self.first += drop;
    }

    pub fn reset(&mut self) {
        self.state = State::new();
        self.pending.clear();
        self.probs.clear();
        self.first = 0;
        self.speech_before_first = false;
    }
}

fn still_speech(speech: bool, p: f32) -> bool {
    p >= if speech {
        REGION_EXIT
    } else {
        SPEECH_THRESHOLD
    }
}

fn regions_mask(probs: &[f32], mut speech: bool) -> Vec<bool> {
    let core: Vec<bool> = probs
        .iter()
        .map(|&p| {
            speech = still_speech(speech, p);
            speech
        })
        .collect();
    let mut mask = core.clone();
    for (i, _) in core.iter().enumerate().filter(|(_, s)| **s) {
        let lo = i.saturating_sub(REGION_PAD_FRAMES);
        let hi = (i + REGION_PAD_FRAMES + 1).min(mask.len());
        mask[lo..hi].fill(true);
    }
    mask
}

fn on_frames(mask: &[bool], first: usize, from: u64, frame: usize, count: usize) -> Vec<bool> {
    (0..count)
        .map(|k| {
            let mid = from as usize + k * frame + frame / 2;
            (mid / WINDOW)
                .checked_sub(first)
                .and_then(|i| mask.get(i))
                .copied()
                .unwrap_or(false)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{
        BRIDGE_FRAMES, FRAME_S, PAD_S, REGION_PAD_FRAMES, SPEECH_THRESHOLD, Silero, SpeechStream,
        State, WINDOW, analyze, mask_to_regions, regions_mask, speech_regions,
    };

    fn reference_audio() -> Vec<f32> {
        include_bytes!("vad_reference.pcm")
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32_768.0)
            .collect()
    }

    #[test]
    fn stream_matches_whole_recording() {
        let audio = reference_audio().repeat(12);
        let pcm: Vec<i16> = audio.iter().map(|v| (v * 32_768.0) as i16).collect();
        let whole = analyze(&pcm, 16_000).expect("silero weights");
        let mut stream = SpeechStream::new().expect("silero weights");
        for chunk in audio.chunks(480) {
            stream.push(chunk);
        }
        assert_eq!(
            stream.regions(0, 480),
            whole.regions(480)[..stream.regions(0, 480).len()]
        );
        assert_eq!(stream.regions(96_000, 480), stream.regions(0, 480)[200..]);
        stream.forget_before(96_000);
        assert!(stream.first > 0);
        assert_eq!(
            stream.regions(96_000, 480),
            whole.regions(480)[200..200 + stream.regions(96_000, 480).len()]
        );
    }

    #[test]
    fn forgotten_frames_keep_speech_going() {
        let mut stream = SpeechStream::new().expect("silero weights");
        stream.probs = std::iter::once(0.9)
            .chain(std::iter::repeat_n(0.4, 300))
            .collect();
        let from = 200 * WINDOW as u64;
        stream.forget_before(from);
        assert!(stream.first > 0);
        assert!(stream.regions(from, WINDOW).iter().all(|&speech| speech));
    }

    #[test]
    fn parallel_frames_match_frame_by_frame() {
        let audio = reference_audio().repeat(12);
        let vad = Silero::load().expect("silero weights");
        let mut state = State::new();
        let stepped: Vec<f32> = audio
            .as_chunks::<WINDOW>()
            .0
            .iter()
            .map(|chunk| vad.step(&mut state, chunk))
            .collect();
        assert_eq!(vad.frame_probs(&audio, &|| false), stepped);
    }

    #[test]
    fn regions_hold_through_dips_and_pad_both_sides() {
        let mut probs = vec![0.1; 40];
        probs[20] = 0.9;
        probs[21] = 0.4;
        probs[22] = 0.2;
        let mask = regions_mask(&probs, false);
        assert!(mask[21] && mask[20 - REGION_PAD_FRAMES] && mask[21 + REGION_PAD_FRAMES]);
        assert!(!mask[20 - REGION_PAD_FRAMES - 1] && !mask[21 + REGION_PAD_FRAMES + 1]);
    }

    #[test]
    fn bridges_short_gaps_and_pads_regions() {
        let mut mask = vec![true; 10];
        mask.extend(std::iter::repeat_n(false, BRIDGE_FRAMES));
        mask.extend(std::iter::repeat_n(true, 5));
        mask.extend(std::iter::repeat_n(false, BRIDGE_FRAMES + 2));
        mask.extend(std::iter::repeat_n(true, 3));

        let regions = mask_to_regions(&mask);
        assert_eq!(regions.len(), 2);
        assert_eq!(regions[0].0, 0.0);
        assert!((regions[0].1 - (19.0 * FRAME_S + PAD_S)).abs() < 1e-6);
    }

    #[test]
    fn quiet_speech_keeps_regions_and_quiet_noise_has_none() {
        let quiet: Vec<i16> = reference_audio()
            .iter()
            .map(|v| (v * 32_768.0 / 100.0) as i16)
            .collect();
        assert!(
            !speech_regions(&quiet, 16_000)
                .expect("silero weights")
                .is_empty()
        );
        let mut seed = 1u32;
        let noise: Vec<i16> = (0..quiet.len())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 16) % 65) as i16 - 32
            })
            .collect();
        assert!(
            speech_regions(&noise, 16_000)
                .expect("silero weights")
                .is_empty()
        );
        assert!(
            speech_regions(&vec![0; quiet.len()], 16_000)
                .expect("silero weights")
                .is_empty()
        );
    }

    #[test]
    fn silence_yields_no_regions() {
        assert!(mask_to_regions(&[false; 20]).is_empty());
    }

    #[test]
    fn bundled_model_loads_and_rejects_silence() {
        let vad = Silero::load().expect("silero weights");
        let probs = vad.frame_probs(&[0.0; 4 * WINDOW], &|| false);
        assert_eq!(probs.len(), 4);
        assert!(probs.iter().all(|&p| p < SPEECH_THRESHOLD));
    }

    #[test]
    fn matches_onnxruntime_on_speech() {
        // First 24 frames of whisper.cpp's jfk.wav (s16le) and onnxruntime's
        // probabilities for them from the bundled model.
        const REFERENCE: [f32; 24] = [
            0.001670, 0.084632, 0.301986, 0.133493, 0.083199, 0.043454, 0.055422, 0.052693,
            0.031314, 0.037638, 0.343341, 0.945989, 0.932934, 0.857259, 0.972762, 0.988260,
            0.990164, 0.989361, 0.995614, 0.993969, 0.982173, 0.994392, 0.994515, 0.994812,
        ];
        let probs = Silero::load()
            .expect("silero weights")
            .frame_probs(&reference_audio(), &|| false);
        assert_eq!(probs.len(), REFERENCE.len());
        for (p, r) in probs.iter().zip(REFERENCE) {
            assert!((p - r).abs() < 1e-4, "{p} vs {r}");
        }
    }
}
