//! This module provides filters for detection and repair.  The detector uses
//! band-pass FIR filters ([`Fir`] and 16-lane [`VectorizedFir`]).  The repair
//! stage uses a peaking (bell) IIR filter.
//!
//! Everything here uses portable floating-point arithmetic.  Filter design
//! runs in `f64` once at start-up.  FIR evaluation runs in `f32`, and the
//! biquad runs in `f64` because its feedback path is sensitive to precision.

use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Window function
// ---------------------------------------------------------------------------

/// Coefficients of the SFT3F window: `w(u) = a0 + a1*cos(2*pi*u) + a2*cos(4*pi*u)`.
///
/// SFT3F is a three term "flat top" window (Heinzel et al., "Spectrum and
/// spectral density estimation by the DFT", Appendix D).  It was chosen by the
/// original plug-in because it has the highest ratio of -3 dB width to first
/// zero among the windows considered, i.e. the steepest main lobe for a given
/// width, which is what you want when you isolate a narrow frequency band.
const SFT3F: [f64; 3] = [0.26526, -0.5, 0.23474];

/// Width of the SFT3F main lobe at -3 dB, expressed in DFT bins (a "bin" being
/// the reciprocal of the window duration).  Used to match the filter bandwidth
/// to the width of a frequency band.
const SFT3F_3DB_WIDTH_BINS: f64 = 3.1502;

/// Evaluates the window at position `u`, where `u` runs from 0 at the first
/// sample to 1 at the (nominal) end of the window.
///
/// Note that `a0 + a1 + a2 == 0`, so the window starts and ends at zero and
/// peaks at 1.0 in the middle.
fn sft3f_window(u: f64) -> f64 {
    SFT3F[0] + SFT3F[1] * (2.0 * PI * u).cos() + SFT3F[2] * (4.0 * PI * u).cos()
}

// ---------------------------------------------------------------------------
// Band-pass FIR design
// ---------------------------------------------------------------------------

/// A designed band-pass kernel, ready to be handed to [`Fir::new`].
pub struct BandPassKernel {
    /// Impulse response, `taps[0]` multiplies the newest sample.
    pub taps: Vec<f32>,
    /// Group delay in samples (`taps.len() / 2`).  The kernel is symmetric, so
    /// the output at time `n` describes the input at time `n - latency`.
    pub latency: usize,
    /// Centre frequency the kernel was designed for, in Hz.
    pub center_hz: f64,
    /// Number of whole cycles of `center_hz` that fit in the kernel.
    pub periods: u32,
}

/// Designs a band-pass FIR for the band `band_lo .. band_hi`.
///
/// The kernel is a cosine at the centre frequency multiplied by a window:
///
/// ```text
///     k[n] = w(u[n]) * cos(2*pi * center * n / fs)
/// ```
///
/// A windowed cosine is a band-pass filter whose passband shape is the
/// spectrum of the window shifted up to the centre frequency, and whose phase
/// is linear (the kernel is symmetric).  Two design decisions matter:
///
/// 1. **The window must contain a whole number `P` of cycles.**  Otherwise the
///    kernel does not start and end symmetrically around the centre and the
///    passband is skewed.  `P` is therefore rounded down, which can only make
///    the window shorter and the passband wider.
///
/// 2. **The bandwidth is matched to the band.**  The -3 dB width of the main
///    lobe is `SFT3F_3DB_WIDTH_BINS / T` Hz for a window of duration `T`, so
///    requiring that this equals the width of the band fixes `T`, and with it
///    `P = center * T` and the kernel length `L = fs * T`.
///
/// Finally the kernel is scaled so that a sinusoid at the centre frequency
/// passes through with **unchanged amplitude**.  This is what makes the
/// absolute detection threshold meaningful: the detector compares the filtered
/// signal against a plain amplitude value.
pub fn design_band_pass(sample_rate: f64, band_lo: f64, band_hi: f64) -> BandPassKernel {
    assert!(band_lo > 0.0 && band_hi > band_lo);

    let center_hz = 0.5 * (band_lo + band_hi);
    let band_width_hz = band_hi - band_lo;

    // Widest bin (= shortest window) that still resolves this band ...
    let min_bin_hz = band_width_hz / SFT3F_3DB_WIDTH_BINS;
    // ... turned into a whole number of cycles, at least one.
    let periods = (center_hz / min_bin_hz).floor().max(1.0) as u32;

    // Exact window duration in samples.  It is generally not an integer; the
    // kernel is truncated to the samples that fit, and `length_exact` stays as
    // the reference for the window shape so that the window really spans the
    // whole `periods` cycles.
    let length_exact = sample_rate * periods as f64 / center_hz;
    let length = length_exact.floor() as usize;

    let mut taps = vec![0.0f64; length];
    // Response of the (still unnormalised) kernel to a cosine at the centre
    // frequency, accumulated while the taps are generated.
    let mut gain_at_center = 0.0f64;
    for (n, tap) in taps.iter_mut().enumerate() {
        let u = n as f64 / length_exact;
        let phase = 2.0 * PI * center_hz * n as f64 / sample_rate;
        let value = sft3f_window(u) * phase.cos();
        gain_at_center += value * phase.cos();
        *tap = value;
    }

    // A symmetric kernel of length L delays the signal by L/2 samples, which
    // at the centre frequency is a phase shift of pi*P.  For odd `P` that
    // inverts the band-passed waveform.  Flipping the sign undoes it; this is
    // cosmetic for a detector that looks at magnitudes, but it keeps the
    // filtered signal in phase with the input if anyone ever plots it.
    let sign = if periods % 2 == 1 { -1.0 } else { 1.0 };
    let scale = sign / gain_at_center;

    BandPassKernel {
        taps: taps.iter().map(|t| (t * scale) as f32).collect(),
        latency: length / 2,
        center_hz,
        periods,
    }
}

// ---------------------------------------------------------------------------
// FIR filter
// ---------------------------------------------------------------------------

/// A direct form FIR filter: `y[n] = sum(taps[m] * x[n-m])`.
///
/// The history is kept in a circular buffer, so no samples are ever moved
/// around.  Cost is one multiply-add per tap per sample; for this program that
/// is about 2800 multiply-adds per input sample across all ten bands.
pub struct Fir {
    taps: Vec<f32>,
    history: Vec<f32>,
    /// Index in `history` where the newest sample is stored.
    newest: usize,
}

impl Fir {
    pub fn new(taps: Vec<f32>) -> Self {
        assert!(!taps.is_empty());
        let history = vec![0.0; taps.len()];
        Fir {
            taps,
            history,
            newest: 0,
        }
    }

    /// Feeds one sample and returns one output sample.
    pub fn process(&mut self, sample: f32) -> f32 {
        let len = self.history.len();
        self.history[self.newest] = sample;

        // Walk the taps forwards and the history backwards in time.
        let mut acc = 0.0f32;
        let mut index = self.newest;
        for &tap in &self.taps {
            acc += tap * self.history[index];
            index = if index == 0 { len - 1 } else { index - 1 };
        }

        self.newest = if self.newest + 1 == len { 0 } else { self.newest + 1 };
        acc
    }
}

/// Direct-form FIR filter that evaluates 16 output samples in parallel.
///
/// Each lane accumulates taps from index `0` to `taps.len() - 1` in the same
/// order as [`Fir::process`].  Every IEEE-754 `f32` output is bit-identical to
/// [`Fir`].
pub struct VectorizedFir {
    /// Impulse response where `taps[0]` multiplies the newest sample.
    taps: Vec<f32>,
    /// Contiguous buffer of `taps.len() - 1` history samples plus up to `CHUNK` inputs.
    buf: Vec<f32>,
}

impl VectorizedFir {
    /// Number of consecutive output samples that one vector loop evaluates.
    const BLOCK: usize = 16;
    /// Maximum input chunk (`32 * BLOCK = 512`) buffered in `buf` per pass.
    const CHUNK: usize = 32 * Self::BLOCK;

    pub fn new(taps: Vec<f32>) -> Self {
        assert!(!taps.is_empty());
        let hist_len = taps.len() - 1;
        let mut buf = Vec::with_capacity(hist_len + Self::CHUNK);
        buf.resize(hist_len, 0.0);
        VectorizedFir { taps, buf }
    }

    /// Returns the impulse response slice of this filter.
    pub fn taps(&self) -> &[f32] {
        &self.taps
    }

    /// Copies the `taps.len() - 1` samples before a step into filter state.
    pub fn set_history(&mut self, prev: &[f32]) {
        let hist_len = self.taps.len() - 1;
        assert_eq!(prev.len(), hist_len);
        self.buf.truncate(hist_len);
        self.buf.copy_from_slice(prev);
    }

    /// Filters `samples` into `output` (`output.len() == samples.len()`) in 16-sample blocks.
    pub fn process_block(&mut self, samples: &[f32], output: &mut [f32]) {
        assert_eq!(samples.len(), output.len());
        let taps_len = self.taps.len();
        let hist_len = taps_len - 1;

        for (chunk, out_chunk) in samples
            .chunks(Self::CHUNK)
            .zip(output.chunks_mut(Self::CHUNK))
        {
            self.buf.truncate(hist_len);
            self.buf.extend_from_slice(chunk);
            let count = chunk.len();
            let mut r = 0usize;
            while r + Self::BLOCK <= count {
                let base = hist_len + r;
                let region = &self.buf[base + 1 - taps_len..base + Self::BLOCK];
                let mut acc = [0.0f32; Self::BLOCK];
                for (&tap, win) in self.taps.iter().zip(region.windows(Self::BLOCK).rev()) {
                    let src: &[f32; Self::BLOCK] = win.try_into().unwrap();
                    for k in 0..Self::BLOCK {
                        acc[k] += tap * src[k];
                    }
                }
                out_chunk[r..r + Self::BLOCK].copy_from_slice(&acc);
                r += Self::BLOCK;
            }
            while r < count {
                let base = hist_len + r;
                out_chunk[r] = Self::eval_sample(&self.taps, &self.buf[base + 1 - taps_len..=base]);
                r += 1;
            }
            self.retain_history();
        }
    }

    /// Filters `samples` in 16-sample blocks and returns the largest output magnitude `|y|`.
    pub fn process_peak(&mut self, samples: &[f32]) -> f32 {
        let mut out = [0.0f32; Self::CHUNK];
        let mut peak = 0.0f32;
        for chunk in samples.chunks(Self::CHUNK) {
            let buf = &mut out[..chunk.len()];
            self.process_block(chunk, buf);
            for &y in buf.iter() {
                let v = y.abs();
                if v > peak {
                    peak = v;
                }
            }
        }
        peak
    }

    /// Evaluates one scalar FIR output over `region` (`region.len() == taps.len()`).
    #[inline(always)]
    fn eval_sample(taps: &[f32], region: &[f32]) -> f32 {
        let mut acc = 0.0f32;
        for (&tap, &sample) in taps.iter().zip(region.iter().rev()) {
            acc += tap * sample;
        }
        acc
    }

    /// Moves the newest `taps.len() - 1` samples in `buf` back to `0..hist_len`.
    fn retain_history(&mut self) {
        let hist_len = self.taps.len() - 1;
        if self.buf.len() > hist_len && hist_len > 0 {
            let total = self.buf.len();
            self.buf.copy_within(total - hist_len..total, 0);
        }
        self.buf.truncate(hist_len);
    }
}

/// Filter state and group delay for one sub-band inside [`MultiBandFir`].
struct BandSlot {
    /// Band-pass FIR filter for this sub-band.
    fir: VectorizedFir,
    /// Group delay of `fir` in samples (`fir.taps().len() / 2`).
    latency: usize,
}

/// Multi-band FIR bank that evaluates steps with [`VectorizedFir`].
///
/// Each band-pass kernel is symmetric around tap `latency = L / 2`.  That
/// symmetry gives the causal FIR filter constant group delay `latency`.
/// Output `y[n]` measures input energy around sample `n - latency`, and the
/// first `latency` outputs describe positions before sample `0`.
///
/// Because the sub-bands have constant relative bandwidth (`27` cycles per
/// kernel), lower-frequency bands have more taps and a larger `latency` than
/// higher-frequency bands.  During step `s`, band `b` evaluates outputs at
/// `s * step + latency_b + r` for `r in 0..step`.  `lead_history` equals
/// `max_b(L_b - 1 - latency_b)` and `max_latency` equals `max_b(latency_b)`,
/// so one window of `lead_history + step + max_latency` samples covers every band.
pub struct MultiBandFir<const N: usize> {
    /// Per-band filters ordered from low to high frequency.
    bands: [BandSlot; N],
    /// Detector step length in samples.
    step: usize,
    /// Causal history length before `s * step` (`max_b(L_b - 1 - latency_b)`).
    lead_history: usize,
    /// Largest group delay across all `N` bands (`max_b(latency_b)`), in samples.
    max_latency: usize,
    /// Contiguous input window of length `lead_history + step + max_latency`.
    window: Vec<f32>,
}

impl<const N: usize> MultiBandFir<N> {
    pub fn new(kernels: [BandPassKernel; N], step: usize) -> Self {
        assert!(step > 0);
        let mut lead_history = 0usize;
        let mut max_latency = 0usize;

        let bands = kernels.map(|kernel| {
            let taps_len = kernel.taps.len();
            assert!(taps_len > 0 && kernel.latency < taps_len);
            lead_history = lead_history.max(taps_len - 1 - kernel.latency);
            max_latency = max_latency.max(kernel.latency);
            BandSlot {
                fir: VectorizedFir::new(kernel.taps),
                latency: kernel.latency,
            }
        });

        assert!(max_latency < step);
        let window_len = lead_history + step + max_latency;

        MultiBandFir {
            bands,
            step,
            lead_history,
            max_latency,
            window: vec![0.0; window_len],
        }
    }

    /// Returns the largest group delay across all bands, in samples.
    #[inline]
    pub fn max_latency(&self) -> usize {
        self.max_latency
    }

    /// Loads the initial look-ahead samples (`samples.len() <= max_latency`) before step `0`.
    pub fn seed_lookahead(&mut self, samples: &[f32]) {
        assert!(samples.len() <= self.max_latency);
        self.window.fill(0.0);
        let start = self.step + self.lead_history;
        self.window[start..start + samples.len()].copy_from_slice(samples);
    }

    /// Shifts the window by `new_samples` (`<= step`, zero-padded at end-of-file) and returns step peaks.
    pub fn process_step(&mut self, new_samples: &[f32]) -> [f32; N] {
        assert!(new_samples.len() <= self.step);
        let keep = self.lead_history + self.max_latency;
        self.window.copy_within(self.step..self.step + keep, 0);
        self.window[keep..keep + new_samples.len()].copy_from_slice(new_samples);
        self.window[keep + new_samples.len()..].fill(0.0);

        let mut envelopes = [0.0f32; N];
        for (b, band) in self.bands.iter_mut().enumerate() {
            let first = self.lead_history + band.latency;
            let hist_len = band.fir.taps().len() - 1;
            band.fir.set_history(&self.window[first - hist_len..first]);
            envelopes[b] = band.fir.process_peak(&self.window[first..first + self.step]);
        }
        envelopes
    }
}

// ---------------------------------------------------------------------------
// Peaking (bell) EQ
// ---------------------------------------------------------------------------

/// The parts of a peaking EQ that do not depend on the gain.
///
/// The repair stage builds a new filter for every event, but always at the
/// same centre frequency and bandwidth, so these two numbers are computed once
/// per band at start-up.
#[derive(Clone, Copy)]
pub struct PeakingDesign {
    cos_w0: f64,
    alpha: f64,
}

impl PeakingDesign {
    /// `bandwidth_octaves` is the distance between the two frequencies at
    /// which the response reaches half of the peak gain **in dB** - the same
    /// definition Nyquist's `eq-band` and the RBJ Audio EQ Cookbook use.
    pub fn new(sample_rate: f64, center_hz: f64, bandwidth_octaves: f64) -> Self {
        let w0 = 2.0 * PI * center_hz / sample_rate;
        let sin_w0 = w0.sin();
        // alpha = sin(w0) * sinh( ln(2)/2 * BW * w0/sin(w0) )
        let alpha = sin_w0 * (0.5 * 2f64.ln() * bandwidth_octaves * w0 / sin_w0).sinh();
        PeakingDesign {
            cos_w0: w0.cos(),
            alpha,
        }
    }

    /// Instantiates a filter with the given gain (negative = cut).
    pub fn biquad(&self, gain_db: f64) -> Biquad {
        // A is the square root of the linear gain: the peaking design applies
        // A to the numerator and 1/A to the denominator, so the peak ends up
        // at A^2 = 10^(gain_db/20).
        let a = 10f64.powf(gain_db / 40.0);
        let a0 = 1.0 + self.alpha / a;
        Biquad {
            b0: (1.0 + self.alpha * a) / a0,
            b1: (-2.0 * self.cos_w0) / a0,
            b2: (1.0 - self.alpha * a) / a0,
            a1: (-2.0 * self.cos_w0) / a0,
            a2: (1.0 - self.alpha / a) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }
}

/// A second order IIR section in direct form I:
///
/// ```text
///     y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]
/// ```
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    /// Filters one sample.
    pub fn process(&mut self, sample: f32) -> f32 {
        let x0 = sample as f64;
        let y0 = self.b0 * x0 + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x0;
        self.y2 = self.y1;
        self.y1 = y0;
        y0 as f32
    }

    /// Filters a whole slice in place, starting from a zeroed state.
    ///
    /// The repair stage always filters short, independent excerpts, so each
    /// one starts with an empty filter memory - exactly like the original
    /// plug-in, where every excerpt is a fresh sound.  The resulting start-up
    /// transient is hidden by the crossfade that is applied afterwards.
    pub fn process_in_place(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process(*sample);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 44_100.0;

    /// Feeds a sinusoid through a filter and returns the peak amplitude of the
    /// steady state part of the output.
    fn measure_amplitude(mut filter: impl FnMut(f32) -> f32, freq: f64, samples: usize) -> f64 {
        let mut peak = 0.0f64;
        for n in 0..samples {
            let x = (2.0 * PI * freq * n as f64 / FS).sin() as f32;
            let y = filter(x);
            // Ignore the start-up transient (first half of the run).
            if n >= samples / 2 {
                peak = peak.max(y.abs() as f64);
            }
        }
        peak
    }

    #[test]
    fn band_pass_has_unity_gain_at_center() {
        let kernel = design_band_pass(FS, 2500.0, 2808.37);
        let mut fir = Fir::new(kernel.taps.clone());
        let amplitude = measure_amplitude(|x| fir.process(x), kernel.center_hz, 8192);
        assert!(
            (amplitude - 1.0).abs() < 0.01,
            "expected unity gain, measured {amplitude}"
        );
    }

    #[test]
    fn band_pass_rejects_far_away_frequencies() {
        let kernel = design_band_pass(FS, 2500.0, 2808.37);
        let mut fir = Fir::new(kernel.taps.clone());
        // One octave below the band: should be far down the stop band.
        let amplitude = measure_amplitude(|x| fir.process(x), 1300.0, 8192);
        assert!(amplitude < 0.02, "expected strong rejection, measured {amplitude}");
    }

    #[test]
    fn band_pass_geometry_matches_the_specification() {
        // The worked example from DEESSER.md, band 1 of the default layout.
        let kernel = design_band_pass(FS, 2500.0, 2808.37);
        assert_eq!(kernel.periods, 27);
        assert_eq!(kernel.taps.len(), 448);
        assert_eq!(kernel.latency, 224);
    }

    #[test]
    fn peaking_eq_reaches_the_requested_gain() {
        let design = PeakingDesign::new(FS, 2649.70, 0.16781);
        let mut biquad = design.biquad(-6.0);
        let amplitude = measure_amplitude(|x| biquad.process(x), 2649.70, 8192);
        let measured_db = 20.0 * amplitude.log10();
        assert!(
            (measured_db + 6.0).abs() < 0.1,
            "expected -6 dB at the centre, measured {measured_db} dB"
        );
    }

    #[test]
    fn peaking_eq_leaves_distant_frequencies_alone() {
        let design = PeakingDesign::new(FS, 2649.70, 0.16781);
        let mut biquad = design.biquad(-12.0);
        let amplitude = measure_amplitude(|x| biquad.process(x), 500.0, 8192);
        let measured_db = 20.0 * amplitude.log10();
        assert!(
            measured_db.abs() < 0.2,
            "expected no change at 500 Hz, measured {measured_db} dB"
        );
    }

    #[test]
    fn vectorized_fir_matches_scalar_fir_bit_for_bit() {
        let kernel = design_band_pass(FS, 2500.0, 2808.37);
        let total = 2000usize;
        let signal: Vec<f32> = (0..total)
            .map(|n| {
                let t = n as f64 / FS;
                (0.6 * (2.0 * PI * 2650.0 * t).sin()
                    + 0.25 * (2.0 * PI * 4100.0 * t + 0.3).cos()
                    - 0.15 * (2.0 * PI * 630.0 * t).sin()) as f32
            })
            .collect();

        for taps in [vec![0.75f32], kernel.taps.clone()] {
            let hist_len = taps.len() - 1;
            let mut scalar = Fir::new(taps.clone());
            let scalar_out: Vec<f32> = signal.iter().map(|&x| scalar.process(x)).collect();

            // Check sequential `process_block` calls across chunk sizes.
            let mut vec_fir = VectorizedFir::new(taps.clone());
            let mut vec_out = vec![0.0f32; total];
            let mut pos = 0usize;
            for chunk_len in [0usize, 1, 15, 16, 17, 441, 1510] {
                vec_fir.process_block(
                    &signal[pos..pos + chunk_len],
                    &mut vec_out[pos..pos + chunk_len],
                );
                pos += chunk_len;
            }
            assert_eq!(pos, total);
            assert_eq!(vec_fir.buf.capacity(), hist_len + VectorizedFir::CHUNK);
            for (i, (&g, &w)) in vec_out.iter().zip(&scalar_out).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "process_block mismatch at {i}");
            }

            // Check consecutive `process_peak` calls without `set_history`.
            let mut stream_peak = VectorizedFir::new(taps.clone());
            let mut p = 0usize;
            for chunk_len in [0usize, 1, 15, 16, 17, 441, 441] {
                let got = stream_peak.process_peak(&signal[p..p + chunk_len]);
                let want = scalar_out[p..p + chunk_len]
                    .iter()
                    .fold(0.0f32, |acc, y| acc.max(y.abs()));
                assert_eq!(got.to_bits(), want.to_bits());
                p += chunk_len;
            }

            // Check `set_history` and `process_peak` across block and chunk boundary sizes.
            for count in [0usize, 1, 15, 16, 17, 441, 1200] {
                let start = hist_len + 37;
                vec_fir.set_history(&signal[start - hist_len..start]);
                let got = vec_fir.process_peak(&signal[start..start + count]);
                let want = scalar_out[start..start + count]
                    .iter()
                    .fold(0.0f32, |acc, y| acc.max(y.abs()));
                assert_eq!(got.to_bits(), want.to_bits(), "process_peak mismatch at count={count}");
            }
        }

        // Check signed zero, subnormals, all-NaN, and special IEEE-754 values.
        let hist_len = kernel.taps.len() - 1;
        let mut v_zero = VectorizedFir::new(kernel.taps.clone());
        v_zero.set_history(&vec![-0.0f32; hist_len]);
        assert_eq!(v_zero.process_peak(&[-0.0f32; 35]).to_bits(), 0.0f32.to_bits());

        let sub = f32::from_bits(1);
        let mut s_sub = Fir::new(kernel.taps.clone());
        for _ in 0..hist_len {
            s_sub.process(sub);
        }
        let mut want_sub = 0.0f32;
        for _ in 0..35 {
            want_sub = want_sub.max(s_sub.process(sub).abs());
        }
        let mut v_sub = VectorizedFir::new(kernel.taps.clone());
        v_sub.set_history(&vec![sub; hist_len]);
        assert_eq!(v_sub.process_peak(&[sub; 35]).to_bits(), want_sub.to_bits());

        let mut v_nan = VectorizedFir::new(kernel.taps.clone());
        v_nan.set_history(&vec![f32::NAN; hist_len]);
        assert_eq!(v_nan.process_peak(&[f32::NAN; 35]).to_bits(), 0.0f32.to_bits());

        for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut buf = signal[..hist_len + 64].to_vec();
            buf[hist_len + 19] = special;
            let mut s_sp = Fir::new(kernel.taps.clone());
            for &x in &buf[..hist_len + 10] {
                s_sp.process(x);
            }
            let mut want_sp = 0.0f32;
            for &x in &buf[hist_len + 10..hist_len + 45] {
                want_sp = want_sp.max(s_sp.process(x).abs());
            }

            let mut v_sp = VectorizedFir::new(kernel.taps.clone());
            v_sp.set_history(&buf[10..hist_len + 10]);
            let got_sp = v_sp.process_peak(&buf[hist_len + 10..hist_len + 45]);
            assert_eq!(got_sp.to_bits(), want_sp.to_bits());

            let mut s_blk = Fir::new(kernel.taps.clone());
            let want_blk: Vec<f32> = buf.iter().map(|&x| s_blk.process(x)).collect();
            let mut v_blk = VectorizedFir::new(kernel.taps.clone());
            let mut got_blk = vec![0.0f32; buf.len()];
            v_blk.process_block(&buf, &mut got_blk);
            for (&g, &w) in got_blk.iter().zip(&want_blk) {
                assert!((g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits());
            }
        }
    }

    #[test]
    fn multi_band_fir_matches_scalar_fir_across_steps_and_eof() {
        let kernels: [BandPassKernel; 10] = crate::deesser::design_bands()
            .into_iter()
            .map(|d| d.kernel)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        let latencies: [usize; 10] = std::array::from_fn(|b| kernels[b].latency);
        let mut scalar_firs: [Fir; 10] = std::array::from_fn(|b| Fir::new(kernels[b].taps.clone()));
        let step = 441usize;
        let mut bank = MultiBandFir::<10>::new(kernels, step);

        let total = 1_800usize;
        let signal: Vec<f32> = (0..total)
            .map(|n| {
                let t = n as f64 / FS;
                (0.45 * (2.0 * PI * 2650.0 * t).sin()
                    + 0.35 * (2.0 * PI * 4226.6 * t + 0.4).cos()
                    + 0.25 * (2.0 * PI * 7548.0 * t).sin()) as f32
            })
            .collect();

        let look = bank.max_latency();
        bank.seed_lookahead(&signal[..look]);
        let mut pos = look;

        let max_lat = *latencies.iter().max().unwrap();
        let mut scalar_outs: [Vec<f32>; 10] = std::array::from_fn(|_| Vec::new());
        for &x in signal.iter().chain(std::iter::repeat_n(&0.0f32, max_lat)) {
            for b in 0..10 {
                scalar_outs[b].push(scalar_firs[b].process(x));
            }
        }

        let full_steps = total / step;
        for s in 0..full_steps {
            let end = (pos + step).min(total);
            let got = bank.process_step(&signal[pos..end]);
            pos = end;
            for b in 0..10 {
                let start = s * step + latencies[b];
                let want = scalar_outs[b][start..start + step]
                    .iter()
                    .fold(0.0f32, |acc, y| acc.max(y.abs()));
                assert_eq!(got[b].to_bits(), want.to_bits(), "step {s} band {b}");
            }
        }
    }
}
