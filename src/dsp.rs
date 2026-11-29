//! This module provides filters and step bounds for detection and repair.
//! The detector uses band-pass FIR filters ([`Fir`] and 16-lane
//! [`VectorizedFir`]), a time-domain `L1` bound, and a 1024-point FFT bound.
//! The repair stage uses a peaking (bell) IIR filter.
//!
//! Everything here uses portable floating-point arithmetic.  Filter design
//! runs in `f64` once at start-up.  FIR evaluation and both step bounds run in
//! `f32`, and the biquad runs in `f64` because its feedback path is sensitive
//! to precision.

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

/// Returns the largest `|x|` in `slice`, or `0.0` when `slice` is empty.
///
/// Returns `NaN` when any element in `slice` is `NaN`.
fn max_abs_slice(slice: &[f32]) -> f32 {
    let mut max = 0.0f32;
    for &sample in slice {
        let abs = sample.abs();
        if abs.is_nan() {
            return abs;
        }
        if abs > max {
            max = abs;
        }
    }
    max
}

// ---------------------------------------------------------------------------
// 1024-point real FFT and frequency bound
// ---------------------------------------------------------------------------

/// Transform length of [`RealFft1024`].
const FFT_LEN: usize = 1024;
const HALF_FFT: usize = FFT_LEN / 2;
const BINS: usize = HALF_FFT + 1;

/// Relative gain cutoff (`-60 dB`) that separates passband bins from stopband bins.
const PASSBAND_CUTOFF: f64 = 1e-3;

/// Relative error margin (`1e-3`) that exceeds 1024-point `f32` FFT and FIR error (`< 6.3e-5`).
const FFT_ROUNDING_SLACK: f64 = 1e-3;

/// Input floor below which [`MultiBandFir`] skips the `f32` FFT to avoid `xr * xr` underflow.
const FFT_MIN_SAFE_INPUT: f32 = 1e-18;

/// Input ceiling above which [`MultiBandFir`] skips the `f32` FFT to avoid `xr * xr` overflow.
const FFT_MAX_SAFE_INPUT: f32 = 1e15;

/// Tables and scratch buffers for a 1024-point real FFT.
///
/// [`RealFft1024::analyze`] fills `mag[0..=512]` with folded DFT magnitudes
/// and sets `sum_all` to their sum.  Bins `0` and `512` store `|X[k]|`, and
/// interior bins `1..512` store `2 * |X[k]|`.  For any real filter `h`:
///
/// ```text
///     |(x (*) h)[n]| <= (1 / 1024) * sum_{k=0}^{512} mag[k] * |H[k]|
/// ```
struct RealFft1024 {
    /// Bit-reversal table (9-bit) for the 512-point complex FFT.
    bitrev: [u16; HALF_FFT],
    /// Stage cosines `cos(-pi * j / half)` at `half + j` (`slot 0` unused).
    tw_re: [f32; HALF_FFT],
    /// Stage sines `sin(-pi * j / half)` at `half + j` (`slot 0` unused).
    tw_im: [f32; HALF_FFT],
    /// Unpack cosines `cos(2 * pi * k / 1024)` for `k = 0..256`.
    unpack_cos: [f32; HALF_FFT / 2],
    /// Unpack sines `sin(2 * pi * k / 1024)` for `k = 0..256`.
    unpack_sin: [f32; HALF_FFT / 2],
    /// Real part of the 512-point work array.
    re: [f32; HALF_FFT],
    /// Imaginary part of the 512-point work array.
    im: [f32; HALF_FFT],
    /// Folded DFT magnitudes for bins `0..=512`.
    mag: [f32; BINS],
    /// Sum of `mag[k]` across all `513` bins.
    sum_all: f32,
}

impl RealFft1024 {
    fn new() -> Self {
        let mut bitrev = [0u16; HALF_FFT];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            *slot = (i as u16).reverse_bits() >> (16 - 9);
        }

        let mut tw_re = [0.0f32; HALF_FFT];
        let mut tw_im = [0.0f32; HALF_FFT];
        let mut half = 1usize;
        while half < HALF_FFT {
            let step = -PI / half as f64;
            for j in 0..half {
                let angle = step * j as f64;
                tw_re[half + j] = angle.cos() as f32;
                tw_im[half + j] = angle.sin() as f32;
            }
            half *= 2;
        }

        let mut unpack_cos = [0.0f32; HALF_FFT / 2];
        let mut unpack_sin = [0.0f32; HALF_FFT / 2];
        for k in 0..(HALF_FFT / 2) {
            let angle = 2.0 * PI * k as f64 / FFT_LEN as f64;
            unpack_cos[k] = angle.cos() as f32;
            unpack_sin[k] = angle.sin() as f32;
        }

        RealFft1024 {
            bitrev,
            tw_re,
            tw_im,
            unpack_cos,
            unpack_sin,
            re: [0.0; HALF_FFT],
            im: [0.0; HALF_FFT],
            mag: [0.0; BINS],
            sum_all: 0.0,
        }
    }

    /// Zero-pads `input` (`input.len() <= 1024`) to 1024 samples and computes `mag` and `sum_all`.
    fn analyze(&mut self, input: &[f32]) {
        assert!(input.len() <= FFT_LEN);
        let pairs = input.len() / 2;

        for m in 0..pairs {
            let dst = (self.bitrev[m] as usize) & (HALF_FFT - 1);
            self.re[dst] = input[2 * m];
            self.im[dst] = input[2 * m + 1];
        }
        let mut zero_from = pairs;
        if input.len() % 2 == 1 {
            let dst = (self.bitrev[pairs] as usize) & (HALF_FFT - 1);
            self.re[dst] = input[2 * pairs];
            self.im[dst] = 0.0;
            zero_from += 1;
        }
        for m in zero_from..HALF_FFT {
            let dst = (self.bitrev[m] as usize) & (HALF_FFT - 1);
            self.re[dst] = 0.0;
            self.im[dst] = 0.0;
        }

        let mut half = 1usize;
        while half < HALF_FFT {
            let step = half * 2;
            for base in (0..HALF_FFT).step_by(step) {
                for j in 0..half {
                    let wr = self.tw_re[half + j];
                    let wi = self.tw_im[half + j];
                    let lo = base + j;
                    let hi = lo + half;
                    let tr = self.re[hi] * wr - self.im[hi] * wi;
                    let ti = self.re[hi] * wi + self.im[hi] * wr;
                    self.re[hi] = self.re[lo] - tr;
                    self.im[hi] = self.im[lo] - ti;
                    self.re[lo] += tr;
                    self.im[lo] += ti;
                }
            }
            half = step;
        }

        let dc = (self.re[0] + self.im[0]).abs();
        let nyq = (self.re[0] - self.im[0]).abs();
        self.mag[0] = dc;
        self.mag[HALF_FFT] = nyq;
        let mut sum_all = dc + nyq;

        let c256 = 2.0 * (self.re[256] * self.re[256] + self.im[256] * self.im[256]).sqrt();
        self.mag[256] = c256;
        sum_all += c256;

        for k in 1..256 {
            let mirror = HALF_FFT - k;
            let zr1 = self.re[k];
            let zi1 = self.im[k];
            let zr2 = self.re[mirror];
            let zi2 = self.im[mirror];

            let er = zr1 + zr2;
            let ei = zi1 - zi2;
            let or = zi1 + zi2;
            let oi = zr2 - zr1;

            let ck = self.unpack_cos[k];
            let sk = self.unpack_sin[k];
            let tr = ck * or + sk * oi;
            let ti = ck * oi - sk * or;

            let xr_lo = er + tr;
            let xi_lo = ei + ti;
            let m_lo = (xr_lo * xr_lo + xi_lo * xi_lo).sqrt();

            let xr_hi = er - tr;
            let xi_hi = ti - ei;
            let m_hi = (xr_hi * xr_hi + xi_hi * xi_hi).sqrt();

            self.mag[k] = m_lo;
            self.mag[mirror] = m_hi;
            sum_all += m_lo + m_hi;
        }

        self.sum_all = sum_all;
    }
}

/// Frequency-domain bound for one FIR kernel.
struct BandFreqBound {
    /// First bin index in the passband slice.
    k_lo: usize,
    /// End bin index (exclusive) of the passband slice.
    k_hi: usize,
    /// Inflated passband weights `|H[k]| - tail` for `k in k_lo..k_hi`.
    weights: Vec<f32>,
    /// Inflated stopband peak `max |H[k]|` outside `k_lo..k_hi`.
    tail: f32,
    /// Scaled error slack multiplied by `max_abs_input` in [`Self::upper_bound`].
    slack: f32,
}

impl BandFreqBound {
    fn new(taps: &[f32], fft: &mut RealFft1024) -> Self {
        assert!(taps.len() <= FFT_LEN);
        let max_tap = max_abs_slice(taps);
        assert!(max_tap == 0.0 || (FFT_MIN_SAFE_INPUT..FFT_MAX_SAFE_INPUT).contains(&max_tap));
        let l1_h: f64 = taps.iter().map(|&t| (t as f64).abs()).sum();
        fft.analyze(taps);

        // Divide interior bins `1..512` by two to undo conjugate mirror scale.
        // Inflate each bin by `100 ppm` plus `1e-5 * l1_h` to bound `f32` FFT error.
        let mut h_mag = [0.0f64; BINS];
        let mut peak_h = 0.0f64;
        for (k, slot) in h_mag.iter_mut().enumerate() {
            let unscaled = if k == 0 || k == HALF_FFT {
                fft.mag[k] as f64
            } else {
                0.5 * fft.mag[k] as f64
            };
            let inflated = unscaled * 1.0001 + 1e-5 * l1_h;
            peak_h = peak_h.max(inflated);
            *slot = inflated;
        }

        let cutoff = PASSBAND_CUTOFF * peak_h;
        let mut k_lo = 0usize;
        while k_lo < BINS && h_mag[k_lo] <= cutoff {
            k_lo += 1;
        }
        let mut k_hi = BINS;
        while k_hi > k_lo && h_mag[k_hi - 1] <= cutoff {
            k_hi -= 1;
        }

        let mut tail_f64 = 0.0f64;
        for (k, &v) in h_mag.iter().enumerate() {
            if k < k_lo || k >= k_hi {
                tail_f64 = tail_f64.max(v);
            }
        }
        let tail = (tail_f64 as f32).next_up();
        let weights = h_mag[k_lo..k_hi]
            .iter()
            .map(|&v| ((v - tail_f64).max(0.0) as f32).next_up())
            .collect();
        let slack = ((FFT_ROUNDING_SLACK * peak_h.max(l1_h)) as f32).next_up();

        BandFreqBound {
            k_lo,
            k_hi,
            weights,
            tail,
            slack,
        }
    }

    /// Returns an upper bound on the peak FIR output for `max_abs_input` in `0.0` or `1e-18..1e15`.
    #[inline]
    fn upper_bound(&self, fft: &RealFft1024, max_abs_input: f32) -> f32 {
        let passband: f32 = fft.mag[self.k_lo..self.k_hi]
            .iter()
            .zip(&self.weights)
            .map(|(&m, &w)| m * w)
            .sum();
        (self.tail * fft.sum_all + passband) * (1.0 / FFT_LEN as f32)
            + self.slack * max_abs_input
    }
}

/// Filter state and frequency bound for one sub-band inside [`MultiBandFir`].
struct BandSlot {
    /// Band-pass FIR filter for this sub-band.
    fir: VectorizedFir,
    /// Sparse DFT bound for `fir`.
    bound: BandFreqBound,
    /// Group delay of `fir` in samples (`fir.taps().len() / 2`).
    latency: usize,
}

/// Absolute margin added to `max_l1 * 1.0001` so `f32` FIR error never exceeds the bound.
const L1_ROUNDING_SLACK: f64 = 1e-3;
/// Subnormal slack (`1024 * 2^-149`) so subnormal `mx * max_l1_with_margin` never underflows below a tiny peak.
const L1_SUBNORMAL_SLACK: f32 = (FFT_LEN as f32) * f32::from_bits(1);

/// Multi-band FIR bank with time-domain `L1` and 1024-point FFT bounds.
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
///
/// [`RealFft1024::analyze`] zero-pads that window (`<= 1024` samples) to `1024`
/// samples.  Band `b` evaluates outputs only at indices `(L_b - 1)..window.len()`,
/// where `0 <= n - m < 1024` holds for all `m in 0..L_b`.  Therefore 1024-point
/// circular convolution equals linear FIR convolution at every step sample.
pub struct MultiBandFir<const N: usize> {
    /// Per-band filters and bounds ordered from low to high frequency.
    bands: [BandSlot; N],
    /// Detector step length in samples.
    step: usize,
    /// Causal history length before `s * step` (`max_b(L_b - 1 - latency_b)`).
    lead_history: usize,
    /// Largest group delay across all `N` bands (`max_b(latency_b)`), in samples.
    max_latency: usize,
    /// Inflated `max_b sum_m |taps_b[m]|` factor for the time-domain `L1` bound.
    max_l1_with_margin: f32,
    /// Contiguous input window of length `lead_history + step + max_latency`.
    window: Vec<f32>,
    /// Shared 1024-point FFT state.
    fft: RealFft1024,
}

impl<const N: usize> MultiBandFir<N> {
    pub fn new(kernels: [BandPassKernel; N], step: usize) -> Self {
        assert!(step > 0);
        let mut lead_history = 0usize;
        let mut max_latency = 0usize;
        let mut max_l1 = 0.0f64;
        let mut fft = RealFft1024::new();

        let bands = kernels.map(|kernel| {
            let taps_len = kernel.taps.len();
            assert!(taps_len > 0 && kernel.latency < taps_len);
            let l1: f64 = kernel.taps.iter().map(|&t| (t as f64).abs()).sum();
            assert!(l1.is_finite());
            max_l1 = max_l1.max(l1);
            lead_history = lead_history.max(taps_len - 1 - kernel.latency);
            max_latency = max_latency.max(kernel.latency);
            let bound = BandFreqBound::new(&kernel.taps, &mut fft);
            BandSlot {
                fir: VectorizedFir::new(kernel.taps),
                bound,
                latency: kernel.latency,
            }
        });

        assert!(max_latency < step);
        let window_len = lead_history + step + max_latency;
        assert!(window_len <= FFT_LEN);

        MultiBandFir {
            bands,
            step,
            lead_history,
            max_latency,
            max_l1_with_margin: ((max_l1 * 1.0001 + L1_ROUNDING_SLACK) as f32).next_up(),
            window: vec![0.0; window_len],
            fft,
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
    ///
    /// Steps or bands whose `L1` or FFT upper bound does not exceed `threshold` return `0.0`.
    pub fn process_step(&mut self, new_samples: &[f32], threshold: f32) -> [f32; N] {
        assert!(new_samples.len() <= self.step);
        let keep = self.lead_history + self.max_latency;
        self.window.copy_within(self.step..self.step + keep, 0);
        self.window[keep..keep + new_samples.len()].copy_from_slice(new_samples);
        self.window[keep + new_samples.len()..].fill(0.0);

        let mx = max_abs_slice(&self.window);
        // Holder's inequality bounds `|taps . x|` by `||taps||_1 * max|x|`.
        // `mx < FFT_MAX_SAFE_INPUT` rejects `NaN`, `+Infinity`, and huge finite `mx`.
        let time_bound = if mx == 0.0 {
            0.0
        } else {
            mx * self.max_l1_with_margin + L1_SUBNORMAL_SLACK
        };
        if mx < FFT_MAX_SAFE_INPUT && time_bound <= threshold {
            return [0.0; N];
        }

        let use_fft = (FFT_MIN_SAFE_INPUT..FFT_MAX_SAFE_INPUT).contains(&mx);
        if use_fft {
            self.fft.analyze(&self.window);
        }

        let mut envelopes = [0.0f32; N];
        for (b, band) in self.bands.iter_mut().enumerate() {
            if use_fft && band.bound.upper_bound(&self.fft, mx) <= threshold {
                continue;
            }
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
            let got = bank.process_step(&signal[pos..end], 0.1);
            pos = end;
            for b in 0..10 {
                let start = s * step + latencies[b];
                let want = scalar_outs[b][start..start + step]
                    .iter()
                    .fold(0.0f32, |acc, y| acc.max(y.abs()));
                if want > 0.1 {
                    assert_eq!(got[b].to_bits(), want.to_bits(), "step {s} band {b}");
                } else {
                    assert!(got[b] == 0.0 || got[b].to_bits() == want.to_bits());
                }
            }
        }
    }

    fn scalar_fir_step_peak(taps: &[f32], prev: &[f32], step_samples: &[f32]) -> f32 {
        let mut fir = Fir::new(taps.to_vec());
        for &x in prev {
            fir.process(x);
        }
        let mut peak = 0.0f32;
        for &x in step_samples {
            let v = fir.process(x).abs();
            if v > peak {
                peak = v;
            }
        }
        peak
    }

    #[test]
    fn max_abs_slice_handles_empty_signed_zero_inf_and_nan() {
        assert_eq!(max_abs_slice(&[]).to_bits(), 0.0f32.to_bits());
        assert_eq!(max_abs_slice(&[-0.0f32; 9]).to_bits(), 0.0f32.to_bits());

        let mut data = vec![0.1f32, -0.9, 0.4, -0.2, 0.7, -0.85];
        assert_eq!(max_abs_slice(&data), 0.9);
        data[5] = -0.95;
        assert_eq!(max_abs_slice(&data), 0.95);

        data[1] = f32::NEG_INFINITY;
        assert_eq!(max_abs_slice(&data), f32::INFINITY);
        data[3] = -f32::NAN;
        assert!(max_abs_slice(&data).is_nan());
    }

    #[test]
    fn real_fft_1024_matches_naive_dft_for_even_and_odd_lengths() {
        let mut fft = RealFft1024::new();
        for len in [0usize, 1, 157, 448, 888, FFT_LEN] {
            let mut x = vec![0.0f32; len];
            for (n, slot) in x.iter_mut().enumerate() {
                let t = n as f64 / FS;
                *slot = (0.4 * (2.0 * PI * 440.0 * t).sin()
                    - 0.3 * (2.0 * PI * 3200.0 * t + 0.7).cos()
                    + 0.2 * (2.0 * PI * 11025.0 * t).cos()
                    + 0.05 * ((n % 7) as f64 - 3.0)) as f32;
            }
            fft.analyze(&x);

            let mut ref_sum = 0.0f64;
            for k in 0..BINS {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                let freq = 2.0 * PI * k as f64 / FFT_LEN as f64;
                for (n, &sample) in x.iter().enumerate() {
                    let angle = freq * n as f64;
                    re += sample as f64 * angle.cos();
                    im -= sample as f64 * angle.sin();
                }
                let weight = if k == 0 || k == HALF_FFT { 1.0 } else { 2.0 };
                let expected = weight * re.hypot(im);
                ref_sum += expected;
                let err = (fft.mag[k] as f64 - expected).abs();
                assert!(
                    err < 5e-3,
                    "len={len} bin {k}: got {}, expected {expected} (err {err})",
                    fft.mag[k]
                );
            }
            assert!((fft.sum_all as f64 - ref_sum).abs() < 5e-2);
        }
    }

    #[test]
    fn band_freq_bound_upper_bounds_scalar_fir_across_adversarial_signals() {
        let mut fft = RealFft1024::new();
        let kernel_lo = design_band_pass(FS, 2500.0, 2808.37);
        let kernel_hi = design_band_pass(FS, 7121.56, 8000.0);
        for kernel in [&kernel_lo, &kernel_hi] {
            let bound = BandFreqBound::new(&kernel.taps, &mut fft);
            let lead = 223usize;
            let step = 441usize;
            let win_len = lead + step + 224;

            let mut signals: Vec<Vec<f32>> = Vec::new();
            let mut impulse = vec![0.0f32; win_len];
            impulse[lead + 100] = 1.0;
            signals.push(impulse);

            let top_scale = 1e15_f32.next_down() as f64;
            signals.push(
                (0..win_len)
                    .map(|n| (top_scale * (2.0 * PI * kernel.center_hz * n as f64 / FS).cos()) as f32)
                    .collect(),
            );

            for &freq in &[0.0, kernel.center_hz, FS * 0.25, FS * 0.5] {
                signals.push(
                    (0..win_len)
                        .map(|n| {
                            if freq == 0.0 {
                                0.25
                            } else {
                                (0.25 * (2.0 * PI * freq * n as f64 / FS).cos()) as f32
                            }
                        })
                        .collect(),
                );
            }

            for sig in &signals {
                let mx = max_abs_slice(sig);
                fft.analyze(sig);
                let ub = bound.upper_bound(&fft, mx);
                let first = lead + kernel.latency;
                let hist_len = kernel.taps.len() - 1;
                let exact = scalar_fir_step_peak(
                    &kernel.taps,
                    &sig[first - hist_len..first],
                    &sig[first..first + step],
                );
                assert!(
                    ub.is_finite() && ub >= exact,
                    "upper_bound {ub} < exact {exact} for center_hz={}",
                    kernel.center_hz
                );
            }
        }

        // Check scaled non-unity kernels and tiny sub-1e-23 inputs in `MultiBandFir`.
        let scaled = BandPassKernel {
            taps: vec![1000.0f32],
            latency: 0,
            center_hz: 4000.0,
            periods: 1,
        };
        let bound_scaled = BandFreqBound::new(&scaled.taps, &mut fft);
        let one = [0.5f32; 8];
        fft.analyze(&one);
        assert!(bound_scaled.upper_bound(&fft, 0.5) >= 500.0);

        let mut bank = MultiBandFir::<1>::new([kernel_lo], 441);
        let tiny: Vec<f32> = (0..224)
            .map(|n| (1e-26 * (2.0 * PI * 2654.0 * n as f64 / FS).cos()) as f32)
            .collect();
        bank.seed_lookahead(&tiny);
        let tiny_step: Vec<f32> = (224..665)
            .map(|n| (1e-26 * (2.0 * PI * 2654.0 * n as f64 / FS).cos()) as f32)
            .collect();
        let peaks = bank.process_step(&tiny_step, 1e-27);
        assert!(peaks[0] > 5e-27, "expected tiny step peak > 5e-27, got {}", peaks[0]);
    }

    #[test]
    fn time_domain_l1_bound_never_skips_sign_matched_worst_case() {
        let kernels: [BandPassKernel; 10] = crate::deesser::design_bands()
            .into_iter()
            .map(|d| d.kernel)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        let mut bank = MultiBandFir::<10>::new(kernels, 441);
        let threshold = 0.1f32;
        let mx_boundary = ((threshold - L1_SUBNORMAL_SLACK) / bank.max_l1_with_margin).next_down();
        assert!(mx_boundary * bank.max_l1_with_margin + L1_SUBNORMAL_SLACK <= threshold);

        for slot in &bank.bands {
            let taps = slot.fir.taps();
            let mut prev = vec![0.0f32; taps.len() - 1];
            for (m, &tap) in taps[1..].iter().enumerate() {
                prev[taps.len() - 2 - m] = mx_boundary.copysign(tap);
            }
            let sample0 = mx_boundary.copysign(taps[0]);
            let peak = scalar_fir_step_peak(taps, &prev, &[sample0]);
            assert!(peak <= threshold, "sign-matched peak {peak} exceeded {threshold}");
        }

        // Check `process_step` across a skipped quiet step into an unskipped loud step,
        // plus subnormal thresholds and non-finite inputs.
        let mut ref_firs: Vec<Fir> = bank
            .bands
            .iter()
            .map(|b| Fir::new(b.fir.taps().to_vec()))
            .collect();
        let look = bank.max_latency();
        let seed = vec![0.01f32; look];
        bank.seed_lookahead(&seed);

        let quiet_step = vec![0.02f32; 441];
        assert_eq!(bank.process_step(&quiet_step, threshold), [0.0; 10]);

        let loud_step: Vec<f32> = (0..441)
            .map(|n| (0.6 * (2.0 * PI * 4226.6 * n as f64 / FS).sin()) as f32)
            .collect();
        let got_loud = bank.process_step(&loud_step, threshold);
        assert!(got_loud[5] > threshold);
        for (b, fir) in ref_firs.iter_mut().enumerate() {
            let lat = bank.bands[b].latency;
            let all_out: Vec<f32> = seed
                .iter()
                .chain(&quiet_step)
                .chain(&loud_step)
                .map(|&x| fir.process(x))
                .collect();
            let want_peak = all_out[441 + lat..882 + lat]
                .iter()
                .fold(0.0f32, |acc, y| acc.max(y.abs()));
            if want_peak > threshold {
                assert_eq!(got_loud[b].to_bits(), want_peak.to_bits(), "band {b}");
            } else {
                assert!(got_loud[b] == 0.0 || got_loud[b].to_bits() == want_peak.to_bits());
            }
        }

        // Each tap multiplies `0.51` by `2^-149` and rounds to `2^-149`.
        // Across 448 taps the output reaches `448 * 2^-149`, while `mx * max_l1_with_margin` equals `228 * 2^-149`.
        let mut sub_bank = MultiBandFir::<1>::new(
            [BandPassKernel {
                taps: vec![0.51f32; 448],
                latency: 224,
                center_hz: 4000.0,
                periods: 27,
            }],
            441,
        );
        sub_bank.seed_lookahead(&[f32::from_bits(1); 224]);
        let sub_peaks = sub_bank.process_step(&[f32::from_bits(1); 441], f32::from_bits(300));
        assert_eq!(sub_peaks[0].to_bits(), f32::from_bits(448).to_bits());

        // Check zero-input and negative-threshold boundaries (`0.0` skips zero input, `-0.1` never skips).
        bank.seed_lookahead(&[0.0; 224]);
        assert_eq!(bank.process_step(&[0.0; 441], 0.0), [0.0; 10]);
        assert_eq!(bank.process_step(&[0.0; 441], -0.1), [0.0; 10]);
        bank.seed_lookahead(&[1e-6; 224]);
        assert!(bank.process_step(&[1e-6; 441], -0.1).iter().all(|&p| p > 0.0));

        // Non-finite inputs on a loud step must never take the early `0.0` return.
        for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            bank.seed_lookahead(&loud_step[..look]);
            let mut step_sp = loud_step.clone();
            step_sp[if special.is_nan() { 430 } else { 210 }] = special;
            let peaks = bank.process_step(&step_sp, threshold);
            if special.is_nan() {
                assert!(peaks[5] > threshold, "NaN caused false skip: {}", peaks[5]);
            } else {
                assert!(peaks.iter().all(|&p| p.is_infinite() || p.is_nan()));
            }
        }
    }
}
