//! Signal processing building blocks: a band-pass FIR and 1024-point forward
//! FFT bound used by the detector, plus a peaking (bell) IIR filter used by
//! the repair stage.
//!
//! Everything here is portable floating point arithmetic (`#![forbid(unsafe_code)]`,
//! no target-specific intrinsics).  Filter design is done in `f64` (it happens
//! once, at start-up), FIR evaluation and the FFT pre-screener run in `f32`,
//! and the biquad runs in `f64`, whose feedback path is more sensitive to
//! rounding.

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
#[cfg(test)]
pub struct Fir {
    taps: Vec<f32>,
    history: Vec<f32>,
    /// Index in `history` where the newest sample is stored.
    newest: usize,
}

#[cfg(test)]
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

/// Computes `max_{r in 0..count} |y[first_sample_idx + r]|` where each output
/// `y[k] = sum_{m=0}^{L-1} taps[m] * window[k - m]` is accumulated in the
/// exact IEEE-754 `f32` left-to-right order of `Fir::process`.
///
/// Written in safe Rust with a fixed 16-sample output block (`4 x f32x4` on
/// baseline SSE2 / NEON), vectorising **across consecutive output positions
/// `r`** rather than across `m`, so every lane performs the exact same sequence
/// of IEEE-754 multiplications and additions as the scalar filter.
pub fn fir_step_peak(
    window: &[f32],
    taps: &[f32],
    first_sample_idx: usize,
    count: usize,
) -> f32 {
    let taps_len = taps.len();
    assert!(taps_len > 0);
    assert!(first_sample_idx >= taps_len - 1);
    assert!(count <= window.len() && first_sample_idx <= window.len() - count);

    const BLOCK: usize = 16;
    let mut peak_lanes = [0.0f32; BLOCK];
    let mut r = 0usize;

    while r + BLOCK <= count {
        let base = first_sample_idx + r;
        let region = &window[base + 1 - taps_len..base + BLOCK];
        let mut acc = [0.0f32; BLOCK];

        for (&tap, win) in taps.iter().zip(region.windows(BLOCK).rev()) {
            // Fixed-size array reference lets LLVM elide bounds checks and
            // auto-vectorise across the 16 independent output lanes.
            let src: &[f32; BLOCK] = win.try_into().unwrap();
            for k in 0..BLOCK {
                acc[k] += tap * src[k];
            }
        }

        for k in 0..BLOCK {
            let v = acc[k].abs();
            if v > peak_lanes[k] {
                peak_lanes[k] = v;
            }
        }
        r += BLOCK;
    }

    let mut peak = 0.0f32;
    for &v in &peak_lanes {
        if v > peak {
            peak = v;
        }
    }

    while r < count {
        let base = first_sample_idx + r;
        let region = &window[base + 1 - taps_len..=base];
        let mut acc = 0.0f32;
        for (&tap, &sample) in taps.iter().zip(region.iter().rev()) {
            acc += tap * sample;
        }
        let v = acc.abs();
        if v > peak {
            peak = v;
        }
        r += 1;
    }

    peak
}

/// Returns `max_{x in slice} |x|` (or `0.0` if empty), propagating `NaN` if any
/// element in `slice` is `NaN`.
///
/// Clearing the sign bit maps finite magnitudes onto `0 .. 0x7f80_0000`,
/// `+Infinity` onto `0x7f80_0000`, and every `NaN` strictly above `0x7f80_0000`,
/// so unsigned integer maximum is both fast (8 independent lanes) and exact for
/// `NaN` propagation.
pub fn max_abs_slice(slice: &[f32]) -> f32 {
    let mut lanes = [0u32; 8];
    let mut chunks = slice.chunks_exact(8);
    for chunk in &mut chunks {
        let chunk: &[f32; 8] = chunk.try_into().unwrap();
        for i in 0..8 {
            lanes[i] = lanes[i].max(chunk[i].to_bits() & 0x7fff_ffff);
        }
    }
    let max_bits = lanes
        .into_iter()
        .chain(chunks.remainder().iter().map(|x| x.to_bits() & 0x7fff_ffff))
        .fold(0u32, u32::max);
    f32::from_bits(max_bits)
}

// ---------------------------------------------------------------------------
// 1024-point real FFT & sparse frequency-domain L1 upper bound
// ---------------------------------------------------------------------------

pub const FFT_LEN: usize = 1024;
const HALF_FFT: usize = FFT_LEN / 2; // 512
const BINS: usize = HALF_FFT + 1; // 513
/// Relative stopband cutoff (`~-60 dB`, just above SFT3F's `-63 dB` sidelobes)
/// separating explicit passband bins from the uniform stopband `tail` bound.
const PASSBAND_CUTOFF: f64 = 1e-3;
/// Conservative slack (`1e-3 * max|x|`, >15x larger than the combined 1024-pt
/// FFT + 448-tap `f32` rounding bound `< 6.3e-5 * max|x|`).
const FFT_ROUNDING_SLACK: f32 = 1e-3;

/// Precomputed tables and scratch storage for a 1024-point forward real FFT
/// (computed via a 512-point split-complex radix-2 FFT).
///
/// [`RealFft1024::analyze`] populates `mag[0..=512]` with conjugate-folded DFT
/// magnitudes (`mag[0] = |X[0]|`, `mag[512] = |X[512]|`, and
/// `mag[k] = 2 * |X[k]|` for `1..512`) together with `sum_all = sum_k mag[k]`,
/// so for any real symmetric/general kernel `h`:
///
/// ```text
///     |(x (*) h)[n]| <= (1 / 1024) * sum_{k=0}^{512} mag[k] * |H[k]|
/// ```
pub struct RealFft1024 {
    bitrev: [u16; HALF_FFT],
    /// Stage twiddles stored at `half + j` (`1..512`) for `half = 1, 2, ..., 256`.
    tw_re: [f32; HALF_FFT],
    tw_im: [f32; HALF_FFT],
    /// Real-FFT unpack twiddles for `k = 1..256`: `cos/sin(2*pi*k / 1024)`.
    unpack_cos: [f32; HALF_FFT / 2],
    unpack_sin: [f32; HALF_FFT / 2],
    re: [f32; HALF_FFT],
    im: [f32; HALF_FFT],
    mag: [f32; BINS],
    sum_all: f32,
}

impl RealFft1024 {
    pub fn new() -> Self {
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

    /// Computes folded 1024-point DFT magnitudes of `input` (`input.len() <= 1024`,
    /// zero-padded to 1024 samples).
    pub fn analyze(&mut self, input: &[f32]) {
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

        // Stage 0 (half = 1, twiddle = 1 + 0i): pure add/sub.
        for base in (0..HALF_FFT).step_by(2) {
            let ur = self.re[base];
            let ui = self.im[base];
            let vr = self.re[base + 1];
            let vi = self.im[base + 1];
            self.re[base] = ur + vr;
            self.im[base] = ui + vi;
            self.re[base + 1] = ur - vr;
            self.im[base + 1] = ui - vi;
        }

        // Remaining stages: half = 2, 4, 8, ..., 256.  Splitting each block
        // into disjoint `lo` and `hi` slices allows clean auto-vectorisation.
        let mut half = 2usize;
        while half < HALF_FFT {
            let step = half * 2;
            let tw_r = &self.tw_re[half..step];
            let tw_i = &self.tw_im[half..step];
            for (block_re, block_im) in self
                .re
                .chunks_exact_mut(step)
                .zip(self.im.chunks_exact_mut(step))
            {
                let (lo_re, hi_re) = block_re.split_at_mut(half);
                let (lo_im, hi_im) = block_im.split_at_mut(half);
                for j in 0..half {
                    let wr = tw_r[j];
                    let wi = tw_i[j];
                    let hr = hi_re[j];
                    let hi = hi_im[j];
                    let tr = hr * wr - hi * wi;
                    let ti = hr * wi + hi * wr;
                    let ur = lo_re[j];
                    let ui = lo_im[j];
                    hi_re[j] = ur - tr;
                    hi_im[j] = ui - ti;
                    lo_re[j] = ur + tr;
                    lo_im[j] = ui + ti;
                }
            }
            half = step;
        }

        // Unpack 1024-point real spectrum magnitudes:
        // mag[0] = |X[0]|, mag[512] = |X[512]|, mag[k] = 2 * |X[k]| for 1..512.
        let dc = (self.re[0] + self.im[0]).abs();
        let nyq = (self.re[0] - self.im[0]).abs();
        self.mag[0] = dc;
        self.mag[HALF_FFT] = nyq;
        let mut sum_all = dc + nyq;

        // Center bin k = 256: 2 * |X[256]| = 2 * |Z[256]|.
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

/// Sparse representation of `|H_b[k]|` on `0..=512` for fast upper-bounding of
/// `max_n |(w (*) h_b)[n]| <= (1/1024) * sum_k mag[k] * |H_b[k]|`.
pub struct BandFreqBound {
    k_lo: usize,
    k_hi: usize,
    /// `(|H_b[k]| - tail)` for `k in k_lo..k_hi`, inflated upward so rounding
    /// can only make the upper bound more conservative.
    weights: Vec<f32>,
    /// `max_{k not in k_lo..k_hi} |H_b[k]|`, inflated upward.
    tail: f32,
}

impl BandFreqBound {
    pub fn new(taps: &[f32], fft: &mut RealFft1024) -> Self {
        assert!(taps.len() <= FFT_LEN);
        fft.analyze(taps);

        // Recover `|H_b[k]|` from `fft.mag` (undoing the factor of 2 on
        // interior bins `1..512`) and inflate conservatively by `+100 ppm + 1e-5`
        // so `f32` FFT error (`< 2e-7`) never underestimates `|H_b[k]|`.
        let mut h_mag = [0.0f64; BINS];
        for (k, slot) in h_mag.iter_mut().enumerate() {
            let unscaled = if k == 0 || k == HALF_FFT {
                fft.mag[k] as f64
            } else {
                0.5 * fft.mag[k] as f64
            };
            *slot = unscaled * 1.0001 + 1e-5;
        }

        let mut k_lo = 0usize;
        while k_lo < BINS && h_mag[k_lo] <= PASSBAND_CUTOFF {
            k_lo += 1;
        }
        let mut k_hi = BINS;
        while k_hi > k_lo && h_mag[k_hi - 1] <= PASSBAND_CUTOFF {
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

        BandFreqBound {
            k_lo,
            k_hi,
            weights,
            tail,
        }
    }

    /// Upper-bounds `fir_step_peak` on the window most recently passed to
    /// `fft.analyze` (valid for normal finite inputs `1e-12 <= max_abs_input < 1e15`),
    /// including conservative IEEE-754 `f32` rounding slack.
    #[inline]
    pub fn upper_bound(&self, fft: &RealFft1024, max_abs_input: f32) -> f32 {
        let passband = dot_slice(&fft.mag[self.k_lo..self.k_hi], &self.weights);
        (self.tail * fft.sum_all + passband) * (1.0 / FFT_LEN as f32)
            + FFT_ROUNDING_SLACK * max_abs_input
    }
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut lanes = [0.0f32; 4];
    let mut a_chunks = a.chunks_exact(4);
    let mut b_chunks = b.chunks_exact(4);
    for (ac, bc) in (&mut a_chunks).zip(&mut b_chunks) {
        let ac: &[f32; 4] = ac.try_into().unwrap();
        let bc: &[f32; 4] = bc.try_into().unwrap();
        for i in 0..4 {
            lanes[i] += ac[i] * bc[i];
        }
    }
    let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (&av, &bv) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        total += av * bv;
    }
    total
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
    fn block_step_peak_is_bit_identical_to_scalar_fir() {
        let kernel = design_band_pass(FS, 2500.0, 2808.37);
        let len = kernel.taps.len();
        let latency = kernel.latency;
        let total = 2000usize;
        let mut signal = Vec::with_capacity(total);
        for n in 0..total {
            let t = n as f64 / FS;
            let s = 0.6 * (2.0 * PI * 2650.0 * t).sin()
                + 0.25 * (2.0 * PI * 4100.0 * t + 0.3).cos()
                - 0.15 * (2.0 * PI * 630.0 * t).sin();
            signal.push(s as f32);
        }

        let mut fir = Fir::new(kernel.taps.clone());
        let mut scalar_out = Vec::with_capacity(total);
        for &x in &signal {
            scalar_out.push(fir.process(x));
        }

        let lead = len - 1;
        let mut padded = vec![0.0f32; lead + total];
        padded[lead..].copy_from_slice(&signal);

        for count in [0usize, 1, 15, 16, 17, 441] {
            let mut pos = latency;
            while pos + count <= total {
                let want = scalar_out[pos..pos + count]
                    .iter()
                    .fold(0.0f32, |acc, y| acc.max(y.abs()));
                let got = fir_step_peak(&padded, &kernel.taps, lead + pos, count);
                assert_eq!(got.to_bits(), want.to_bits(), "mismatch at count={count}, pos={pos}");
                pos += count.max(113);
            }
        }

        // Verify signed-zero, finite+NaN, all-NaN, and +-Infinity parity separately
        // so `+Infinity` cannot mask `-0.0` or `NaN` behaviour.
        let neg_zeros = vec![-0.0f32; lead + 35];
        assert_eq!(fir_step_peak(&neg_zeros, &kernel.taps, lead, 35).to_bits(), 0.0f32.to_bits());

        let all_nans = vec![f32::NAN; lead + 35];
        assert_eq!(fir_step_peak(&all_nans, &kernel.taps, lead, 35).to_bits(), 0.0f32.to_bits());

        for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut buf = padded[..lead + 64].to_vec();
            buf[lead + 19] = special;
            let mut fir_sp = Fir::new(kernel.taps.clone());
            let mut want_sp = 0.0f32;
            for (i, &x) in buf[lead..].iter().enumerate() {
                let y = fir_sp.process(x);
                if (10..45).contains(&i) {
                    want_sp = want_sp.max(y.abs());
                }
            }
            let got_sp = fir_step_peak(&buf, &kernel.taps, lead + 10, 35);
            assert_eq!(got_sp.to_bits(), want_sp.to_bits());
        }
    }

    #[test]
    fn max_abs_slice_handles_remainder_signed_zero_inf_and_nan() {
        assert_eq!(max_abs_slice(&[]).to_bits(), 0.0f32.to_bits());
        assert_eq!(max_abs_slice(&[-0.0f32; 9]).to_bits(), 0.0f32.to_bits());

        // Peak in the first 8-element chunk, then move peak into the remainder.
        let mut data = vec![0.1f32, -0.9, 0.4, -0.2, 0.7, -0.3, 0.5, -0.6, 0.2, -0.85];
        assert_eq!(max_abs_slice(&data), 0.9);
        data[9] = -0.95;
        assert_eq!(max_abs_slice(&data), 0.95);

        // `-Infinity` maps to `+Infinity`, and `NaN` in remainder dominates `Infinity`.
        data[1] = f32::NEG_INFINITY;
        assert_eq!(max_abs_slice(&data), f32::INFINITY);
        data[9] = -f32::NAN;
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
    fn band_freq_bound_upper_bounds_fir_step_peak_across_adversarial_signals() {
        let mut fft = RealFft1024::new();
        let kernel_lo = design_band_pass(FS, 2500.0, 2808.37);
        let kernel_hi = design_band_pass(FS, 7121.56, 8000.0);
        for kernel in [&kernel_lo, &kernel_hi] {
            let bound = BandFreqBound::new(&kernel.taps, &mut fft);
            let lead = 223usize;
            let step = 441usize;
            let win_len = lead + step + 224;

            // Test impulse, passband centre tone, DC, Nyquist, quarter-rate bin 256,
            // and maximum safe FFT input scale (`1e15_f32.next_down()`).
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
                let exact = fir_step_peak(sig, &kernel.taps, lead + kernel.latency, step);
                assert!(
                    ub.is_finite() && ub >= exact,
                    "upper_bound {ub} < fir_step_peak {exact} for center_hz={}",
                    kernel.center_hz
                );
            }
        }
    }
}
