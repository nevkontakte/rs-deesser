//! The de-esser itself: an `Iterator<Item = f32>` adapter that sits between
//! the file source and the file sink.
//!
//! # What the algorithm does
//!
//! This is not a compressor with attack and release times.  It works in two
//! stages, "detect events, then repair them":
//!
//! 1. **Detection.**  The band 2500..8000 Hz is split into ten logarithmically
//!    spaced sub bands.  Each sub band is isolated with a band-pass FIR whose
//!    gain at the centre frequency is exactly 1, and the peak magnitude of the
//!    filtered signal is measured over blocks of 10 ms ("steps").  A run of
//!    consecutive steps whose peak exceeds -20 dBFS is a *click*.
//!
//! 2. **Repair.**  Clicks that start in the same step form an *event*; events
//!    that overlap (after both ends are widened by the 5 ms crossfade) form a
//!    *group*.  For every event, the corresponding excerpt of the input is
//!    passed through a cascade of peaking EQ filters - one per sub band that
//!    fired - each cutting exactly as many dB as that sub band exceeded the
//!    threshold.  The difference between the filtered and the original excerpt
//!    is faded in and out with a trapezoid and added to the output.
//!
//! Because every cut is exactly the measured excess, a sibilant is pushed down
//! to the threshold and nothing else is touched.  Two caveats worth knowing:
//! the cut is exact only for material at the centre of a band (a tone halfway
//! between two centres is measured through the skirts of two detectors and
//! repaired by the skirts of two bells, so it stays a few dB above the
//! threshold), and where two events are close enough for their crossfades to
//! overlap the attenuation dips by about a dB.  Both are properties of the
//! original algorithm, and both are covered by tests at the end of this file.
//!
//! # How it stays within a fixed amount of memory
//!
//! Samples flow through a ring buffer.  The detector runs ahead of the output,
//! and a sample is only handed to the sink once no future correction can reach
//! it any more, which is decided by [`DeEsser::safe_limit`].  Two safety
//! limits that the original Nyquist plug-in did not have keep the look-ahead
//! bounded on dense material: a single run is cut after `MAX_RUN_STEPS`, and a
//! group is closed after `MAX_GROUP_SAMPLES`.  Nothing here scales with the
//! length of the input: measured peak memory of the whole program is about
//! 3 MB for a ten second file and for a ten minute file alike.
//!
//! # Block FIR evaluation and streaming equivalence
//!
//! All ten bands filter the same input stream, so recent input samples are
//! held in one shared linear sliding window ([`InputWindow`]) and each
//! 441-sample step peak is evaluated with [`crate::dsp::fir_step_peak`], which
//! vectorises across 16 consecutive output positions while keeping the exact
//! IEEE-754 `f32` left-to-right tap accumulation order (after rejecting quiet
//! and out-of-band steps via exact time-domain and 1024-point forward FFT `L1`
//! upper bounds).  Step completions are
//! replayed in ascending `(latency, band_index)` order so event grouping and
//! `safe_limit` transitions stay identical to sample-by-sample filtering.

use std::collections::VecDeque;

use crate::dsp::{
    design_band_pass, fir_step_peak, max_abs_slice, BandFreqBound, BandPassKernel, PeakingDesign,
    RealFft1024, FFT_LEN,
};
use crate::ring::SampleRing;

// ---------------------------------------------------------------------------
// Fixed configuration
// ---------------------------------------------------------------------------

/// The only sample rate this program supports.
pub const SAMPLE_RATE: f64 = 44_100.0;

/// Lower edge of the analysed frequency range, in Hz.
const DETECT_LOW_HZ: f64 = 2500.0;
/// Upper edge of the analysed frequency range, in Hz.
const DETECT_HIGH_HZ: f64 = 8000.0;
/// Number of sub bands the range is split into.
const BAND_COUNT: usize = 10;
/// Absolute detection threshold, in dBFS.
const THRESHOLD_DB: f64 = -20.0;
/// Detector block length, in milliseconds.
const STEP_MS: f64 = 10.0;
/// Length of the fade in and fade out of every correction, in milliseconds.
const CROSSFADE_MS: f64 = 5.0;

// --- limits that bound look-ahead, memory and CPU (not in the original) ----

/// Longest run of consecutive loud steps that is treated as one click (1 s).
/// A longer stretch is simply split into several clicks, which also makes the
/// gain follow the signal a little more closely.
const MAX_RUN_STEPS: u32 = 100;
/// Longest chain of overlapping events that is repaired as one unit (2 s).
const MAX_GROUP_SAMPLES: u64 = 2 * 44_100;
/// Ring buffer capacity (`2^18 = 262,144` samples, ~5.94 s).  Power of two so
/// `SampleRing` indexes slots with a bitmask; exceeds `MAX_GROUP_SAMPLES` plus
/// the detector look-ahead by a wide margin (see `push_ring_up_to`).
const RING_CAPACITY: usize = 1 << 18;
/// Number of completed steps accumulated in [`InputWindow`] before shifting
/// old history down.
const DET_COMPACT_STEPS: usize = 16;
/// Conservative slack added to `max_b ||taps_b||_1` (~1.532) to exceed the
/// worst-case 448-tap `f32` dot-product rounding error (`< 4.2e-5`) by >20x.
const L1_ROUNDING_SLACK: f64 = 1e-3;
/// Inputs at or above `1e15` skip the `f32` FFT pre-screener to avoid
/// `xr^2 + xi^2` / butterfly overflow to `Infinity`/`NaN` (`NaN` and
/// `+Infinity` also fail `< FFT_MAX_SAFE_INPUT`).
const FFT_MAX_SAFE_INPUT: f32 = 1e15;

// ---------------------------------------------------------------------------
// Filter bank layout
// ---------------------------------------------------------------------------

/// Everything that is decided about one sub band before any audio is seen.
pub struct BandDesign {
    pub low_hz: f64,
    pub high_hz: f64,
    /// Band-pass filter used to detect activity in this band.
    pub kernel: BandPassKernel,
    /// Centre frequency of the peaking filter used to repair this band.
    ///
    /// The detector uses the arithmetic centre of the band, the repair uses
    /// the geometric one; that is how the original plug-in does it, and the
    /// difference (a few Hz) is inaudible.
    pub eq_center_hz: f64,
    /// Width of the peaking filter, in octaves.  It equals the width of the
    /// band, so cascading neighbouring bands adds up to a smooth curve.
    pub eq_bandwidth_octaves: f64,
}

/// Designs the whole filter bank: `BAND_COUNT` logarithmically spaced bands
/// between `DETECT_LOW_HZ` and `DETECT_HIGH_HZ`.
///
/// The `N+1` band edges are `low * ratio^i` with `ratio = (high/low)^(1/N)`,
/// so every band spans the same number of octaves.
pub fn design_bands() -> Vec<BandDesign> {
    let ratio = (DETECT_HIGH_HZ / DETECT_LOW_HZ).powf(1.0 / BAND_COUNT as f64);
    let edges: Vec<f64> = (0..=BAND_COUNT)
        .map(|i| DETECT_LOW_HZ * ratio.powi(i as i32))
        .collect();

    (0..BAND_COUNT)
        .map(|i| {
            let (low_hz, high_hz) = (edges[i], edges[i + 1]);
            BandDesign {
                low_hz,
                high_hz,
                kernel: design_band_pass(SAMPLE_RATE, low_hz, high_hz),
                eq_center_hz: (low_hz * high_hz).sqrt(),
                eq_bandwidth_octaves: (high_hz / low_hz).log2(),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Detector state
// ---------------------------------------------------------------------------

/// A run of consecutive steps above the threshold, in one sub band.
#[derive(Clone, Copy)]
struct Run {
    start_step: u64,
    steps: u32,
    /// Largest step peak seen so far, as a linear amplitude.
    peak: f32,
}

/// One detected event: all the clicks that start in the same step.
///
/// The per band results are kept in a fixed size array instead of a list, so
/// an event needs no allocation and the bands are naturally ordered by
/// increasing frequency - the order in which the repair filters are applied.
#[derive(Clone, Copy)]
struct Event {
    start_step: u64,
    /// Length of the event in steps: the longest of the runs that formed it.
    steps: u32,
    /// `peak / threshold` per band, or 0.0 for bands that did not fire.
    ratios: [f32; BAND_COUNT],
}

/// Everything that belongs to one sub band.
struct Band {
    taps: Vec<f32>,
    /// Sparse 1024-point DFT magnitude upper bound for `taps`.
    bound: BandFreqBound,
    /// Group delay of `taps`, in samples (`taps.len() / 2`).
    latency: usize,
    /// Peaking EQ parameters used to repair this band.
    eq: PeakingDesign,

    // --- detection state ---
    /// Number of steps completed by this band so far.
    steps_done: u64,
    /// Run of loud steps currently open, if any.
    run: Option<Run>,
}

impl Band {
    /// Threshold comparison and run bookkeeping for one envelope value.
    #[inline]
    fn close_step(&mut self, index: u64, envelope: f32, threshold: f32) -> Option<Run> {
        if envelope <= threshold {
            // Quiet step: whatever run was open ends here.
            return self.run.take();
        }

        match &mut self.run {
            None => {
                self.run = Some(Run {
                    start_step: index,
                    steps: 1,
                    peak: envelope,
                })
            }
            Some(run) => {
                run.steps += 1;
                run.peak = run.peak.max(envelope);
            }
        }

        // Enforce the length limit.  Note that the current step has already
        // been counted, so the next loud step simply opens a new run - no step
        // is skipped and no time is lost.
        if self.run.is_some_and(|run| run.steps >= MAX_RUN_STEPS) {
            return self.run.take();
        }
        None
    }
}

/// Shared linear sliding window of recent input samples used by all ten band
/// detectors.
///
/// Because each band-pass kernel is symmetric, its output at index `n`
/// describes input position `n - latency` (the first `latency` outputs are
/// warm-up).  Real input sample `x[idx]` is stored at
/// `buf[(idx + lead_history) - base_step * step]`, preceded by `lead_history`
/// leading zeros at the start of the stream and followed by zero padding once
/// `inner` reaches EOF.
struct InputWindow<I> {
    inner: I,
    buf: Vec<f32>,
    base_step: u64,
    step: usize,
    lead_history: usize,
    step_window_len: usize,
    total_read: u64,
    eof_seen: bool,
}

impl<I: Iterator<Item = f32>> InputWindow<I> {
    fn new(inner: I, step: usize, lead_history: usize, max_latency: usize) -> Self {
        let step_window_len = lead_history + step + max_latency;
        let mut buf = Vec::with_capacity(DET_COMPACT_STEPS * step + step_window_len);
        buf.resize(lead_history, 0.0);
        InputWindow {
            inner,
            buf,
            base_step: 0,
            step,
            lead_history,
            step_window_len,
            total_read: 0,
            eof_seen: false,
        }
    }

    /// Ensures `buf` holds the full `step_window_len` window for `step_index`
    /// (compacting old history every `DET_COMPACT_STEPS` steps) and returns
    /// that window slice.
    fn ensure_step(&mut self, step_index: u64) -> &[f32] {
        let mut local_step = (step_index - self.base_step) as usize;
        if local_step >= DET_COMPACT_STEPS {
            let drop_samples = local_step * self.step;
            let new_len = self.buf.len() - drop_samples;
            self.buf.copy_within(drop_samples.., 0);
            self.buf.truncate(new_len);
            self.base_step = step_index;
            local_step = 0;
        }

        let offset = local_step * self.step;
        let target_len = offset + self.step_window_len;
        let old_len = self.buf.len();
        if old_len < target_len {
            self.buf.resize(target_len, 0.0);
            if !self.eof_seen {
                for slot in &mut self.buf[old_len..target_len] {
                    match self.inner.next() {
                        Some(sample) => {
                            *slot = sample;
                            self.total_read += 1;
                        }
                        None => {
                            self.eof_seen = true;
                            break;
                        }
                    }
                }
            }
        }
        &self.buf[offset..target_len]
    }

    #[inline]
    fn step_slice(&self, step_index: u64) -> &[f32] {
        let offset = (step_index - self.base_step) as usize * self.step;
        &self.buf[offset..offset + self.step_window_len]
    }

    /// Returns the slice of real input samples `start..end` (`<= total_read`).
    #[inline]
    fn real_samples(&self, start: u64, end: u64) -> &[f32] {
        let base_sample = self.base_step * self.step as u64;
        debug_assert!(start <= end && end <= self.total_read);
        debug_assert!(start + self.lead_history as u64 >= base_sample);
        let offset = (start + self.lead_history as u64 - base_sample) as usize;
        let len = (end - start) as usize;
        &self.buf[offset..offset + len]
    }
}

// ---------------------------------------------------------------------------
// The filter
// ---------------------------------------------------------------------------

/// De-esser as an iterator adapter.  See the module documentation.
pub struct DeEsser<I> {
    /// Sliding window over the upstream sample iterator.
    window: InputWindow<I>,

    bands: Vec<Band>,
    /// Band indices sorted by `(latency, band_index)` so step completions are
    /// replayed in the exact sample order of sample-by-sample filtering.
    latency_order: [usize; BAND_COUNT],
    /// Detection threshold as a linear amplitude (10^(-20/20) = 0.1).
    threshold: f32,
    /// `max_b sum_m |taps_b[m]| + L1_ROUNDING_SLACK` for fast quiet-step skipping.
    max_l1_with_margin: f32,
    /// Detector block length in samples (441).
    step: u64,
    /// Crossfade length in samples (220).
    crossfade: u64,

    /// Step currently being replayed through the 10 band checkpoints.
    current_step: u64,
    /// Next position in `latency_order` (`0..BAND_COUNT`) to replay for `current_step`.
    next_order_pos: usize,
    /// Precomputed envelope per band (`0.0` when proven `<= threshold`) for `current_step`.
    step_envelopes: [f32; BAND_COUNT],
    /// Shared 1024-point forward real FFT scratch used to pre-screen loud steps.
    fft: RealFft1024,

    /// Audio that has been read but not yet handed to the sink.  The repair
    /// stage writes its corrections directly into this buffer.
    ring: SampleRing,
    /// Absolute index of the next sample to be returned by `next`.
    emit_index: u64,
    /// Cached `compute_safe_limit()`, refreshed after every checkpoint and in
    /// `finish_stream`.
    safe_limit: u64,

    /// Detected events that are not part of a closed group yet, ordered by
    /// `start_step`.
    events: VecDeque<Event>,
    /// Events of the group currently being collected.
    group: Vec<Event>,
    /// Sample range covered by `group`, including crossfades.
    group_start: u64,
    group_end: u64,

    /// Scratch buffers for the repair stage, allocated once.
    excerpt: Vec<f32>,
    filtered: Vec<f32>,

    /// The upstream iterator is exhausted and the tail has been flushed.
    input_done: bool,
}

impl<I: Iterator<Item = f32>> DeEsser<I> {
    pub fn new(inner: I) -> Self {
        let step = (SAMPLE_RATE * STEP_MS / 1000.0).floor() as u64;
        let crossfade = (SAMPLE_RATE * CROSSFADE_MS / 1000.0).round() as u64;
        let threshold = 10f64.powf(THRESHOLD_DB / 20.0) as f32;

        let mut lead_history = 0usize;
        let mut max_latency = 0usize;
        let mut max_l1 = 0.0f64;
        let mut fft = RealFft1024::new();

        let bands: Vec<Band> = design_bands()
            .into_iter()
            .map(|design| {
                let taps = design.kernel.taps;
                let latency = design.kernel.latency;
                let l1: f64 = taps.iter().map(|&t| (t as f64).abs()).sum();
                max_l1 = max_l1.max(l1);
                lead_history = lead_history.max(taps.len() - 1 - latency);
                max_latency = max_latency.max(latency);
                let bound = BandFreqBound::new(&taps, &mut fft);
                Band {
                    taps,
                    bound,
                    latency,
                    eq: PeakingDesign::new(
                        SAMPLE_RATE,
                        design.eq_center_hz,
                        design.eq_bandwidth_octaves,
                    ),
                    steps_done: 0,
                    run: None,
                }
            })
            .collect();

        let mut latency_order = [0usize; BAND_COUNT];
        for (i, slot) in latency_order.iter_mut().enumerate() {
            *slot = i;
        }
        latency_order.sort_by_key(|&b| (bands[b].latency, b));

        let step_usize = step as usize;
        // Ensures every band finishes step `s` (`(s + 1) * step + latency_b`)
        // strictly before any band finishes step `s + 1`.
        assert!(max_latency < step_usize);
        assert!(lead_history + step_usize + max_latency <= FFT_LEN);

        // Longest excerpt the repair stage can ever be asked to filter.
        let max_excerpt = (MAX_RUN_STEPS as u64 * step + 2 * crossfade) as usize;

        DeEsser {
            window: InputWindow::new(inner, step_usize, lead_history, max_latency),
            bands,
            latency_order,
            threshold,
            max_l1_with_margin: (max_l1 + L1_ROUNDING_SLACK) as f32,
            step,
            crossfade,
            current_step: 0,
            next_order_pos: 0,
            step_envelopes: [0.0; BAND_COUNT],
            fft,
            ring: SampleRing::new(RING_CAPACITY),
            emit_index: 0,
            safe_limit: 0,
            events: VecDeque::new(),
            group: Vec::new(),
            group_start: 0,
            group_end: 0,
            excerpt: Vec::with_capacity(max_excerpt),
            filtered: Vec::with_capacity(max_excerpt),
            input_done: false,
        }
    }

    // -- detection ---------------------------------------------------------

    /// Advances to the next band-step checkpoint, or finishes the stream if
    /// EOF arrives before that checkpoint.
    fn advance_to_next_checkpoint(&mut self) {
        if self.next_order_pos == 0 {
            self.window.ensure_step(self.current_step);
            if self.window.eof_seen
                && (self.current_step + 1) * self.step > self.window.total_read
            {
                // Fewer than `step` real samples remain at the tail of the
                // file, so no further step can complete even after zero-padding.
                self.push_ring_up_to(self.window.total_read);
                self.finish_stream();
                return;
            }
            self.step_envelopes = self.compute_step_envelopes(self.current_step);
        }

        let first_band = self.latency_order[self.next_order_pos];
        let checkpoint_latency = self.bands[first_band].latency;
        let target_write = (self.current_step + 1) * self.step + checkpoint_latency as u64;

        if self.window.eof_seen && target_write > self.window.total_read {
            // Upstream ended inside the filter look-ahead for `current_step`:
            // push the remaining real samples and flush via zero-padding.
            self.push_ring_up_to(self.window.total_read);
            self.finish_stream();
            return;
        }

        self.push_ring_up_to(target_write);

        // Close `current_step` for every band sharing this exact latency, in
        // ascending band index order.
        let step_index = self.current_step;
        let threshold = self.threshold;
        let mut finished: [Option<Run>; BAND_COUNT] = [None; BAND_COUNT];

        while self.next_order_pos < BAND_COUNT {
            let b = self.latency_order[self.next_order_pos];
            if self.bands[b].latency != checkpoint_latency {
                break;
            }
            self.bands[b].steps_done = step_index + 1;
            finished[b] = self.bands[b].close_step(step_index, self.step_envelopes[b], threshold);
            self.next_order_pos += 1;
        }

        for (band_index, run) in finished.into_iter().enumerate() {
            if let Some(run) = run {
                self.record_click(band_index, run);
            }
        }

        if self.next_order_pos == BAND_COUNT {
            self.current_step += 1;
            self.next_order_pos = 0;
        }

        // A step boundary was just crossed, so events/groups may now be final.
        self.advance_grouping();
        self.safe_limit = self.compute_safe_limit();
    }

    /// Computes all ten band envelopes for `step_index` (whose window was just
    /// prepared by `InputWindow::ensure_step`), returning `0.0` for steps
    /// proven `<= threshold` (`Band::close_step` only tests `envelope <= threshold`).
    fn compute_step_envelopes(&mut self, step_index: u64) -> [f32; BAND_COUNT] {
        let lead = self.window.lead_history;
        let seg = self.window.step_slice(step_index);

        // Holder's inequality (`|taps . x| <= ||taps||_1 * max|x|`).  Ordered
        // `<=` evaluates to `false` on `NaN` and `+Infinity`, falling through.
        let mx = max_abs_slice(seg);
        if mx * self.max_l1_with_margin <= self.threshold {
            return [0.0; BAND_COUNT];
        }
        let step_usize = self.step as usize;
        let threshold = self.threshold;
        let mut envelopes = [0.0f32; BAND_COUNT];

        if mx < FFT_MAX_SAFE_INPUT {
            self.fft.analyze(seg);
            for (b, band) in self.bands.iter().enumerate() {
                if !(band.bound.upper_bound(&self.fft, mx) <= threshold) {
                    envelopes[b] = fir_step_peak(seg, &band.taps, lead + band.latency, step_usize);
                }
            }
            return envelopes;
        }

        for (b, band) in self.bands.iter().enumerate() {
            envelopes[b] = fir_step_peak(seg, &band.taps, lead + band.latency, step_usize);
        }

        envelopes
    }

    /// Pushes real input samples already buffered in `self.window` into
    /// `self.ring` up to absolute index `target_write`.
    fn push_ring_up_to(&mut self, target_write: u64) {
        let current_write = self.ring.write_index();
        if target_write <= current_write {
            return;
        }
        // The ring must never overwrite a sample that has not been emitted yet.
        // The distance between the write position and the output position is
        // bounded by the detector look-ahead plus MAX_GROUP_SAMPLES, which is
        // well below RING_CAPACITY; if this ever fires, those limits and the
        // capacity have drifted apart.
        assert!(
            target_write - self.emit_index <= self.ring.capacity() as u64,
            "ring buffer overflow: look-ahead exceeded RING_CAPACITY"
        );

        self.ring.push_slice(self.window.real_samples(current_write, target_write));
    }

    /// Merges a finished run into the event that starts at the same step.
    fn record_click(&mut self, band_index: usize, run: Run) {
        let ratio = run.peak / self.threshold;

        // Runs finish out of order (bands have different filter delays and
        // different run lengths), so the queue is kept sorted by start step.
        // Searching from the back is cheap because a new click almost always
        // belongs to one of the most recent events.
        let mut position = self.events.len();
        while position > 0 && self.events[position - 1].start_step > run.start_step {
            position -= 1;
        }

        if position > 0 && self.events[position - 1].start_step == run.start_step {
            let event = &mut self.events[position - 1];
            event.steps = event.steps.max(run.steps);
            event.ratios[band_index] = event.ratios[band_index].max(ratio);
        } else {
            let mut event = Event {
                start_step: run.start_step,
                steps: run.steps,
                ratios: [0.0; BAND_COUNT],
            };
            event.ratios[band_index] = ratio;
            self.events.insert(position, event);
        }
    }

    /// Number of steps that *every* band has finished.  Bands with a longer
    /// filter lag behind, so this is the position of the slowest one.
    fn detector_steps_done(&self) -> u64 {
        self.bands
            .iter()
            .map(|band| band.steps_done)
            .min()
            .unwrap_or(0)
    }

    /// Earliest sample that a correction which does not exist yet could still
    /// touch.  Everything before it is final.
    fn earliest_future_correction(&self) -> u64 {
        // A brand new run could start at the first step nobody has processed.
        let mut earliest = self.detector_steps_done() * self.step;

        // Runs that are already open start earlier than that.
        for band in &self.bands {
            if let Some(run) = band.run {
                earliest = earliest.min(run.start_step * self.step);
            }
        }

        // So do events that are waiting to be finalised (the queue is sorted,
        // so the front is the earliest).
        if let Some(event) = self.events.front() {
            earliest = earliest.min(event.start_step * self.step);
        }

        earliest.saturating_sub(self.crossfade)
    }

    /// An event is final when no band can still add a click to it: all bands
    /// have processed its starting step, and none of them has a run open that
    /// started there.
    fn event_is_final(&self, event: &Event) -> bool {
        if self.detector_steps_done() <= event.start_step {
            return false;
        }
        !self
            .bands
            .iter()
            .any(|band| band.run.is_some_and(|run| run.start_step == event.start_step))
    }

    /// Sample range covered by an event, including the crossfades.
    fn event_span(&self, event: &Event) -> (u64, u64) {
        let start_sample = event.start_step * self.step;
        let start = start_sample.saturating_sub(self.crossfade);
        let end = start_sample + event.steps as u64 * self.step + self.crossfade;
        (start, end)
    }

    // -- grouping ----------------------------------------------------------

    /// Moves finalised events into the current group and repairs the group as
    /// soon as it is certain that nothing else can join it.
    fn advance_grouping(&mut self) {
        while let Some(&event) = self.events.front() {
            if !self.event_is_final(&event) {
                break;
            }
            self.events.pop_front();
            self.add_to_group(event);
        }

        if !self.group.is_empty() && self.earliest_future_correction() >= self.group_end {
            self.repair_group();
        }
    }

    fn add_to_group(&mut self, event: Event) {
        let (start, end) = self.event_span(&event);

        if self.group.is_empty() {
            self.group_start = start;
            self.group_end = end;
            self.group.push(event);
            return;
        }

        let overlaps = start < self.group_end;
        let extended_end = self.group_end.max(end);
        if overlaps && extended_end - self.group_start <= MAX_GROUP_SAMPLES {
            self.group_end = extended_end;
            self.group.push(event);
        } else {
            // Either there is a gap, or the chain has grown too long to be
            // repaired as one unit.  Close it and start a new one.
            self.repair_group();
            self.group_start = start;
            self.group_end = end;
            self.group.push(event);
        }
    }

    // -- repair ------------------------------------------------------------

    /// Applies the corrections of all events of the current group to the ring
    /// buffer, then clears the group.
    ///
    /// Events are processed in time order and the correction is written back
    /// into the ring, so an event that overlaps an earlier one automatically
    /// sees the already corrected signal - which is what the original does.
    /// The detector has long since read these samples, so modifying them does
    /// not feed back into detection.
    fn repair_group(&mut self) {
        // Destructuring gives us disjoint borrows of the fields we touch.
        let DeEsser {
            ring,
            bands,
            group,
            excerpt,
            filtered,
            step,
            crossfade,
            ..
        } = self;
        let (step, crossfade) = (*step, *crossfade);

        for event in group.iter() {
            let start_sample = event.start_step * step;
            let start = start_sample
                .saturating_sub(crossfade)
                .max(ring.oldest_index());
            // The tail of the last event can reach past the end of the file.
            let end = (start_sample + event.steps as u64 * step + crossfade)
                .min(ring.write_index());
            if end <= start {
                continue;
            }
            let length = (end - start) as usize;

            let (head, tail) = ring.slices(start, length);
            excerpt.clear();
            excerpt.extend_from_slice(head);
            excerpt.extend_from_slice(tail);
            filtered.clear();
            filtered.extend_from_slice(excerpt);

            // Cascade of peaking filters, from the lowest band upwards.
            for (band_index, band) in bands.iter().enumerate() {
                let ratio = event.ratios[band_index];
                if ratio <= 0.0 {
                    continue; // this band did not fire
                }
                // Cut exactly the excess: a peak that was 6 dB above the
                // threshold gets -6 dB.
                let gain_db = -20.0 * (ratio as f64).log10();
                band.eq.biquad(gain_db).process_in_place(filtered);
            }

            // Fade the correction in and out so that it cannot click.
            apply_trapezoid_correction(ring, start, filtered, excerpt, crossfade as usize);
        }

        group.clear();
    }

    // -- output ------------------------------------------------------------

    /// Absolute index up to which samples are final and may be handed to the
    /// sink.
    fn compute_safe_limit(&self) -> u64 {
        if self.input_done {
            // Everything has been detected and repaired already.
            return self.ring.write_index();
        }

        let mut limit = self.earliest_future_correction();
        if !self.group.is_empty() {
            // A group that is still collecting events will be rewritten from
            // its start, so nothing from there on may leave yet.
            limit = limit.min(self.group_start);
        }
        limit.min(self.ring.write_index())
    }

    /// Called once the upstream iterator is exhausted and all real input
    /// samples are in `ring`.
    fn finish_stream(&mut self) {
        // The band-pass filters still hold `latency` samples worth of signal.
        // Because `InputWindow` pads past EOF with zeros, `step_envelopes` for
        // the last full step (`total_steps - 1`) already reflects feeding
        // `latency` zeros into each filter, analysing the tail of the file
        // exactly as if the signal continued with silence.
        let total_steps = self.window.total_read / self.step;
        let threshold = self.threshold;

        if self.current_step < total_steps {
            debug_assert_eq!(self.current_step + 1, total_steps);
            let step_index = self.current_step;
            for index in 0..BAND_COUNT {
                if self.bands[index].steps_done < total_steps {
                    self.bands[index].steps_done = total_steps;
                    if let Some(run) = self.bands[index].close_step(
                        step_index,
                        self.step_envelopes[index],
                        threshold,
                    ) {
                        self.record_click(index, run);
                    }
                }
            }
        }

        // Close runs that are still open at the end of the file.
        for index in 0..BAND_COUNT {
            if let Some(run) = self.bands[index].run.take() {
                self.record_click(index, run);
            }
        }

        // No more clicks can appear, so every queued event is final.
        while let Some(event) = self.events.pop_front() {
            self.add_to_group(event);
        }
        if !self.group.is_empty() {
            self.repair_group();
        }

        self.input_done = true;
        self.safe_limit = self.compute_safe_limit();
    }
}

impl<I: Iterator<Item = f32>> Iterator for DeEsser<I> {
    type Item = f32;

    #[inline]
    fn next(&mut self) -> Option<f32> {
        loop {
            debug_assert_eq!(self.safe_limit, self.compute_safe_limit());
            // 1. Hand out a sample that can no longer be modified.
            if self.emit_index < self.safe_limit {
                let sample = self.ring.get(self.emit_index);
                self.emit_index += 1;
                return Some(sample);
            }

            // 2. Nothing is ready: advance to the next band-step checkpoint.
            if self.input_done {
                return None;
            }
            self.advance_to_next_checkpoint();
        }
    }
}

/// Blends `filtered - excerpt` into `ring` at `start..start + length` with a
/// trapezoidal fade.
///
/// Rises linearly from 0 to 1 over the first `ramp` samples, stays at 1 across
/// the middle body (added directly over contiguous ring slices without
/// per-sample branches), and falls back to 0 over the last `ramp` samples.
/// With `ramp == 0` (or `length <= 2 * ramp`) it is a plain rectangle.
fn apply_trapezoid_correction(
    ring: &mut SampleRing,
    start: u64,
    filtered: &[f32],
    excerpt: &[f32],
    ramp: usize,
) {
    let length = filtered.len();
    debug_assert_eq!(length, excerpt.len());
    let add_unity_span = |ring: &mut SampleRing, span_start: u64, f: &[f32], e: &[f32]| {
        let (head, tail) = ring.slices_mut(span_start, f.len());
        let split = head.len();
        for ((dst, &fv), &ev) in head.iter_mut().zip(&f[..split]).zip(&e[..split]) {
            *dst += fv - ev;
        }
        for ((dst, &fv), &ev) in tail.iter_mut().zip(&f[split..]).zip(&e[split..]) {
            *dst += fv - ev;
        }
    };

    if ramp == 0 || length <= 2 * ramp {
        add_unity_span(ring, start, filtered, excerpt);
        return;
    }

    let ramp_f32 = ramp as f32;
    for offset in 0..=ramp {
        let fade = offset as f32 / ramp_f32;
        ring.add(start + offset as u64, (filtered[offset] - excerpt[offset]) * fade);
    }

    let mid_start = ramp + 1;
    let mid_end = length - ramp;
    if mid_start < mid_end {
        add_unity_span(
            ring,
            start + mid_start as u64,
            &filtered[mid_start..mid_end],
            &excerpt[mid_start..mid_end],
        );
    }

    for offset in mid_end..length {
        let fade = (length - offset) as f32 / ramp_f32;
        ring.add(start + offset as u64, (filtered[offset] - excerpt[offset]) * fade);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::FilterExt;
    use std::f64::consts::PI;

    fn sine(freq: f64, amplitude: f64, length: usize) -> Vec<f32> {
        (0..length)
            .map(|n| (amplitude * (2.0 * PI * freq * n as f64 / SAMPLE_RATE).sin()) as f32)
            .collect()
    }

    fn peak(samples: &[f32]) -> f32 {
        samples.iter().fold(0.0f32, |acc, s| acc.max(s.abs()))
    }

    /// Applies a raised cosine fade to both ends of a buffer.
    ///
    /// A tone that starts abruptly is a click: its energy is spread over all
    /// bands, so neighbouring detectors fire as well and add their own cuts.
    /// That is correct behaviour, but it gets in the way when the point of the
    /// test is the steady state, hence the smooth edges.
    fn fade_edges(samples: &mut [f32], ramp: usize) {
        let length = samples.len();
        for index in 0..ramp.min(length / 2) {
            let gain = 0.5 - 0.5 * (PI * index as f64 / ramp as f64).cos();
            samples[index] *= gain as f32;
            samples[length - 1 - index] *= gain as f32;
        }
    }

    #[test]
    fn quiet_signal_passes_through_unchanged() {
        // Well below the -20 dB threshold: nothing should be detected, so the
        // output must be bit identical to the input.
        let input = sine(4000.0, 0.02, 44_100);
        let output: Vec<f32> = input.iter().copied().deesser().collect();
        assert_eq!(input, output);
    }

    #[test]
    fn signal_outside_the_detection_range_passes_through_unchanged() {
        // 400 Hz at full scale: loud, but nowhere near the analysed band.
        let input = sine(400.0, 0.9, 44_100);
        let output: Vec<f32> = input.iter().copied().deesser().collect();
        assert_eq!(input, output);
    }

    #[test]
    fn length_is_preserved() {
        // Whatever happens inside, the filter must return exactly as many
        // samples as it was given - including for inputs shorter than one
        // detector step or one filter kernel.
        for length in [0usize, 1, 100, 441, 1000, 44_100, 100_000] {
            let count = sine(4000.0, 0.5, length).into_iter().deesser().count();
            assert_eq!(count, length, "input of {length} samples");
        }
    }

    #[test]
    fn band_layout_matches_the_specification() {
        // Cross-check against the table in DEESSER.md section 13.1.
        let bands = design_bands();
        assert_eq!(bands.len(), 10);

        let first = &bands[0];
        assert!((first.low_hz - 2500.00).abs() < 0.01);
        assert!((first.high_hz - 2808.37).abs() < 0.01);
        assert_eq!(first.kernel.periods, 27);
        assert_eq!(first.kernel.taps.len(), 448);
        assert_eq!(first.kernel.latency, 224);
        assert!((first.eq_center_hz - 2649.70).abs() < 0.01);
        assert!((first.eq_bandwidth_octaves - 0.16781).abs() < 0.0001);

        let last = &bands[9];
        assert!((last.low_hz - 7121.56).abs() < 0.01);
        assert!((last.high_hz - 8000.00).abs() < 0.01);
        assert_eq!(last.kernel.periods, 27);
        assert_eq!(last.kernel.taps.len(), 157);
        assert_eq!(last.kernel.latency, 78);
        assert!((last.eq_center_hz - 7548.01).abs() < 0.01);

        // Every band must be designed for the same number of cycles: with
        // logarithmic spacing the filter bank has constant Q.
        assert!(bands.iter().all(|band| band.kernel.periods == 27));
    }

    /// Detection centre of band 5 (3981.07 .. 4472.14 Hz).  A tone here is
    /// measured by exactly one band, at that band's unity gain point.
    const BAND5_CENTER_HZ: f64 = 4226.60;

    #[test]
    fn loud_tone_at_a_band_centre_is_pushed_down_to_the_threshold() {
        // Half a second of tone: short enough to stay one single run, so the
        // whole thing is corrected by one event.  0.5 is about -6 dBFS, i.e.
        // 14 dB above the -20 dB threshold, and the correction should land the
        // steady state exactly on the threshold.
        let mut input = vec![0.0f32; 44_100];
        let mut tone = sine(BAND5_CENTER_HZ, 0.5, 22_050);
        fade_edges(&mut tone, 2205);
        input[11_000..11_000 + tone.len()].copy_from_slice(&tone);

        let output: Vec<f32> = input.iter().copied().deesser().collect();
        assert_eq!(output.len(), input.len());

        // Skip the fades at both ends of the correction.
        let measured_db = 20.0 * (peak(&output[13_000..31_000]) as f64).log10();
        assert!(
            (measured_db - THRESHOLD_DB).abs() < 0.5,
            "expected about {THRESHOLD_DB} dB, measured {measured_db} dB"
        );
    }

    #[test]
    fn sustained_tone_stays_close_to_the_threshold() {
        // A tone that never stops is split into several events, because a run
        // is cut after MAX_RUN_STEPS.  Neighbouring events overlap by two
        // crossfades and the later one is computed on top of the correction of
        // the earlier one, so the attenuation dips slightly at every seam.
        // The same happens in the original plug-in whenever two events are
        // close together; it stays around a dB and is not audible on speech,
        // but it means "exactly the threshold" only holds per event.
        let input = sine(BAND5_CENTER_HZ, 0.5, 3 * 44_100);
        let output: Vec<f32> = input.iter().copied().deesser().collect();

        let measured_db = 20.0 * (peak(&output[44_100..2 * 44_100]) as f64).log10();
        assert!(
            (measured_db - THRESHOLD_DB).abs() < 2.0,
            "expected roughly {THRESHOLD_DB} dB, measured {measured_db} dB"
        );
    }

    #[test]
    fn loud_tone_between_two_band_centres_is_only_partly_reduced() {
        // This documents a property of the algorithm rather than a bug: the
        // cut is exact only at the centre of a band.  A tone sitting between
        // two centres is measured through the skirts of two detectors (so the
        // measured excess is smaller than the real one) and repaired by the
        // skirts of two bells, so it ends up above the threshold.
        let input = sine(4000.0, 0.5, 3 * 44_100);
        let output: Vec<f32> = input.iter().copied().deesser().collect();

        let measured_db = 20.0 * (peak(&output[44_100..2 * 44_100]) as f64).log10();
        assert!(
            measured_db < -14.0,
            "expected a clear reduction, measured {measured_db} dB"
        );
        assert!(
            measured_db > THRESHOLD_DB,
            "cannot go below the threshold, measured {measured_db} dB"
        );
    }

    #[test]
    fn a_short_burst_is_attenuated_and_its_surroundings_are_not() {
        // 100 ms of a loud tone in the middle of an otherwise silent file.
        let mut input = vec![0.0f32; 44_100];
        let burst = sine(BAND5_CENTER_HZ, 0.6, 4410);
        input[20_000..20_000 + burst.len()].copy_from_slice(&burst);

        let output: Vec<f32> = input.iter().copied().deesser().collect();
        assert_eq!(output.len(), input.len());

        // The body of the burst is pushed down to the threshold.  The first
        // and last few hundred samples are skipped: that is where the
        // correction fades in and out.
        let body = 21_000..23_400;
        let before = peak(&input[body.clone()]);
        let after = peak(&output[body]);
        assert!(
            after < before * 0.25,
            "burst was not attenuated: {before} -> {after}"
        );

        // ... and the silence around it is untouched.
        assert_eq!(&output[..19_000], &input[..19_000]);
        assert_eq!(&output[26_000..], &input[26_000..]);
    }

    /// Baseline sample-by-sample reference implementation using [`crate::dsp::Fir`],
    /// matching the original pre-optimisation streaming order (including
    /// staggered per-band latencies and zero-padded EOF tail flushing).
    fn reference_deesser_sample_by_sample(input: &[f32]) -> Vec<f32> {
        use crate::dsp::Fir;

        struct RefBand {
            fir: Fir,
            latency: usize,
            eq: PeakingDesign,
            warmup: usize,
            peak: f32,
            filled: u64,
            steps_done: u64,
            run: Option<Run>,
        }

        impl RefBand {
            fn close_step(&mut self, index: u64, envelope: f32, threshold: f32) -> Option<Run> {
                if envelope <= threshold {
                    return self.run.take();
                }
                match &mut self.run {
                    None => {
                        self.run = Some(Run {
                            start_step: index,
                            steps: 1,
                            peak: envelope,
                        });
                    }
                    Some(run) => {
                        run.steps += 1;
                        run.peak = run.peak.max(envelope);
                    }
                }
                if self.run.is_some_and(|run| run.steps >= MAX_RUN_STEPS) {
                    return self.run.take();
                }
                None
            }

            fn accept(&mut self, sample: f32, step: u64, threshold: f32) -> (bool, Option<Run>) {
                if self.warmup > 0 {
                    self.warmup -= 1;
                    return (false, None);
                }
                self.peak = self.peak.max(sample.abs());
                self.filled += 1;
                if self.filled < step {
                    return (false, None);
                }
                let envelope = self.peak;
                self.peak = 0.0;
                self.filled = 0;
                let index = self.steps_done;
                self.steps_done += 1;
                (true, self.close_step(index, envelope, threshold))
            }
        }

        let step = (SAMPLE_RATE * STEP_MS / 1000.0).floor() as u64;
        let crossfade = (SAMPLE_RATE * CROSSFADE_MS / 1000.0).round() as u64;
        let threshold = 10f64.powf(THRESHOLD_DB / 20.0) as f32;
        let mut bands: Vec<RefBand> = design_bands()
            .into_iter()
            .map(|d| RefBand {
                latency: d.kernel.latency,
                warmup: d.kernel.latency,
                fir: Fir::new(d.kernel.taps),
                eq: PeakingDesign::new(SAMPLE_RATE, d.eq_center_hz, d.eq_bandwidth_octaves),
                peak: 0.0,
                filled: 0,
                steps_done: 0,
                run: None,
            })
            .collect();
        let mut events: VecDeque<Event> = VecDeque::new();
        let mut group: Vec<Event> = Vec::new();
        let mut group_start = 0u64;
        let mut group_end = 0u64;
        let mut samples = input.to_vec();

        let record_click = |events: &mut VecDeque<Event>, band_index: usize, run: Run| {
            let ratio = run.peak / threshold;
            let mut pos = events.len();
            while pos > 0 && events[pos - 1].start_step > run.start_step {
                pos -= 1;
            }
            if pos > 0 && events[pos - 1].start_step == run.start_step {
                events[pos - 1].steps = events[pos - 1].steps.max(run.steps);
                events[pos - 1].ratios[band_index] = events[pos - 1].ratios[band_index].max(ratio);
            } else {
                let mut ev = Event {
                    start_step: run.start_step,
                    steps: run.steps,
                    ratios: [0.0; BAND_COUNT],
                };
                ev.ratios[band_index] = ratio;
                events.insert(pos, ev);
            }
        };

        let repair_group =
            |samples: &mut [f32], bands: &[RefBand], group: &mut Vec<Event>, written: usize| {
                for ev in group.iter() {
                    let start_sample = ev.start_step * step;
                    let start = start_sample.saturating_sub(crossfade) as usize;
                    let end = ((start_sample + ev.steps as u64 * step + crossfade) as usize)
                        .min(written);
                    if end <= start {
                        continue;
                    }
                    let excerpt = samples[start..end].to_vec();
                    let mut filtered = excerpt.clone();
                    for (b, band) in bands.iter().enumerate() {
                        let ratio = ev.ratios[b];
                        if ratio > 0.0 {
                            let gain_db = -20.0 * (ratio as f64).log10();
                            band.eq.biquad(gain_db).process_in_place(&mut filtered);
                        }
                    }
                    let len = end - start;
                    for off in 0..len {
                        let fade = if crossfade == 0 || len <= 2 * crossfade as usize {
                            1.0
                        } else if off <= crossfade as usize {
                            off as f32 / crossfade as f32
                        } else if off >= len - crossfade as usize {
                            (len - off) as f32 / crossfade as f32
                        } else {
                            1.0
                        };
                        samples[start + off] += (filtered[off] - excerpt[off]) * fade;
                    }
                }
                group.clear();
            };

        let add_event_to_group = |samples: &mut [f32],
                                  bands: &[RefBand],
                                  group: &mut Vec<Event>,
                                  group_start: &mut u64,
                                  group_end: &mut u64,
                                  ev: Event,
                                  written: usize| {
            let start_sample = ev.start_step * step;
            let s = start_sample.saturating_sub(crossfade);
            let e = start_sample + ev.steps as u64 * step + crossfade;
            if group.is_empty() {
                *group_start = s;
                *group_end = e;
                group.push(ev);
            } else if s < *group_end && (*group_end).max(e) - *group_start <= MAX_GROUP_SAMPLES {
                *group_end = (*group_end).max(e);
                group.push(ev);
            } else {
                repair_group(samples, bands, group, written);
                *group_start = s;
                *group_end = e;
                group.push(ev);
            }
        };

        let advance_grouping = |samples: &mut [f32],
                                bands: &[RefBand],
                                events: &mut VecDeque<Event>,
                                group: &mut Vec<Event>,
                                group_start: &mut u64,
                                group_end: &mut u64,
                                written: usize| {
            loop {
                let Some(&ev) = events.front() else { break };
                let done = bands.iter().map(|b| b.steps_done).min().unwrap_or(0);
                if done <= ev.start_step
                    || bands
                        .iter()
                        .any(|b| b.run.is_some_and(|r| r.start_step == ev.start_step))
                {
                    break;
                }
                events.pop_front();
                add_event_to_group(samples, bands, group, group_start, group_end, ev, written);
            }
            if !group.is_empty() {
                let mut earliest = bands.iter().map(|b| b.steps_done).min().unwrap_or(0) * step;
                for b in bands {
                    if let Some(r) = b.run {
                        earliest = earliest.min(r.start_step * step);
                    }
                }
                if let Some(ev) = events.front() {
                    earliest = earliest.min(ev.start_step * step);
                }
                if earliest.saturating_sub(crossfade) >= *group_end {
                    repair_group(samples, bands, group, written);
                }
            }
        };

        for (i, &sample) in input.iter().enumerate() {
            let mut finished = [None; BAND_COUNT];
            let mut closed = false;
            for (b, band) in bands.iter_mut().enumerate() {
                let y = band.fir.process(sample);
                let (sc, run) = band.accept(y, step, threshold);
                closed |= sc;
                finished[b] = run;
            }
            for (b, run) in finished.into_iter().enumerate() {
                if let Some(run) = run {
                    record_click(&mut events, b, run);
                }
            }
            if closed {
                advance_grouping(
                    &mut samples,
                    &bands,
                    &mut events,
                    &mut group,
                    &mut group_start,
                    &mut group_end,
                    i + 1,
                );
            }
        }

        for b in 0..BAND_COUNT {
            for _ in 0..bands[b].latency {
                let y = bands[b].fir.process(0.0);
                if let (_, Some(run)) = bands[b].accept(y, step, threshold) {
                    record_click(&mut events, b, run);
                }
            }
        }
        for b in 0..BAND_COUNT {
            if let Some(run) = bands[b].run.take() {
                record_click(&mut events, b, run);
            }
        }
        while let Some(ev) = events.pop_front() {
            add_event_to_group(
                &mut samples,
                &bands,
                &mut group,
                &mut group_start,
                &mut group_end,
                ev,
                input.len(),
            );
        }
        if !group.is_empty() {
            repair_group(&mut samples, &bands, &mut group, input.len());
        }
        samples
    }

    #[test]
    fn matches_sample_by_sample_reference_bit_for_bit() {
        // Multi-band sibilant + low-frequency signal spanning >27 steps so
        // `DET_COMPACT_STEPS` compaction and staggered band checkpoints fire.
        let total = 12_000usize;
        let mut input = vec![0.0f32; total];
        for (n, slot) in input.iter_mut().enumerate() {
            let t = n as f64 / SAMPLE_RATE;
            if (4_500..6_000).contains(&n) {
                // Truly quiet gap (`<= 0.02`, below time-domain L1 cutoff) to
                // exercise run closing across quiet steps.
                *slot = (0.015 * (2.0 * PI * 4226.6 * t).sin()) as f32;
            } else {
                let env = if (1_000..4_500).contains(&n) || (6_000..9_800).contains(&n) {
                    0.55
                } else {
                    0.02
                };
                *slot = (env
                    * ((2.0 * PI * 2700.0 * t).sin()
                        + 0.7 * (2.0 * PI * 4226.6 * t).cos()
                        + 0.5 * (2.0 * PI * 7500.0 * t).sin())
                    + 0.12 * (2.0 * PI * 350.0 * t).sin()) as f32;
            }
        }

        let got: Vec<f32> = input.iter().copied().deesser().collect();
        let want = reference_deesser_sample_by_sample(&input);
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "sample mismatch at index {i}: {g} vs {w}");
        }
    }

    #[test]
    fn tail_sibilant_at_eof_matches_reference_across_checkpoint_boundaries() {
        // Exercises `finish_stream` when a loud sibilant extends right up to
        // EOF across sub-latency, sub-step, mid-checkpoint, and post-checkpoint
        // lengths (`78..=224` are the minimum and maximum band latencies).
        for length in [0usize, 1, 78, 100, 224, 440, 441, 519, 541, 665, 666, 1000] {
            let mut input = sine(BAND5_CENTER_HZ, 0.55, length);
            for (n, s) in input.iter_mut().enumerate() {
                *s += (0.45 * (2.0 * PI * 7548.0 * n as f64 / SAMPLE_RATE).sin()) as f32;
            }
            let got: Vec<f32> = input.iter().copied().deesser().collect();
            let want = reference_deesser_sample_by_sample(&input);
            assert_eq!(got.len(), want.len(), "length={length}");
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "EOF mismatch at length={length}, sample={i}: {g} vs {w}"
                );
            }
        }
    }

    #[test]
    fn time_domain_l1_bound_never_false_skips_sign_matched_worst_case() {
        let deesser = DeEsser::new(std::iter::empty::<f32>());
        let mx_boundary = deesser.threshold / deesser.max_l1_with_margin;
        assert!(mx_boundary * deesser.max_l1_with_margin <= deesser.threshold);
        assert!(mx_boundary.next_up() * deesser.max_l1_with_margin > deesser.threshold);
        for band in &deesser.bands {
            // Construct the exact Holder worst-case input aligned with `band.taps`.
            let mut window = vec![0.0f32; band.taps.len()];
            for (m, &tap) in band.taps.iter().enumerate() {
                window[band.taps.len() - 1 - m] = mx_boundary.copysign(tap);
            }
            let peak = fir_step_peak(&window, &band.taps, band.taps.len() - 1, 1);
            assert!(
                peak <= deesser.threshold,
                "worst-case sign-matched peak {peak} exceeded threshold {}",
                deesser.threshold
            );
        }
    }

    #[test]
    fn huge_finite_sibilant_does_not_overflow_fft_bound_to_nan_skip() {
        // Regression test: amplitudes near `f32::MAX` (`1e37`) would overflow
        // a 1024-point `f32` FFT to `Infinity`/`NaN`; `FFT_MAX_SAFE_INPUT` must
        // route them directly to `fir_step_peak` rather than skipping clicks.
        let mut input = vec![0.0f32; 4_410];
        let mut burst = sine(BAND5_CENTER_HZ, 1.0, 1_764);
        fade_edges(&mut burst, 220);
        for s in &mut burst {
            *s *= 1e37;
        }
        input[1_000..1_000 + burst.len()].copy_from_slice(&burst);

        let got: Vec<f32> = input.iter().copied().deesser().collect();
        let want = reference_deesser_sample_by_sample(&input);
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "sample {i}: {g} vs {w}");
        }
    }

    #[test]
    fn apply_trapezoid_correction_matches_scalar_across_wrap_and_regimes() {
        for (length, ramp) in [(10usize, 0usize), (6, 3), (7, 3), (12, 3)] {
            let mut ring_got = SampleRing::new(16);
            let mut ring_want = SampleRing::new(16);
            // Advance to slot 11 so spans of length >= 6 straddle slot `15 -> 0`.
            let init: Vec<f32> = (0..27)
                .map(|i| if i == 15 { -0.0 } else { (i as f32) * 0.25 - 2.0 })
                .collect();
            ring_got.push_slice(&init[..16]);
            ring_got.push_slice(&init[16..]);
            ring_want.push_slice(&init[..16]);
            ring_want.push_slice(&init[16..]);

            let start = 11u64;
            let excerpt: Vec<f32> = (0..length).map(|i| ring_want.get(start + i as u64)).collect();
            let mut filtered: Vec<f32> = excerpt
                .iter()
                .enumerate()
                .map(|(i, &x)| x - (i as f32 + 1.0) * 0.125)
                .collect();
            // Include an exact `-0.0` difference at one unity-gain sample.
            if length > 4 {
                filtered[4] = excerpt[4];
            }

            apply_trapezoid_correction(&mut ring_got, start, &filtered, &excerpt, ramp);

            for off in 0..length {
                let fade = if ramp == 0 || length <= 2 * ramp {
                    1.0
                } else if off <= ramp {
                    off as f32 / ramp as f32
                } else if off >= length - ramp {
                    (length - off) as f32 / ramp as f32
                } else {
                    1.0
                };
                ring_want.add(start + off as u64, (filtered[off] - excerpt[off]) * fade);
            }

            for idx in ring_want.oldest_index()..ring_want.write_index() {
                assert_eq!(
                    ring_got.get(idx).to_bits(),
                    ring_want.get(idx).to_bits(),
                    "len={length}, ramp={ramp}, idx={idx}"
                );
            }
        }
    }

    #[test]
    fn repair_across_ring_capacity_wrap_boundary_is_bit_exact() {
        // Place an identical sibilant burst straddling `RING_CAPACITY` (`262,144`)
        // vs. in a short non-wrapping buffer, verifying wrapped `slices` and
        // `slices_mut` paths in `repair_group` / `apply_trapezoid_correction`.
        let burst_len = 4_410usize;
        let mut burst = sine(BAND5_CENTER_HZ, 0.6, burst_len);
        fade_edges(&mut burst, 441);

        let short_start = 4_410usize;
        let mut short_in = vec![0.0f32; short_start + burst_len + 4_410];
        short_in[short_start..short_start + burst_len].copy_from_slice(&burst);
        let short_out: Vec<f32> = short_in.iter().copied().deesser().collect();

        // Align `wrap_start` to the same step boundary modulo `441` (`590 * 441 = 260_190`),
        // so `260_190 .. 264_600` straddles `RING_CAPACITY = 262_144`.
        let wrap_start = 590 * 441;
        let mut wrap_in = vec![0.0f32; wrap_start + burst_len + 4_410];
        wrap_in[wrap_start..wrap_start + burst_len].copy_from_slice(&burst);
        let wrap_out: Vec<f32> = wrap_in.iter().copied().deesser().collect();

        let span = burst_len + 2 * 441;
        for i in 0..span {
            let g = wrap_out[wrap_start - 441 + i];
            let w = short_out[short_start - 441 + i];
            assert_eq!(g.to_bits(), w.to_bits(), "wrap mismatch at offset {i}: {g} vs {w}");
        }
    }
}
