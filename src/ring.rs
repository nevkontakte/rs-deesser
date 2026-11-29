//! A fixed size ring buffer of samples addressed by *absolute* sample index.
//!
//! The de-esser needs to look back a little (it repairs audio that it has
//! already seen) and to hold audio until it is certain that nothing will
//! modify it any more.  Addressing by absolute index keeps the bookkeeping
//! readable: positions of clicks, events and groups are all plain sample
//! counters from the beginning of the file, and this buffer simply refuses to
//! answer questions about samples that have already been dropped.
//!
//! Capacity is a power of two fixed at construction, so memory use is
//! independent of input length and slot lookup is a single bitmask without
//! integer division.

pub struct SampleRing {
    data: Vec<f32>,
    /// Absolute index that the next pushed sample will get.
    write_index: u64,
}

impl SampleRing {
    pub fn new(capacity: usize) -> Self {
        assert!(
            capacity.is_power_of_two(),
            "SampleRing capacity must be a power of two"
        );
        SampleRing {
            data: vec![0.0; capacity],
            write_index: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.data.len()
    }

    /// Absolute index of the sample that will be written next, i.e. one past
    /// the newest sample currently stored.
    #[inline]
    pub fn write_index(&self) -> u64 {
        self.write_index
    }

    /// Absolute index of the oldest sample still available.
    #[inline]
    pub fn oldest_index(&self) -> u64 {
        self.write_index
            .saturating_sub(self.data.len() as u64)
    }

    /// True if `index` is still stored.
    #[inline]
    pub fn contains(&self, index: u64) -> bool {
        index >= self.oldest_index() && index < self.write_index
    }

    /// Appends a sample, overwriting the oldest one.
    ///
    /// The caller is responsible for having consumed anything it still needs;
    /// see `DeEsser::push_ring_up_to`, which checks this before every push.
    #[cfg(test)]
    pub fn push(&mut self, sample: f32) {
        let slot = self.slot(self.write_index);
        self.data[slot] = sample;
        self.write_index += 1;
    }

    /// Appends `samples` (`samples.len() <= self.capacity()`) in at most two
    /// contiguous `memcpy` spans, overwriting the oldest slots.
    ///
    /// The caller is responsible for having consumed anything it still needs;
    /// see `DeEsser::push_ring_up_to`, which checks this before every push.
    pub fn push_slice(&mut self, samples: &[f32]) {
        assert!(samples.len() <= self.data.len());
        if samples.is_empty() {
            return;
        }
        let slot = self.slot(self.write_index);
        let first = samples.len().min(self.data.len() - slot);
        self.data[slot..slot + first].copy_from_slice(&samples[..first]);
        let rest = samples.len() - first;
        if rest > 0 {
            self.data[..rest].copy_from_slice(&samples[first..]);
        }
        self.write_index += samples.len() as u64;
    }

    #[inline]
    pub fn get(&self, index: u64) -> f32 {
        debug_assert!(self.contains(index), "sample {index} is no longer buffered");
        self.data[self.slot(index)]
    }

    /// Adds `delta` to a sample that is still buffered.  This is how the
    /// repair stage applies its correction.
    #[inline]
    pub fn add(&mut self, index: u64, delta: f32) {
        debug_assert!(self.contains(index), "sample {index} is no longer buffered");
        let slot = self.slot(index);
        self.data[slot] += delta;
    }

    /// Returns buffered samples `start .. start + len` as one or two
    /// contiguous slices.
    #[inline]
    pub fn slices(&self, start: u64, len: usize) -> (&[f32], &[f32]) {
        if len == 0 {
            return (&[], &[]);
        }
        debug_assert!(self.contains(start), "sample {start} is no longer buffered");
        debug_assert!(
            self.contains(start + len as u64 - 1),
            "sample {} is no longer buffered",
            start + len as u64 - 1
        );
        let (wrapped, head) = self.data.split_at(self.slot(start));
        let first = len.min(head.len());
        (&head[..first], &wrapped[..len - first])
    }

    /// Mutable counterpart to [`SampleRing::slices`] for buffered samples
    /// `start .. start + len`.
    #[inline]
    pub fn slices_mut(&mut self, start: u64, len: usize) -> (&mut [f32], &mut [f32]) {
        if len == 0 {
            return (&mut [], &mut []);
        }
        debug_assert!(self.contains(start), "sample {start} is no longer buffered");
        debug_assert!(
            self.contains(start + len as u64 - 1),
            "sample {} is no longer buffered",
            start + len as u64 - 1
        );
        let slot = self.slot(start);
        let (wrapped, head) = self.data.split_at_mut(slot);
        let first = len.min(head.len());
        (&mut head[..first], &mut wrapped[..len - first])
    }

    #[inline]
    fn slot(&self, index: u64) -> usize {
        (index as usize) & (self.data.len() - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_most_recent_samples() {
        let mut ring = SampleRing::new(4);
        for i in 0..6 {
            ring.push(i as f32);
        }
        assert_eq!(ring.write_index(), 6);
        assert_eq!(ring.oldest_index(), 2);
        assert!(!ring.contains(1));
        assert_eq!(ring.get(2), 2.0);
        assert_eq!(ring.get(5), 5.0);
    }

    #[test]
    fn add_modifies_in_place() {
        let mut ring = SampleRing::new(4);
        ring.push(1.0);
        ring.add(0, 0.5);
        assert_eq!(ring.get(0), 1.5);
    }

    #[test]
    fn slice_operations_handle_wrap_around_and_boundaries() {
        let mut ring = SampleRing::new(8);
        assert_eq!(ring.slices(0, 0), (&[][..], &[][..]));
        assert_eq!(ring.slices_mut(0, 0), (&mut [][..], &mut [][..]));
        ring.push_slice(&[]);
        assert_eq!(ring.write_index(), 0);

        // Advance write_index to 6 (`slot == 6`), then wrap across `8 -> 0` with
        // 6 distinct values (`write_index == 12`, buffered range `4..12`).
        ring.push_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        ring.push_slice(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
        assert_eq!(ring.write_index(), 12);
        assert_eq!(ring.oldest_index(), 4);

        // Exact end-of-buffer boundary without wrap (`4..8` -> slots `4..8`).
        assert_eq!(ring.slices(4, 4), (&[5.0f32, 6.0, 10.0, 20.0][..], &[][..]));

        // Full-capacity wrapped span (`4..12` -> slots `4..8` then `0..4`).
        let (head, tail) = ring.slices(4, 8);
        assert_eq!(head, &[5.0, 6.0, 10.0, 20.0]);
        assert_eq!(tail, &[30.0, 40.0, 50.0, 60.0]);

        // Mutate across the wrap boundary (`6..11`) with distinct non-cancelling deltas.
        let deltas = [100.0f32, 200.0, 300.0, 400.0, 500.0];
        let (h_mut, t_mut) = ring.slices_mut(6, 5);
        for (dst, &d) in h_mut.iter_mut().chain(t_mut.iter_mut()).zip(&deltas) {
            *dst += d;
        }
        let expected = [5.0f32, 6.0, 110.0, 220.0, 330.0, 440.0, 550.0, 60.0];
        for (off, &want) in expected.iter().enumerate() {
            assert_eq!(ring.get(4 + off as u64), want);
        }

        // Full-capacity (`len == cap == 8`) push starting from non-zero slot (`slot == 4`).
        let full = [11.0f32, 22.0, 33.0, 44.0, 55.0, 66.0, 77.0, 88.0];
        ring.push_slice(&full);
        let (h_full, t_full) = ring.slices(12, 8);
        assert_eq!(h_full, &full[..4]);
        assert_eq!(t_full, &full[4..]);
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_zero_capacity() {
        let _ = SampleRing::new(0);
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_non_power_of_two_capacity() {
        let _ = SampleRing::new(6);
    }
}
