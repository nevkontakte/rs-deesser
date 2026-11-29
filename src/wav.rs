//! Minimal WAV (RIFF/WAVE) reading and writing, implemented from scratch.
//!
//! This module provides the two ends of the processing pipeline:
//!
//! * [`WavReader`] - the *source*.  It is an `Iterator<Item = f32>`, so it can
//!   be plugged into any chain of iterator adapters.
//! * [`write_wav`] - the *sink*.  It pulls samples out of any
//!   `Iterator<Item = f32>` and writes them to a file.
//!
//! Connecting the source directly to the sink copies the file: samples are
//! converted `i16 -> f32 -> i16`, and that round trip is exact (see
//! [`sample_from_i16`] / [`sample_to_i16`]).
//!
//! Only the exact format this program is specified for is accepted:
//! 16-bit signed PCM, one channel, 44100 Hz.  Anything else is rejected with a
//! descriptive error instead of being converted, resampled or guessed at.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// The one and only sample rate this program accepts.
pub const REQUIRED_SAMPLE_RATE: u32 = 44_100;
/// The one and only channel count this program accepts.
pub const REQUIRED_CHANNELS: u16 = 1;
/// The one and only sample format this program accepts.
pub const REQUIRED_BITS_PER_SAMPLE: u16 = 16;

/// `WAVE_FORMAT_PCM`, the only format tag we accept.
const FORMAT_TAG_PCM: u16 = 1;

/// Byte chunk size (64 KiB) used by [`WavReader`] and [`WavWriter`] to amortise
/// OS `read` / `write` syscalls and decode/encode samples directly from slices.
const IO_BUF_BYTES: usize = 65_536;

/// Samples travel through the pipeline as `f32` in the range -1.0 ..= +1.0.
///
/// 16-bit PCM is scaled by 32768 (not 32767): the scale factor is a power of
/// two, so every `i16` maps to an exactly representable `f32` and the value
/// can be recovered without loss.
#[inline]
pub fn sample_from_i16(raw: i16) -> f32 {
    raw as f32 / 32768.0
}

/// Inverse of [`sample_from_i16`], with clipping.
///
/// `+1.0` would map to 32768, which does not fit into an `i16`, so the
/// positive side is clamped to 32767.  Rounding is half-away-from-zero, which
/// makes the round trip `i16 -> f32 -> i16` exact for every input value.
#[inline]
pub fn sample_to_i16(sample: f32) -> i16 {
    // Promote `sample * 32768.0` (`f32`) to `f64` (exact for every `f32`) so
    // `+- 0.5` never double-rounds values like `0.5 - 2^-25`; Rust's saturating
    // `as i16` clamps out-of-range values to `i16::MIN ..= i16::MAX` and maps
    // `NaN` to 0 without calling `libm::roundf`.
    let d = (sample * 32768.0) as f64;
    (d + 0.5_f64.copysign(d)) as i16
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

// ---------------------------------------------------------------------------
// Source
// ---------------------------------------------------------------------------

/// Streaming reader for 16-bit mono PCM WAV files.
///
/// The header is parsed and validated by [`WavReader::open`]; the sample data
/// is then read lazily in 64 KiB byte chunks.  Memory use does not depend on
/// the length of the file.
///
/// `Iterator::next` cannot report errors, so a read error stops the iteration
/// (`next` returns `None`) and is stored inside the reader.  Callers must ask
/// for it with [`WavReader::take_error`] once the pipeline has finished,
/// otherwise a truncated file would silently look like a short file.
pub struct WavReader<R: Read> {
    reader: R,
    /// Number of samples not yet returned.
    remaining: u64,
    /// Total number of samples in the `data` chunk.
    total: u64,
    buf: Box<[u8; IO_BUF_BYTES]>,
    buf_pos: usize,
    buf_len: usize,
    error: Option<io::Error>,
}

impl WavReader<File> {
    /// Opens a file and validates that it is 16-bit mono PCM at 44100 Hz.
    pub fn open(path: &Path) -> io::Result<Self> {
        WavReader::new(File::open(path)?)
    }
}

impl<R: Read> WavReader<R> {
    /// Parses and validates the RIFF header, leaving the reader positioned at
    /// the first sample of the `data` chunk.
    pub fn new(mut reader: R) -> io::Result<Self> {
        let mut fourcc = [0u8; 4];

        // ---- RIFF container header: "RIFF" <size> "WAVE" ----
        reader.read_exact(&mut fourcc)?;
        if &fourcc != b"RIFF" {
            return Err(invalid_data("not a RIFF file (missing 'RIFF' magic)"));
        }
        read_u32(&mut reader)?; // total size, not needed for streaming
        reader.read_exact(&mut fourcc)?;
        if &fourcc != b"WAVE" {
            return Err(invalid_data("not a WAVE file (missing 'WAVE' magic)"));
        }

        // ---- Walk the chunks until "data" is found ----
        // A conforming file has "fmt " before "data"; other chunks (LIST,
        // fact, ...) are skipped.
        let mut format_seen = false;
        loop {
            if let Err(e) = reader.read_exact(&mut fourcc) {
                return if e.kind() == io::ErrorKind::UnexpectedEof {
                    Err(invalid_data("no 'data' chunk found"))
                } else {
                    Err(e)
                };
            }
            let chunk_size = read_u32(&mut reader)?;

            match &fourcc {
                b"fmt " => {
                    if chunk_size < 16 {
                        return Err(invalid_data("'fmt ' chunk is too short"));
                    }
                    let format_tag = read_u16(&mut reader)?;
                    let channels = read_u16(&mut reader)?;
                    let sample_rate = read_u32(&mut reader)?;
                    let _byte_rate = read_u32(&mut reader)?;
                    let _block_align = read_u16(&mut reader)?;
                    let bits_per_sample = read_u16(&mut reader)?;
                    skip(&mut reader, chunk_size as u64 - 16)?;

                    if format_tag != FORMAT_TAG_PCM {
                        return Err(invalid_data(format!(
                            "unsupported WAV format tag {format_tag} (only uncompressed PCM = 1 is supported)"
                        )));
                    }
                    if channels != REQUIRED_CHANNELS {
                        return Err(invalid_data(format!(
                            "expected {REQUIRED_CHANNELS} channel, found {channels}"
                        )));
                    }
                    if sample_rate != REQUIRED_SAMPLE_RATE {
                        return Err(invalid_data(format!(
                            "expected {REQUIRED_SAMPLE_RATE} Hz, found {sample_rate} Hz"
                        )));
                    }
                    if bits_per_sample != REQUIRED_BITS_PER_SAMPLE {
                        return Err(invalid_data(format!(
                            "expected {REQUIRED_BITS_PER_SAMPLE} bits per sample, found {bits_per_sample}"
                        )));
                    }
                    format_seen = true;
                }
                b"data" => {
                    if !format_seen {
                        return Err(invalid_data("'data' chunk appears before 'fmt '"));
                    }
                    let samples = chunk_size as u64 / 2;
                    return Ok(WavReader {
                        reader,
                        remaining: samples,
                        total: samples,
                        buf: Box::new([0u8; IO_BUF_BYTES]),
                        buf_pos: 0,
                        buf_len: 0,
                        error: None,
                    });
                }
                _ => {
                    // Unknown chunk: skip its payload, plus the pad byte that
                    // RIFF inserts after odd-sized chunks.
                    skip(&mut reader, chunk_size as u64 + (chunk_size as u64 & 1))?;
                }
            }
        }
    }

    /// Total number of samples in the file.
    pub fn len(&self) -> u64 {
        self.total
    }

    /// Returns the read error that stopped the iteration, if any.
    pub fn take_error(&mut self) -> Option<io::Error> {
        self.error.take()
    }

    #[cold]
    fn refill(&mut self) -> Option<f32> {
        if self.remaining == 0 || self.error.is_some() {
            return None;
        }

        let leftover = self.buf_len - self.buf_pos;
        if leftover == 1 {
            self.buf[0] = self.buf[self.buf_pos];
        }
        self.buf_pos = 0;
        self.buf_len = leftover;

        let max_bytes = (self.remaining * 2).min(IO_BUF_BYTES as u64) as usize;
        while self.buf_len < 2 {
            match self.reader.read(&mut self.buf[self.buf_len..max_bytes]) {
                Ok(0) => {
                    // Truncated or unreadable file: remember why we stopped.
                    self.error = Some(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer",
                    ));
                    return None;
                }
                Ok(n) => self.buf_len += n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    // Truncated or unreadable file: remember why we stopped.
                    self.error = Some(e);
                    return None;
                }
            }
        }

        let bytes = [self.buf[0], self.buf[1]];
        self.buf_pos = 2;
        self.remaining -= 1;
        Some(sample_from_i16(i16::from_le_bytes(bytes)))
    }
}

impl<R: Read> Iterator for WavReader<R> {
    type Item = f32;

    #[inline]
    fn next(&mut self) -> Option<f32> {
        if self.buf_pos + 2 <= self.buf_len {
            let bytes = [self.buf[self.buf_pos], self.buf[self.buf_pos + 1]];
            self.buf_pos += 2;
            self.remaining -= 1;
            return Some(sample_from_i16(i16::from_le_bytes(bytes)));
        }
        self.refill()
    }
}

// ---------------------------------------------------------------------------
// Sink
// ---------------------------------------------------------------------------

/// Streaming writer for 16-bit mono PCM WAV files.
///
/// The header contains two length fields that are only known once all samples
/// have been written, so a placeholder header is written first and patched in
/// [`WavWriter::finish`].
pub struct WavWriter {
    file: File,
    buf: Box<[u8; IO_BUF_BYTES]>,
    buf_len: usize,
    samples_written: u64,
}

/// Size of the fixed header this writer emits: 12 bytes of RIFF/WAVE, a
/// 24-byte `fmt ` chunk and an 8-byte `data` chunk header.
const HEADER_LEN: u64 = 44;

impl WavWriter {
    /// Creates the file and writes a placeholder header.
    pub fn create(path: &Path) -> io::Result<Self> {
        let mut file = File::create(path)?;
        write_file_header(&mut file, 0)?;
        Ok(WavWriter {
            file,
            buf: Box::new([0u8; IO_BUF_BYTES]),
            buf_len: 0,
            samples_written: 0,
        })
    }

    /// Appends one sample.
    #[inline]
    pub fn write_sample(&mut self, sample: f32) -> io::Result<()> {
        if self.buf_len + 2 > IO_BUF_BYTES {
            self.flush_buf()?;
        }
        let bytes = sample_to_i16(sample).to_le_bytes();
        self.buf[self.buf_len] = bytes[0];
        self.buf[self.buf_len + 1] = bytes[1];
        self.buf_len += 2;
        self.samples_written += 1;
        Ok(())
    }

    /// Flushes the data and patches the two size fields in the header.
    pub fn finish(mut self) -> io::Result<u64> {
        self.flush_buf()?;
        self.file.seek(SeekFrom::Start(0))?;
        write_file_header(&mut self.file, self.samples_written)?;
        self.file.flush()?;
        Ok(self.samples_written)
    }

    #[cold]
    fn flush_buf(&mut self) -> io::Result<()> {
        if self.buf_len > 0 {
            self.file.write_all(&self.buf[..self.buf_len])?;
            self.buf_len = 0;
        }
        Ok(())
    }
}

/// The sink of the pipeline: drains an iterator of samples into a WAV file.
///
/// This is what actually drives the whole chain - every filter upstream is
/// lazy and computes nothing until the sink asks for the next sample.
pub fn write_wav<I>(path: &Path, samples: I) -> io::Result<u64>
where
    I: Iterator<Item = f32>,
{
    let mut writer = WavWriter::create(path)?;
    for sample in samples {
        writer.write_sample(sample)?;
    }
    writer.finish()
}

fn write_file_header(file: &mut File, samples: u64) -> io::Result<()> {
    let mut header = [0u8; HEADER_LEN as usize];
    write_header(&mut header.as_mut_slice(), samples)?;
    file.write_all(&header)
}

fn write_header(writer: &mut impl Write, samples: u64) -> io::Result<()> {
    let data_bytes = (samples * 2) as u32;
    let byte_rate = REQUIRED_SAMPLE_RATE * REQUIRED_CHANNELS as u32 * (REQUIRED_BITS_PER_SAMPLE as u32 / 8);
    let block_align = REQUIRED_CHANNELS * (REQUIRED_BITS_PER_SAMPLE / 8);

    writer.write_all(b"RIFF")?;
    // Size of everything after this field.
    writer.write_all(&((HEADER_LEN as u32 - 8) + data_bytes).to_le_bytes())?;
    writer.write_all(b"WAVE")?;

    writer.write_all(b"fmt ")?;
    writer.write_all(&16u32.to_le_bytes())?; // chunk size of a plain PCM fmt
    writer.write_all(&FORMAT_TAG_PCM.to_le_bytes())?;
    writer.write_all(&REQUIRED_CHANNELS.to_le_bytes())?;
    writer.write_all(&REQUIRED_SAMPLE_RATE.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&block_align.to_le_bytes())?;
    writer.write_all(&REQUIRED_BITS_PER_SAMPLE.to_le_bytes())?;

    writer.write_all(b"data")?;
    writer.write_all(&data_bytes.to_le_bytes())?;
    Ok(())
}

fn read_u16(reader: &mut impl Read) -> io::Result<u16> {
    let mut bytes = [0u8; 2];
    reader.read_exact(&mut bytes)?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

/// Skips `count` bytes without requiring `Seek`, so that the reader also works
/// on non-seekable streams.
fn skip(reader: &mut impl Read, mut count: u64) -> io::Result<()> {
    let mut scratch = [0u8; 512];
    while count > 0 {
        let chunk = count.min(scratch.len() as u64) as usize;
        reader.read_exact(&mut scratch[..chunk])?;
        count -= chunk as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i16_round_trip_is_exact() {
        // Every 16-bit value must survive i16 -> f32 -> i16 unchanged,
        // otherwise "source connected straight to sink" would not be a copy.
        for raw in i16::MIN..=i16::MAX {
            assert_eq!(sample_to_i16(sample_from_i16(raw)), raw);
        }
    }

    #[test]
    fn out_of_range_samples_are_clipped() {
        assert_eq!(sample_to_i16(2.0), i16::MAX);
        assert_eq!(sample_to_i16(-2.0), i16::MIN);
    }

    #[test]
    fn fast_sample_to_i16_matches_roundf_at_all_boundaries() {
        fn ref_sample_to_i16(sample: f32) -> i16 {
            let scaled = (sample * 32768.0).round();
            if scaled >= 32767.0 {
                i16::MAX
            } else if scaled <= -32768.0 {
                i16::MIN
            } else {
                scaled as i16
            }
        }

        let specials = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::NAN,
            f32::from_bits(0xffc0_0001), // negative quiet NaN
            f32::from_bits(0x7f80_0001), // positive signaling NaN
            f32::from_bits(0xff80_0001), // negative signaling NaN
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
        ];
        for s in specials {
            assert_eq!(sample_to_i16(s), ref_sample_to_i16(s), "bits={:#010x}", s.to_bits());
        }

        // Check every half-integer boundary `(k + 0.5) / 32768.0` and +-3 ULPs
        // around it (including `0x377f_ffff` -> `0.5 - 2^-25` at `k = 0`).
        for k in -32770i32..=32770 {
            let half = (k as f32 + 0.5) / 32768.0;
            let bits = half.to_bits();
            for delta in -3i32..=3 {
                let b = bits.wrapping_add(delta as u32);
                let s = f32::from_bits(b);
                assert_eq!(
                    sample_to_i16(s),
                    ref_sample_to_i16(s),
                    "mismatch at s={s} (bits={b:#010x})"
                );
            }
        }
    }

    fn make_wav_bytes(samples: &[i16], declared_samples: usize, trailing: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        write_header(&mut buf, declared_samples as u64).unwrap();
        for &s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf.extend_from_slice(trailing);
        buf
    }

    #[test]
    fn reader_handles_odd_short_reads_interrupted_and_trailing_chunks() {
        struct FragmentedReader<'a> {
            data: &'a [u8],
            pos: usize,
            step: usize,
        }

        impl Read for FragmentedReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.step += 1;
                if self.step % 4 == 0 {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "simulated EINTR"));
                }
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                // Cycle chunk sizes `[1, 3, 5]` so 16-bit frames regularly split across reads.
                let chunk = [1usize, 3, 5][self.step % 3]
                    .min(buf.len())
                    .min(self.data.len() - self.pos);
                buf[..chunk].copy_from_slice(&self.data[self.pos..self.pos + chunk]);
                self.pos += chunk;
                Ok(chunk)
            }
        }

        let raw_samples: Vec<i16> = (0..37).map(|i| (i * 777 - 14_000) as i16).collect();
        let trailing = b"LIST\x04\x00\x00\x00INFO";
        let bytes = make_wav_bytes(&raw_samples, raw_samples.len(), trailing);
        let mut frag = FragmentedReader {
            data: &bytes,
            pos: 0,
            step: 0,
        };

        let mut reader = WavReader::new(&mut frag).unwrap();
        assert_eq!(reader.len(), raw_samples.len() as u64);
        let decoded: Vec<i16> = (&mut reader).map(sample_to_i16).collect();
        assert!(reader.take_error().is_none());
        assert_eq!(decoded, raw_samples);
        // Must stop at the exact end of the `data` chunk without consuming `LIST`.
        assert_eq!(&bytes[frag.pos..], trailing);
    }

    #[test]
    fn reader_reports_unexpected_eof_on_truncated_data() {
        // Sample-aligned truncation: header declares 10 samples (20 bytes), only 6 present.
        let aligned = make_wav_bytes(&[100, -200, 300], 10, &[]);
        let mut r1 = WavReader::new(aligned.as_slice()).unwrap();
        let got1: Vec<i16> = (&mut r1).map(sample_to_i16).collect();
        assert_eq!(got1, vec![100, -200, 300]);
        assert_eq!(r1.take_error().unwrap().kind(), io::ErrorKind::UnexpectedEof);

        // Mid-sample odd-byte truncation: 7 payload bytes for 5 declared samples.
        let odd = make_wav_bytes(&[100, -200, 300], 5, &[0x42]);
        let mut r2 = WavReader::new(odd.as_slice()).unwrap();
        let got2: Vec<i16> = (&mut r2).map(sample_to_i16).collect();
        assert_eq!(got2, vec![100, -200, 300]);
        assert_eq!(r2.next(), None); // stays None when leftover == 1
        assert_eq!(r2.take_error().unwrap().kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn multi_chunk_file_round_trip_preserves_all_samples() {
        // 70,000 samples = 140,000 bytes (> 2 x 64 KiB `IO_BUF_BYTES`),
        // exercising multiple `WavWriter::flush_buf` and `WavReader::refill` cycles.
        let path = std::env::temp_dir().join(format!("rs_deesser_wav_test_{}.wav", std::process::id()));
        let want: Vec<i16> = (0..70_000)
            .map(|i| ((i as i64 * 31_337) % 65_536 - 32_768) as i16)
            .collect();

        let written = write_wav(&path, want.iter().map(|&s| sample_from_i16(s))).unwrap();
        assert_eq!(written, want.len() as u64);

        let mut reader = WavReader::open(&path).unwrap();
        assert_eq!(reader.len(), want.len() as u64);
        let got: Vec<i16> = (&mut reader).map(sample_to_i16).collect();
        assert!(reader.take_error().is_none());
        let _ = std::fs::remove_file(&path);
        assert_eq!(got, want);
    }
}
