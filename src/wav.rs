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

/// Buffer size in bytes (64 KiB) for bulk OS reads and writes.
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
/// `+1.0` maps to `32768`, which exceeds `i16::MAX`, so `sample_to_i16` clips
/// the positive side to `32767`.  Values round to nearest with halfway values
/// away from zero.  Every `i16` value survives `i16 -> f32 -> i16` without loss.
#[inline]
pub fn sample_to_i16(sample: f32) -> i16 {
    // `f64` arithmetic keeps `d +- 0.5` exact near `0.5 - 2^-25` (`sample = 0x377f_ffff`).
    // Rust's `as i16` cast clips out-of-range values and maps `NaN` to `0`.
    let d = sample as f64 * 32768.0;
    (d + 0.5_f64.copysign(d)) as i16
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn alloc_io_buf() -> Box<[u8; IO_BUF_BYTES]> {
    vec![0u8; IO_BUF_BYTES].try_into().unwrap()
}

// ---------------------------------------------------------------------------
// Source
// ---------------------------------------------------------------------------

/// Streaming reader for 16-bit mono PCM WAV files.
///
/// [`WavReader::open`] parses and validates the RIFF header.
/// [`Iterator::next`] then reads sample data lazily in 64 KiB chunks.
/// Memory use does not depend on file length.
///
/// `Iterator::next` cannot report errors, so a read error stops the iteration
/// (`next` returns `None`) and is stored inside the reader.  Callers must ask
/// for it with [`WavReader::take_error`] once the pipeline has finished,
/// otherwise a truncated file would silently look like a short file.
pub struct WavReader<R: Read> {
    /// Input byte stream inside the `data` chunk.
    reader: R,
    /// Number of samples not yet returned.
    remaining: u64,
    /// Total number of samples in the `data` chunk.
    total: u64,
    /// 64-KiB heap buffer for bulk reads.
    buf: Box<[u8; IO_BUF_BYTES]>,
    /// Index of the next unread byte in `buf` (`0..=buf_len`).
    buf_pos: usize,
    /// Number of valid bytes in `buf`.
    buf_len: usize,
    /// Read error that stopped sample iteration, if any.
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
                        buf: alloc_io_buf(),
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

    /// Refills `buf` from `reader` and returns the next decoded sample.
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
                    // Premature end of file inside the `data` chunk.
                    self.error = Some(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer",
                    ));
                    return None;
                }
                Ok(n) => self.buf_len += n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    // Read error from the input stream.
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
        if let Some(&bytes) = self
            .buf
            .get(self.buf_pos..self.buf_len)
            .and_then(|s| s.first_chunk::<2>())
        {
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
    /// Output file handle.
    file: File,
    /// 64-KiB heap buffer for encoded PCM samples.
    buf: Box<[u8; IO_BUF_BYTES]>,
    /// Number of valid bytes in `buf`.
    buf_len: usize,
    /// Total number of samples written so far.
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
            buf: alloc_io_buf(),
            buf_len: 0,
            samples_written: 0,
        })
    }

    /// Appends one sample.
    #[inline]
    pub fn write_sample(&mut self, sample: f32) -> io::Result<()> {
        let bytes = sample_to_i16(sample).to_le_bytes();
        if let Some(slot) = self
            .buf
            .get_mut(self.buf_len..)
            .and_then(|s| s.first_chunk_mut::<2>())
        {
            *slot = bytes;
            self.buf_len += 2;
            self.samples_written += 1;
            return Ok(());
        }
        self.flush_and_append(bytes)
    }

    /// Flushes the data and patches the two size fields in the header.
    pub fn finish(mut self) -> io::Result<u64> {
        self.flush_buf()?;
        self.file.seek(SeekFrom::Start(0))?;
        write_file_header(&mut self.file, self.samples_written)?;
        Ok(self.samples_written)
    }

    /// Flushes `buf` when full and stores the next two PCM bytes.
    #[cold]
    fn flush_and_append(&mut self, bytes: [u8; 2]) -> io::Result<()> {
        self.flush_buf()?;
        self.buf[..2].copy_from_slice(&bytes);
        self.buf_len = 2;
        self.samples_written += 1;
        Ok(())
    }

    /// Writes buffered PCM bytes in `buf` to `file`.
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

/// Formats the 44-byte RIFF/WAVE header on the stack and writes it in one call.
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
            f32::from_bits(0xffc0_0001),
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xff80_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x0000_00ff),
            f32::from_bits(0x0000_0100),
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x807f_ffff),
            f32::from_bits(0x377f_ffff),
            f32::from_bits(0xb77f_ffff),
            f32::from_bits(0x77ff_ffff),
            f32::from_bits(0x7800_0000),
            f32::from_bits(0xf800_0000),
        ];
        for s in specials {
            assert_eq!(sample_to_i16(s), ref_sample_to_i16(s), "bits={:#010x}", s.to_bits());
        }

        // Test every midpoint `(k + 0.5) / 32768.0` and `+-3` ULPs around it.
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

    #[test]
    fn out_of_range_samples_are_clipped() {
        assert_eq!(sample_to_i16(2.0), i16::MAX);
        assert_eq!(sample_to_i16(-2.0), i16::MIN);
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
        assert_eq!(&bytes[frag.pos..], trailing);
    }

    #[test]
    fn reader_reports_unexpected_eof_on_truncated_data() {
        let aligned = make_wav_bytes(&[100, -200, 300], 10, &[]);
        let mut r1 = WavReader::new(aligned.as_slice()).unwrap();
        let got1: Vec<i16> = (&mut r1).map(sample_to_i16).collect();
        assert_eq!(got1, vec![100, -200, 300]);
        assert_eq!(r1.take_error().unwrap().kind(), io::ErrorKind::UnexpectedEof);

        let odd = make_wav_bytes(&[100, -200, 300], 5, &[0x42]);
        let mut r2 = WavReader::new(odd.as_slice()).unwrap();
        let got2: Vec<i16> = (&mut r2).map(sample_to_i16).collect();
        assert_eq!(got2, vec![100, -200, 300]);
        assert_eq!(r2.next(), None);
        assert_eq!(r2.take_error().unwrap().kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn reader_handles_empty_data_chunk_and_large_declared_size() {
        let empty = make_wav_bytes(&[], 0, b"JUNK\x02\x00\x00\x00\x00\x00");
        let mut r_empty = WavReader::new(empty.as_slice()).unwrap();
        assert_eq!(r_empty.len(), 0);
        assert_eq!(r_empty.next(), None);
        assert!(r_empty.take_error().is_none());

        // `chunk_size = 0xFFFF_FFFE` (`0x7FFF_FFFF` samples) must clamp `max_bytes`
        // to `IO_BUF_BYTES` without overflow and report `UnexpectedEof` at stream end.
        let mut huge = make_wav_bytes(&[1234, -5678], 2, &[]);
        huge[40..44].copy_from_slice(&0xFFFF_FFFEu32.to_le_bytes());
        let mut r_huge = WavReader::new(huge.as_slice()).unwrap();
        assert_eq!(r_huge.len(), 0x7FFF_FFFF);
        let got: Vec<i16> = (&mut r_huge).map(sample_to_i16).collect();
        assert_eq!(got, vec![1234, -5678]);
        assert_eq!(r_huge.take_error().unwrap().kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn multi_chunk_file_round_trip_preserves_all_samples() {
        struct TempFileGuard(std::path::PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let guard = TempFileGuard(std::env::temp_dir().join(format!(
            "rs_deesser_wav_test_{}.wav",
            std::process::id()
        )));

        assert_eq!(write_wav(&guard.0, std::iter::empty()).unwrap(), 0);
        let mut empty_reader = WavReader::open(&guard.0).unwrap();
        assert_eq!(empty_reader.len(), 0);
        assert_eq!(empty_reader.next(), None);
        assert!(empty_reader.take_error().is_none());

        let want: Vec<i16> = (0..70_000)
            .map(|i| ((i as i64 * 31_337) % 65_536 - 32_768) as i16)
            .collect();

        let written = write_wav(&guard.0, want.iter().map(|&s| sample_from_i16(s))).unwrap();
        assert_eq!(written, want.len() as u64);

        let mut reader = WavReader::open(&guard.0).unwrap();
        assert_eq!(reader.len(), want.len() as u64);
        let got: Vec<i16> = (&mut reader).map(sample_to_i16).collect();
        assert!(reader.take_error().is_none());
        assert_eq!(got, want);
    }
}
