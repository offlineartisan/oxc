use std::{borrow::Cow, collections::hash_map::Entry, path::Path};

use oxc_index::{IndexVec, define_nonmax_u32_index_type};
use oxc_span::Span;
use oxc_syntax::line_terminator::{LS, LS_LAST_2_BYTES, LS_OR_PS_FIRST_BYTE, PS, PS_LAST_2_BYTES};
use rustc_hash::FxHashMap;

/// Number of lines to check with linear search when translating byte position to line index
const LINE_SEARCH_LINEAR_ITERATIONS: usize = 16;

/// Bytes processed per SWAR (SIMD-within-a-register) word.
const STRIDE: usize = 8;
const LO: u64 = 0x0101_0101_0101_0101;
const HI: u64 = 0x8080_8080_8080_8080;

/// Mark each byte of `word` that is `\n` (0x0A), `\r` (0x0D), or non-ASCII (>= 0x80)
/// by setting the high bit of that byte, using the classic "zero byte in a word" bit trick.
///
/// The result is non-zero if and only if `word` contains such a byte. Borrows only propagate
/// toward more significant bytes, so the least significant set bit always marks a real match,
/// but bytes above a match may also be marked.
#[inline]
fn special_bytes(word: u64) -> u64 {
    let lf = word ^ (LO * u64::from(b'\n'));
    let cr = word ^ (LO * u64::from(b'\r'));
    let has_lf = lf.wrapping_sub(LO) & !lf & HI;
    let has_cr = cr.wrapping_sub(LO) & !cr & HI;
    has_lf | has_cr | (word & HI)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
}

/// Return a 16-bit mask with bit `i` set iff `chunk[i]` is `\n`, `\r`, or non-ASCII (`>= 0x80`).
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
fn special_mask_sse2(chunk: &[u8; 16]) -> u32 {
    use std::arch::x86_64::{
        __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8,
    };

    // SAFETY: SSE2 is enabled by `cfg`, and `chunk` is 16 bytes for an unaligned load.
    unsafe {
        #[expect(clippy::cast_ptr_alignment)]
        let bytes = _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>());
        #[expect(clippy::cast_possible_wrap)]
        let lf = _mm_cmpeq_epi8(bytes, _mm_set1_epi8(b'\n' as i8));
        #[expect(clippy::cast_possible_wrap)]
        let cr = _mm_cmpeq_epi8(bytes, _mm_set1_epi8(b'\r' as i8));
        // Non-ASCII bytes already have bit 7 set, so ORing `bytes` marks them for `movemask`.
        let special = _mm_or_si128(_mm_or_si128(lf, cr), bytes);
        // `_mm_movemask_epi8` sets only the low 16 bits, so the value is non-negative.
        #[expect(clippy::cast_sign_loss)]
        let mask = _mm_movemask_epi8(special) as u32;
        mask
    }
}

/// Return a 32-bit mask with bit `i` set iff `chunk[i]` is `\n`, `\r`, or non-ASCII (`>= 0x80`).
///
/// # Safety
/// Caller must ensure the CPU supports AVX2.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn special_mask_avx2(chunk: &[u8; 32]) -> u32 {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8,
    };

    // SAFETY: Caller guarantees AVX2, and `chunk` is 32 bytes for an unaligned load.
    #[expect(clippy::cast_ptr_alignment)]
    let bytes = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast::<__m256i>()) };
    #[expect(clippy::cast_possible_wrap)]
    let lf = _mm256_cmpeq_epi8(bytes, _mm256_set1_epi8(b'\n' as i8));
    #[expect(clippy::cast_possible_wrap)]
    let cr = _mm256_cmpeq_epi8(bytes, _mm256_set1_epi8(b'\r' as i8));
    let special = _mm256_or_si256(_mm256_or_si256(lf, cr), bytes);
    #[expect(clippy::cast_sign_loss)]
    let mask = _mm256_movemask_epi8(special) as u32;
    mask
}

/// Scan `bytes[offset..]` with 32-byte AVX2 vectors and an overlapping 32-byte tail load.
///
/// # Safety
/// Caller must ensure the CPU supports AVX2, `bytes.len() >= 32`, `offset <= bytes.len()`,
/// and `bytes[..offset]` contains no `\n`, `\r`, or non-ASCII bytes.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn find_ascii_line_end_avx2(bytes: &[u8], mut offset: usize) -> usize {
    let len = bytes.len();
    debug_assert!(len >= 32 && offset <= len);

    while offset + 32 <= len {
        let chunk: &[u8; 32] = bytes[offset..offset + 32].try_into().unwrap();
        // SAFETY: Caller guarantees AVX2 support.
        let mask = unsafe { special_mask_avx2(chunk) };
        if mask != 0 {
            return offset + mask.trailing_zeros() as usize;
        }
        offset += 32;
    }

    if offset < len {
        // Overlapping tail load: bytes before `offset` are already known clean.
        let tail_start = len - 32;
        let chunk: &[u8; 32] = bytes[tail_start..].try_into().unwrap();
        // SAFETY: Caller guarantees AVX2 support.
        let mask = unsafe { special_mask_avx2(chunk) };
        if mask != 0 {
            return tail_start + mask.trailing_zeros() as usize;
        }
    }

    len
}

/// Scan `bytes[offset..]` with 16-byte SSE2 vectors and an overlapping 16-byte tail load.
///
/// Precondition: `bytes.len() >= 16`, `offset <= bytes.len()`, and `bytes[..offset]` is clean.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
fn find_ascii_line_end_sse2_from(bytes: &[u8], mut offset: usize) -> usize {
    let len = bytes.len();
    debug_assert!(len >= 16 && offset <= len);

    while offset + 16 <= len {
        let chunk: &[u8; 16] = bytes[offset..offset + 16].try_into().unwrap();
        let mask = special_mask_sse2(chunk);
        if mask != 0 {
            return offset + mask.trailing_zeros() as usize;
        }
        offset += 16;
    }

    if offset < len {
        // Overlapping tail load: bytes before `offset` are already known clean.
        let tail_start = len - 16;
        let chunk: &[u8; 16] = bytes[tail_start..].try_into().unwrap();
        let mask = special_mask_sse2(chunk);
        if mask != 0 {
            return tail_start + mask.trailing_zeros() as usize;
        }
    }

    len
}

/// Scan `bytes` on x86-64 using SSE2 (16B), runtime/static AVX2 (32B) for long slices,
/// and overlapping SWAR / scalar fallbacks for `< 16`-byte slices.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
fn find_ascii_line_end_simd(bytes: &[u8]) -> usize {
    let len = bytes.len();
    if len >= 16 {
        // Inspect the first 16 bytes with SSE2 first so short lines avoid AVX2 transitions.
        let first = special_mask_sse2(bytes[..16].try_into().unwrap());
        if first != 0 {
            return first.trailing_zeros() as usize;
        }
        if len >= 48 && has_avx2() {
            // SAFETY: `has_avx2()` confirmed AVX2, `len >= 48 >= 32`, and `bytes[..16]` is clean.
            return unsafe { find_ascii_line_end_avx2(bytes, 16) };
        }
        return find_ascii_line_end_sse2_from(bytes, 16);
    }

    if len >= STRIDE {
        let word = u64::from_le_bytes(bytes[..STRIDE].try_into().unwrap());
        let special = special_bytes(word);
        if special != 0 {
            return special.trailing_zeros() as usize / 8;
        }
        if len > STRIDE {
            let tail_start = len - STRIDE;
            let word = u64::from_le_bytes(bytes[tail_start..].try_into().unwrap());
            let special = special_bytes(word);
            if special != 0 {
                return tail_start + special.trailing_zeros() as usize / 8;
            }
        }
        return len;
    }

    for (offset, &byte) in bytes.iter().enumerate() {
        if byte == b'\n' || byte == b'\r' || !byte.is_ascii() {
            return offset;
        }
    }
    len
}

/// Portable 8-byte SWAR scan for the first CR, LF, or non-ASCII byte.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "sse2"))))]
fn find_ascii_line_end_swar(bytes: &[u8]) -> usize {
    let mut offset = 0;
    while offset + STRIDE <= bytes.len() {
        // Load in little-endian order so the first byte in memory is the least significant,
        // and `trailing_zeros` finds the first matching byte on any host.
        let word = u64::from_le_bytes(bytes[offset..offset + STRIDE].try_into().unwrap());
        let special = special_bytes(word);
        if special != 0 {
            return offset + special.trailing_zeros() as usize / 8;
        }
        offset += STRIDE;
    }

    // Fewer than STRIDE bytes remain.
    while offset < bytes.len() {
        let byte = bytes[offset];
        if byte == b'\n' || byte == b'\r' || !byte.is_ascii() {
            break;
        }
        offset += 1;
    }
    offset
}

define_nonmax_u32_index_type! {
    /// Index into vec of `ColumnOffsets`
    struct ColumnOffsetsId;
}

/// Line offset tables.
///
/// Used for tracking lines and columns from byte offsets via binary search.
///
/// Code is adapted from [esbuild](https://github.com/evanw/esbuild/blob/cc74e6042a9f573bf58e1e3f165ebda70af4ad3b/internal/js_printer/js_printer.go#L4806-L4808)
///
/// Most lines of source code will not contain Unicode chars, so optimize storage for this common case.
///
/// Each line is represented by a `Line`.
/// Where a line is entirely ASCII, translating byte offset to UTF-16 column is simple,
/// given the byte offset of start of line. A column lookup table isn't needed for that line.
/// In this case, `Line::column_offsets_id` is `None`.
/// For rare lines which do contain Unicode chars, we store column offsets in a `ColumnOffsets` which
/// is stored in a separate `IndexVec`. `Line::column_offsets_id` contains index for that line's `ColumnOffsets`.
/// All column lookup tables share one buffer, indexed by `ColumnOffsets::start`.
/// Storing column offset info which is rarely used in a separate structure keeps `Line` as small as possible.
#[derive(Debug, Default)]
#[cfg_attr(test, derive(PartialEq, Eq))]
pub struct LineOffsetTables {
    lines: Vec<Line>,
    column_offsets: IndexVec<ColumnOffsetsId, ColumnOffsets>,
    columns: Vec<ColumnBlock>,
}

#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq, Eq))]
pub struct Line {
    byte_offset_to_start_of_line: u32,
    column_offsets_id: Option<ColumnOffsetsId>,
}

#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq, Eq))]
pub struct ColumnOffsets {
    byte_offset_to_first: u32,
    start: u32,
}

/// UTF-16 columns for 16 consecutive byte positions, starting at the first
/// non-ASCII byte on a line. Each position has two bits. Set one bit per
/// UTF-16 code unit at the position *after* each character, so positions
/// inside a multibyte character still resolve to its starting column.
#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq, Eq))]
struct ColumnBlock {
    base: u32,
    increments: u32,
}

impl ColumnBlock {
    const LEN: usize = 16;

    fn column(&self, offset: usize) -> u32 {
        let shift = 2 * (Self::LEN - 1 - offset % Self::LEN);
        self.base + (self.increments << shift).count_ones()
    }
}

pub struct SourcemapBuilder<'a> {
    source_name: String,
    original_source: &'a str,
    names: Vec<&'a str>,
    names_map: FxHashMap<&'a str, u32>,
    tokens: Vec<oxc_sourcemap::Token>,
    last_generated_update: usize,
    last_position: Option<u32>,
    last_token_has_name: bool,
    line_offset_tables: LineOffsetTables,
    generated_line: u32,
    generated_column: u32,
    /// Tracks the last accessed line index to optimize sequential lookups in `search_original_line_and_column`.
    /// Most calls to this method access positions in increasing order (e.g., when mapping source tokens linearly),
    /// so we can avoid unnecessary binary searches by advancing linearly from this cached index.
    last_line_lookup: u32,
    // Positions in this interval are on the cached line and have ASCII columns.
    last_line_start: u32,
    last_line_ascii_len: u32,
}

impl<'a> SourcemapBuilder<'a> {
    pub fn new(path: &Path, source_text: &'a str) -> Self {
        let line_offset_tables = Self::generate_line_offset_tables(source_text);
        // Estimate mapping and name counts from source length to reduce reallocations.
        let source_len = source_text.len();
        Self {
            source_name: path.to_string_lossy().into_owned(),
            original_source: source_text,
            names: Vec::with_capacity(source_len / 64),
            names_map: FxHashMap::default(),
            // Most code has 8 or more source bytes per mapping. Denser code, like minified input,
            // grows the `Vec`.
            tokens: Vec::with_capacity(source_len / 8),
            last_generated_update: 0,
            last_position: None,
            last_token_has_name: false,
            line_offset_tables,
            generated_line: 0,
            generated_column: 0,
            last_line_lookup: 0,
            last_line_start: 0,
            last_line_ascii_len: 0,
        }
    }

    /// Account for the output printed after the last mapping, so the generated lines there are
    /// covered too (see [`Self::cover_line`]). Call once printing is complete.
    pub fn finalize(&mut self, output: &[u8]) {
        self.update_generated_line_and_column(output);
    }

    pub fn into_sourcemap(self) -> oxc_sourcemap::SourceMap<'a> {
        oxc_sourcemap::SourceMap::from_parts(oxc_sourcemap::SourceMapParts {
            file: None,
            names: self.names.into_iter().map(Cow::Borrowed).collect(),
            source_root: None,
            sources: vec![Some(Cow::Owned(self.source_name))],
            source_contents: vec![Some(Cow::Borrowed(self.original_source))],
            tokens: self.tokens.into_boxed_slice(),
            token_chunks: None,
            ignore_list: None,
            debug_id: None,
            scopes: None,
            ranges: None,
        })
    }

    pub fn add_source_mapping_for_name(&mut self, output: &[u8], span: Span, name: &str) {
        // Unchanged identifiers usually borrow their spelling from the source.
        let token_name = self
            .original_name(span, name)
            .filter(|&original| !std::ptr::eq(original, name) && original != name);
        self.add_source_mapping(output, span.start, token_name);
    }

    /// Add a mapping for a private identifier, which prints as `#` followed by `name`.
    ///
    /// The token is `#name`, so that is what the mapping is compared against and what it records.
    pub fn add_source_mapping_for_private_name(&mut self, output: &[u8], span: Span, name: &str) {
        let token_name = self
            .original_name(span, name)
            .filter(|original| original.strip_prefix('#') != Some(name));
        self.add_source_mapping(output, span.start, token_name);
    }

    /// Get the source text `span` covers, which is the name to record unless nothing was renamed.
    fn original_name(&self, span: Span, name: &str) -> Option<&'a str> {
        debug_assert!(
            (span.end as usize) <= self.original_source.len(),
            "violated {}:{} <= {} for {name}",
            span.start,
            span.end,
            self.original_source.len()
        );
        self.original_source.get(span.start as usize..span.end as usize)
    }

    /// End the preceding source range before emitting generated code.
    pub fn add_unmapped_source_mapping(&mut self, output: &[u8]) {
        if self.last_position.is_none() {
            return;
        }
        self.update_generated_line_and_column(output);
        let token =
            oxc_sourcemap::Token::new(self.generated_line, self.generated_column, 0, 0, None, None);
        self.push_or_replace_token(token);
        self.last_position = None;
        self.last_token_has_name = false;
    }

    pub fn add_source_mapping(&mut self, output: &[u8], position: u32, name: Option<&'a str>) {
        if self.last_position == Some(position) {
            if let Some(name) = name
                && !self.last_token_has_name
            {
                let name_id = self.add_name(name);
                let token = self.tokens.last_mut().unwrap();
                *token = oxc_sourcemap::Token::new(
                    token.get_dst_line(),
                    token.get_dst_col(),
                    token.get_src_line(),
                    token.get_src_col(),
                    token.get_source_id(),
                    Some(name_id),
                );
                self.last_token_has_name = true;
            }
            return;
        }
        let (original_line, original_column) = self.search_original_line_and_column(position);
        self.update_generated_line_and_column(output);
        let name_id = name.map(|s| self.add_name(s));
        let token = oxc_sourcemap::Token::new(
            self.generated_line,
            self.generated_column,
            original_line,
            original_column,
            Some(0),
            name_id,
        );
        self.push_or_replace_token(token);
        self.last_position = Some(position);
        self.last_token_has_name = name_id.is_some();
    }

    fn push_or_replace_token(&mut self, token: oxc_sourcemap::Token) {
        // Consumers use the first mapping at a generated position. Replace an outer node's
        // mapping if nothing was printed before the next one (e.g. a removed `public` modifier).
        match self.tokens.last_mut() {
            Some(last)
                if last.get_dst_line() == token.get_dst_line()
                    && last.get_dst_col() == token.get_dst_col() =>
            {
                *last = token;
            }
            _ => self.tokens.push(token),
        }
    }

    fn add_name(&mut self, name: &'a str) -> u32 {
        match self.names_map.entry(name) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let id = u32::try_from(self.names.len())
                    .expect("sourcemap names length should fit in u32");
                entry.insert(id);
                self.names.push(name);
                id
            }
        }
    }

    #[expect(clippy::cast_possible_truncation)]
    fn search_original_line_and_column(&mut self, position: u32) -> (u32, u32) {
        // Positions before the cached line wrap past its length.
        let column = position.wrapping_sub(self.last_line_start);
        if column < self.last_line_ascii_len {
            return (self.last_line_lookup, column);
        }
        let original_line = self.search_original_line(position);

        // Store line index as starting point for next search
        self.last_line_lookup = original_line as u32;

        let line = &self.line_offset_tables.lines[original_line];
        self.last_line_start = line.byte_offset_to_start_of_line;
        self.last_line_ascii_len = if line.column_offsets_id.is_some() {
            0
        } else {
            self.line_offset_tables
                .lines
                .get(original_line + 1)
                .map_or(u32::MAX, |next| next.byte_offset_to_start_of_line)
                - self.last_line_start
        };
        let mut original_column = position - self.last_line_start;
        if let Some(column_offsets_id) = line.column_offsets_id {
            let column_offsets = &self.line_offset_tables.column_offsets[column_offsets_id];
            if original_column >= column_offsets.byte_offset_to_first {
                let offset = (original_column - column_offsets.byte_offset_to_first) as usize;
                let block = column_offsets.start as usize + offset / ColumnBlock::LEN;
                original_column = self.line_offset_tables.columns[block].column(offset);
            }
        }
        (original_line as u32, original_column)
    }

    /// Find line index for byte index `position`, using line offset table.
    ///
    /// Usually output code is roughly in same order as it was in original source,
    /// so line will be close to the line found in last call to this function.
    ///
    /// So do fast linear search first over a few lines, and fallback to slower binary search
    /// if this doesn't find the line.
    fn search_original_line(&self, position: u32) -> usize {
        let lines = &self.line_offset_tables.lines;
        let idx = self.last_line_lookup as usize;

        if position >= lines[idx].byte_offset_to_start_of_line {
            self.search_original_line_forwards(position)
        } else {
            self.search_original_line_backwards(position)
        }
    }

    /// Find line index for byte index `position`, starting search at `last_line_lookup`,
    /// and working forwards.
    ///
    /// Search forwards, looking for first line which starts *after* `position`.
    /// `position` then must be on the line before that one.
    fn search_original_line_forwards(&self, position: u32) -> usize {
        let lines = &self.line_offset_tables.lines;
        let last_idx = self.last_line_lookup as usize;

        let start_idx = last_idx + 1;
        let end_idx = start_idx + LINE_SEARCH_LINEAR_ITERATIONS;

        // We have a fast path for when there are more than `LINE_SEARCH_LINEAR_ITERATIONS` lines
        // to search (common case unless file is very short).
        // Fast path is do linear search on first `LINE_SEARCH_LINEAR_ITERATIONS` lines,
        // then fallback to binary search over remaining lines.
        // If less than `LINE_SEARCH_LINEAR_ITERATIONS` lines to search, just do linear search,
        // but that's slower as number of lines being searched is not constant, so loop cannot be unrolled.
        if end_idx > lines.len() {
            // Less than `LINE_SEARCH_LINEAR_ITERATIONS` lines to search. Take slow path.
            // Unless file is very short, this branch is rarely taken.
            return self.search_original_line_forwards_when_few_lines(position);
        }

        // Linear search for `LINE_SEARCH_LINEAR_ITERATIONS` lines.
        // Compiler should unroll this loop as it has constant number of iterations.
        // https://godbolt.org/z/heh1cnYa4
        for (line_idx, line) in lines[start_idx..end_idx].iter().enumerate() {
            if line.byte_offset_to_start_of_line > position {
                // This line starts after `position`. `position` must be on previous line.
                return start_idx + line_idx - 1;
            }
        }

        // Line not found yet. Binary search over remaining lines.
        lines[end_idx..].partition_point(|line| line.byte_offset_to_start_of_line <= position)
            + end_idx
            - 1
    }

    #[cold]
    fn search_original_line_forwards_when_few_lines(&self, position: u32) -> usize {
        let lines = &self.line_offset_tables.lines;
        let last_idx = self.last_line_lookup as usize;
        let start_idx = last_idx + 1;

        for (line_idx, line) in lines[start_idx..].iter().enumerate() {
            if line.byte_offset_to_start_of_line > position {
                // This line starts after `position`. `position` must be on previous line.
                return start_idx + line_idx - 1;
            }
        }

        // No line starts after `position`. `position` must be on last line.
        lines.len() - 1
    }

    #[cold]
    fn search_original_line_backwards(&self, position: u32) -> usize {
        let lines = &self.line_offset_tables.lines;
        let end = self.last_line_lookup as usize;
        let start = end.saturating_sub(LINE_SEARCH_LINEAR_ITERATIONS);

        if let Some(idx) =
            lines[start..end].iter().rposition(|line| line.byte_offset_to_start_of_line <= position)
        {
            return start + idx;
        }

        // Line zero starts at byte zero, so the remaining prefix contains a match.
        lines[..start].partition_point(|line| line.byte_offset_to_start_of_line <= position) - 1
    }

    /// Cover the current generated line, which is being left without a token: add one at its
    /// column 0 which repeats the original position of the last token.
    ///
    /// Without this, a generated line which no mapping reaches (the continuation lines of a
    /// multi-line template literal, or the debug object printed for a dev-mode `jsxDEV` call)
    /// has no segment, and source map consumers resolve none of its positions. Istanbul, for
    /// example, drops coverage entries which start or end on such a line.
    /// esbuild covers these lines the same way (`coverLinesWithoutMappings`).
    ///
    /// Nothing is added before the first token, or after an unmapped token, which marks output
    /// the printer deliberately left without a mapping.
    #[cold]
    #[inline(never)]
    fn cover_line(&mut self) {
        if let Some(&last) = self.tokens.last()
            && let Some(source_id) = last.get_source_id()
        {
            self.tokens.push(oxc_sourcemap::Token::new(
                self.generated_line,
                0,
                last.get_src_line(),
                last.get_src_col(),
                Some(source_id),
                None,
            ));
        }
    }

    /// Scan the output printed since the last call, advancing the generated line and column,
    /// and cover the lines left without a token (see [`Self::cover_line`]).
    ///
    /// Callers other than [`Self::finalize`] must add a token on the line this ends on, so the
    /// next scan starts on the line of the last token.
    #[expect(clippy::cast_possible_truncation)]
    fn update_generated_line_and_column(&mut self, output: &[u8]) {
        let len = output.len();
        let start_index = self.last_generated_update;
        debug_assert!(
            self.tokens.last().is_none_or(|token| token.get_dst_line() == self.generated_line),
            "the line a scan starts on should have the last token"
        );

        // Short runs between mappings often contain only ASCII. Read the last
        // vector/word and discard bytes already accounted for by the previous mapping.
        let delta = len - start_index;
        if delta == 0 {
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if delta <= 16
            && let Some(bytes) = output.last_chunk::<16>()
            && (special_mask_sse2(bytes) >> (16 - delta)) == 0
        {
            self.generated_column += delta as u32;
            self.last_generated_update = len;
            return;
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        if delta <= STRIDE
            && let Some(bytes) = output.last_chunk::<STRIDE>()
            && special_bytes(u64::from_le_bytes(*bytes) >> (8 * (STRIDE - delta))) == 0
        {
            self.generated_column += delta as u32;
            self.last_generated_update = len;
            return;
        }

        // Find last line break
        let mut line_start_index = start_index;
        let mut idx = start_index;
        let mut excess_bytes = 0;

        while idx < len {
            if output[idx].is_ascii() {
                idx += Self::find_ascii_line_end(&output[idx..]);
                if idx >= len {
                    break;
                }
            }

            let byte = output[idx];
            match byte {
                b'\n' => {}
                b'\r' => {
                    // Handle Windows-specific "\r\n" newlines
                    if output.get(idx + 1) == Some(&b'\n') {
                        idx += 1;
                    }
                }
                _ => {
                    if byte == LS_OR_PS_FIRST_BYTE
                        && let Some(next) = output.get(idx + 1..idx + 3)
                        && (next == LS_LAST_2_BYTES || next == PS_LAST_2_BYTES)
                    {
                        idx += 2;
                    } else {
                        // UTF-8 lead bytes encode the width in their leading ones.
                        // Only four-byte characters need two UTF-16 code units.
                        let width = byte.leading_ones() as usize;
                        excess_bytes += width - 1 - usize::from(width == 4);
                        idx += width;
                        continue;
                    }
                }
            }

            // Line break found.
            // Every call except the one in `finalize` is followed by adding a token on the line
            // it ends on, so the line it starts on has the last token. A line left after an
            // earlier line break in this call has no token.
            if line_start_index != start_index {
                self.cover_line();
            }
            line_start_index = idx + 1;
            self.generated_line += 1;
            self.generated_column = 0;
            excess_bytes = 0;
            idx += 1;
        }

        self.generated_column += (len - line_start_index - excess_bytes) as u32;
        self.last_generated_update = len;
    }

    /// Find the first CR, LF, or non-ASCII byte, or return the input length.
    fn find_ascii_line_end(bytes: &[u8]) -> usize {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            find_ascii_line_end_simd(bytes)
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        {
            find_ascii_line_end_swar(bytes)
        }
    }

    /// Populate UTF-16 column tables for a line starting at `line_byte_offset` whose first
    /// non-ASCII byte is at `first_non_ascii`, returning the byte offset of the next line
    /// if a line terminator is found before EOF.
    #[cold]
    #[inline(never)]
    #[expect(clippy::cast_possible_truncation)]
    fn push_unicode_line(
        content: &str,
        lines: &mut [Line],
        column_offsets: &mut IndexVec<ColumnOffsetsId, ColumnOffsets>,
        columns: &mut Vec<ColumnBlock>,
        line_byte_offset: u32,
        first_non_ascii: usize,
    ) -> Option<u32> {
        let byte_offset_from_line_start = first_non_ascii as u32 - line_byte_offset;

        // Record where this line's column table starts in the shared buffer.
        // Each byte before this line adds at most one entry, so `start <= content.len()` fits in `u32`.
        let start = columns.len() as u32;
        let line = lines.last_mut().unwrap();
        line.column_offsets_id = Some(
            column_offsets
                .push(ColumnOffsets { byte_offset_to_first: byte_offset_from_line_start, start }),
        );

        let mut block = ColumnBlock { base: byte_offset_from_line_start, increments: 0 };
        let mut next_offset = first_non_ascii as u32;
        let remaining = &content[first_non_ascii..];
        for (offset, ch) in remaining.char_indices() {
            let end = offset + ch.len_utf8();
            if end / ColumnBlock::LEN != offset / ColumnBlock::LEN {
                let base = block.base + block.increments.count_ones();
                columns.push(block);
                block = ColumnBlock { base, increments: 0 };
            }
            let bits = if ch.len_utf16() == 2 { 3 } else { 1 };
            block.increments |= bits << (2 * (end % ColumnBlock::LEN));

            if matches!(ch, '\r' | '\n' | LS | PS) {
                columns.push(block);
                next_offset += end as u32;
                if ch == '\r' && remaining.as_bytes().get(end) == Some(&b'\n') {
                    next_offset += 1;
                }
                return Some(next_offset);
            }
        }

        columns.push(block);
        None
    }

    /// Bulk SIMD chunked line-offset table builder.
    ///
    /// Processes `CHUNK` bytes per mask and drains all special bytes in the chunk with
    /// `trailing_zeros` + `mask &= mask - 1`, avoiding restarting vector loads at every newline.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[expect(clippy::inline_always, clippy::cast_possible_truncation)]
    #[inline(always)]
    fn generate_line_offset_tables_chunked<const CHUNK: usize, F>(
        content: &str,
        chunk_mask: F,
    ) -> LineOffsetTables
    where
        F: Fn(&[u8; CHUNK]) -> u32,
    {
        let bytes = content.as_bytes();
        let len = bytes.len();
        let mut lines = Vec::with_capacity(len / 24 + 1);
        let mut column_offsets = IndexVec::new();
        // Append all Unicode lines' column tables directly to a shared buffer.
        let mut columns = Vec::new();
        lines.push(Line { byte_offset_to_start_of_line: 0, column_offsets_id: None });

        let mut line_byte_offset = 0_u32;
        let mut pos = 0_usize;

        while pos + CHUNK <= len {
            let chunk: &[u8; CHUNK] = bytes[pos..pos + CHUNK].try_into().unwrap();
            let mut mask = chunk_mask(chunk);
            let mut next_pos = pos + CHUNK;

            while mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                let idx = pos + tz;
                let b = bytes[idx];
                if b == b'\n' {
                    line_byte_offset = (idx + 1) as u32;
                    lines.push(Line {
                        byte_offset_to_start_of_line: line_byte_offset,
                        column_offsets_id: None,
                    });
                    mask &= mask - 1;
                } else if b == b'\r' {
                    mask &= mask - 1;
                    if bytes.get(idx + 1) == Some(&b'\n') {
                        line_byte_offset = (idx + 2) as u32;
                        lines.push(Line {
                            byte_offset_to_start_of_line: line_byte_offset,
                            column_offsets_id: None,
                        });
                        if tz + 1 < CHUNK {
                            debug_assert_eq!(mask.trailing_zeros() as usize, tz + 1);
                            mask &= mask - 1;
                        } else {
                            debug_assert_eq!(mask, 0);
                            next_pos = idx + 2;
                        }
                    } else {
                        line_byte_offset = (idx + 1) as u32;
                        lines.push(Line {
                            byte_offset_to_start_of_line: line_byte_offset,
                            column_offsets_id: None,
                        });
                    }
                } else {
                    let Some(next_line) = Self::push_unicode_line(
                        content,
                        &mut lines,
                        &mut column_offsets,
                        &mut columns,
                        line_byte_offset,
                        idx,
                    ) else {
                        return LineOffsetTables { lines, column_offsets, columns };
                    };
                    line_byte_offset = next_line;
                    lines.push(Line {
                        byte_offset_to_start_of_line: line_byte_offset,
                        column_offsets_id: None,
                    });
                    next_pos = next_line as usize;
                    break;
                }
            }
            pos = next_pos;
        }

        while pos < len {
            let b = bytes[pos];
            if b == b'\n' {
                pos += 1;
                line_byte_offset = pos as u32;
                lines.push(Line {
                    byte_offset_to_start_of_line: line_byte_offset,
                    column_offsets_id: None,
                });
            } else if b == b'\r' {
                pos += 1 + usize::from(bytes.get(pos + 1) == Some(&b'\n'));
                line_byte_offset = pos as u32;
                lines.push(Line {
                    byte_offset_to_start_of_line: line_byte_offset,
                    column_offsets_id: None,
                });
            } else if !b.is_ascii() {
                let Some(next_line) = Self::push_unicode_line(
                    content,
                    &mut lines,
                    &mut column_offsets,
                    &mut columns,
                    line_byte_offset,
                    pos,
                ) else {
                    return LineOffsetTables { lines, column_offsets, columns };
                };
                line_byte_offset = next_line;
                lines.push(Line {
                    byte_offset_to_start_of_line: line_byte_offset,
                    column_offsets_id: None,
                });
                pos = next_line as usize;
            } else {
                pos += 1;
            }
        }

        LineOffsetTables { lines, column_offsets, columns }
    }

    /// 32-byte AVX2 specialization of [`Self::generate_line_offset_tables_chunked`].
    ///
    /// # Safety
    /// Caller must ensure the CPU supports AVX2.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx2")]
    unsafe fn generate_line_offset_tables_avx2(content: &str) -> LineOffsetTables {
        // SAFETY: Caller guarantees AVX2, and this function is compiled with AVX2 enabled.
        Self::generate_line_offset_tables_chunked::<32, _>(content, |chunk| unsafe {
            special_mask_avx2(chunk)
        })
    }

    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "sse2"))))]
    fn generate_line_offset_tables_swar(content: &str) -> LineOffsetTables {
        let mut lines = Vec::with_capacity(content.len() / 24 + 1);
        let mut column_offsets = IndexVec::new();
        // Append all Unicode lines' column tables directly to a shared buffer.
        let mut columns = Vec::new();

        // Process content line-by-line.
        // For each line, start by assuming line will be entirely ASCII, and scan in words.
        // If line is all ASCII, UTF-8 columns and UTF-16 columns are the same,
        // so no column table is needed. This is the fast path for common case.
        // If a Unicode character found, read rest of line char-by-char, populating `columns` Vec.
        // At end of line, go back to top of outer loop, and again assume ASCII for next line.
        let mut line_byte_offset = 0;
        loop {
            lines.push(Line {
                byte_offset_to_start_of_line: line_byte_offset,
                column_offsets_id: None,
            });

            let remaining = &content.as_bytes()[line_byte_offset as usize..];

            let ascii_end = find_ascii_line_end_swar(remaining);
            let Some(&byte) = remaining.get(ascii_end) else {
                // EOF reached, and remainder of file is plain ASCII.
                break;
            };

            // ASCII line: UTF-8 and UTF-16 columns are identical, so no column table is needed.
            if byte.is_ascii() {
                #[expect(clippy::cast_possible_truncation)]
                let mut byte_offset_from_line_start = ascii_end as u32 + 1;
                // Handle Windows-specific "\r\n" newlines, including across word boundaries.
                if byte == b'\r'
                    && remaining.get(byte_offset_from_line_start as usize) == Some(&b'\n')
                {
                    byte_offset_from_line_start += 1;
                }

                // Line break found.
                // `byte_offset_from_line_start` is now the length of line *including* line break.
                line_byte_offset += byte_offset_from_line_start;
                continue;
            }

            // Slow path: process the rest of the line char-by-char, starting at the first
            // non-ASCII byte (which may itself start a Unicode line break such as LS/PS).
            let Some(next_line) = Self::push_unicode_line(
                content,
                &mut lines,
                &mut column_offsets,
                &mut columns,
                line_byte_offset,
                line_byte_offset as usize + ascii_end,
            ) else {
                break;
            };
            line_byte_offset = next_line;
        }

        LineOffsetTables { lines, column_offsets, columns }
    }

    fn generate_line_offset_tables(content: &str) -> LineOffsetTables {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            if content.len() >= 32 && has_avx2() {
                // SAFETY: `has_avx2()` confirmed AVX2 support on this CPU.
                return unsafe { Self::generate_line_offset_tables_avx2(content) };
            }
            Self::generate_line_offset_tables_chunked::<16, _>(content, special_mask_sse2)
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        {
            Self::generate_line_offset_tables_swar(content)
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn builder_ascii() {
        assert_mapping("", &[(0, 0, 0)]);
        assert_mapping("a", &[(0, 0, 0), (1, 0, 1)]);
        assert_mapping("\n", &[(0, 0, 0), (1, 1, 0)]);
        assert_mapping("a\n", &[(0, 0, 0), (1, 0, 1), (2, 1, 0)]);
        assert_mapping("\na", &[(0, 0, 0), (1, 1, 0), (2, 1, 1)]);
        assert_mapping(
            "ab\ncd\n\nef",
            &[
                (0, 0, 0),
                (1, 0, 1),
                (2, 0, 2),
                (3, 1, 0),
                (4, 1, 1),
                (5, 1, 2),
                (6, 2, 0),
                (7, 3, 0),
                (8, 3, 1),
                (9, 3, 2),
            ],
        );

        assert_mapping("\r", &[(0, 0, 0), (1, 1, 0)]);
        assert_mapping("\r\r", &[(0, 0, 0), (1, 1, 0), (2, 2, 0)]);
        assert_mapping("a\ra", &[(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)]);

        assert_mapping("\r\n", &[(0, 0, 0), (1, 0, 1), (2, 1, 0)]);
        assert_mapping("\r\n\r\n", &[(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1), (4, 2, 0)]);
        assert_mapping("a\r\na", &[(0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 1, 0), (4, 1, 1)]);
    }

    #[test]
    fn builder_ascii_line_break_boundaries() {
        // Lengths either side of SWAR word boundaries, plus one spanning many words.
        for prefix_len in [0_u32, 7, 8, 15, 16, 1023] {
            for terminator in ["\n", "\r", "\r\n"] {
                let source = format!("{}{terminator}x", "a".repeat(prefix_len as usize));
                let next_line = prefix_len + u32::try_from(terminator.len()).unwrap();
                assert_mapping(
                    &source,
                    &[(prefix_len, 0, prefix_len), (next_line, 1, 0), (next_line + 1, 1, 1)],
                );
                assert!(
                    SourcemapBuilder::generate_line_offset_tables(&source)
                        .column_offsets
                        .is_empty()
                );
            }
        }
    }

    #[test]
    fn builder_unicode() {
        assert_mapping("Ö", &[(0, 0, 0), (2, 0, 1)]);
        assert_mapping("ÖÖ", &[(0, 0, 0), (2, 0, 1), (4, 0, 2)]);
        assert_mapping("Ö\n", &[(0, 0, 0), (2, 0, 1), (3, 1, 0)]);
        assert_mapping("ÖÖ\n", &[(0, 0, 0), (2, 0, 1), (4, 0, 2), (5, 1, 0)]);
        assert_mapping("\nÖ", &[(0, 0, 0), (1, 1, 0), (3, 1, 1)]);
        assert_mapping("\nÖÖ", &[(0, 0, 0), (1, 1, 0), (3, 1, 1), (5, 1, 2)]);
        assert_mapping("Ö\nÖ", &[(0, 0, 0), (2, 0, 1), (3, 1, 0), (5, 1, 1)]);
        assert_mapping("\nÖÖ\n", &[(0, 0, 0), (1, 1, 0), (3, 1, 1), (5, 1, 2), (6, 2, 0)]);
        assert_mapping("Ö\ra", &[(0, 0, 0), (2, 0, 1), (3, 1, 0), (4, 1, 1)]);
        assert_mapping("Ö\r\na", &[(0, 0, 0), (2, 0, 1), (3, 0, 2), (4, 1, 0), (5, 1, 1)]);
    }

    #[test]
    fn builder_mixed_unicode_line_terminators() {
        assert_mapping(
            "a\u{2028}😀\r\né\u{2029}中\rb\n",
            &[
                (0, 0, 0),
                (1, 0, 1),
                (4, 1, 0),
                (8, 1, 2),
                (9, 1, 3),
                (10, 2, 0),
                (12, 2, 1),
                (15, 3, 0),
                (18, 3, 1),
                (19, 4, 0),
                (20, 4, 1),
                (21, 5, 0),
            ],
        );
    }

    #[test]
    fn ascii_scan_stops_at_unicode() {
        // Lengths either side of SWAR word boundaries, plus one spanning many words.
        for prefix_len in [0, 7, 8, 15, 16, 1023] {
            let prefix = "x".repeat(prefix_len);
            assert_eq!(SourcemapBuilder::find_ascii_line_end(prefix.as_bytes()), prefix_len);
            for terminator in ["\n", "\r", "\r\n", "\u{2028}", "\u{2029}", "Ö", "𝄞"] {
                // A distant CR/LF must not make the scan skip over a Unicode separator.
                let source = format!("{prefix}{terminator}{}\n", "x".repeat(4096));
                assert_eq!(SourcemapBuilder::find_ascii_line_end(source.as_bytes()), prefix_len);
            }
        }
    }

    #[test]
    fn ascii_scan_word_and_tail_bytes() {
        // Exercise each byte value at every position across scalar, SWAR, SSE2, AVX2,
        // and overlapping-tail boundaries (0..=80 bytes).
        for len in 1..=80 {
            for index in 0..len {
                for byte in 0..=u8::MAX {
                    let mut bytes = vec![b'x'; len];
                    bytes[index] = byte;
                    let expected =
                        if matches!(byte, b'\n' | b'\r' | 0x80..=0xff) { index } else { len };
                    assert_eq!(SourcemapBuilder::find_ascii_line_end(&bytes), expected);
                    assert_eq!(find_ascii_line_end_swar(&bytes), expected);
                }
            }
        }

        // Subtraction can mark bytes after a match too; the first match must be used.
        for bytes in [b"xx\n\x0b\r\x0cxx", b"xx\r\x0c\n\x0bxx", b"xx\x80\n\x0bxxx"] {
            assert_eq!(SourcemapBuilder::find_ascii_line_end(bytes), 2);
            assert_eq!(find_ascii_line_end_swar(bytes), 2);
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[test]
    fn ascii_scan_simd_backend_parity() {
        for len in 0..=96 {
            let mut bytes = vec![b'a'; len];
            assert_eq!(find_ascii_line_end_simd(&bytes), len);
            assert_eq!(find_ascii_line_end_swar(&bytes), len);
            if len >= 16 {
                assert_eq!(find_ascii_line_end_sse2_from(&bytes, 0), len);
            }
            if len >= 32 && has_avx2() {
                // SAFETY: `has_avx2()` checked above, `len >= 32`, `bytes[..0]` is empty.
                assert_eq!(unsafe { find_ascii_line_end_avx2(&bytes, 0) }, len);
            }

            for pos in 0..len {
                for special in [b'\n', b'\r', 0x80, 0xC3, 0xE2, 0xFF] {
                    bytes[pos] = special;
                    assert_eq!(find_ascii_line_end_simd(&bytes), pos);
                    assert_eq!(find_ascii_line_end_swar(&bytes), pos);
                    if len >= 16 {
                        assert_eq!(find_ascii_line_end_sse2_from(&bytes, 0), pos);
                    }
                    if len >= 32 && has_avx2() {
                        // SAFETY: `has_avx2()` checked above, `len >= 32`, `bytes[..0]` is empty.
                        assert_eq!(unsafe { find_ascii_line_end_avx2(&bytes, 0) }, pos);
                    }
                }
                bytes[pos] = b'a';
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[test]
    fn line_offset_tables_simd_swar_parity() {
        let mut cases: Vec<String> = vec![
            String::new(),
            "a".to_string(),
            "\n".to_string(),
            "\r".to_string(),
            "\r\n".to_string(),
            "é\r\n".to_string(),
            "é\u{2028}".to_string(),
            "a\né".to_string(),
        ];

        // Place every terminator and Unicode pattern across 16-byte and 32-byte boundaries,
        // including CRLF split across chunk boundaries and mixed ASCII + Unicode chunks.
        for prefix_len in 0..=66 {
            let prefix = "a".repeat(prefix_len);
            for suffix in [
                "\n",
                "\r",
                "\r\n",
                "\r\r\n",
                "\r\n\r\nb",
                "\n\n\r\nb\n",
                "\n\r\né😀\npost\r\n",
                "é\r\n",
                "😀\u{2028}b\r\nc",
                "\u{2029}x",
                "a\né\nb\r\nc",
            ] {
                cases.push(format!("{prefix}{suffix}"));
            }
        }

        for source in &cases {
            let expected = SourcemapBuilder::generate_line_offset_tables_swar(source);
            let sse2 = SourcemapBuilder::generate_line_offset_tables_chunked::<16, _>(
                source,
                special_mask_sse2,
            );
            assert_eq!(sse2, expected, "SSE2 mismatch on {source:?}");
            if has_avx2() {
                // SAFETY: `has_avx2()` checked above.
                let avx2 = unsafe { SourcemapBuilder::generate_line_offset_tables_avx2(source) };
                assert_eq!(avx2, expected, "AVX2 mismatch on {source:?}");
            }
            assert_eq!(
                SourcemapBuilder::generate_line_offset_tables(source),
                expected,
                "dispatched mismatch on {source:?}"
            );
        }
    }

    #[test]
    fn generated_line_and_column_short_run_boundaries() {
        // Directly test the short-run fast path for `delta = 1..=16` with special bytes
        // immediately before the suffix (must stay ASCII fast path) and at every index
        // inside the suffix (must fall back and compute the exact line and column).
        for prefix_len in [16usize, 17, 24, 32] {
            for delta in 1..=16usize {
                // Special byte immediately before the `delta`-byte ASCII suffix.
                let mut output = vec![b'a'; prefix_len + delta];
                output[prefix_len - 1] = b'\n';
                let mut builder = SourcemapBuilder::new(Path::new("x.js"), "");
                builder.update_generated_line_and_column(&output[..prefix_len]);
                assert_eq!((builder.generated_line, builder.generated_column), (1, 0));
                builder.update_generated_line_and_column(&output);
                assert_eq!(
                    (builder.generated_line, builder.generated_column),
                    (1, u32::try_from(delta).unwrap()),
                    "clean suffix mismatch: prefix_len={prefix_len}, delta={delta}"
                );

                // Special byte at every position inside the `delta`-byte suffix.
                for offset in 0..delta {
                    for &(special, expected_line, expected_col) in &[
                        ("\n", 2_u32, u32::try_from(delta - offset - 1).unwrap()),
                        ("\r", 2_u32, u32::try_from(delta - offset - 1).unwrap()),
                    ] {
                        let mut s = format!("{}\n", "a".repeat(prefix_len - 1));
                        s.push_str(&"b".repeat(offset));
                        s.push_str(special);
                        s.push_str(&"c".repeat(delta - offset - 1));
                        let mut b = SourcemapBuilder::new(Path::new("x.js"), "");
                        b.update_generated_line_and_column(&s.as_bytes()[..prefix_len]);
                        b.update_generated_line_and_column(s.as_bytes());
                        assert_eq!(
                            (b.generated_line, b.generated_column),
                            (expected_line, expected_col),
                            "special {special:?} at offset={offset}, delta={delta}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn builder_unicode_columns_at_word_boundaries() {
        for prefix_len in 0..=16 {
            for unicode in [
                "é",
                "中",
                "😀",
                "😀0123456789中é😀0123456789😀",
                "é0123456789abc",
                "é0123456789ab",
                "é0123456789ab😀",
            ] {
                for terminator in ["\n", "\r", "\r\n", "\u{2028}", "\u{2029}"] {
                    // Alternate ASCII and Unicode lines, then finish with a Unicode EOF
                    // entry. Different prefixes exercise every word alignment.
                    let unicode_line = format!("{}{unicode}x", "a".repeat(prefix_len));
                    let source = format!(
                        "{}{unicode_line}",
                        format!("{unicode_line}{terminator}ascii\n").repeat(20)
                    );
                    let mut builder = SourcemapBuilder::new(Path::new("x.js"), &source);
                    let mut expected = Vec::new();
                    let (mut line, mut column) = (0, 0);
                    let mut chars = source.chars().peekable();
                    while let Some(ch) = chars.next() {
                        expected.extend(std::iter::repeat_n((line, column), ch.len_utf8()));
                        match ch {
                            '\r' => {
                                if chars.peek() == Some(&'\n') {
                                    chars.next();
                                    expected.push((line, column + 1));
                                }
                                line += 1;
                                column = 0;
                            }
                            '\n' | LS | PS => {
                                line += 1;
                                column = 0;
                            }
                            _ => column += u32::try_from(ch.len_utf16()).unwrap(),
                        }
                    }
                    expected.push((line, column));

                    // Include positions inside multibyte chars and CRLF, and reverse
                    // the lookups to exercise the cached line search in both directions.
                    for (position, expected) in
                        expected.iter().enumerate().chain(expected.iter().enumerate().rev())
                    {
                        assert_eq!(
                            builder
                                .search_original_line_and_column(u32::try_from(position).unwrap()),
                            *expected,
                            "prefix {prefix_len}, Unicode {unicode:?}, terminator {terminator:?}, position {position}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn builder_many_unicode_line_separators() {
        // Without bounding the ASCII scan, each LS/PS rescans the remaining suffix: O(n²).
        const LINE_COUNT: usize = 256_000;
        for separator in [LS, PS] {
            let source = format!("x;{separator}").repeat(LINE_COUNT);
            let tables = SourcemapBuilder::generate_line_offset_tables(&source);
            assert_eq!(tables.lines.len(), LINE_COUNT + 1);
            assert_eq!(tables.column_offsets.len(), LINE_COUNT);
            assert_eq!(tables.columns.len(), LINE_COUNT);
            for (index, line) in tables.lines.iter().enumerate() {
                assert_eq!(line.byte_offset_to_start_of_line as usize, index * 5);
                if index == LINE_COUNT {
                    assert!(line.column_offsets_id.is_none());
                } else {
                    let offsets = &tables.column_offsets[line.column_offsets_id.unwrap()];
                    assert_eq!(offsets.byte_offset_to_first, 2);
                    let start = offsets.start as usize;
                    assert_eq!(start, index);
                    assert_eq!(tables.columns[start].base, 2);
                }
            }
        }
    }

    #[test]
    fn builder_with_unordered_position() {
        assert_mapping("\na\nb", &[(4, 2, 1), (0, 0, 0), (1, 1, 0), (2, 1, 1), (3, 2, 0)]);
    }

    fn assert_mapping(source: &str, mappings: &[(u32, u32, u32)]) {
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), source);
        for (position, expected_line, expected_col) in mappings.iter().copied() {
            let (line, col) = builder.search_original_line_and_column(position);
            assert_eq!(
                builder.search_original_line_and_column(position),
                (expected_line, expected_col),
                "Incorrect mapping for '{source}' - position {position} = line {line}, column {col}"
            );
        }
    }

    #[test]
    fn add_source_mapping() {
        fn create_mappings(source: &str, line: u32, column: u32) {
            let mut builder = SourcemapBuilder::new(Path::new("x.js"), source);
            let output: Vec<u8> = source.as_bytes().into();
            for (i, _ch) in source.char_indices() {
                #[expect(clippy::cast_possible_truncation)]
                builder.add_source_mapping(&output, i as u32, None);
                assert!(
                    builder.generated_line == line && builder.generated_column == column,
                    "Incorrect generated mapping for '{source}' ({:?}) starting at {i} - line {}, column {}",
                    source.as_bytes(),
                    builder.generated_line,
                    builder.generated_column
                );
                assert_eq!(builder.last_generated_update, source.len());
            }
        }

        create_mappings("", 0, 0);
        create_mappings("abc", 0, 3);
        create_mappings("\n", 1, 0);
        create_mappings("\n\n\n", 3, 0);
        create_mappings("\r", 1, 0);
        create_mappings("\r\r\r", 3, 0);
        create_mappings("\r\n", 1, 0);
        create_mappings("\r\n\r\n\r\n", 3, 0);
        create_mappings("\nabc", 1, 3);
        create_mappings("abc\n", 1, 0);
        create_mappings("\rabc", 1, 3);
        create_mappings("abc\r", 1, 0);
        create_mappings("\r\nabc", 1, 3);
        create_mappings("abc\r\n", 1, 0);
        create_mappings("ÖÖ\nÖ\nÖÖÖ", 2, 3);
        create_mappings("😀é中€\r\n😄€é中x", 1, 6);
        create_mappings("😀é中€\u{2028}😀😀\u{2029}é€😄", 2, 4);
        create_mappings("\u{2028}", 1, 0);
        create_mappings("\u{2029}", 1, 0);
        create_mappings("a\u{2028}b", 1, 1);
        create_mappings("a\u{2029}b", 1, 1);
        create_mappings("`\u{2028}`", 1, 1);
        create_mappings("`\u{2029}`", 1, 1);

        // Long lines (>= 8 bytes) to exercise the SWAR boring-byte fast-forward in
        // `update_generated_line_and_column`, with line breaks / unicode at various offsets.
        create_mappings("abcdefghijklmnop", 0, 16);
        create_mappings("abcdefgh\nijklmnop", 1, 8);
        create_mappings("abcdefghijklmnop\n", 1, 0);
        create_mappings("\nabcdefghijklmnop", 1, 16);
        create_mappings("aaaaaaaaaa\r\nbbbbbbbbbb", 1, 10);
        create_mappings("aaaaaaaaaa\rbbbbbbbbbb", 1, 10);
        create_mappings("aaaaaaaaÖbbbbbbbb", 0, 17);
        create_mappings("aaaaaaaaaaaaaaaa\u{2028}bbbbbbbbbbbbbbbb", 1, 16);
        create_mappings("abcdefghijklmnopqrstuvwxyz0123456789", 0, 36);
        // Line breaks straddling the 8-byte SWAR word boundary (`\r` at index 7).
        create_mappings("aaaaaaa\r\nbbbbbbbb", 1, 8);
        create_mappings("aaaaaaa\rbbbbbbbb", 1, 8);
    }

    #[test]
    fn generated_line_and_column_ascii_tails() {
        for prefix_len in 0..=24 {
            for (suffix, expected_line, expected_column) in [
                ("", 0, prefix_len),
                ("1234567\n", 1, 0),
                ("12345678", 0, prefix_len + 8),
                ("\txyz", 0, prefix_len + 4),
                ("é😀", 0, prefix_len + 3),
                ("\nxyz", 1, 3),
                ("\rxyz", 1, 3),
                ("\r\nxyz", 1, 3),
                ("\u{2028}xyz", 1, 3),
                ("\u{2029}xyz", 1, 3),
            ] {
                let output = format!("{}{suffix}", "a".repeat(prefix_len as usize));
                // Scan the whole output and then just the suffix after an earlier mapping.
                for split in [0, prefix_len as usize] {
                    let mut builder = SourcemapBuilder::new(Path::new("x.js"), "");
                    builder.update_generated_line_and_column(&output.as_bytes()[..split]);
                    builder.update_generated_line_and_column(output.as_bytes());
                    assert_eq!(
                        (builder.generated_line, builder.generated_column),
                        (expected_line, expected_column),
                        "prefix length {prefix_len}, suffix {suffix:?}, split {split}"
                    );
                    assert_eq!(builder.last_generated_update, output.len());
                }
            }
        }
    }

    #[test]
    fn add_source_mapping_for_name() {
        let source = "abcde";
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), source);
        builder.add_source_mapping_for_name(b"", Span::new(0, 1), &source[..1]);
        builder.add_source_mapping_for_name(b"a", Span::new(1, 2), "c");
        let copied = source[2..3].to_owned();
        builder.add_source_mapping_for_name(b"ac", Span::new(2, 3), &copied);
        builder.add_source_mapping_for_name(b"acc", Span::new(3, 5), &source[3..4]);
        let sm = builder.into_sourcemap();
        let names = sm.get_source_view_tokens().map(|token| token.get_name()).collect::<Vec<_>>();
        assert_eq!(names, [None, Some("b"), None, Some("de")]);
    }

    #[test]
    fn duplicate_source_mappings_preserve_names_and_coordinates() {
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), "first second");
        builder.add_source_mapping(b"", 0, None);
        builder.add_source_mapping(b"(a", 0, Some("first"));
        builder.add_source_mapping(b"(a", 0, Some("ignored"));
        builder.add_source_mapping(b"(a\n", 6, None);
        builder.add_source_mapping(b"(a\nb", 6, Some("second"));
        builder.add_source_mapping(b"(a\nb", 6, None);
        builder.add_source_mapping(b"(a\nb", 6, Some("ignored"));

        let sm = builder.into_sourcemap();
        let tokens = sm
            .get_source_view_tokens()
            .map(|token| {
                (
                    token.get_dst_line(),
                    token.get_dst_col(),
                    token.get_src_line(),
                    token.get_src_col(),
                    token.get_name(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(tokens, [(0, 0, 0, 0, Some("first")), (1, 0, 0, 6, Some("second"))]);
        assert_eq!(sm.get_names().collect::<Vec<_>>(), ["first", "second"]);
    }

    #[test]
    fn add_source_mapping_for_name_from_private_identifier() {
        // A transform can print a plain identifier where the source had a private one.
        // The `#` is part of the region the mapping describes, so it is part of the name recorded.
        let output = b"foo";
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), "#foo");
        builder.add_source_mapping_for_name(output, Span::new(0, 4), "foo");
        let sm = builder.into_sourcemap();
        assert_eq!(
            sm.get_source_view_token(0_u32)
                .as_ref()
                .and_then(oxc_sourcemap::SourceViewToken::get_name),
            Some("#foo")
        );
    }

    #[test]
    fn add_source_mapping_for_private_name() {
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), "#a#b");
        builder.add_source_mapping_for_private_name(b"", Span::new(0, 2), "a");
        builder.add_source_mapping_for_private_name(b"#a", Span::new(2, 4), "c");
        let sm = builder.into_sourcemap();
        // The name `#a` not change.
        assert_eq!(
            sm.get_source_view_token(0_u32)
                .as_ref()
                .and_then(oxc_sourcemap::SourceViewToken::get_name),
            None
        );
        // The name `#b` -> `#c`, save `#b` to token, `#` included.
        assert_eq!(
            sm.get_source_view_token(1_u32)
                .as_ref()
                .and_then(oxc_sourcemap::SourceViewToken::get_name),
            Some("#b")
        );
    }

    #[test]
    fn add_source_mapping_for_private_name_from_plain_identifier() {
        // A transform can print a private identifier where the source had a plain one.
        // The token still differs from the source text, so the original name is recorded.
        let output = b"#foo";
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), "ffoo");
        builder.add_source_mapping_for_private_name(output, Span::new(0, 4), "foo");
        let sm = builder.into_sourcemap();
        assert_eq!(
            sm.get_source_view_token(0_u32)
                .as_ref()
                .and_then(oxc_sourcemap::SourceViewToken::get_name),
            Some("ffoo")
        );
    }

    #[test]
    fn same_generated_position_keeps_last_mapping() {
        // Nothing is printed between the first two mappings, or between the last two,
        // so the later mapping replaces the earlier one. The name of the later mapping is kept.
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), "(c).d (e).f");
        builder.add_source_mapping(b"", 0, None);
        builder.add_source_mapping(b"", 1, None);
        builder.add_source_mapping(b"c.d ", 6, None);
        builder.add_source_mapping(b"c.d ", 7, Some("e"));
        let sm = builder.into_sourcemap();
        let tokens = sm
            .get_source_view_tokens()
            .map(|token| {
                (
                    token.get_dst_line(),
                    token.get_dst_col(),
                    token.get_src_line(),
                    token.get_src_col(),
                    token.get_name(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(tokens, [(0, 0, 0, 1, None), (0, 4, 0, 7, Some("e"))]);
    }

    #[test]
    fn add_source_mapping_for_unordered_position() {
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), "ab");
        builder.add_source_mapping(b"", 1, None);
        builder.add_source_mapping(b"b", 0, None);
        let sm = builder.into_sourcemap();
        assert_eq!(sm.get_tokens().count(), 2);
    }

    static SOURCE: &str = "a\nbc\ndef";
    static MAPPINGS: &[(u32, u32)] = &[
        (0, 0), // 'a'
        (0, 1), // '\n'
        (1, 0), // 'b'
        (1, 1), // 'c'
        (1, 2), // '\n'
        (2, 0), // 'd'
        (2, 1), // 'e'
        (2, 2), // 'f'
        (2, 3), // EOF
    ];

    #[test]
    fn test_search_original_line_and_column_sequential() {
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), SOURCE);

        #[expect(clippy::cast_possible_truncation)]
        for (pos, (expected_line, expected_col)) in MAPPINGS.iter().copied().enumerate() {
            let (line, col) = builder.search_original_line_and_column(pos as u32);
            assert_eq!((line, col), (expected_line, expected_col), "Mismatch at position {pos}");
        }
    }

    #[test]
    fn test_search_original_line_and_column_reverse_sequential() {
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), SOURCE);

        #[expect(clippy::cast_possible_truncation)]
        for (pos, (expected_line, expected_col)) in MAPPINGS.iter().copied().enumerate().rev() {
            let (line, col) = builder.search_original_line_and_column(pos as u32);
            assert_eq!((line, col), (expected_line, expected_col), "Mismatch at position {pos}");
        }
    }

    #[test]
    fn test_search_original_line_and_column_non_sequential() {
        let mut builder = SourcemapBuilder::new(Path::new("x.js"), SOURCE);

        let indexes = [8, 0, 7, 1, 6, 2, 5, 3, 4];

        for pos in indexes {
            let (expected_line, expected_col) = MAPPINGS[pos as usize];
            let (line, col) = builder.search_original_line_and_column(pos);
            assert_eq!((line, col), (expected_line, expected_col), "Mismatch at position {pos}");
        }
    }
}
