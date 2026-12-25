// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#![forbid(unsafe_code)]

//! Pure-`std` zero-dependency Rust fast kernels for Hybrid CLS-v2:
//!   1. `WholeSymbolBloom`: >= 64 B (default 128 B = 1,024-bit) whole-symbol Bloom filter
//!      with Kirsch-Mitzenmacher double hashing and a 1-bit `BLOOM_SATURATED` fuse (> 50%).
//!   2. `window_integral_excess`: strictly O(L) prefix-sum sliding window-integral excess
//!      surprisal scorer (fixing single-byte spike selection).
//!   3. `flanking_ambient_noise_mask`: strictly O(L) prefix-sum 3-regime flanking ambient
//!      noise gate.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpillStatus {
    WithinCapacity,
    NoiseShed,
    CapacityExceeded,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpillDecision {
    pub status: SpillStatus,
    pub should_escalate_to_ol: bool,
    pub evicted_symbol_hit: bool,
    pub bloom_saturated: bool,
    pub bloom_fill_ratio: f32,
    pub excess_dropped_bits: f32,
    pub noise_shed_ratio: f32,
    pub evicted_symbol_count: u32,
}

#[derive(Debug, Clone)]
pub struct WholeSymbolBloom {
    bits: Vec<u8>,
    num_bits: usize,
    num_hashes: usize,
    saturation_threshold: f32,
    excess_bits_threshold: f32,
    noise_dominant_threshold: f32,
    evicted_symbol_count: u32,
    excess_dropped_bits: f32,
    noise_shed_ratio: f32,
    saturated_fuse: bool,
}

const BLAKE2B_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

#[inline]
fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, is_last: bool) {
    let mut m = [0u64; 16];
    for (i, chunk) in block.chunks_exact(8).enumerate() {
        m[i] = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
    }

    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= t as u64;
    v[13] ^= (t >> 64) as u64;
    if is_last {
        v[14] = !v[14];
    }

    for r in 0..12 {
        let s = &BLAKE2B_SIGMA[r % 10];
        blake2b_g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        blake2b_g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        blake2b_g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        blake2b_g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);

        blake2b_g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        blake2b_g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        blake2b_g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        blake2b_g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }

    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// Pure-`std` RFC 7693 unkeyed BLAKE2b with 16-byte (128-bit) digest.
/// Matches Python's `hashlib.blake2b(input, digest_size=16).digest()` bit-for-bit.
pub fn blake2b_16(input: &[u8]) -> [u8; 16] {
    let mut h = BLAKE2B_IV;
    // Parameter block word 0: fanout=1, depth=1, key_len=0, digest_len=16
    h[0] ^= 0x0101_0010u64;

    let mut offset = 0usize;
    while offset + 128 < input.len() {
        let mut block = [0u8; 128];
        block.copy_from_slice(&input[offset..offset + 128]);
        offset += 128;
        blake2b_compress(&mut h, &block, offset as u128, false);
    }

    let mut final_block = [0u8; 128];
    let rem = &input[offset..];
    final_block[..rem.len()].copy_from_slice(rem);
    blake2b_compress(&mut h, &final_block, input.len() as u128, true);

    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&h[0].to_le_bytes());
    out[8..].copy_from_slice(&h[1].to_le_bytes());
    out
}

fn normalize_symbol(sym: &str) -> String {
    sym.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl WholeSymbolBloom {
    pub fn new(bloom_bytes: usize, saturation_threshold: f32, num_hashes: usize) -> Self {
        assert!(bloom_bytes >= 64, "bloom_bytes must be >= 64");
        assert!((2..=8).contains(&num_hashes), "num_hashes must be in 2..=8");
        Self {
            bits: vec![0u8; bloom_bytes],
            num_bits: bloom_bytes * 8,
            num_hashes,
            saturation_threshold,
            excess_bits_threshold: 48.0,
            noise_dominant_threshold: 0.80,
            evicted_symbol_count: 0,
            excess_dropped_bits: 0.0,
            noise_shed_ratio: 0.0,
            saturated_fuse: false,
        }
    }

    pub fn set_noise_shed_ratio(&mut self, ratio: f32) {
        self.noise_shed_ratio = ratio.clamp(0.0, 1.0);
    }

    /// Borrow the raw Bloom bitmask bytes (little-endian bit order within each byte).
    pub fn bits(&self) -> &[u8] {
        &self.bits
    }

    /// Serialize fixed-size Bloom + stats payload matching Python `WholeSymbolSpillBoundary.to_bytes()`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(40 + self.bits.len());
        out.extend_from_slice(&(self.bits.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_hashes as u32).to_le_bytes());
        out.extend_from_slice(&self.saturation_threshold.to_le_bytes());
        out.extend_from_slice(&self.excess_bits_threshold.to_le_bytes());
        out.extend_from_slice(&self.noise_dominant_threshold.to_le_bytes());
        out.extend_from_slice(&0.0f32.to_le_bytes());
        out.extend_from_slice(&(self.evicted_symbol_count as f32).to_le_bytes());
        out.extend_from_slice(&self.excess_dropped_bits.to_le_bytes());
        out.extend_from_slice(&self.noise_shed_ratio.to_le_bytes());
        let fuse_f32: f32 = if self.saturated_fuse { 1.0 } else { 0.0 };
        out.extend_from_slice(&fuse_f32.to_le_bytes());
        out.extend_from_slice(&self.bits);
        out
    }

    /// Deserialize a payload produced by `to_bytes()` or Python `WholeSymbolSpillBoundary.to_bytes()`.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 40 {
            return Err("Truncated WholeSymbolBloom payload".to_string());
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };
        let read_f32 = |off: usize| -> f32 {
            f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };

        let bloom_bytes = read_u32(0) as usize;
        let num_hashes = read_u32(4) as usize;
        let saturation_threshold = read_f32(8);
        let excess_bits_threshold = read_f32(12);
        let noise_dominant_threshold = read_f32(16);
        let evicted_symbol_count = read_f32(24).round().max(0.0) as u32;
        let excess_dropped_bits = read_f32(28);
        let noise_shed_ratio = read_f32(32);
        let saturated_fuse = read_f32(36) >= 0.5;

        if bloom_bytes < 64 {
            return Err(format!("bloom_bytes must be >= 64, got {bloom_bytes}"));
        }
        if !(2..=8).contains(&num_hashes) {
            return Err(format!("num_hashes must be in 2..=8, got {num_hashes}"));
        }
        if data.len() < 40 + bloom_bytes {
            return Err("Truncated Bloom buffer in WholeSymbolBloom payload".to_string());
        }

        Ok(Self {
            bits: data[40..40 + bloom_bytes].to_vec(),
            num_bits: bloom_bytes * 8,
            num_hashes,
            saturation_threshold,
            excess_bits_threshold,
            noise_dominant_threshold,
            evicted_symbol_count,
            excess_dropped_bits,
            noise_shed_ratio,
            saturated_fuse,
        })
    }

    fn hash_positions(&self, norm: &str) -> Vec<usize> {
        let digest = blake2b_16(norm.as_bytes());
        let h1 = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
        let h2_raw = u64::from_le_bytes([
            digest[8], digest[9], digest[10], digest[11], digest[12], digest[13], digest[14],
            digest[15],
        ]);
        let m = self.num_bits as u64;
        let mut h2 = (h2_raw | 1) % m;
        if h2 == 0 {
            h2 = 1;
        }
        let m128 = self.num_bits as u128;
        let h1_128 = h1 as u128;
        let h2_128 = h2 as u128;
        (0..self.num_hashes)
            .map(|i| ((h1_128 + (i as u128) * h2_128) % m128) as usize)
            .collect()
    }

    #[inline]
    fn get_bit(&self, idx: usize) -> bool {
        ((self.bits[idx >> 3] >> (idx & 7)) & 1) != 0
    }

    #[inline]
    fn set_bit(&mut self, idx: usize) {
        self.bits[idx >> 3] |= 1u8 << (idx & 7);
    }

    pub fn popcount(&self) -> usize {
        self.bits.iter().map(|b| b.count_ones() as usize).sum()
    }

    pub fn fill_ratio(&self) -> f32 {
        (self.popcount() as f32) / (self.num_bits as f32)
    }

    pub fn is_saturated(&self) -> bool {
        self.saturated_fuse || self.fill_ratio() > self.saturation_threshold
    }

    pub fn contains_symbol(&self, symbol: &str) -> bool {
        let norm = normalize_symbol(symbol);
        if norm.is_empty()
            || (self.evicted_symbol_count == 0 && self.bits.iter().all(|&b| b == 0))
        {
            return false;
        }
        self.hash_positions(&norm).into_iter().all(|p| self.get_bit(p))
    }

    pub fn add_evicted_symbol(&mut self, symbol: &str, excess_bits: f32) -> bool {
        let norm = normalize_symbol(symbol);
        if norm.is_empty() {
            return false;
        }
        let existed = self.contains_symbol(&norm);
        for pos in self.hash_positions(&norm) {
            self.set_bit(pos);
        }
        if !existed {
            self.evicted_symbol_count = self.evicted_symbol_count.saturating_add(1);
        }
        if excess_bits > 0.0 {
            self.excess_dropped_bits += excess_bits;
        }
        if self.fill_ratio() > self.saturation_threshold {
            self.saturated_fuse = true;
        }
        !existed
    }

    pub fn evaluate(&self, query_symbols: &[&str]) -> SpillDecision {
        let fill = self.fill_ratio();
        let sat = self.is_saturated();
        let hit = query_symbols.iter().any(|s| self.contains_symbol(s));

        if sat {
            return SpillDecision {
                status: SpillStatus::CapacityExceeded,
                should_escalate_to_ol: true,
                evicted_symbol_hit: hit,
                bloom_saturated: true,
                bloom_fill_ratio: fill,
                excess_dropped_bits: self.excess_dropped_bits,
                noise_shed_ratio: self.noise_shed_ratio,
                evicted_symbol_count: self.evicted_symbol_count,
            };
        }

        if hit || self.excess_dropped_bits >= self.excess_bits_threshold {
            return SpillDecision {
                status: SpillStatus::CapacityExceeded,
                should_escalate_to_ol: true,
                evicted_symbol_hit: hit,
                bloom_saturated: false,
                bloom_fill_ratio: fill,
                excess_dropped_bits: self.excess_dropped_bits,
                noise_shed_ratio: self.noise_shed_ratio,
                evicted_symbol_count: self.evicted_symbol_count,
            };
        }

        if self.noise_shed_ratio >= self.noise_dominant_threshold && self.evicted_symbol_count == 0 {
            return SpillDecision {
                status: SpillStatus::NoiseShed,
                should_escalate_to_ol: false,
                evicted_symbol_hit: false,
                bloom_saturated: false,
                bloom_fill_ratio: fill,
                excess_dropped_bits: self.excess_dropped_bits,
                noise_shed_ratio: self.noise_shed_ratio,
                evicted_symbol_count: self.evicted_symbol_count,
            };
        }

        SpillDecision {
            status: SpillStatus::WithinCapacity,
            should_escalate_to_ol: false,
            evicted_symbol_hit: false,
            bloom_saturated: false,
            bloom_fill_ratio: fill,
            excess_dropped_bits: self.excess_dropped_bits,
            noise_shed_ratio: self.noise_shed_ratio,
            evicted_symbol_count: self.evicted_symbol_count,
        }
    }
}

/// Strictly O(L) prefix-sum sliding window-integral excess surprisal scorer.
pub fn window_integral_excess(
    spike_bits: &[f32],
    is_noise: &[bool],
    window_span: usize,
) -> Vec<f32> {
    let n = spike_bits.len();
    assert_eq!(n, is_noise.len());
    if n == 0 {
        return Vec::new();
    }
    let w = window_span.max(1).min(n);
    let mut csum = vec![0.0f32; n + 1];
    for i in 0..n {
        let v = if is_noise[i] { 0.0 } else { spike_bits[i].max(0.0) };
        csum[i + 1] = csum[i] + v;
    }
    let mut out = vec![0.0f32; n];
    let half = w / 2;
    for i in 0..=(n - w) {
        out[i + half] = csum[i + w] - csum[i];
    }
    out
}

/// Strictly O(L) flanking ambient noise-gate classification (Regime 3: ambient > tau_noise_bpb).
pub fn flanking_ambient_noise_mask(
    eff_bpb: &[f32],
    tau_noise_bpb: f32,
    flank_inner: usize,
    flank_outer: usize,
) -> Vec<bool> {
    let n = eff_bpb.len();
    if n == 0 {
        return Vec::new();
    }
    let mut csum = vec![0.0f32; n + 1];
    for i in 0..n {
        csum[i + 1] = csum[i] + eff_bpb[i];
    }
    let mut mask = vec![false; n];
    for i in 0..n {
        let l_lo = i.saturating_sub(flank_outer);
        let l_hi = i.saturating_sub(flank_inner);
        let l_cnt = l_hi.saturating_sub(l_lo);
        let l_mean = if l_cnt >= 8 {
            (csum[l_hi] - csum[l_lo]) / (l_cnt as f32)
        } else {
            f32::INFINITY
        };

        let r_lo = (i + flank_inner + 1).min(n);
        let r_hi = (i + flank_outer + 1).min(n);
        let r_cnt = r_hi.saturating_sub(r_lo);
        let r_mean = if r_cnt >= 8 {
            (csum[r_hi] - csum[r_lo]) / (r_cnt as f32)
        } else {
            f32::INFINITY
        };

        let amb = l_mean.min(r_mean);
        mask[i] = amb.is_finite() && amb > tau_noise_bpb;
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_low_fpr_and_saturation_fuse() {
        let mut bloom = WholeSymbolBloom::new(128, 0.50, 4);
        for i in 0..40 {
            assert!(bloom.add_evicted_symbol(&format!("EVICTED_SYM_{i:03}"), 24.0));
        }
        // 100% recall on evicted symbols
        for i in 0..40 {
            assert!(bloom.contains_symbol(&format!("EVICTED_SYM_{i:03}")));
        }
        // < 1% decoy FPR across 200 unseen keys
        let fps = (0..200)
            .filter(|i| bloom.contains_symbol(&format!("UNSEEN_DECOY_{i:04}")))
            .count();
        assert!(fps <= 1, "Decoy FPR too high: {fps}/200");
        assert!(!bloom.is_saturated());

        // Overload past 50% popcount -> BLOOM_SATURATED -> GLOBAL_SPILL
        for i in 40..320 {
            bloom.add_evicted_symbol(&format!("OVERLOAD_{i:04}"), 10.0);
        }
        let dec = bloom.evaluate(&["RANDOM_KEY"]);
        assert!(dec.bloom_saturated);
        assert_eq!(dec.status, SpillStatus::CapacityExceeded);
        assert!(dec.should_escalate_to_ol);
    }

    #[test]
    fn window_integral_beats_single_byte_outlier() {
        let mut spikes = vec![0.2f32; 512];
        let noise = vec![false; 512];
        // Single-byte syntax outlier = 14.0 bits
        spikes[50] = 14.0;
        // Buried 16-byte UUID = 4.5 bits/byte over 16 consecutive bytes = 72.0 bits
        for i in 300..316 {
            spikes[i] = 4.5;
        }
        let win = window_integral_excess(&spikes, &noise, 24);
        let peak_pos = win
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert!((295..=320).contains(&peak_pos), "Peak missed buried UUID: {peak_pos}");
    }

    #[test]
    fn flanking_noise_gate_preserves_isolated_uuid_and_sheds_noise() {
        // 256 bytes clean code (2.0 bpb) with isolated 16B UUID (6.8 bpb) at 120..136,
        // followed by 256 bytes sustained random noise (7.8 bpb)
        let mut bpb = vec![2.0f32; 512];
        for i in 120..136 {
            bpb[i] = 6.8;
        }
        for i in 256..512 {
            bpb[i] = 7.8;
        }
        let mask = flanking_ambient_noise_mask(&bpb, 5.5, 16, 64);
        // Isolated UUID inside clean code MUST NOT be shed
        for i in 120..136 {
            assert!(!mask[i], "False shed on isolated UUID at {i}");
        }
        // Core of sustained random noise (past flank_outer=64 transition) MUST be shed
        for i in 320..480 {
            assert!(mask[i], "Missed sustained noise at {i}");
        }
    }

    fn to_hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn blake2b_16_matches_rfc7693_and_python_hashlib() {
        // Cross-verified against Python `hashlib.blake2b(data, digest_size=16).hexdigest()`
        assert_eq!(
            to_hex(&blake2b_16(b"")),
            "cae66941d9efbd404e4d88758ea67670"
        );
        assert_eq!(
            to_hex(&blake2b_16(b"abc")),
            "cf4ab791c62b8d2b2109c90275287816"
        );
        assert_eq!(
            to_hex(&blake2b_16(&[b'x'; 128])),
            "874acca82a22239ec64a3e70c3ae494e"
        );
        assert_eq!(
            to_hex(&blake2b_16(&[b'a'; 200])),
            "d63a46941ee0449fd1a7292005e08096"
        );
        assert_eq!(
            to_hex(&blake2b_16(&[b'z'; 256])),
            "3960886b0325740f56846a77bca2ce57"
        );
    }

    #[test]
    fn bloom_bitmask_and_serialization_match_python_bit_for_bit() {
        let mut bloom = WholeSymbolBloom::new(128, 0.50, 4);
        let long_sym = "a".repeat(200);
        let syms = [
            "EVICTED_SYM_001",
            "  spaced   symbol  ",
            "uuid-550e8400-e29b-41d4-a716-446655440000",
            "def compute_attention_scores(q, k, v)",
            long_sym.as_str(),
        ];
        for s in syms {
            assert!(bloom.add_evicted_symbol(s, 12.5));
        }

        // Exact 128-byte bitmask from Python `WholeSymbolSpillBoundary(128, 0.50, 4)`
        let expected_bloom_hex = concat!(
            "1200000000000000000000000000001000000000000000000000000004000408",
            "0000000000000000000000000000000000000000000000000001000000008000",
            "0000400000000000000200000002000100000000808000000000400000000010",
            "0024200000000000000000000000000000000000000800000000000000000000"
        );
        assert_eq!(to_hex(bloom.bits()), expected_bloom_hex);
        assert_eq!(bloom.popcount(), 20);

        // Exact 168-byte wire payload from Python `WholeSymbolSpillBoundary.to_bytes()`
        let expected_to_bytes_hex = concat!(
            "80000000040000000000003f00004042cdcc4c3f000000000000a04000007a42",
            "0000000000000000",
            "1200000000000000000000000000001000000000000000000000000004000408",
            "0000000000000000000000000000000000000000000000000001000000008000",
            "0000400000000000000200000002000100000000808000000000400000000010",
            "0024200000000000000000000000000000000000000800000000000000000000"
        );
        let serialized = bloom.to_bytes();
        assert_eq!(to_hex(&serialized), expected_to_bytes_hex);

        // Round-trip via from_bytes()
        let restored = WholeSymbolBloom::from_bytes(&serialized).expect("from_bytes failed");
        assert_eq!(restored.bits(), bloom.bits());
        assert_eq!(restored.to_bytes(), serialized);
        for s in syms {
            assert!(restored.contains_symbol(s));
        }
        assert!(!restored.contains_symbol("NEVER_INSERTED_SYMBOL"));
    }
}
