"""
Integer arithmetic coder (Witten-Neal-Cleary style, 32-bit state) driven by
quantised model probabilities.

Why integers: neural probabilities are floats; tiny float drift between the
encoder and decoder breaks arithmetic decoding. We (1) compute probabilities on
the SAME deterministic code path in encoder and decoder (see lm_coder.py) and
(2) quantise them to integer frequencies with a minimum count of 1, so every
token stays decodable. CDF total is ~2^24 (cf. Nacrith, 2026, who show 2^16 is
too coarse for 50k-token vocabularies).
"""
import numpy as np

PRECISION = 32
FULL = (1 << PRECISION) - 1
HALF = 1 << (PRECISION - 1)
QUARTER = 1 << (PRECISION - 2)
CDF_TOTAL = 1 << 24          # must stay <= 2**(PRECISION-2)


def probs_to_cdf(probs: np.ndarray, total: int = CDF_TOTAL) -> np.ndarray:
    """float probabilities (V,) -> integer cumulative frequencies (V+1,)."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 0.0, None)
    p = p / p.sum()
    V = p.shape[0]
    freq = np.floor(p * (total - V)).astype(np.int64) + 1      # every symbol >= 1
    cdf = np.zeros(V + 1, dtype=np.int64)
    np.cumsum(freq, out=cdf[1:])
    return cdf


def cdf_bits(cdf: np.ndarray, sym: int) -> float:
    """Ideal code length (bits) of `sym` under the quantised CDF."""
    return float(np.log2(cdf[-1]) - np.log2(cdf[sym + 1] - cdf[sym]))


class BitWriter:
    def __init__(self):
        self.bits = []

    def write(self, b):
        self.bits.append(b)

    def to_bytes(self) -> bytes:
        bits = self.bits + [0] * ((-len(self.bits)) % 8)
        out = bytearray()
        for i in range(0, len(bits), 8):
            v = 0
            for b in bits[i:i + 8]:
                v = (v << 1) | b
            out.append(v)
        return bytes(out)


class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.nbits = len(data) * 8

    def read(self):
        if self.pos >= self.nbits:
            self.pos += 1
            return 0                     # pad with zeros past the end
        byte = self.data[self.pos >> 3]
        b = (byte >> (7 - (self.pos & 7))) & 1
        self.pos += 1
        return b


class ArithmeticEncoder:
    def __init__(self):
        self.low, self.high, self.pending = 0, FULL, 0
        self.out = BitWriter()

    def _emit(self, bit):
        self.out.write(bit)
        for _ in range(self.pending):
            self.out.write(1 - bit)
        self.pending = 0

    def encode(self, cdf: np.ndarray, sym: int):
        total = int(cdf[-1])
        rng = self.high - self.low + 1
        self.high = self.low + (rng * int(cdf[sym + 1])) // total - 1
        self.low = self.low + (rng * int(cdf[sym])) // total
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low = 2 * self.low
            self.high = 2 * self.high + 1

    def finish(self) -> bytes:
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        return self.out.to_bytes()


class ArithmeticDecoder:
    def __init__(self, data: bytes):
        self.inp = BitReader(data)
        self.low, self.high, self.code = 0, FULL, 0
        for _ in range(PRECISION):
            self.code = (self.code << 1) | self.inp.read()

    def decode(self, cdf: np.ndarray) -> int:
        total = int(cdf[-1])
        rng = self.high - self.low + 1
        value = ((self.code - self.low + 1) * total - 1) // rng
        sym = int(np.searchsorted(cdf, value, side="right")) - 1
        self.high = self.low + (rng * int(cdf[sym + 1])) // total - 1
        self.low = self.low + (rng * int(cdf[sym])) // total
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.code -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.low -= QUARTER
                self.high -= QUARTER
                self.code -= QUARTER
            else:
                break
            self.low = 2 * self.low
            self.high = 2 * self.high + 1
            self.code = 2 * self.code + self.inp.read()
        return sym


def write_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def read_varint(data: bytes, pos: int = 0):
    shift = n = 0
    while True:
        b = data[pos]
        pos += 1
        n |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return n, pos


if __name__ == "__main__":       # self-test with random distributions
    rng = np.random.default_rng(0)
    V = 50257
    dists = [rng.dirichlet(np.full(V, 0.01)) for _ in range(200)]
    syms = [int(rng.choice(V, p=d)) for d in dists]
    enc = ArithmeticEncoder()
    ideal = 0.0
    for d, s in zip(dists, syms):
        c = probs_to_cdf(d)
        enc.encode(c, s)
        ideal += cdf_bits(c, s)
    data = enc.finish()
    dec = ArithmeticDecoder(data)
    out = [dec.decode(probs_to_cdf(d)) for d in dists]
    assert out == syms, "round-trip failed"
    print(f"OK: {len(syms)} symbols, ideal {ideal:.1f} bits, actual {8*len(data)} bits")
