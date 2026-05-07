"""
Unit tests for the hg38 mapper: normal coding-sequence annotation cases and
edge cases where a variant lands in the last incomplete codon of a transcript
(tpos > tlen).
"""
import logging
import sys
import unittest

sys.path.insert(0, ".")
import cravat

# Load hg38 module-level constants and Mapper class without instantiating it.
# We exec the source so that module globals (codon tables, SO constants, etc.)
# are available without going through the full mapper setup pipeline.
_hg38_globals: dict = {"cravat": cravat, "__name__": "hg38"}
with open("cravat/modules/mappers/hg38/hg38.py") as _f:
    exec(compile(_f.read(), "hg38.py", "exec"), _hg38_globals)

Mapper = _hg38_globals["Mapper"]
SO_FSD = _hg38_globals["SO_FSD"]
SO_IND = _hg38_globals["SO_IND"]
SO_MIS = _hg38_globals["SO_MIS"]
SO_STG = _hg38_globals["SO_STG"]
SO_STL = _hg38_globals["SO_STL"]
SO_STR = _hg38_globals["SO_STR"]
SO_SYN = _hg38_globals["SO_SYN"]
MET = _hg38_globals["MET"]
LYS = _hg38_globals["LYS"]
TER = _hg38_globals["TER"]
THR = _hg38_globals["THR"]
ARG = _hg38_globals["ARG"]
XAA = _hg38_globals["XAA"]


def _make_mapper(tid, seq_bytes, tlen, alen, prots_bytes) -> Mapper:
    """Return a Mapper instance with minimal data structures for one transcript."""
    m = object.__new__(Mapper)
    m.logger = logging.getLogger("test.hg38_mapper")
    m.mrnas = {tid: [seq_bytes, set()]}  # seq + empty exon-junction set
    m.tr_info = {
        tid: (tid, 1, None, alen, tlen, "TESTGENE", 0, None, None, None)
    }
    m.prots = {tid: prots_bytes}
    return m


def _encode_seq(bases: str) -> bytes:
    """Pack a base string (ACGT) into hg38 2-bits-per-base byte encoding.

    Each byte holds 4 bases: base1 in bits 7-6, base2 in bits 5-4, etc.
    A=00, T=01, G=10, C=11.
    """
    basenum = {"A": 0, "T": 1, "G": 2, "C": 3}
    result = bytearray((len(bases) + 3) // 4)
    for i, b in enumerate(bases):
        byte_i, bit_i = divmod(i, 4)
        result[byte_i] |= basenum[b] << (6 - bit_i * 2)
    return bytes(result)


class TestHg38MapperNormalCases(unittest.TestCase):
    """Tests for standard CDS annotation: SNVs and deletions within transcript bounds.

    Transcript fixture: ATGAAATGA (9 bases)
      Codon 1 (pos 1-3): ATG → Met
      Codon 2 (pos 4-6): AAA → Lys
      Codon 3 (pos 7-9): TGA → Stop
    cstart=1, tstart=1, tlen=9, alen=2
    """

    TID = "ENST00000000001"
    # ATGAAATGA: Met Lys Stop
    SEQ = _encode_seq("ATGAAATGA")
    PROTS = bytearray([MET, LYS])
    TLEN = 9
    ALEN = 2

    def _mapper(self):
        return _make_mapper(self.TID, self.SEQ, self.TLEN, self.ALEN, self.PROTS)

    def _snv(self, cpos, tpos, alt_base, apos):
        return self._mapper()._get_svn_cds_so(
            tid=self.TID, cpos=cpos, cstart=1, tpos=tpos, tstart=1,
            alt_base=alt_base, apos=apos,
        )

    def _del(self, cpos, tpos, lenref, apos, cpos_end, tpos_end):
        return self._mapper()._get_del_cds_cds_data(
            tid=self.TID, cpos=cpos, cstart=1, tpos=tpos, tstart=1,
            chrom="chr1", strand="+", lenalt=0, apos=apos,
            lenref=lenref, alen=self.ALEN, cpos_end=cpos_end,
            tpos_end=tpos_end, tlen=self.TLEN,
        )

    # --- SNV tests ---

    def test_snv_missense(self):
        """AAA→ACA at codon 2, position 5: Lys→Thr (missense)."""
        so, ref, alt = self._snv(cpos=5, tpos=5, alt_base="C", apos=2)
        self.assertEqual(so, (SO_MIS,))
        self.assertEqual(ref, LYS)
        self.assertEqual(alt, THR)

    def test_snv_synonymous(self):
        """AAA→AAG at codon 2, position 6: Lys→Lys (synonymous)."""
        so, ref, alt = self._snv(cpos=6, tpos=6, alt_base="G", apos=2)
        self.assertEqual(so, (SO_SYN,))
        self.assertEqual(ref, LYS)
        self.assertEqual(alt, LYS)

    def test_snv_stop_gained(self):
        """AAA→TAA at codon 2, position 4: Lys→Stop (stop-gained)."""
        so, ref, alt = self._snv(cpos=4, tpos=4, alt_base="T", apos=2)
        self.assertEqual(so, (SO_STG,))
        self.assertEqual(ref, LYS)
        self.assertEqual(alt, TER)

    def test_snv_stop_lost(self):
        """TGA→CGA at codon 3 (stop), position 7: Stop→Arg (stop-lost)."""
        so, ref, alt = self._snv(cpos=7, tpos=7, alt_base="C", apos=3)
        self.assertEqual(so, (SO_STL,))
        self.assertEqual(ref, TER)
        self.assertEqual(alt, ARG)

    def test_snv_stop_retained(self):
        """TGA→TAA at codon 3 (stop), position 8: Stop→Stop (stop-retained)."""
        so, ref, alt = self._snv(cpos=8, tpos=8, alt_base="A", apos=3)
        self.assertEqual(so, (SO_STR,))
        self.assertEqual(ref, TER)
        self.assertEqual(alt, TER)

    # --- Deletion tests ---

    def test_del_conservative_inframe(self):
        """Delete the entire Lys codon (3 bases, positions 4-6): in-frame deletion."""
        so, achange = self._del(cpos=4, tpos=4, lenref=3, apos=2, cpos_end=6, tpos_end=6)
        self.assertEqual(so, (SO_IND,))
        self.assertEqual(achange, "p.Lys2del")

    def test_del_frameshift_normal(self):
        """Delete 1 base at position 4 (Lys codon): frameshift within bounds."""
        so, achange = self._del(cpos=4, tpos=4, lenref=1, apos=2, cpos_end=4, tpos_end=4)
        self.assertEqual(so, (SO_FSD,))
        self.assertEqual(achange, "p.Lys2AsnfsTer?")


class TestHg38MapperEdgeCases(unittest.TestCase):
    """Tests for boundary conditions where tpos > tlen would previously crash."""

    TID = "ENST00000000001"

    # Transcript: 9 bases = 3 complete codons (ATG ATG ATG → Met Met Met)
    SEQ_9 = _encode_seq("ATGATGATG")
    PROTS_3 = bytearray([MET, MET, MET])

    def test_snv_within_transcript_no_error(self):
        """Normal SNV within transcript boundaries should return a valid SO."""
        m = _make_mapper(self.TID, self.SEQ_9, tlen=9, alen=3, prots_bytes=self.PROTS_3)
        so, ref_aanum, alt_aanum = m._get_svn_cds_so(
            tid=self.TID, cpos=9, cstart=1, tpos=9, tstart=1, alt_base="T", apos=3
        )
        # ATG→ATT: Met→Ile — missense, not a crash
        self.assertIsInstance(so, tuple)
        self.assertGreater(len(so), 0)

    def test_snv_codon_extends_past_tlen_returns_syn_xaa(self):
        """SNV where the containing codon runs past tlen must not IndexError.

        With tlen=7 and apos=3 the codon spans positions 7,8,9 — positions 8,9
        are beyond tlen=7.  Before the fix this crashed with IndexError; after
        the fix it should return SO_SYN and XAA for both amino acids.
        """
        seq7 = _encode_seq("ATGATGA")  # 7 bases, 2 complete codons + 1 partial
        m = _make_mapper(self.TID, seq7, tlen=7, alen=2, prots_bytes=bytearray([MET, MET]))
        so, ref_aanum, alt_aanum = m._get_svn_cds_so(
            tid=self.TID, cpos=7, cstart=1, tpos=7, tstart=1, alt_base="T", apos=3
        )
        self.assertEqual(so, (SO_SYN,))
        self.assertEqual(ref_aanum, XAA)
        self.assertEqual(alt_aanum, XAA)

    def test_frameshift_del_start_codon_extends_past_tlen_returns_fsd(self):
        """Frameshift deletion where the start codon extends past tlen must not KeyError.

        With a 1-base deletion at cpos=8, tpos=9, tlen=9 and cpos%3==2:
          ref_tpos_start = tpos-1 = 8
          _get_codonnum(tid, 8) reads positions 8,9,10 — pos 10 > tlen=9 → None.
        Before the fix this crashed with KeyError: None; after the fix it returns
        (SO_FSD, '.').
        """
        m = _make_mapper(self.TID, self.SEQ_9, tlen=9, alen=3, prots_bytes=self.PROTS_3)
        so, achange = m._get_del_cds_cds_data(
            tid=self.TID, cpos=8, cstart=1, tpos=9, tstart=1,
            chrom="chr1", strand="+", lenalt=0, apos=3,
            lenref=1, alen=3, cpos_end=8, tpos_end=9, tlen=9,
        )
        self.assertEqual(so, (SO_FSD,))
        self.assertEqual(achange, ".")

    def test_frameshift_del_end_codon_extends_past_tlen_returns_fsd(self):
        """Frameshift deletion where the end codon extends past tlen must not KeyError.

        With tlen=8, a 1-base deletion at cpos=8, tpos=8 and cpos%3==2:
          ref_tpos_start = tpos-1 = 7
          _get_codonnum(tid, 7) reads positions 7,8,9 — pos 9 > tlen=8 → None.
        """
        seq8 = _encode_seq("ATGATGAT")
        prots = bytearray([MET, MET])
        m = _make_mapper(self.TID, seq8, tlen=8, alen=2, prots_bytes=prots)
        so, achange = m._get_del_cds_cds_data(
            tid=self.TID, cpos=8, cstart=1, tpos=8, tstart=1,
            chrom="chr1", strand="+", lenalt=0, apos=3,
            lenref=1, alen=2, cpos_end=8, tpos_end=8, tlen=8,
        )
        self.assertEqual(so, (SO_FSD,))
        self.assertEqual(achange, ".")


if __name__ == "__main__":
    unittest.main()
