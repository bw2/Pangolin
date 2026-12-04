"""Tests for get_genes in pangolin/pangolin.py.

Importing pangolin.pangolin needs its full dependencies (torch, pyfastx, gffutils, pandas, PyVCF), but not the models.

Run from the repo root with:  python3 -m unittest tests.get_genes_tests -v
"""

import unittest

import gffutils

from pangolin.pangolin import get_genes

# One + strand transcript spanning chr1:101-200 and one - strand transcript spanning chr1:301-400,
# each with two exons. Columns: seqname, source, feature, start, end, score, strand, frame, attributes.
GTF_TEXT = "\n".join([
    'chr1\ttest\tgene\t101\t200\t.\t+\t.\tgene_id "PLUS_GENE"; gene_name "PLUS_GENE";',
    'chr1\ttest\ttranscript\t101\t200\t.\t+\t.\tgene_id "PLUS_GENE"; transcript_id "PLUS_TX";',
    'chr1\ttest\texon\t101\t120\t.\t+\t.\tgene_id "PLUS_GENE"; transcript_id "PLUS_TX"; exon_number "1";',
    'chr1\ttest\texon\t181\t200\t.\t+\t.\tgene_id "PLUS_GENE"; transcript_id "PLUS_TX"; exon_number "2";',
    'chr1\ttest\tgene\t301\t400\t.\t-\t.\tgene_id "MINUS_GENE"; gene_name "MINUS_GENE";',
    'chr1\ttest\ttranscript\t301\t400\t.\t-\t.\tgene_id "MINUS_GENE"; transcript_id "MINUS_TX";',
    'chr1\ttest\texon\t381\t400\t.\t-\t.\tgene_id "MINUS_GENE"; transcript_id "MINUS_TX"; exon_number "1";',
    'chr1\ttest\texon\t301\t320\t.\t-\t.\tgene_id "MINUS_GENE"; transcript_id "MINUS_TX"; exon_number "2";',
])


class GetGenesTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Disable gene and transcript inference as in scripts/create_db.py, which builds the databases Pangolin runs against.
        cls.gtf = gffutils.create_db(
            GTF_TEXT, ":memory:", from_string=True,
            disable_infer_genes=True, disable_infer_transcripts=True)

    def get_transcript_ids_containing_position(self, pos):
        genes_pos, genes_neg = get_genes("chr1", pos, self.gtf)
        return sorted(genes_pos), sorted(genes_neg)

    def test_first_base_of_plus_strand_transcript_is_found(self):
        # https://github.com/broadinstitute/SpliceAI-lookup/issues/142: this base used to be missed.
        self.assertEqual(self.get_transcript_ids_containing_position(101), (["PLUS_TX"], []))

    def test_leftmost_base_of_minus_strand_transcript_is_found(self):
        self.assertEqual(self.get_transcript_ids_containing_position(301), ([], ["MINUS_TX"]))

    def test_last_base_of_each_transcript_is_found(self):
        self.assertEqual(self.get_transcript_ids_containing_position(200), (["PLUS_TX"], []))
        self.assertEqual(self.get_transcript_ids_containing_position(400), ([], ["MINUS_TX"]))

    def test_interior_base_is_found(self):
        self.assertEqual(self.get_transcript_ids_containing_position(150), (["PLUS_TX"], []))

    def test_bases_just_outside_each_transcript_are_not_found(self):
        for pos in (100, 201, 300, 401):
            with self.subTest(pos=pos):
                self.assertEqual(self.get_transcript_ids_containing_position(pos), ([], []))

    def test_exon_boundaries_are_returned_for_the_transcript(self):
        genes_pos, _ = get_genes("chr1", 101, self.gtf)
        self.assertEqual(sorted(genes_pos["PLUS_TX"]), [101, 120, 181, 200])

    def test_position_zero_is_not_found(self):
        # gffutils ignores a 0 coordinate in region(), which would otherwise match every transcript on chr1.
        self.assertEqual(get_genes("chr1", 0, self.gtf), ({}, {}))

    def test_other_chromosome_is_not_found(self):
        self.assertEqual(get_genes("chr2", 150, self.gtf), ({}, {}))


if __name__ == "__main__":
    unittest.main()
