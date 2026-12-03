import unittest

from audit_reference_answer_sentences import explicit_first_sentence


class SentenceAuditTests(unittest.TestCase):
    def test_supported_forms(self):
        for text in (' Canberra. More text', ' Canberra is the capital of Australia. Next',
                     ' The capital of Australia is Canberra. Next'):
            self.assertTrue(explicit_first_sentence(text, 'Australia', ' Canberra'))

    def test_abstains_on_wrong_incomplete_or_embedded_claims(self):
        for text in (' Sydney.', ' Canberra', ' The answer is not Canberra.',
                     ' Australia is a country. The capital of Australia is Canberra.',
                     ' Canberra is not the capital of Australia.'):
            self.assertFalse(explicit_first_sentence(text, 'Australia', ' Canberra'))


if __name__ == '__main__':
    unittest.main()
