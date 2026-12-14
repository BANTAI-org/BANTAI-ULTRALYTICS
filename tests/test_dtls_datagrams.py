import unittest

from src.dtls_datagrams import DTLS_MAX_DATAGRAM_LENGTH, pack_dtls_records


def _dtls_record(size):
    payload_length = size - 13
    header = b"\x16\xfe\xfd" + b"\x00" * 8 + payload_length.to_bytes(2, "big")
    return header + b"\x00" * payload_length


class PackDtlsRecordsTest(unittest.TestCase):
    def test_keeps_records_whole_and_under_mtu(self):
        records = [_dtls_record(1000), _dtls_record(500), _dtls_record(100)]

        datagrams = pack_dtls_records(b"".join(records))

        self.assertEqual(datagrams, [records[0], records[1] + records[2]])
        self.assertTrue(
            all(len(datagram) <= DTLS_MAX_DATAGRAM_LENGTH for datagram in datagrams)
        )
