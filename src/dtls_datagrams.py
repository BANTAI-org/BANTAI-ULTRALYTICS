DTLS_MAX_DATAGRAM_LENGTH = 1200


def _dtls_record_length(data, position):
    first_byte = data[position]
    if first_byte & 0xE0 != 0x20:
        header_length = 13
    elif first_byte & 0x14 == 0x04:
        header_length = 5 if first_byte & 0x08 else 4
    else:
        return len(data) - position

    length = int.from_bytes(
        data[position + header_length - 2 : position + header_length], "big"
    )
    return header_length + length


def pack_dtls_records(data):
    """Pack complete DTLS records into UDP datagrams no larger than 1200 bytes."""
    datagrams = []
    start = position = 0
    while position < len(data):
        end = position + _dtls_record_length(data, position)
        if end - start > DTLS_MAX_DATAGRAM_LENGTH and position > start:
            datagrams.append(data[start:position])
            start = position
        position = end

    if start < len(data):
        datagrams.append(data[start:])
    return datagrams
