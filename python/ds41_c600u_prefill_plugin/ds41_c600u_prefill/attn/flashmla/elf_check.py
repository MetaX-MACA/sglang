"""Verify generated ISA binaries across pinned MACA linkers.

These linkers write fixed-width provenance in the non-loaded .comment section.
The reference hash covers every other byte, including ELF header, symbol and
relocation tables, section offsets, flags and all instructions. Never modify
the executable loaded by the driver.
"""

import hashlib
import struct

REFERENCE = (
    b"2d57aca6b29208cbee006146715d56d7e43e7402;1ad7b4baa111ee60a6251f044ceb48f145aefc34"
)
S1 = (
    b"a4e493749b45d468ee84f2f628e11ba9a2f6256a;83d3db30a074242dc084533102f442146b6b33bf"
)


# MACA 3.11. Match the entire fixed provenance string and
# normalize only the non-ALLOC, non-PT_LOAD .comment for the hash.
# The image sent to the driver is never changed.
MACA_311_COMMENT = (
    b"Linker: LLD 19.1.3 (/workspace/language/llvm-project/llvm 84c9603a1fd824f10ddab7bcb5cc0d51bf978856;"
    b"2492cf230452c0a2255e2122b50d0e0288dbf1fc;"
    b"967c03806562e6bdb1d8cd1c7e9700601977f2d8;"
    b"c698164486f1b63eea6a7c09b41e0c66e055ea43;"
    b"9346b8642309bf39493452821380407453d25e01)\x00"
)
REFERENCE_COMMENT = (
    b"Linker: LLD 19.1.3 (/workspace/language/llvm-project/llvm 2d57aca6b29208cbee006146715d56d7e43e7402;"
    b"1ad7b4baa111ee60a6251f044ceb48f145aefc34;"
    b"e902699efbd5b9fd92f8d805cad9bbbda2769b80;"
    b"122a7fe39934b61bdf1e4dc4af4fa284e0a3d517;"
    b"de2fad37a2e5136f28f3576c099854aa0f628d9d)\x00"
)


def verify(data, expected):
    if hashlib.sha256(data).hexdigest() == expected:
        return True
    if data[:6] != b"\x7fELF\x02\x01":
        return False
    try:
        header = struct.unpack_from("<16sHHIQQQIHHHHHH", data)
        sections = [
            struct.unpack_from("<IIQQQQIIQQ", data, header[6] + i * header[11])
            for i in range(header[12])
        ]
        names = sections[header[13]][4]
        comments = [s for s in sections if data.startswith(b".comment\0", names + s[0])]
        if len(comments) != 1 or comments[0][2] & 2:  # SHF_ALLOC
            return False
        start, length = comments[0][4:6]
        end = start + length
        if end > len(data):
            return False
        comment = data[start:end]
        if comment == MACA_311_COMMENT:
            canonical = REFERENCE_COMMENT
        elif comment.count(S1) == 1:
            canonical = comment.replace(S1, REFERENCE)
        else:
            return False
        for i in range(header[10]):
            ph = struct.unpack_from("<IIQQQQQQ", data, header[5] + i * header[9])
            if ph[0] == 1 and max(start, ph[2]) < min(end, ph[2] + ph[5]):
                return False
    except (struct.error, IndexError):
        return False
    check = hashlib.sha256()
    check.update(data[:start])
    check.update(canonical)
    check.update(data[end:])
    return check.hexdigest() == expected
