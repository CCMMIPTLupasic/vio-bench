"""Minimal ROS1 bag v2.0 reader over HTTP Range / a sequential HTTP stream, no ROS needed.

  idx = BagIndex(url)            # bag header + index section at the end of the file (connections, chunk infos)
  for conn, t, data in stream_messages(url, topics={...}): ...   # one pass over the file, chunks decompressed on the fly
Only what the far-landmarks experiments need: Image / Imu / serial string decoders in landmarks/fieldsafe.py.
"""
import bz2
import struct

import requests

MAGIC = b"#ROSBAG V2.0\n"


def parse_header(b):
    out, i = {}, 0
    while i < len(b):
        n = struct.unpack_from("<I", b, i)[0]; i += 4
        k, _, v = b[i:i + n].partition(b"="); i += n
        out[k.decode()] = v
    return out


def records(buf, off=0, end=None):
    """records in a byte buffer: (header dict, data bytes)."""
    end = len(buf) if end is None else end
    while off + 4 <= end:
        hl = struct.unpack_from("<I", buf, off)[0]; h = parse_header(buf[off + 4:off + 4 + hl]); off += 4 + hl
        dl = struct.unpack_from("<I", buf, off)[0]; d = buf[off + 4:off + 4 + dl]; off += 4 + dl
        yield h, d


def u32(b): return struct.unpack("<I", b)[0]
def u64(b): return struct.unpack("<Q", b)[0]
def rtime(b): s, ns = struct.unpack("<II", b); return s + ns * 1e-9


def get(url, a, b, session=None):
    r = (session or requests).get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
    r.raise_for_status()
    return r.content


class BagIndex:
    def __init__(self, url):
        self.url = url
        head = get(url, 0, 8191)
        assert head.startswith(MAGIC), head[:20]
        h, _ = next(records(head, len(MAGIC)))
        self.index_pos, self.conn_count, self.chunk_count = u64(h["index_pos"]), u32(h["conn_count"]), u32(h["chunk_count"])
        size = int(requests.head(url, timeout=60).headers["content-length"])
        tail = get(url, self.index_pos, size - 1)
        self.conns, self.chunks = {}, []
        for h, d in records(tail):
            op = h["op"][0]
            if op == 0x07:
                c = u32(h["conn"]); ch = parse_header(d)
                self.conns[c] = dict(topic=h["topic"].decode(), type=ch.get("type", b"").decode(),
                                     md5=ch.get("md5sum", b"").decode(), msgdef=ch.get("message_definition", b"").decode())
            elif op == 0x06:
                cnt = {}
                for i in range(u32(h["count"])):
                    c, n = struct.unpack_from("<II", d, 8 * i); cnt[c] = n
                self.chunks.append(dict(pos=u64(h["chunk_pos"]), t0=rtime(h["start_time"]), t1=rtime(h["end_time"]), count=cnt))
        self.size = size


def _decompress(h, d):
    comp = h["compression"].decode()
    if comp == "none":
        return d
    if comp == "bz2":
        return bz2.decompress(d)
    if comp == "lz4":
        import lz4.frame
        return lz4.frame.decompress(d)
    raise ValueError(comp)


def stream_messages(url, topics, start=0, end=None, chunk_bytes=1 << 22, log=None, conns=None, tries=8):
    """sequential GET over [start, end) (start at a record boundary, e.g. a chunk position from BagIndex; conns = its
    conn -> topic map when starting mid-file): yields (topic, t_record, data) for messages on `topics`.
    A dropped connection is resumed at the last complete top-level record."""
    conns = dict(conns or {})
    done = start
    for k in range(tries):
        try:
            for item in _stream(url, topics, done, end, chunk_bytes, log, conns):
                if isinstance(item, int):
                    done = item
                else:
                    yield item
            return
        except (requests.RequestException, ConnectionError, OSError) as e:
            if log:
                log(f"stream {done}: {e!r}, retry {k + 1}")
            import time
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"stream of {url} failed at {done}")


def _stream(url, topics, start, end, chunk_bytes, log, conns):
    hdrs = {"Range": f"bytes={start}-{'' if end is None else end - 1}"}
    with requests.get(url, headers=hdrs, stream=True, timeout=300) as r:
        r.raise_for_status()
        it = r.iter_content(chunk_bytes)
        buf = bytearray(); pos = 0; nread = 0
        def need(n):
            nonlocal buf, pos, nread
            while len(buf) - pos < n:
                b = next(it, None)
                if b is None:
                    return False
                if pos > (1 << 26):
                    del buf[:pos]; pos = 0
                buf += b; nread += len(b)
                if log and (nread - len(b)) >> 30 != nread >> 30:
                    log(nread)
            return True
        if start == 0:
            need(len(MAGIC)); pos = len(MAGIC)
            start = 0
        while need(4):
            hl = struct.unpack_from("<I", buf, pos)[0]
            if not need(8 + hl):
                break
            h = parse_header(bytes(buf[pos + 4:pos + 4 + hl]))
            dl = struct.unpack_from("<I", buf, pos + 4 + hl)[0]
            if not need(8 + hl + dl):
                break
            d = bytes(buf[pos + 8 + hl:pos + 8 + hl + dl]); pos += 8 + hl + dl
            rec_end = start + nread - (len(buf) - pos)
            op = h["op"][0]
            if op == 0x05:
                for h2, d2 in records(_decompress(h, d)):
                    o2 = h2["op"][0]
                    if o2 == 0x07:
                        conns[u32(h2["conn"])] = h2["topic"].decode()
                    elif o2 == 0x02:
                        tp = conns.get(u32(h2["conn"]))
                        if tp in topics:
                            yield tp, rtime(h2["time"]), d2
            elif op == 0x07:
                conns[u32(h["conn"])] = h["topic"].decode()
            elif op == 0x06:     # index section reached
                break
            yield rec_end        # resume point: after this top-level record
