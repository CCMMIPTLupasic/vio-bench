"""Read selected immutable chunks from the public Rosario v2 sequence. No ROS runtime required."""

from io import BytesIO

from rosbags.rosbag1.reader import Header, Reader, RecordType, read_uint32
from rosbags.typesys import Stores, get_typestore
from tools.route_map.night.terra import P

typestore = get_typestore(Stores.ROS1_NOETIC)


def directory(P=P):
    bag = Reader(P / "ros_head.bin")
    with bag.path.open("rb") as f:
        f.readline()
        h = Header.read(f, RecordType.BAGHEADER)
    with (P / "ros_index.bag").open("rb") as f:
        bag.bio = f
        cons = [bag.read_connection() for _ in range(h.get_uint32("conn_count"))]
        chunks = [bag.read_chunk_info() for _ in range(h.get_uint32("chunk_count"))]
    return cons, chunks


def parse(path):
    r = Reader(path)
    with path.open("rb") as f:
        r.bio = f
        while f.tell() < path.stat().st_size:
            h = r.read_chunk()
            f.seek(h.datapos)
            data = h.decompressor(f.read(h.datasize))
            g = BytesIO(data)
            while g.tell() < len(data):
                info = Header.read(g)
                packet = g.read(read_uint32(g))
                if info.get_uint8("op") == RecordType.MSGDATA:
                    yield info.get_uint32("conn"), info.get_time("time"), packet
            while f.tell() < path.stat().st_size:
                pos = f.tell()
                next_h = Header.read(f)
                if next_h.get_uint8("op") == RecordType.CHUNK:
                    f.seek(pos)
                    break
                f.seek(read_uint32(f), 1)


if __name__ == "__main__":
    cons, chunks = directory()
    print([(c.id, c.topic) for c in cons])
    print(chunks[0], chunks[-1])
    for n in ("ppk_gnss", "odom_fix"):
        with Reader(P / ("ros_" + n + ".bag")) as r:
            print(
                n, [(c.id, c.topic, c.msgtype, c.msgcount) for c in r.connections][:8]
            )
            c, t, a = next(r.messages())
            print(t, str(typestore.deserialize_ros1(a, c.msgtype))[:440])
