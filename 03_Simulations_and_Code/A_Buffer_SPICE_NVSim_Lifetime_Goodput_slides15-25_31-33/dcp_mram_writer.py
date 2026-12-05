"""
Part D - prototype: exposing a persistent MRAM ring to PyTorch Distributed Checkpoint (DCP).

MRAMTierWriter is a FileSystemWriter that *tees* every write item into a persistent ring (emulated here by
an mmap'd file with a bandwidth throttle and a commit log) while the normal file path writes to SSD.

Durability contract it implements
---------------------------------
  staged    : GPU state copied to pinned DRAM          (DCP's staging future)       -> training resumes
  durable   : every byte is in MRAM *or* fsynced on SSD (this writer's tier-1 future) -> safe vs host crash
  drained   : every byte fsynced on SSD, .metadata written (DCP's upload future)     -> safe vs node loss

Run (CPU, single process):  python dcp_mram_writer.py   -> prints the three timestamps for a toy model.
Swap MRAMRing for a DAX/CXL mapping (mmap of /dev/daxX.Y with MAP_SYNC) to run on real persistent memory.
"""
import os, time, mmap, struct, threading, json
from concurrent.futures import Future
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemWriter


class MRAMRing:
    """Slotted ring + circular commit log on a persistent mapping.

    Emulation knobs: bw_Bps throttles copies (MRAM write bandwidth B_m); fence_s models the persist
    fence (CLWB+SFENCE or a CXL GPF/flush ack).  Commit records are appended round-robin over the log
    region so no single cell takes every pointer update (Section C, metadata hot spot)."""
    REC = struct.Struct("<QQQQ")          # (ckpt_id, seq, offset, nbytes)  32 B per record

    def __init__(self, path, ring_bytes, log_bytes=1 << 20, bw_Bps=40e9, fence_s=2e-6):
        self.ring_bytes, self.log_bytes, self.bw, self.fence_s = ring_bytes, log_bytes, bw_Bps, fence_s
        size = ring_bytes + log_bytes
        fd = os.open(path, os.O_RDWR | os.O_CREAT)
        os.ftruncate(fd, size)
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        self.head = 0            # next free byte in the data ring
        self.used = 0            # bytes not yet drained (credits = ring_bytes - used)
        self.log_pos = 0
        self.seq = 0
        self.lock = threading.Lock()

    def credits(self):
        return self.ring_bytes - self.used

    def _persist(self):
        time.sleep(self.fence_s)                  # stand-in for CLWB/SFENCE or device flush ack

    def append(self, ckpt_id, payload: memoryview):
        n = len(payload)
        with self.lock:
            if n > self.credits():
                return None                       # no credit: caller relies on the SSD path
            off = self.head
            first = min(n, self.ring_bytes - off)
            self.mm[off:off + first] = payload[:first]
            if first < n:
                self.mm[0:n - first] = payload[first:]
            self.head = (off + n) % self.ring_bytes
            self.used += n
        time.sleep(n / self.bw)                   # MRAM write bandwidth
        self._persist()
        self._commit(ckpt_id, off, n)
        return off

    def _commit(self, ckpt_id, off, n):
        with self.lock:
            rec = self.REC.pack(ckpt_id, self.seq, off, n)
            p = self.ring_bytes + self.log_pos
            self.mm[p:p + self.REC.size] = rec
            self.log_pos = (self.log_pos + self.REC.size) % (self.log_bytes - self.REC.size)
            self.seq += 1
        self._persist()

    def release(self, n):
        with self.lock:
            self.used = max(0, self.used - n)


class MRAMTierWriter(FileSystemWriter):
    def __init__(self, path, ring: MRAMRing, ckpt_id: int, **kw):
        super().__init__(path, **kw)
        self.ring, self.ckpt_id = ring, ckpt_id
        self.t = {}
        self.durable = Future()

    def write_data(self, plan, planner):
        self.t["write_start"] = time.perf_counter()
        ssd_future = super().write_data(plan, planner)      # normal SSD path, runs in its own threads
        in_ring = {"bytes": 0, "all": True}

        def tee():
            for item in plan.items:
                data = planner.resolve_data(item)
                if isinstance(data, torch.Tensor):
                    buf = memoryview(data.detach().contiguous().view(torch.uint8).numpy())
                else:                                       # BytesIO for non-tensor state
                    buf = memoryview(data.getvalue())
                if self.ring.append(self.ckpt_id, buf) is None:
                    in_ring["all"] = False
                else:
                    in_ring["bytes"] += len(buf)
            self.t["mram_sealed"] = time.perf_counter()
            if in_ring["all"] and not self.durable.done():
                self.durable.set_result("durable-in-MRAM")

        th = threading.Thread(target=tee, daemon=True)
        th.start()

        def on_ssd(_):
            self.t["ssd_written"] = time.perf_counter()
            if not self.durable.done():
                th.join()
                if not self.durable.done():
                    self.durable.set_result("durable-on-SSD")
            self.ring.release(in_ring["bytes"])            # drained: free the slots
        ssd_future.add_done_callback(on_ssd)
        return ssd_future

    def finish(self, metadata, results):
        super().finish(metadata, results)                   # writes .metadata (global commit point)
        self.t["metadata_committed"] = time.perf_counter()


if __name__ == "__main__":
    torch.manual_seed(0)
    model = torch.nn.Sequential(*[torch.nn.Linear(2048, 2048) for _ in range(8)])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model(torch.randn(4, 2048)).sum().backward()
    opt.step()
    state = {"model": model.state_dict(), "optim": opt.state_dict()}
    nbytes = sum(t.numel() * t.element_size() for t in model.state_dict().values()) * 3
    ring = MRAMRing("/dev/shm/mram_ring.bin", ring_bytes=2 * nbytes, bw_Bps=4e9)
    out = "/tmp/ckpt_mram"
    for ring_scale, label in ((2.0, "ring holds the shard"), (0.25, "ring holds 1/4 of the shard")):
        ring = MRAMRing("/dev/shm/mram_ring.bin", ring_bytes=int(ring_scale * nbytes), bw_Bps=4e9)
        w = MRAMTierWriter(out + label.replace(" ", "_"), ring, ckpt_id=1, thread_count=1, sync_files=True)
        t0 = time.perf_counter()
        fut = dcp.async_save(state, storage_writer=w, no_dist=True) if "no_dist" in dcp.async_save.__code__.co_varnames \
            else dcp.async_save(state, storage_writer=w)
        t_ret = time.perf_counter() - t0
        how = w.durable.result()
        t_dur = time.perf_counter() - t0
        (fut.upload_completion if hasattr(fut, "upload_completion") else fut).result()
        t_up = time.perf_counter() - t0
        print(json.dumps(dict(case=label, state_MB=round(nbytes / 1e6, 1), async_save_returned_s=round(t_ret, 3),
                              durable_s=round(t_dur, 3), durable_via=how, upload_done_s=round(t_up, 3))))
