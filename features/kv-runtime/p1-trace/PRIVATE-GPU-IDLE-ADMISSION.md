# Separate terminal, drain and publish facts

A child wait result answers only whether that child exited successfully.
It does not prove VRAM is idle or the child completed its output file.
A successful role must first seal its independent terminal receipt and
raw artifact identity. Before any next role can start, a supervising
owner under the actual private OS lock must obtain a fresh resource
observation after that exit, on the same boot/device/lock identity.
A high, missing, stale, wrong-device, wrong-lock or expired sample is
not permission. Release the caller to its deliberate later wake or
other work; never run an implicit poll loop or an unguarded retry.

`private_gpu_idle_admission.py` is a pure CPU state machine. It never
opens the lock, samples a device or creates artifacts; a trusted
runner has to supply fresh linearized observations and hold the actual
cooperative lock continuously across sample and launch. The one-shot
permit is bound to this supervisor, role, sample timestamp, expiry,
and lock instance, not just PID. Running in a different lock scope
requires deliberate fresh admission; do not replay an earlier permit
across processes or boots. A low sample is evidence at that point,
not exclusion of noncooperating GPU work or proof of driver cleanup.

Busy/stale rejection does not call the launch callback and therefore
cannot reserve an output path or create a provisional byte file.
Actual child failure can leave partial raw evidence; do not erase it
or promote it. Exit nonzero is terminal. Exit zero without an exact
sealed artifact is incomplete, not PASS. A pair has metadata eligibility
only after both exits and sealed complete distinct artifacts agree.
Publication still requires the strict stage/log/output byte checker
and a fresh atomically published final report by the real runner.
No previously running SAW artifact is modified or inspected by this
fixture, and the CPU tests fake all hardware observations.
