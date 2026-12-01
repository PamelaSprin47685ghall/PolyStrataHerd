"""CPU-only one-observation protocol; never reads a sensor or launches a GPU itself."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Scope:
    boot: str
    device: str
    lock_dev: int
    lock_ino: int
    lock_epoch: int


@dataclass(frozen=True)
class Sample:
    scope: Scope
    observed_ns: int
    used_bytes: int


@dataclass(frozen=True)
class Permit:
    scope: Scope
    role: str
    sample_ns: int
    expires_ns: int


@dataclass(frozen=True)
class Artifact:
    role: str
    dev: int
    ino: int
    size: int
    sha256: str


@dataclass(frozen=True)
class Decision:
    reason: str
    permit: Permit | None = None


class PairAdmission:
    """Single serialized supervisor, one cooperative lock/device and monotonic boot."""
    roles = ("native", "observer")

    def __init__(self, scope, *, ceiling=512 << 20, max_age_ns=1_000_000_000,
                 expected_bytes=33*248320*4):
        if (not isinstance(scope, Scope) or not scope.boot or not scope.device or
                any(type(n) is not int or n <= 0 for n in
                    (scope.lock_dev,scope.lock_ino,scope.lock_epoch,ceiling,max_age_ns,expected_bytes))):
            raise ValueError("invalid private admission scope")
        self.scope = scope
        self._ceiling = ceiling
        self._max_age = max_age_ns
        self._expected_bytes = expected_bytes
        self._last_sample = self._last_exit = -1
        self._permit = self._running = self._waited = None
        self._launched_ns = -1
        self._artifacts = []
        self.failed = False

    def observe(self, role, held_scope, sample, now_ns):
        """Consumes at most one sample; rejection never calls a launch/reserve callback."""
        if self.failed or len(self._artifacts) == len(self.roles):
            return Decision("terminal")
        if self._permit or self._running or self._waited:
            return Decision("state")
        if role != self.roles[len(self._artifacts)]:
            return Decision("role")
        if held_scope != self.scope or not isinstance(sample, Sample) or sample.scope != self.scope:
            return Decision("scope")
        at = sample.observed_ns
        if (type(at) is not int or type(now_ns) is not int or type(sample.used_bytes) is not int
                or sample.used_bytes < 0 or at < 0 or at > now_ns or now_ns-at > self._max_age
                or at <= self._last_sample or at <= self._last_exit):
            return Decision("stale-or-invalid")
        self._last_sample = at
        if sample.used_bytes >= self._ceiling:
            return Decision("device-busy")
        self._permit = Permit(self.scope, role, at, at+self._max_age)
        return Decision("ready", self._permit)

    def launch(self, permit, held_scope, now_ns, invoke):
        """One-shot permit. Supervisor holds actual OS lock continuously."""
        if permit is None or permit is not self._permit:
            return False
        self._permit = None  # Wrong scope/expired reservation is consumed too.
        if (self.failed or held_scope != self.scope or type(now_ns) is not int or
                not permit.sample_ns <= now_ns <= permit.expires_ns):
            return False
        self._running = permit.role
        self._launched_ns = now_ns
        try:
            invoke(permit.role)
        except BaseException:
            self._running = None
            self.failed = True
            raise
        return True

    def child_exit(self, role, code, observed_ns):
        """Exit alone neither seals the artifact nor proves released VRAM."""
        if (self.failed or self._running != role or type(code) is not int or
                type(observed_ns) is not int or observed_ns < self._launched_ns):
            return False
        self._running = None
        self._last_exit = observed_ns
        if code:
            self.failed = True
            return False
        self._waited = role
        return True

    def seal_output(self, artifact):
        """Caller supplies verified terminal/app/cloud receipt plus measured artifact."""
        if (self.failed or not isinstance(artifact, Artifact) or artifact.role != self._waited
                or type(artifact.dev) is not int or artifact.dev <= 0
                or type(artifact.ino) is not int or artifact.ino <= 0
                or type(artifact.size) is not int or artifact.size != self._expected_bytes
                or not isinstance(artifact.sha256, str) or not re.fullmatch("[0-9a-f]{64}",artifact.sha256)
                or any((a.dev,a.ino)==(artifact.dev,artifact.ino) for a in self._artifacts)):
            return False
        self._waited = None
        self._artifacts.append(artifact)
        return True

    def matching_outputs(self):
        """Metadata eligibility only; caller additionally verifies strict stage logs/bytes."""
        if (self.failed or len(self._artifacts) != len(self.roles)
                or self._artifacts[0].sha256 != self._artifacts[1].sha256):
            return None
        return tuple(self._artifacts)
