"""No-launch acquisition assembly for a fixed q400 observer and reused control."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path

from stage3_q400_model_binding import FLAGS, borrow
from stage3_q400_process_binding import BorrowedImage, borrow_image, exact_wait
import stage3_q400_same_run as outer

CONTROL = {"control.log": outer.MAX_LOG, "control.logits.bin": outer.LOGITS_BYTES}
INITIAL = {"policy.json": outer.INVENTORY["policy.json"], **CONTROL}
RETIRED = {"policy.json": outer.INVENTORY["policy.json"], **outer.ARTIFACTS}


@dataclass(frozen=True)
class BorrowedInputs:
    image: BorrowedImage
    model_path: str
    model_parent_fd: int
    output_directory_fd: int
    approved_config_pin: str


class Acquisition:
    def __init__(self, inputs, expected_observed):
        self.inputs = inputs
        self._expected_observed = expected_observed
        self._pid = self._wait = self._observed = self._receipt = None
        self._open = True
        self._retirement_attempted = False

    def record_child(self, trusted_pid):
        if not self._open or self._pid is not None or type(trusted_pid) is not int or not 0 < trusted_pid < 2**31:
            raise ValueError("expected one trusted observer spawn PID")
        self._pid = trusted_pid

    def retire(self, *, waited_pid, raw_status, trusted_observed):
        if not self._open or self._retirement_attempted:
            raise ValueError("observer retirement already consumed or closed")
        self._retirement_attempted = True
        terminal = exact_wait(expected_pid=self._pid, waited_pid=waited_pid, raw_status=raw_status)
        outer.require_exit(terminal, "observer wait")
        if type(trusted_observed) is not dict or trusted_observed != self._expected_observed:
            raise ValueError("trusted observed inputs/configuration disagree")
        self._wait = terminal
        self._observed = json.loads(json.dumps(trusted_observed))

    def receipt(self):
        if self._receipt is None:
            raise ValueError("no accepted acquisition after both borrows retired")
        return self._receipt


@contextmanager
def acquire(bundle, *, stage, model, policy_pin, prior_model_record, prior_model_pin, observer_run):
    """Assemble canonical supervisor bytes after trusted fixed observation.

    Policy and exact reused-control copies are the only pre-existing
    artifacts. The caller supplies actual spawn/wait, fixed argv/env,
    genuinely observed effective inputs, and exclusive output collection.
    This routine does not supply these facts or execute the observer.
    """
    if not outer.nonce(observer_run):
        raise ValueError("expected independently selected observer run ID")
    bundle = Path(bundle)
    tx = None
    try:
        with ExitStack() as stack:
            directory = os.open(bundle, FLAGS | os.O_DIRECTORY)
            stack.callback(os.close, directory)
            initial = outer._snapshot(bundle, INITIAL, directory)
            policy = outer.checked_policy(initial["policy.json"], policy_pin)
            control = policy["control"]
            if control["mode"] != "reused":
                raise ValueError("acquisition supports only a pre-approved reused control")
            if len(initial["control.logits.bin"]) != outer.LOGITS_BYTES:
                raise ValueError("reused control logits incomplete before observer")
            for k, name in (("log_sha256", "control.log"), ("logits_sha256", "control.logits.bin")):
                outer.pinned(initial[name], control[k], name)
            image = stack.enter_context(borrow_image(stage, role="observer",
                                                       approved_image_pin=policy["observer_image_sha256"]))
            model_path, model_parent, model_descriptor = stack.enter_context(borrow(
                model, prior_record=prior_model_record, prior_pin=prior_model_pin,
                approved_model_pin=policy["model_sha256"]))
            if model_descriptor != policy["model_descriptor_sha256"]:
                raise ValueError("borrowed model descriptor differs from policy")
            tx = Acquisition(BorrowedInputs(image, model_path, model_parent, directory,
                                            policy["effective_config_sha256"]),
                             outer.expected_observed(policy, "observer"))
            yield tx
            tx._open = False
            if tx._wait is None:
                raise ValueError("no trusted successful wait; refusing output collection")
            final = outer._snapshot(bundle, RETIRED, directory)
            if any(final[k] != v for k, v in initial.items()):
                raise ValueError("pre-existing inputs changed across observer")
            if len(final["observer.logits.bin"]) != outer.LOGITS_BYTES:
                raise ValueError("observer original logits incomplete")
            manifest = {
                name: {"origin": observer_run if name.startswith("observer.") else control["source_receipt_sha256"],
                       "bytes": len(final[name]), "sha256": outer.sha(final[name])}
                for name in outer.ARTIFACTS
            }
            receipt = {"schema": outer.RUNNER, "policy_sha256": policy_pin,
                       "observer_run": observer_run, "observer_wait": tx._wait,
                       "observer_observed": tx._observed, "files": manifest,
                       "control": {"mode": "reused", "source_receipt_sha256": control["source_receipt_sha256"]}}
        # Both borrowed guards crossed a clean exit. An independent
        # supervisor must publish and pin these bytes; no file written here.
        tx._receipt = (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    finally:
        if tx is not None:
            tx._open = False
