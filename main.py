import copy
import hashlib
import json
import threading
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

LOCK = threading.RLock()

# Persistent in-process state.
# State is isolated by session.
SESSIONS: dict[str, dict[str, Any]] = {}

NODES = [
    "verify_data",
    "prepare",
    "train",
    "evaluate",
    "register",
    "publish",
]

NODE_INDEX = {node: i for i, node in enumerate(NODES)}

INPUT_NAMES = [
    "generation",
    "checksum",
    "canonicalData",
    "prepareCode",
    "prepareConfig",
    "trainCode",
    "trainConfig",
    "runtime",
    "evaluateCode",
    "evaluateConfig",
    "schemaDigest",
    "publishConfig",
]

EVENT_FIELDS = [
    "eventId",
    "revision",
    "node",
    "attempt",
    "status",
    "key",
    "artifactDigest",
    "receiptId",
]

STATUSES = {
    "started",
    "succeeded",
    "retryable_failed",
    "terminal_failed",
}

SAFE_MAX = 9007199254740991


def compact_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sha256_json_array(values: list[Any]) -> str:
    return hashlib.sha256(
        compact_json(values).encode("utf-8")
    ).hexdigest()


def is_safe_positive_int(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= SAFE_MAX
    )


def is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def conflict(code: str):
    return JSONResponse(
        status_code=409,
        content={"error": code},
    )


def parent_of(node: str):
    index = NODE_INDEX[node]
    if index == 0:
        return None
    return NODES[index - 1]


def validate_request(body: Any) -> bool:
    if not isinstance(body, dict):
        return False

    if not is_nonempty_string(body.get("session")):
        return False

    if not is_safe_positive_int(body.get("revision")):
        return False

    inputs = body.get("inputs")
    events = body.get("events")

    if not isinstance(inputs, dict):
        return False

    if not isinstance(events, list):
        return False

    for name in INPUT_NAMES:
        if not is_nonempty_string(inputs.get(name)):
            return False

    return True


def validate_event(event: Any) -> bool:
    if not isinstance(event, dict):
        return False

    if set(event.keys()) != set(EVENT_FIELDS):
        return False

    if not is_nonempty_string(event["eventId"]):
        return False

    if not is_safe_positive_int(event["revision"]):
        return False

    if event["node"] not in NODES:
        return False

    if not is_safe_positive_int(event["attempt"]):
        return False

    if event["status"] not in STATUSES:
        return False

    if not is_nonempty_string(event["key"]):
        return False

    if event["status"] == "succeeded":
        if not is_nonempty_string(event["artifactDigest"]):
            return False
    else:
        if event["artifactDigest"] is not None:
            return False

    if (
        event["node"] in {"register", "publish"}
        and event["status"] == "succeeded"
    ):
        expected_receipt = (
            f"receipt:{event['node']}:{event['key']}"
        )

        if event["receiptId"] != expected_receipt:
            return False
    else:
        if event["receiptId"] is not None:
            return False

    return True


def event_canonical(event: dict[str, Any]) -> str:
    return compact_json(event)


def get_cache(
    session: dict[str, Any],
    node: str,
    key: str | None,
):
    if key is None:
        return None

    return session["cache"].get(node, {}).get(key)


def get_state(
    session: dict[str, Any],
    node: str,
):
    return session["states"].get(node)


def parent_is_reusable(
    session: dict[str, Any],
    node: str,
) -> bool:
    parent = parent_of(node)

    if parent is None:
        return True

    state = get_state(session, parent)

    if state and state.get("status") == "succeeded":
        return True

    return False


def calculate_keys(
    inputs: dict[str, Any],
    reusable: dict[str, str | None],
):
    keys: dict[str, str | None] = {
        node: None for node in NODES
    }

    # verify_data
    keys["verify_data"] = sha256_json_array(
        [
            inputs["generation"],
            inputs["checksum"],
        ]
    )

    # prepare
    if reusable["verify_data"] is not None:
        keys["prepare"] = sha256_json_array(
            [
                inputs["canonicalData"],
                inputs["prepareCode"],
                inputs["prepareConfig"],
            ]
        )

    # train
    if reusable["prepare"] is not None:
        keys["train"] = sha256_json_array(
            [
                reusable["prepare"],
                inputs["trainCode"],
                inputs["trainConfig"],
                inputs["runtime"],
            ]
        )

    # evaluate
    if reusable["train"] is not None:
        keys["evaluate"] = sha256_json_array(
            [
                reusable["train"],
                inputs["canonicalData"],
                inputs["evaluateCode"],
                inputs["evaluateConfig"],
            ]
        )

    # register
    if reusable["evaluate"] is not None:
        keys["register"] = sha256_json_array(
            [
                reusable["evaluate"],
                inputs["schemaDigest"],
            ]
        )

    # publish
    if reusable["register"] is not None:
        keys["publish"] = sha256_json_array(
            [
                reusable["register"],
                inputs["publishConfig"],
            ]
        )

    return keys


def compute_reusable(
    session: dict[str, Any],
    inputs: dict[str, Any],
):
    reusable: dict[str, str | None] = {
        node: None for node in NODES
    }

    keys: dict[str, str | None] = {
        node: None for node in NODES
    }

    # Walk the fixed DAG in order.
    for node in NODES:
        if node == "verify_data":
            key = sha256_json_array(
                [
                    inputs["generation"],
                    inputs["checksum"],
                ]
            )
        elif node == "prepare":
            if reusable["verify_data"] is None:
                break

            key = sha256_json_array(
                [
                    inputs["canonicalData"],
                    inputs["prepareCode"],
                    inputs["prepareConfig"],
                ]
            )
        elif node == "train":
            if reusable["prepare"] is None:
                break

            key = sha256_json_array(
                [
                    reusable["prepare"],
                    inputs["trainCode"],
                    inputs["trainConfig"],
                    inputs["runtime"],
                ]
            )
        elif node == "evaluate":
            if reusable["train"] is None:
                break

            key = sha256_json_array(
                [
                    reusable["train"],
                    inputs["canonicalData"],
                    inputs["evaluateCode"],
                    inputs["evaluateConfig"],
                ]
            )
        elif node == "register":
            if reusable["evaluate"] is None:
                break

            key = sha256_json_array(
                [
                    reusable["evaluate"],
                    inputs["schemaDigest"],
                ]
            )
        else:
            if reusable["register"] is None:
                break

            key = sha256_json_array(
                [
                    reusable["register"],
                    inputs["publishConfig"],
                ]
            )

        keys[node] = key

        cache = get_cache(session, node, key)

        if cache is not None:
            reusable[node] = cache["artifactDigest"]
        else:
            state = get_state(session, node)

            if (
                state is not None
                and state.get("status") == "succeeded"
                and state.get("key") == key
            ):
                reusable[node] = state["artifactDigest"]
            else:
                # Cannot calculate downstream keys.
                break

    return keys, reusable


def dependency_digests(
    node: str,
    keys: dict[str, str | None],
    inputs: dict[str, Any],
    reusable: dict[str, str | None],
):
    if node == "verify_data":
        return {
            "generation": inputs["generation"],
            "checksum": inputs["checksum"],
            "cacheKey": keys["verify_data"],
        }

    if node == "prepare":
        return {
            "canonicalData": inputs["canonicalData"],
            "prepareCode": inputs["prepareCode"],
            "prepareConfig": inputs["prepareConfig"],
            "cacheKey": keys["prepare"],
        }

    if node == "train":
        return {
            "prepareArtifact": reusable["prepare"],
            "trainCode": inputs["trainCode"],
            "trainConfig": inputs["trainConfig"],
            "runtime": inputs["runtime"],
            "cacheKey": keys["train"],
        }

    if node == "evaluate":
        return {
            "trainArtifact": reusable["train"],
            "canonicalData": inputs["canonicalData"],
            "evaluateCode": inputs["evaluateCode"],
            "evaluateConfig": inputs["evaluateConfig"],
            "cacheKey": keys["evaluate"],
        }

    if node == "register":
        return {
            "evaluateArtifact": reusable["evaluate"],
            "schemaDigest": inputs["schemaDigest"],
            "cacheKey": keys["register"],
        }

    return {
        "registerArtifact": reusable["register"],
        "publishConfig": inputs["publishConfig"],
        "cacheKey": keys["publish"],
    }


def store_success(
    session: dict[str, Any],
    node: str,
    key: str,
    artifact: str,
    event_id: str,
):
    cache = session["cache"][node]

    existing = cache.get(key)

    if existing is None:
        cache[key] = {
            "status": "succeeded",
            "artifactDigest": artifact,
            "eventId": event_id,
        }
        return

    if existing["artifactDigest"] != artifact:
        raise ValueError("EVIDENCE_CONFLICT")

    if existing["eventId"] != event_id:
        raise ValueError("STATUS_CONFLICT")


def process_event(
    session: dict[str, Any],
    event: dict[str, Any],
    revision: int,
    keys: dict[str, str | None],
    reusable: dict[str, str | None],
):
    event_revision = event["revision"]
    node = event["node"]
    key = event["key"]
    attempt = event["attempt"]
    status = event["status"]
    event_id = event["eventId"]

    # Stale/future revision events are ignored.
    if event_revision != revision:
        return "ignored"

    # Key must be the current key.
    if keys.get(node) != key:
        return "ignored"

    # Parent must be reusable.
    if not parent_is_reusable(session, node):
        return "ignored"

    # Existing successful cache is immutable.
    cache = get_cache(session, node, key)

    if cache is not None:
        if status == "succeeded":
            if event["artifactDigest"] != cache["artifactDigest"]:
                raise ValueError("EVIDENCE_CONFLICT")

            if event_id == cache["eventId"]:
                return "ignored"

            raise ValueError("STATUS_CONFLICT")

        raise ValueError("STATUS_CONFLICT")

    state = get_state(session, node)

    # No current state.
    if state is None:
        if status == "started" and attempt == 1:
            session["states"][node] = {
                "status": "started",
                "attempt": attempt,
                "eventId": event_id,
                "key": key,
            }
            return "accepted"

        # Completion without start or attempt > 1.
        return "ignored"

    previous_status = state["status"]
    previous_attempt = state["attempt"]

    # Terminal state is immutable.
    if previous_status == "terminal_failed":
        raise ValueError("STATUS_CONFLICT")

    # Running.
    if previous_status == "started":
        if attempt < previous_attempt:
            return "ignored"

        if (
            attempt == previous_attempt
            and status in {
                "succeeded",
                "retryable_failed",
                "terminal_failed",
            }
        ):
            if status == "succeeded":
                artifact = event["artifactDigest"]

                store_success(
                    session,
                    node,
                    key,
                    artifact,
                    event_id,
                )

                session["states"][node] = {
                    "status": "succeeded",
                    "attempt": attempt,
                    "eventId": event_id,
                    "key": key,
                    "artifactDigest": artifact,
                }

            else:
                session["states"][node] = {
                    "status": status,
                    "attempt": attempt,
                    "eventId": event_id,
                    "key": key,
                }

            return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # Retryable failure.
    if previous_status == "retryable_failed":
        if attempt <= previous_attempt:
            return "ignored"

        if (
            attempt == previous_attempt + 1
            and status == "started"
        ):
            session["states"][node] = {
                "status": "started",
                "attempt": attempt,
                "eventId": event_id,
                "key": key,
            }
            return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # Successful state.
    if previous_status == "succeeded":
        raise ValueError("STATUS_CONFLICT")

    raise ValueError("STATUS_CONFLICT")


def build_response(
    session: dict[str, Any],
    inputs: dict[str, Any],
    revision: int,
    accepted_ids: list[str],
    ignored_ids: list[str],
):
    keys, reusable = compute_reusable(
        session,
        inputs,
    )

    output_nodes = []

    for index, node in enumerate(NODES):
        key = keys[node]
        dep = dependency_digests(
            node,
            keys,
            inputs,
            reusable,
        )

        state = get_state(session, node)

        cache = get_cache(
            session,
            node,
            key,
        )

        # Successful current cache.
        if cache is not None:
            output_nodes.append(
                {
                    "node": node,
                    "action": "reuse",
                    "reasonCodes": ["CACHE_HIT"],
                    "dependencyDigests": dep,
                    "triggeringEventIds": [
                        cache["eventId"]
                    ],
                }
            )
            continue

        # Successful current state.
        if (
            state is not None
            and state.get("status") == "succeeded"
            and state.get("key") == key
        ):
            output_nodes.append(
                {
                    "node": node,
                    "action": "reuse",
                    "reasonCodes": ["CACHE_HIT"],
                    "dependencyDigests": dep,
                    "triggeringEventIds": [
                        state["eventId"]
                    ],
                }
            )
            continue

        # Running.
        if (
            state is not None
            and state.get("status") == "started"
            and state.get("key") == key
        ):
            output_nodes.append(
                {
                    "node": node,
                    "action": "block",
                    "reasonCodes": ["RUNNING"],
                    "dependencyDigests": dep,
                    "triggeringEventIds": [
                        state["eventId"]
                    ],
                }
            )
            continue

        # Terminal failure.
        if (
            state is not None
            and state.get("status") == "terminal_failed"
            and state.get("key") == key
        ):
            output_nodes.append(
                {
                    "node": node,
                    "action": "block",
                    "reasonCodes": [
                        "TERMINAL_FAILURE"
                    ],
                    "dependencyDigests": dep,
                    "triggeringEventIds": [
                        state["eventId"]
                    ],
                }
            )
            continue

        # Retryable failure.
        if (
            state is not None
            and state.get("status") == "retryable_failed"
            and state.get("key") == key
        ):
            output_nodes.append(
                {
                    "node": node,
                    "action": "rerun",
                    "reasonCodes": [
                        "RETRYABLE_FAILURE"
                    ],
                    "dependencyDigests": dep,
                    "triggeringEventIds": [
                        state["eventId"]
                    ],
                }
            )
            continue

        # First node with no cache/state.
        if index == 0:
            output_nodes.append(
                {
                    "node": node,
                    "action": "rerun",
                    "reasonCodes": ["CACHE_MISS"],
                    "dependencyDigests": dep,
                    "triggeringEventIds": [],
                }
            )
            continue

        # Dependency status.
        parent_output = output_nodes[index - 1]
        parent_reasons = parent_output["reasonCodes"]

        if parent_reasons == ["TERMINAL_FAILURE"]:
            reason = "UPSTREAM_TERMINAL"
        elif parent_reasons == ["UPSTREAM_TERMINAL"]:
            reason = "UPSTREAM_TERMINAL"
        else:
            reason = "UPSTREAM_PENDING"

        # If the parent is cached/reusable, this node is ready.
        if (
            parent_output["action"] == "reuse"
            and parent_reasons == ["CACHE_HIT"]
        ):
            output_nodes.append(
                {
                    "node": node,
                    "action": "rerun",
                    "reasonCodes": ["CACHE_MISS"],
                    "dependencyDigests": dep,
                    "triggeringEventIds": [],
                }
            )
            continue

        output_nodes.append(
            {
                "node": node,
                "action": "block",
                "reasonCodes": [reason],
                "dependencyDigests": dep,
                "triggeringEventIds": [],
            }
        )

    return {
        "revision": revision,
        "acceptedEventIds": accepted_ids,
        "ignoredEventIds": ignored_ids,
        "nodes": output_nodes,
    }


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/pipeline")
async def pipeline(request: Request):
    try:
        body = await request.json()
    except Exception:
        return conflict("INVALID_REQUEST")

    if not validate_request(body):
        return conflict("INVALID_REQUEST")

    session_id = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    with LOCK:
        existing = SESSIONS.get(session_id)

        # New session.
        if existing is None:
            existing = {
                "revision": revision,
                "inputs": copy.deepcopy(inputs),
                "states": {},
                "cache": {
                    node: {}
                    for node in NODES
                },
                "events": {},
            }

            SESSIONS[session_id] = existing

        # New revision.
        elif revision > existing["revision"]:
            existing["revision"] = revision
            existing["inputs"] = copy.deepcopy(inputs)

            # Attempts/terminal/current state reset.
            # Successful cache entries survive.
            existing["states"] = {}

        # Older revision.
        elif revision < existing["revision"]:
            return JSONResponse(
                status_code=200,
                content=build_response(
                    existing,
                    existing["inputs"],
                    existing["revision"],
                    [],
                    [],
                ),
            )

        # Same revision.
        else:
            if (
                compact_json(inputs)
                != compact_json(existing["inputs"])
            ):
                return conflict("REVISION_CONFLICT")

        # Atomic transaction.
        working = copy.deepcopy(existing)

        accepted_ids = []
        ignored_ids = []

        for event in events:
            if not validate_event(event):
                return conflict("INVALID_EVENT")

            event_id = event["eventId"]
            canonical = event_canonical(event)

            previous_event = working["events"].get(
                event_id
            )

            # Exact replay.
            if previous_event is not None:
                if (
                    previous_event["canonical"]
                    == canonical
                ):
                    ignored_ids.append(event_id)
                    continue

                return conflict(
                    "EVENT_ID_CONFLICT"
                )

            # Determine current dependency keys.
            keys, reusable = compute_reusable(
                working,
                inputs,
            )

            try:
                result = process_event(
                    working,
                    event,
                    revision,
                    keys,
                    reusable,
                )
            except ValueError as exc:
                # Entire batch rolls back.
                return conflict(str(exc))

            if result == "accepted":
                accepted_ids.append(event_id)

                working["events"][event_id] = {
                    "canonical": canonical,
                    "event": copy.deepcopy(event),
                }

            else:
                # Ignored events do not consume IDs.
                ignored_ids.append(event_id)

        # Commit entire batch.
        SESSIONS[session_id] = working

        return JSONResponse(
            status_code=200,
            content=build_response(
                working,
                inputs,
                revision,
                accepted_ids,
                ignored_ids,
            ),
        )
