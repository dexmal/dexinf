#!/usr/bin/env python3
"""Send one DM1-Flash observation to the Dexinf HTTP API."""

import argparse
import base64
import json
import math
import re
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

THREE_VIEWS = ("head", "left_wrist", "right_wrist")
CAMERAS = dict.fromkeys(("dosw1", "aloha", "yam", "so101_nexarm", "arx5", "piperx"), THREE_VIEWS)
CAMERAS.update(
    nexarm=("left", "right", "top", "wrist"),
    franka=("camera1", "camera2", "wrist"),
    so101=("top", "wrist"),
)
JOINT_WIDTHS = dict.fromkeys(CAMERAS, 14)
JOINT_WIDTHS.update(nexarm=6, franka=8, so101=6, so101_nexarm=12)


def composite_calibration(base_url, digest):
    source = "--calibration-sha256"
    if digest is None:
        endpoint = f"{base_url}/so101_nexarm/metadata"
        with urlopen(Request(endpoint), timeout=30) as response:
            metadata = json.load(response)
        if not isinstance(metadata, dict) or metadata.get("robot") != "so101_nexarm":
            raise ValueError(f"{endpoint} must return SO101 + NexArm metadata")
        calibration = metadata.get("calibration_sha256")
        digest = calibration.get("left") if isinstance(calibration, dict) else None
        source = f"{endpoint} calibration_sha256.left"
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError(f"{source} must be a 64-character hexadecimal SHA-256")
    return {"left": digest.lower()}


def read_image(path):
    with path.open("rb") as image:
        data = image.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError(f"{path} exceeds 8 MiB")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        extension = "png"
    elif data.startswith(b"\xff\xd8\xff"):
        extension = "jpeg"
    else:
        raise ValueError(f"{path} must be a PNG or JPEG image")
    return data, extension


def json_body(fields, paths):
    body = dict(fields)
    for key in ("states", "image_keys", "calibration", "calibration_sha256", "joint_units"):
        if key in body and (key != "joint_units" or body[key].startswith("{")):
            body[key] = json.loads(body[key])
    body["images"] = [base64.b64encode(read_image(path)[0]).decode("ascii") for path in paths]
    return "application/json", json.dumps(body, allow_nan=False).encode()


def multipart(fields, paths):
    boundary = "dexinf-" + uuid4().hex
    delimiter = f"--{boundary}\r\n".encode()
    parts = []
    for name, value in fields.items():
        parts.extend(
            (
                delimiter,
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                str(value).encode(),
                b"\r\n",
            )
        )
    for index, path in enumerate(paths, 1):
        data, extension = read_image(path)
        parts.extend(
            (
                delimiter,
                f'Content-Disposition: form-data; name="image"; filename="view{index}.{extension}"\r\n'
                f"Content-Type: image/{extension}\r\n\r\n".encode(),
                data,
                b"\r\n",
            )
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Dexinf base URL")
    parser.add_argument("--transport", choices=("multipart", "json"), default="multipart")
    parser.add_argument("--mode", choices=("cot", "no_cot"), default="no_cot")
    parser.add_argument("--robot", "--robot-type", choices=tuple(CAMERAS), default="piperx")
    parser.add_argument(
        "--control",
        "--output",
        choices=("joint", "tcp", "eef"),
        default="tcp",
        help="Action space to return",
    )
    parser.add_argument(
        "--state-space",
        choices=("joint", "tcp", "eef"),
        help="Measured state coordinates (defaults to eef for EEF output, otherwise joint)",
    )
    parser.add_argument(
        "--states", type=Path, required=True, help="JSON array of measured robot state"
    )
    parser.add_argument("--instruction", required=True, help="Robot task instruction")
    parser.add_argument(
        "--image",
        type=Path,
        action="append",
        required=True,
        help="One PNG or JPEG per camera, in the robot's model camera order",
    )
    parser.add_argument(
        "--joint-units",
        choices=("lerobot_degrees", "lerobot_normalized", "urdf_radians"),
        help="SO101 joint feedback convention, defaults to lerobot_degrees",
    )
    parser.add_argument("--calibration", type=Path, help="Optional SO101 encoder calibration JSON")
    parser.add_argument(
        "--calibration-sha256",
        help="SO101 + NexArm left-arm calibration digest for joint feedback; defaults to server metadata",
    )
    parser.add_argument("--session-id", help="Episode ID used for history uploads")
    parser.add_argument("--current-action-step", type=int, help="Current 30 Hz action step")
    parser.add_argument(
        "--include-joint-commands",
        action="store_true",
        help="Return joint commands with TCP targets",
    )
    parser.add_argument("--include-ik-diagnostics", action="store_true")
    parser.add_argument("--include-history-diagnostics", action="store_true")
    args = parser.parse_args()

    try:
        camera_keys = CAMERAS[args.robot]
        if len(camera_keys) != len(args.image):
            raise ValueError(
                f"Supply {len(camera_keys)} --image arguments in this order: {', '.join(camera_keys)}"
            )
        if args.state_space is None:
            args.state_space = "eef" if args.control == "eef" else "joint"
        if args.control == "eef" and args.state_space != "eef":
            raise ValueError("EEF output requires native EEF poses (--state-space eef)")
        if args.control == "joint" and args.state_space != "joint":
            raise ValueError("Joint output requires measured joint feedback")
        if args.include_joint_commands and (args.control != "tcp" or args.state_space != "joint"):
            raise ValueError(
                "--include-joint-commands requires --control tcp and --state-space joint"
            )
        session_id = (args.session_id or "").strip()
        if len(session_id) > 256:
            raise ValueError("--session-id exceeds 256 characters")
        if session_id and args.current_action_step is None:
            raise ValueError("--session-id requires --current-action-step")
        if args.current_action_step is not None and not 0 <= args.current_action_step < 2**64:
            raise ValueError("--current-action-step must be a nonnegative 64-bit integer")
        width = (
            JOINT_WIDTHS[args.robot]
            if args.state_space == "joint"
            else (7 if args.robot in ("nexarm", "franka", "so101") else 14)
        )
        states = json.loads(args.states.read_text(encoding="utf-8"))
        if (
            not isinstance(states, list)
            or len(states) != width
            or not all(type(value) in (int, float) and math.isfinite(value) for value in states)
        ):
            raise ValueError(f"{args.states} must contain a JSON array of {width} finite numbers")
        fields = {
            "mode": args.mode,
            "robot_type": args.robot,
            "output": args.control,
            "text": args.instruction,
            "states": json.dumps(states, allow_nan=False),
            "state_space": args.state_space,
            "image_keys": json.dumps(camera_keys),
        }
        if session_id:
            fields["session_id"] = session_id
        if args.current_action_step is not None:
            fields["current_action_step"] = args.current_action_step
        for name in (
            "include_joint_commands",
            "include_ik_diagnostics",
            "include_history_diagnostics",
        ):
            if getattr(args, name):
                fields[name] = True if args.transport == "json" else "true"
        if args.joint_units or args.calibration:
            if args.robot != "so101" or args.state_space != "joint":
                raise ValueError(
                    "Joint units and encoder calibration apply to SO101 joint feedback"
                )
            if args.joint_units == "lerobot_normalized" and args.calibration is None:
                raise ValueError("--joint-units lerobot_normalized requires --calibration")
            if args.joint_units:
                fields["joint_units"] = args.joint_units
            if args.calibration:
                fields["calibration"] = args.calibration.read_text(encoding="utf-8")
        base_url = args.url.rstrip("/")
        if args.robot == "so101_nexarm" and args.state_space == "joint":
            fields["joint_units"] = json.dumps({"left": "lerobot_degrees", "right": "urdf_radians"})
            fields["calibration_sha256"] = json.dumps(
                composite_calibration(base_url, args.calibration_sha256)
            )
        elif args.calibration_sha256 is not None:
            raise ValueError("--calibration-sha256 applies only to SO101 + NexArm joint feedback")
        encode = json_body if args.transport == "json" else multipart
        content_type, body = encode(fields, args.image)
        endpoint = f"{base_url}/v1/infer"
        request = Request(
            endpoint, data=body, headers={"Content-Type": content_type}, method="POST"
        )
        with urlopen(request, timeout=180) as response:
            print(response.read().decode("utf-8"))
    except HTTPError as error:
        parser.exit(1, f"HTTP {error.code}: {error.read().decode('utf-8', errors='replace')}\n")
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
