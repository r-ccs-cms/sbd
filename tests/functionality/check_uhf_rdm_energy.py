#!/usr/bin/env python3
"""Check TPB/GDB UHF RDM energy contractions against analytic Hamiltonians."""

import argparse
import itertools
import json
import math
import re
import subprocess
from pathlib import Path


def write_case(directory, interacting):
    norb = 3 if interacting else 4
    alpha = [3] if interacting else sorted(
        sum(1 << i for i in pair) for pair in itertools.combinations(range(norb), 2)
    )
    beta = [5] if interacting else alpha
    for name, determinants in [("alpha.bin", alpha), ("beta.bin", beta)]:
        (directory / name).write_bytes(b"".join(
            value.to_bytes((norb + 7) // 8, "big") for value in determinants
        ))
    determinants = sorted(
        sum(((a >> i) & 1) << (2 * i) for i in range(norb))
        | sum(((b >> i) & 1) << (2 * i + 1) for i in range(norb))
        for a in alpha for b in beta
    )
    (directory / "gdb.txt").write_text("".join(
        format(d, f"0{2 * norb}b") + "\n" for d in determinants
    ))
    lines = [f" &FCI NORB={norb},NELEC=4,MS2=0,", " &END"]
    occupied = [0, 1, 2, 5]
    if interacting:
        diagonal = [0.11 * (i + 1) ** 2 for i in range(2 * norb)]
        for i, value in enumerate(diagonal):
            lines.append(f" {value:.16e} {i+1} {i+1} 0 0")
        onebody = sum(diagonal[i] for i in occupied)
        twobody = 0.0
        for i, j in itertools.combinations(range(2 * norb), 2):
            direct = 0.07 * (i + 1) * (j + 1) + 0.03 * (i + j)
            lines.append(f" {direct:.16e} {i+1} {i+1} {j+1} {j+1}")
            exchange = 0.0
            if i % 2 == j % 2:
                exchange = 0.01 * (i + j + 1)
                lines.append(f" {exchange:.16e} {i+1} {j+1} {j+1} {i+1}")
            if i in occupied and j in occupied:
                twobody += direct - exchange
    else:
        for orbital in range(norb - 1):
            for spin, hopping in [(0, 1.0), (1, 1.7)]:
                i, j = 2 * orbital + spin + 1, 2 * (orbital + 1) + spin + 1
                lines.extend([f" {-hopping:.16e} {i} {j} 0 0",
                              f" {-hopping:.16e} {j} {i} 0 0"])
        onebody = -5.4 * sum(math.cos(k * math.pi / (norb + 1)) for k in [1, 2])
        twobody = 0.0
    lines.append(" 2.5000000000000000e-1 0 0 0 0")
    (directory / "fcidump.txt").write_text("\n".join(lines) + "\n")
    return onebody, twobody


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diag", type=Path, required=True)
    parser.add_argument("--app", choices=["tpb", "gdb"], required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--launcher", nargs=argparse.REMAINDER, default=[])
    options = parser.parse_args()
    binary = options.diag.resolve()
    options.work_dir.mkdir(parents=True, exist_ok=True)
    for interacting in [False, True]:
        directory = (options.work_dir / ("interacting" if interacting else "hopping")).resolve()
        directory.mkdir()
        onebody, twobody = write_case(directory, interacting)
        arguments = ["--fcidump", "fcidump.txt", "--method", "0", "--block", "40",
                     "--iteration", "20", "--tolerance", "1e-10", "--bit_length", "32",
                     "--init", "0", "--shuffle", "0", "--rdm", "1"]
        if options.app == "tpb":
            arguments += ["--adetfile", "alpha.bin", "--bdetfile", "beta.bin",
                          "--adet_comm_size", "1", "--bdet_comm_size", "1",
                          "--task_comm_size", "1", "--carryover_type", "0"]
        else:
            arguments += ["--detfiles", "gdb.txt", "--b_comm_size", "1",
                          "--t_comm_size", "1", "--do_redist_alpha_eq", "1"]
        command = options.launcher + [str(binary)] + arguments
        (directory / "command.json").write_text(json.dumps(command, indent=2) + "\n")
        result = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=120)
        (directory / "stdout").write_text(result.stdout)
        (directory / "stderr").write_text(result.stderr)
        if result.returncode:
            raise SystemExit(f"{directory.name}: process exited {result.returncode}")
        energy_label = "Sample-based diagonalization: Energy" if options.app == "tpb" else "sbd: Energy"
        expected = {energy_label: 0.25 + onebody + twobody,
                    "One-Body energy": onebody, "Two-Body energy": twobody,
                    "Zero-Body + One-Body + Two-Body energy": 0.25 + onebody + twobody}
        for label, reference in expected.items():
            if options.app == "gdb" and label != energy_label:
                label = "sbd: " + label.lower()
            matches = re.findall(
                r"(?m)^ *(?:[0-9]+ +)?" + re.escape(label) + r" = *([-+0-9.eE]+) *$",
                result.stdout,
            )
            observed = float(matches[-1]) if matches else float("nan")
            if not math.isfinite(observed) or abs(observed - reference) > 1e-9 * max(1.0, abs(reference)):
                raise SystemExit(f"{directory.name}: {label} = {observed}, expected {reference}")
        print(f"PASS {options.app} {directory.name}: analytic and reconstructed energies agree", flush=True)


if __name__ == "__main__":
    main()
