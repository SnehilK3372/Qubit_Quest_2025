# Qubit Quest 2025

A three-hour, auto-graded quantum computing lab for students with no prior quantum background. Participants work through ten challenges, from "bits vs qubits" to Grover's algorithm with several marked items, and a hidden-test autograder scores each answer.

It ran in August 2025 at IIIT Delhi, organised by **Quantica**, the institute's quantum computing club.

**My role:** I was the lead organiser of Qubit Quest 2025.

## The challenges

| # | Challenge | What participants build |
|---|---|---|
| 1 | Bits vs qubits | A function that tells a classical bit from a qubit state |
| 2 | Superposition | Circuits with H, and a check that H·H = I |
| 3 | Many qubits | A two-qubit circuit with a relative phase |
| 4 | Entanglement | A Bell state |
| 5 | Superposition as input | Uniform superpositions over n qubits |
| 6 | Oracles | A phase oracle, then a 3-bit oracle for f(x₁,x₂,x₃) = (x₁ ∧ x₂) ⊕ (¬x₁ ∧ x₃) |
| 7 | Diffusion operator | Grover's diffusion operator |
| 8 | Reflection operator | A reflection about a chosen state |
| 9 | Grover's algorithm | The full search, end to end |
| 10 | Multiple solutions | Grover's algorithm with more than one marked item |
| Bonus | Real hardware | The same circuit on an IBM Quantum device |

## How grading works

Each challenge calls a grader with the participant's function and the challenge number, for example `grade(phase_oracle, 6.2)`.

- **Visible and hidden tests.** Participants see some test cases. The rest run only at scoring time, so hard-coding answers doesn't pass.
- **State checks, not just counts.** For oracles and operators the grader evolves a `Statevector` and compares phases, checks that the circuit is unitary with `Operator.is_unitary()`, and rejects circuits that measure when they shouldn't.
- **Exhaustive where it's cheap.** The 3-bit oracle in challenge 6 is tested on all 8 inputs.

`Grader2.py` scores challenges 1–5 and `AutoGrader.py` scores challenges 6–8.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Qubit_Quest.ipynb
```

## Files

| File | Contents |
|---|---|
| `Qubit_Quest.ipynb` | The lab, as participants received it |
| `Solutions.ipynb` | Reference solutions |
| `Grader2.py`, `AutoGrader.py` | The autograders |
| `requirements.txt` | Python packages |

Participants could use the official [Qiskit tutorials](https://github.com/Qiskit/qiskit-tutorials) (Apache 2.0) as a reference. Earlier versions of this repo carried a full copy; it now links to the source instead.
