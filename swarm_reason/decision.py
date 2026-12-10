"""Evaluate a finite, risk-neutral decision with one optional observation."""

from fractions import Fraction
import json
import re


TABLE_REQUEST = """
Represent the original problem as a decision table only if it is a single risk-neutral
choice with an optional observation followed by an action. Transcribe the supplied
facts. Do not add a rationale or estimates. Return null for other problems or missing
data. Return only a compact JSON object with these keys:
"states": an array of state names,
"prior": their probabilities as decimal numbers,
"actions": an object mapping every feasible action to its payoffs by state,
"signals": an object mapping every observation outcome to P(outcome|state) by state,
"fee": the fixed cost of acquiring the observation, paid once even when declining.
Use negative numbers for losses and represent a stated zero-payoff option explicitly.
Keep the state order identical in every array. A binary complement is allowed. A
perfect observation reveals the state. If only the maximum fee is asked, use fee 0.
Use only the problem's inputs; do not include the fee in the action payoffs.
"""


def display(x):
    return str(x.numerator) if x.denominator == 1 else f"{float(x):.6g}"


def evaluate_table(text, problem):
    """Return reviewable calculated evidence or None for an unsupported transcription."""
    source = text.strip()
    if source.startswith("```") and source.endswith("```"):
        source = "\n".join(source.splitlines()[1:-1])
    numbers = {Fraction(0), Fraction(1)}
    probabilities = {Fraction(0), Fraction(1)}
    numeric_source = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", problem)
    for token, percent in re.findall(r"(\d*\.\d+|\d+)(\s*(?:%|percent\b))?", numeric_source, re.I):
        if len(token) > 32:
            continue
        n = Fraction(token)
        numbers.add(n)
        p = n / 100 if percent else n
        if 0 <= p <= 1:
            probabilities.update([p, 1 - p])
    try:
        table = json.loads(source, parse_float=Fraction, parse_int=Fraction)
        if not isinstance(table, dict):
            return None
        states = table["states"]
        if not isinstance(states, list) or not 2 <= len(states) <= 12:
            return None
        if not all(isinstance(s, str) and s.strip() for s in states) or len(set(states)) != len(states):
            return None

        def vector(row, valid):
            if isinstance(row, dict):
                if set(row) != set(states):
                    raise ValueError("state labels do not match")
                row = [row[state] for state in states]
            if not isinstance(row, list) or len(row) != len(states):
                raise ValueError("wrong number of states")
            if any(not isinstance(v, Fraction) or not valid(v) for v in row):
                raise ValueError("unsupported numeric input")
            return row

        def rows(mapping, valid):
            if not isinstance(mapping, dict) or not 2 <= len(mapping) <= 12:
                raise ValueError("need multiple named alternatives")
            return {k: vector(v, valid) for k, v in mapping.items() if k.strip()}

        priors = vector(table["prior"], probabilities.__contains__)
        actions = rows(table["actions"], lambda x: abs(x) in numbers)
        signals = rows(table["signals"], probabilities.__contains__)
        fee = table["fee"]
        if not isinstance(fee, Fraction) or fee not in numbers or len(actions) < 2 or len(signals) < 2:
            return None
        if sum(priors) != 1 or any(sum(column) != 1 for column in zip(*signals.values())):
            return None
    except (KeyError, TypeError, ValueError, ArithmeticError, RecursionError):
        return None

    def best(weights):
        payoffs = {a: sum(w * u for w, u in zip(weights, row)) for a, row in actions.items()}
        name = max(payoffs, key=payoffs.get)
        return name, payoffs[name]

    immediate, baseline = best(priors)
    gross = Fraction(0)
    policy = []
    for signal, likelihood in signals.items():
        joint = [p * q for p, q in zip(priors, likelihood)]
        if sum(joint):
            action, contribution = best(joint)
            policy.append(f"{signal} → {action} (contribution {display(contribution)})")
            gross += contribution
    # Include the numeric transcription so the writer and reviewer can check
    # both state ordering and payoff signs against the original natural language.
    def inputs(row):
        return ", ".join(display(x) for x in row)

    net = gross - fee
    preferred = "acquire the observation" if net > baseline else immediate
    if net == baseline:
        preferred = f"either acquire the observation or choose {immediate} immediately"
    return (
        f"Best choice at the quoted fee: {preferred}. "
        + f"States in order: {', '.join(states)}. Priors: {inputs(priors)}. "
        + " ".join(f"{a} payoffs: {inputs(v)}." for a, v in actions.items()) + " "
        + " ".join(f"P({s}|state): {inputs(v)}." for s, v in signals.items())
        + f" Best without observing: {immediate}, expected payoff {display(baseline)}. "
        + f"Contingent policy: {', '.join(policy)}. Gross expected payoff {display(gross)}. "
        + f"After the fee of {display(fee)}, net payoff {display(net)}. "
        + f"Break-even observation fee {display(gross - baseline)}."
    )
