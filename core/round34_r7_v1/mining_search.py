"""Keep the strategy's discovery schedule with its evaluation and data rules."""
from coalpha.prompts import AGENTS


def run(search):
    if search.config.get("pilot"):
        return search.generate(["pilot", "volatility_regime"], "volatility_regime", 1)
    agents = [name for layer, name in AGENTS if layer in {"I", "II", "VI"}]
    kept = []
    for cycle in range(6):
        for agent in agents:
            label = ["r7", cycle, agent]
            kept += search.generate(label, agent, 3)
            ranked = sorted((row for row in kept if row.get("objective") is not None),
                            key=lambda row: (-row["objective"], row["factor_id"]))
            if cycle and ranked:
                first = ranked[cycle % len(ranked)]
                peers = [row for row in ranked if row["kind"] == first["kind"]
                         and row.get("timing") == first.get("timing") and row["factor_id"] != first["factor_id"]]
                crossover = bool(cycle % 2 and peers)
                kept += search.evolve(label + ["evolve"], agent, first, peers[0] if crossover else first,
                                      "crossover" if crossover else "mutation", ("", ""))
            if search.distinct_trials() >= search.config["max_trials"]:
                return kept
    return kept
