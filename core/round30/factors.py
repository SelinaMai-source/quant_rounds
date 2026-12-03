"""Left-join verified original factors and register the sole deterministic placebo."""

import hashlib
import json

import pandas as pd

from core.round27.io import write_json, write_parquet
from core.stock_readonly import sha256_file

from .contract import MIGRATED, NEW, NOISE_COLUMN
from .inputs import KEYS, factor_keys


def noise(day, instrument):
    token = f"R30_NOISE_V1|{pd.Timestamp(day).date()}|{instrument}"
    return int(hashlib.sha256(token.encode()).hexdigest()[:13], 16) / 16**13


def migrate(project, root, keys):
    result = keys.copy()
    counts = {}
    for group, fields in [("round28", list(MIGRATED.values())[:3]), ("round29", list(MIGRATED.values())[3:])]:
        path = project / "result" / group / "factors/factor_panel.parquet"
        extra = ["lag20_vol","lag20_turn","lag_log_float_cap"] if group == "round29" else []
        cols = KEYS + fields + extra
        f = pd.read_parquet(path, columns=cols)
        check = keys.merge(f[KEYS], on=KEYS, how="left", validate="one_to_one", indicator=True)
        miss = check.loc[check["_merge"].eq("left_only"), KEYS]
        counts[group] = {"reused_keys": len(keys)-len(miss), "recomputed_missing_keys": len(miss), "source_sha256": sha256_file(path)}
        if not miss.empty:
            recovery = root/"private"/f"{group}_key_recovery"
            for dirname in ("audit","data","factors"):
                (recovery/dirname).mkdir(parents=True, exist_ok=True)
            if group == "round28":
                from core.round28.data import materialize
            else:
                from core.round29.data import materialize
            materialize(project, recovery, candidate_keys=miss)
            fill = pd.read_parquet(recovery/"factors/factor_panel.parquet", columns=cols)
            f = pd.concat([f, fill], ignore_index=True)
        result = result.merge(f, on=KEYS, how="left", validate="one_to_one")
    return result, counts


def assemble(project, root):
    keys = factor_keys(root)
    features, migration = migrate(project, root, keys)
    for filename in ("daily_factors","minute_factors"):
        path = root / "private" / (filename + ".parquet")
        features = features.merge(pd.read_parquet(path), on=KEYS, how="left", validate="one_to_one")
    features[NOISE_COLUMN] = [noise(d, a) for d, a in features[KEYS].itertuples(index=False, name=None)]
    unknown = {}
    for idx, name in enumerate(NEW.values(), start=1):
        state = f"n{idx}_status"
        features[state] = features[state].fillna("NO_KEY")
        unknown[name] = features[state].value_counts().to_dict()
    factor_file = root/"factors/factors.parquet"
    write_parquet(factor_file, features)
    src = {name: sha256_file(root/"private"/f"{name}.parquet") for name in ("daily_factors","minute_factors")}
    info = {"status": "COMPLETE", "rows":len(features), "migration":migration, "new_missing_reasons":unknown,
            "coverage":{col:float(features[col].notna().mean()) for col in [*MIGRATED.values(),*NEW.values(),NOISE_COLUMN]},
            "input_component_sha": src, "sha256":sha256_file(factor_file), "preregistration_sha256":json.loads((root/"audit/preregistration.json").read_text())["sha256"]}
    write_json(root/"audit/factors.json",info)
    return info
