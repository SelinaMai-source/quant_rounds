"""Stage driver for the v1 research, with source and cache verification."""

import json

from core.stock_readonly import sha256_file

from . import inputs
from .contract import STAGES
from .legacy import reproduce


def report(path):
    return json.loads(path.read_text()) if path.exists() else {}


def recorded_files(root, mapping):
    return bool(mapping) and all((root/key).exists() and sha256_file(root/key)==v for key,v in mapping.items())


def run(args, project, root, identity):
    inputs.inventory(project,root,identity)
    old=report(root/"audit/v1_forward.json")
    reuse_panel = args.resume and (root/"audit/seal_source_recheck.json").is_file() and recorded_files(root/"data",old.get("inputs",{}))
    if not reuse_panel:
        inputs.extension(project,root,identity)
    if args.through == "data":
        return
    from . import daily, factors, minutes
    keys=inputs.factor_keys(root)
    components={}
    for module,name,audit in [(daily,"daily_factors","daily_factor_inputs"),(minutes,"minute_factors","minute_factor_inputs")]:
        status=report(root/f"audit/{audit}.json")
        path=root/f"private/{name}.parquet"
        if not (args.resume and path.exists() and status.get("sha256")==sha256_file(path)):
            if module is daily:
                daily.materialize(project,root,keys)
            else:
                minutes.materialize(project,root,keys,args.workers)
        components[name]=sha256_file(path)
    built=report(root/"audit/factors.json")
    factor_path=root/"factors/factors.parquet"
    prior_prereg=report(root/"audit/preregistration.json")["sha256"]
    reuse_factors = (
        reuse_panel and factor_path.exists() and built.get("sha256") == sha256_file(factor_path)
        and built.get("input_component_sha") == components and built.get("preregistration_sha256") == prior_prereg
    )
    if not reuse_factors:
        factors.assemble(project,root)
    if args.through == "factors":
        return
    reproduce(project,root,identity,args.workers,args.resume)
    from . import train
    fit_report=report(root/"audit/fit.json")
    reuse_fits=reuse_factors and recorded_files(root/"private/scopes",{k+".parquet":v for k,v in fit_report.get("scopes",{}).items()})
    if not reuse_fits:
        train.fit(root,identity,args.workers,args.resume)
    if args.through == "train":
        return
    from . import accounts
    resume_book = reuse_fits and (root/"audit/accounts.json").exists() and all((root/s/"book_index.json").exists() for s in STAGES)
    if not resume_book:
        accounts.execute(project,root,args.workers,args.resume)
    if args.through == "backtest":
        return
    from . import analysis, diagnostics
    gate=analysis.analyze(project,root,args.resume and resume_book)
    accounts.seed_sensitivity(project,root,gate,args.workers,args.resume)
    if not (args.resume and resume_book and (root/"audit/diagnostic_evidence.json").exists()):
        diagnostics.evidence(project,root)
    if args.through == "analysis":
        return
    from .report import render
    render(project,root,identity)
    if args.publish:
        from .publish import push
        push(root)
