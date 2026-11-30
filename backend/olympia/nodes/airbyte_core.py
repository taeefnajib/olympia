"""Airbyte sources through PyAirbyte, run in Airbyte's own environment (``olympia.isolated``).

``_olympia_airbyte_read`` is self-contained: Olympia builds the job script from its source and codegen copies it
into exported scripts. ``_olympia_airbyte_job`` is the job's entry: it reads a stream, checks a connection, or lists
streams.
"""
from __future__ import annotations


def _olympia_airbyte_read(source, config, stream, version="", max_records=0, log=print):
    """One stream of an Airbyte source as a DataFrame. ``source`` is a connector name (source-github, source-faker,
    ...), installed by PyAirbyte on first use; ``config`` is the source's settings (a dict)."""
    import airbyte as ab
    import pandas as pd
    kwargs = {"config": config, "install_if_missing": True}
    if version:
        kwargs["version"] = version
    src = ab.get_source(source, **kwargs)
    available = src.get_available_streams()
    if stream not in available:
        raise ValueError(f"{source} has no stream {stream!r}; its streams: {', '.join(available[:30])}")
    src.select_streams([stream])
    log(f"Reading {stream} from {source}")
    result = src.read()
    df = result[stream].to_pandas()
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("_airbyte_")])  # Airbyte's bookkeeping columns
    if max_records and len(df) > max_records:
        df = df.head(int(max_records))
    return df.reset_index(drop=True) if isinstance(df, pd.DataFrame) else pd.DataFrame(df)


def _olympia_airbyte_job(inputs, args, log):
    """The job's entry: action "read" (a stream), "check" (the connection) or "streams" (list them)."""
    import airbyte as ab
    action = args.get("action", "read")
    if action == "read":
        df = _olympia_airbyte_read(args["source"], args["config"], args["stream"], args.get("version", ""),
                                   args.get("max_records", 0), log)
        return {"dataset": df}, {"rows": len(df), "airbyte_version": getattr(ab, "__version__", "")}
    kwargs = {"config": args["config"], "install_if_missing": True}
    if args.get("version"):
        kwargs["version"] = args["version"]
    src = ab.get_source(args["source"], **kwargs)
    if action == "check":
        src.check()
        return {}, {"ok": True, "streams": list(src.get_available_streams())}
    return {}, {"streams": list(src.get_available_streams())}
