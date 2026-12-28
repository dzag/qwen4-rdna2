"""Recheck saved visible answers independently of server timing, e.g. after a detector fix."""
import argparse
import json
import statistics
from pathlib import Path

from bench import plan, summarize, text_quality


def check(report, directory):
    results = json.loads(report.read_text())
    assert results['mode'] == 'answers'
    timed, problems, sanity = [], {}, {}
    for (name, _, _, verify), row in zip(plan('answers'), results['rows'], strict=True):
        assert name == row['name'] and row['tokens'] == row['gen'] > 0 and row['gen_ms'] > 0
        answer = (directory / f'{name}.txt').read_text()
        assert len(answer.strip()) == row['content_chars']
        if verify:
            sanity[name] = verify(answer)
        else:
            if row['finish'] != 'stop' or text_quality(answer) != 'ok' or row['reasoning_chars']:
                problems[name] = [row['finish'],text_quality(answer),row['reasoning_chars']]
            timed.append(row)
    summary = summarize(timed)
    rates = [row['tokens']*1000 / row['gen_ms'] for row in timed]
    assert summary['pooled_decode_tok_s'] == results['summary']['pooled_decode_tok_s']
    return dict(model=results['model'], summary=summary, min_median_max=[round(f(rates),2) for f in (min,statistics.median,max)],
                reused_prompt_tokens=sum(row['reused'] for row in timed), incomplete_or_malformed=problems, sanity=sanity)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('report',type=Path)
    ap.add_argument('directory',type=Path)
    args=ap.parse_args()
    record = check(args.report,args.directory)
    print(json.dumps(record,indent=2))
    raise SystemExit(1 if record['incomplete_or_malformed'] or not all(record['sanity'].values()) else 0)
