#!/usr/bin/env python3
"""Standalone benchmark for a local single-slot Strata Qwen4 OpenAI-compatible server.

Usage:
  python3 bench.py --mode answers --log ENGINE.log [--port 18081] [--json out.json]
  python3 bench.py --self-test        # offline: fake server + synthetic logs, no GPU

Decode speed comes from the engine's own per-request log line, pooled by time
(sum generated tokens / sum decode ms). The API key is read only from the
STRATA_API_KEY environment variable and is never printed or written.
"""
import argparse, json, os, re, sys, time, urllib.error, urllib.request

LINE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (?:\d+ of )?(\d+) read in ([\d.]+) ms "
                  r"\([\d.]+ tok/s\), (\d+) generated in ([\d.]+) ms \([\d.]+ tok/s\)"
                  r"(?:, drafts accepted (\d+) of (\d+))?")

QUICK = [  # the four 'fresh' prompts of the solo.py baseline
    'Implement a Python parser for HTTP byte ranges with concise tests for boundary cases.',
    'Write a generic TypeScript function to index a list of objects by a unique field and include error handling and examples.',
    'Explain the difference between SQL RANK and ROW_NUMBER and provide an example query returning top three orders per month.',
    'Write a small Python context manager to measure elapsed time and report it to a callback. Include two examples.']
FINAL = [
    'Write a Python function that validates an IPv4 address string without using the ipaddress module. Explain the edge cases.',
    'Implement a thread-safe token bucket rate limiter in Go with a constructor, an Allow method and a short usage example.',
    'In Rust, write a function that reads a text file line by line and counts word frequencies, returning the top ten words. Handle errors with Result.',
    'Explain how a B-tree index speeds up a SQL range query and when a composite index on (a, b) cannot be used for a filter on b alone.',
    'Write a bash script that finds files larger than 100 MB under a directory, sorts them by size and prints human-readable sizes. Explain each flag.',
    'Implement a debounce function in TypeScript with proper generic typing, a cancel method and a short example in a React input handler.',
    'Write a Python asyncio program that fetches several URLs concurrently with a limit of three requests at a time using a semaphore. Use only the standard library and explain the structure.',
    'Describe the differences between optimistic and pessimistic locking in databases and show a SQL example of optimistic locking with a version column.',
    'Write a C function that reverses a singly linked list in place and explain how to test it for memory errors with valgrind.',
    'Implement Dijkstra shortest paths in Java using a PriorityQueue, with a small graph example and the time complexity.',
    'Write a pytest test suite for a function slugify(text) that lowercases, strips accents and replaces non-alphanumeric runs with single hyphens. Include parametrized cases.',
    'Explain what a Git rebase does compared with a merge, when interactive rebase is useful, and the commands to squash the last three commits.',
    'Write a Dockerfile for a small Python FastAPI service using a multi-stage build and a non-root user, and explain the caching of dependency layers.',
]
WARMUP = ['Say hello in one short sentence.', 'Write a Python one-liner that sums the squares of 1 to 10.']
TABLE = ''.join(f'entry_{i:04d} = {i * 7 + 5}\n' for i in range(210))
SANITY = [  # (name, prompt, check(answer)->bool); answers are checked as text, generated code is never run
    ('lookup', 'Review this Python lookup table. Return just the value of entry_0127 and nothing else.\n' + TABLE,
     lambda t: re.search(r'(?<!\d)894(?!\d)', t) is not None),
    ('trace', 'What does this Python program print? Answer with the single number only.\n'
              'x = 0\nfor i in range(1, 6):\n    if i % 2:\n        x += i * i\nprint(x)\n',
     lambda t: re.search(r'(?<!\d)35(?!\d)', t) is not None and not re.search(r'(?<!\d)55(?!\d)', t)),
    ('json', 'Return only a JSON object with keys "lang" set to "python" and "version" set to 3, no markdown.',
     lambda t: _json_ok(t)),
]


def _json_ok(t):
    m = re.search(r'\{.*\}', t, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except ValueError:
        return False
    return isinstance(d, dict) and str(d.get('lang', '')).lower() == 'python' and d.get('version') in (3, '3')


def text_quality(text):
    """Return 'empty', 'gibberish' or 'ok' for a model answer."""
    t = (text or '').strip()
    if not t:
        return 'empty'
    n = len(t)
    if sum(c.isprintable() or c in '\n\t' for c in t) / n < 0.95:
        return 'gibberish'
    if sum(c.isalpha() for c in t) / n < 0.25 and n > 40:
        return 'gibberish'
    # Unicode box-drawing runs are normal in tables and diagrams, as are ASCII rules.
    if re.search(r'([^\s=#*\-_.`\u2500-\u257f])\1{40,}', t):
        return 'gibberish'
    words = re.findall(r'\w+', t.lower())
    if len(words) >= 30 and len(set(words)) / len(words) < 0.12:
        return 'gibberish'
    if len(words) >= 30 and max(map(len, words)) > 60 and sum(len(w) > 25 for w in words) / len(words) > 0.3:
        return 'gibberish'
    return 'ok'


class BenchError(Exception):
    pass


class Client:
    def __init__(self, port, key, timeout):
        self.base, self.key, self.timeout = f'http://127.0.0.1:{port}/v1/', key, timeout

    def call(self, path, body=None):
        h = {'Content-Type': 'application/json'}
        if self.key:
            h['Authorization'] = 'Bearer ' + self.key
        req = urllib.request.Request(self.base + path, json.dumps(body).encode() if body else None, h)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise BenchError(f'HTTP {e.code} from /{path}') from None  # body may echo request data; do not print it
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise BenchError(f'request /{path} failed: {type(e).__name__}') from None


def read_new(log, offset):
    try:
        size = os.path.getsize(log)
    except OSError:
        raise BenchError(f'engine log missing: {log}') from None
    if size < offset:
        raise BenchError('engine log shrank or was rotated during the run')
    with open(log, 'rb') as f:
        f.seek(offset)
        return f.read().decode(errors='replace')


def log_entry(log, offset, wait):
    end = time.monotonic() + wait
    while True:
        found = LINE.findall(read_new(log, offset))
        if found or time.monotonic() > end:
            break
        time.sleep(0.05)
    if not found:
        raise BenchError('no engine request line in the log for this request (wrong log path or engine?)')
    if len(found) > 1:
        raise BenchError(f'{len(found)} engine request lines for one request: server is not single-slot or shared')
    p, reused, read_ms, _, gen, gen_ms, acc, off = found[0]
    return dict(prompt=int(p), reused=int(reused), gen=int(gen), gen_ms=float(gen_ms),
                accepted=int(acc or 0), offered=int(off or 0), has_drafts=acc != '')


def run_one(cli, model, log, name, prompt, max_tokens, wait, answers=False):
    offset = os.path.getsize(log) if os.path.exists(log) else None
    if offset is None:
        raise BenchError(f'engine log missing: {log}')
    t = time.monotonic()
    body = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0, 'top_p': 1, 'max_tokens': max_tokens, 'stream': False}
    if answers:
        body.update(chat_template_kwargs={'enable_thinking': False}, reasoning_effort='none')
    r = cli.call('chat/completions', body)
    wall = time.monotonic() - t
    try:
        choice = r['choices'][0]
        msg = choice.get('message') or {}
        n = int(r['usage']['completion_tokens'])
    except (KeyError, IndexError, TypeError, ValueError):
        raise BenchError(f'{name}: malformed completion response') from None
    e = log_entry(log, offset, wait)
    if e['gen'] != n:
        raise BenchError(f'{name}: log says {e["gen"]} generated, API usage says {n} (mismatched log)')
    content = msg.get('content') or ''
    reasoning = msg.get('reasoning_content') or msg.get('reasoning') or ''
    if not reasoning and '<think>' in content:  # reasoning inlined in content
        m = re.match(r'\s*<think>(.*?)(?:</think>|$)(.*)', content, re.S)
        reasoning, content = m.group(1), m.group(2)
    return dict(name=name, tokens=n, wall_s=round(wall, 3), finish=choice.get('finish_reason'),
                content_chars=len(content.strip()), reasoning_chars=len(reasoning.strip()),
                quality=text_quality(content + '\n' + reasoning), content_quality=text_quality(content),
                content=content, **e)


def summarize(rows):
    tok = sum(r['tokens'] for r in rows)
    ms = sum(r['gen_ms'] for r in rows)
    wall = sum(r['wall_s'] for r in rows)
    acc, off = sum(r['accepted'] for r in rows), sum(r['offered'] for r in rows)
    return dict(requests=len(rows), tokens=tok, decode_ms=round(ms, 1),
                pooled_decode_tok_s=round(tok * 1000 / ms, 2) if ms else None,
                client_total_s=round(wall, 2), client_tok_s=round(tok / wall, 2) if wall else None,
                drafts_accepted=acc, drafts_offered=off,
                accept_pct=round(100 * acc / off, 1) if off else None,
                reasoning_requests=sum(r['reasoning_chars'] > 0 for r in rows))


def plan(mode):
    if mode == 'warmup':
        return [(f'warm{i}', p, 64, None) for i, p in enumerate(WARMUP)]
    if mode == 'quick':
        return [(f'fresh{i}', p, 192, None) for i, p in enumerate(QUICK)]
    if mode == 'sanity':
        return [(name, p, 2048, check) for name, p, check in SANITY]
    limit = 4096 if mode == 'answers' else 384
    return [(f'q{i:02d}', p, limit, None) for i, p in enumerate(FINAL)] + [(n, p, 384, c) for n, p, c in SANITY]


def bench(mode, port, log, timeout=600, wait=3.0, out=print, answer_dir=None):
    key = os.environ.get('STRATA_API_KEY', '')
    if not os.path.isfile(log):
        raise BenchError(f'engine log missing: {log}')
    cli = Client(port, key, timeout)
    models = cli.call('models').get('data') or []
    if not models or not models[0].get('id'):
        raise BenchError('server lists no model')
    model = models[0]['id']
    out(f'mode={mode} model={model} port={port} auth={"env" if key else "none"}')
    rows, sanity, errors = [], {}, []
    for name, prompt, mt, check in plan(mode):
        r = run_one(cli, model, log, name, prompt, mt, wait, answers=(mode == 'answers'))
        if answer_dir is not None:
            os.makedirs(answer_dir, mode=0o700, exist_ok=True)
            fd = os.open(os.path.join(answer_dir, name + '.txt'), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(r['content'])
        if check:
            # Sanity tasks require a visible result (often just a number). Judge the answer,
            # not a potentially all-numeric scratch calculation returned in a separate field.
            r['quality'] = r['content_quality']
            r['sanity_ok'] = bool(check(r['content']))
            sanity[name] = r['sanity_ok']
        rows.append(r)
        out(f"{name:8} tok={r['tokens']:4d} decode={r['gen'] * 1000 / r['gen_ms'] if r['gen_ms'] else 0:7.2f} tok/s "
            f"client={r['tokens'] / r['wall_s'] if r['wall_s'] else 0:7.2f} tok/s "
            f"drafts={r['accepted']}/{r['offered']} prompt={r['prompt']}(reused {r['reused']}) "
            f"finish={r['finish']} content={r['content_chars']}c reasoning={r['reasoning_chars']}c "
            f"{r['quality']}" + (f" sanity={'PASS' if r['sanity_ok'] else 'FAIL'}" if check else ''))
    timed = [r for r in rows if 'sanity_ok' not in r]
    s = summarize(timed if mode != 'sanity' else rows)
    s['all'] = summarize(rows)
    if mode == 'answers':
        for r in timed:
            if r['finish'] != 'stop' or r['content_quality'] != 'ok' or r['reasoning_chars']:
                errors.append(f"{r['name']}: expected a complete visible answer without reasoning")
    if any(r['gen_ms'] <= 0 and r['tokens'] > 0 for r in rows):
        errors.append('log reports 0 ms decode for a non-empty answer')
    if all(r['quality'] != 'ok' for r in rows):
        errors.append('every answer is empty or gibberish')
    bad = [r['name'] for r in rows if r['quality'] != 'ok']
    if bad:
        out(f'WARNING empty/gibberish answers: {", ".join(bad)}')
    if any(not r['has_drafts'] for r in rows):
        out('note: some log lines carry no draft counts (speculation off?)')
    if sanity and not all(sanity.values()):
        errors.append('sanity failed: ' + ', '.join(k for k, v in sanity.items() if not v))
    out(f"SUMMARY {mode}: requests={s['requests']} tokens={s['tokens']} pooled_decode={s['pooled_decode_tok_s']} tok/s "
        f"client={s['client_tok_s']} tok/s over {s['client_total_s']} s accept={s['accept_pct']}% "
        f"({s['drafts_accepted']}/{s['drafts_offered']}) reasoning_requests={s['reasoning_requests']}"
        + (f" sanity={sum(sanity.values())}/{len(sanity)}" if sanity else ''))
    for r in rows:
        r.pop('content')
    result = dict(mode=mode, model=model, summary=s, sanity=sanity, rows=rows, errors=errors,
                  ok=not errors, time=time.strftime('%Y-%m-%dT%H:%M:%S'))
    for e in errors:
        out('FAIL ' + e)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['warmup', 'quick', 'final', 'answers', 'sanity'])
    ap.add_argument('--port', type=int, default=18081)
    ap.add_argument('--log', help='engine log file the server writes')
    ap.add_argument('--json', help='write results (no secrets, no answer text) to this file')
    ap.add_argument('--answer-dir', help='save visible responses to separate local text files for inspection')
    ap.add_argument('--timeout', type=float, default=600)
    ap.add_argument('--log-wait', type=float, default=3.0, help='seconds to wait for the log line')
    ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.mode or not a.log:
        ap.error('--mode and --log are required')
    try:
        res = bench(a.mode, a.port, a.log, a.timeout, a.log_wait, answer_dir=a.answer_dir)
    except BenchError as e:
        print('FAIL', e, file=sys.stderr)
        return 2
    if a.json:
        fd = os.open(a.json, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f:
            json.dump(res, f, indent=1)
    return 0 if res['ok'] else 1


# ---------------------------------------------------------------- offline self-test
def self_test():
    import http.server, tempfile, threading, unittest, io, contextlib

    class Fake(http.server.BaseHTTPRequestHandler):
        cfg = {}

        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _auth(self):
            if self.headers.get('Authorization') != 'Bearer ' + self.cfg['key']:
                self._send(401, {'error': 'bad key'})
                return False
            return True

        def do_GET(self):
            if self._auth():
                self._send(200, {'data': [{'id': 'qwen4-test'}]})

        def do_POST(self):
            if not self._auth():
                return
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            c, p = self.cfg, body['messages'][0]['content']
            assert body['temperature'] == 0
            if 'entry_0127' in p:
                text = '894'
            elif 'print? Answer' in p:
                text = '35'
            elif 'JSON object' in p:
                text = '{"lang": "python", "version": 3}'
            else:
                text = c.get('text', 'Here is a function that handles the case. ' * 3 + 'def f(x):\n    return x + 1\n')
            n = body['max_tokens'] // 2
            msg = {'role': 'assistant', 'content': text}
            if c.get('reasoning'):
                msg['reasoning_content'] = 'First I consider the input carefully and plan the answer.'
            lines = c.get('lines', 1)
            if c.get('log', True):
                with open(c['logpath'], 'a') as f:
                    for _ in range(lines):
                        f.write(f'strata serve: prompt {len(p) // 4} tokens = 0 reused + {len(p) // 4} read in 20 ms '
                                f'(1000.0 tok/s), {n + c.get("skew", 0)} generated in {n * 10} ms (100.0 tok/s), '
                                f'drafts accepted {n // 2} of {n}, 1 checkpoints\n')
            if c.get('visible'):
                assert body['chat_template_kwargs']['enable_thinking'] is False
            self._send(200, {'choices': [{'message': msg, 'finish_reason': c.get('finish', 'length')}],
                             'usage': {'prompt_tokens': len(p) // 4, 'completion_tokens': n}})

    class T(unittest.TestCase):
        def setUp(self):
            self.td = tempfile.TemporaryDirectory()
            self.log = os.path.join(self.td.name, 'engine.log')
            open(self.log, 'w').write('engine started\n')
            self.key = 'sk-SECRET-test-' + os.urandom(4).hex()
            Fake.cfg = {'logpath': self.log, 'key': self.key}
            self.srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Fake)
            threading.Thread(target=self.srv.serve_forever, daemon=True).start()
            self.port = self.srv.server_address[1]
            self.old = os.environ.get('STRATA_API_KEY')
            os.environ['STRATA_API_KEY'] = self.key

        def tearDown(self):
            self.srv.shutdown()
            self.srv.server_close()
            self.td.cleanup()
            if self.old is None:
                os.environ.pop('STRATA_API_KEY', None)
            else:
                os.environ['STRATA_API_KEY'] = self.old

        def run_main(self, mode, extra=()):
            out, err = io.StringIO(), io.StringIO()
            js = os.path.join(self.td.name, 'r.json')
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = main(['--mode', mode, '--port', str(self.port), '--log', self.log, '--json', js,
                           '--log-wait', '0.2', *extra])
            text = out.getvalue() + err.getvalue() + (open(js).read() if os.path.exists(js) else '')
            self.assertNotIn(self.key, text)
            return rc, text, (json.load(open(js)) if rc != 2 else None)

        def test_quick_pooled(self):
            rc, text, res = self.run_main('quick')
            self.assertEqual(rc, 0, text)
            s = res['summary']
            self.assertEqual((s['requests'], s['tokens']), (4, 384))
            self.assertEqual(s['pooled_decode_tok_s'], 100.0)
            self.assertEqual(s['accept_pct'], 50.0)
            self.assertIn('SUMMARY quick', text)

        def test_final_and_sanity(self):
            Fake.cfg['reasoning'] = True
            rc, text, res = self.run_main('final')
            self.assertEqual(rc, 0, text)
            self.assertGreaterEqual(res['summary']['requests'], 12)
            self.assertEqual(len(set(FINAL)), len(FINAL))
            self.assertTrue(all(res['sanity'].values()) and len(res['sanity']) >= 2)
            self.assertEqual(res['summary']['reasoning_requests'], res['summary']['requests'])
            self.assertTrue(all(r['tokens'] == 192 for r in res['rows']))

        def test_answers(self):
            Fake.cfg.update(visible=True, finish='stop')
            dest = os.path.join(self.td.name, 'visible')
            rc, text, res = self.run_main('answers', ['--answer-dir', dest])
            self.assertEqual(rc, 0, text)
            self.assertEqual(len(os.listdir(dest)), len(FINAL) + len(SANITY))
            self.assertEqual(res['summary']['requests'], len(FINAL))
            self.assertTrue(all('content' not in row for row in res['rows']))
            Fake.cfg['reasoning'] = True
            self.assertEqual(self.run_main('answers')[0], 1)
            Fake.cfg.update(reasoning=False, finish='length')
            self.assertEqual(self.run_main('answers')[0], 1)

        def test_sanity_only(self):
            Fake.cfg['reasoning'] = True
            rc, _, res = self.run_main('sanity')
            self.assertEqual(rc, 0)
            self.assertEqual(res['summary']['requests'], len(SANITY))
            self.assertTrue(all(res['sanity'].values()))

        def test_warmup(self):
            self.assertEqual(self.run_main('warmup')[0], 0)

        def test_missing_log(self):
            os.remove(self.log)
            rc, text, _ = self.run_main('quick')
            self.assertEqual(rc, 2)
            self.assertIn('log missing', text)

        def test_no_log_line(self):
            Fake.cfg['log'] = False
            rc, text, _ = self.run_main('quick')
            self.assertEqual(rc, 2)
            self.assertIn('no engine request line', text)

        def test_invalid_log(self):
            Fake.cfg['log'] = False
            with open(self.log, 'a') as f:
                f.write('strata serve: garbage 12 generated\n')
            self.assertEqual(self.run_main('quick')[0], 2)

        def test_mismatched_count(self):
            Fake.cfg['skew'] = 3
            rc, text, _ = self.run_main('quick')
            self.assertEqual(rc, 2)
            self.assertIn('mismatched', text)

        def test_two_lines(self):
            Fake.cfg['lines'] = 2
            rc, text, _ = self.run_main('quick')
            self.assertEqual(rc, 2)
            self.assertIn('single-slot', text)

        def test_all_empty(self):
            Fake.cfg['text'] = ''
            rc, text, res = self.run_main('quick')
            self.assertEqual(rc, 1)
            self.assertIn('empty or gibberish', text)

        def test_all_gibberish(self):
            Fake.cfg['text'] = '!!!!' * 30 + ' ' + 'zzqx ' * 50
            self.assertEqual(self.run_main('quick')[0], 1)

        def test_sanity_fail(self):
            Fake.cfg['text'] = 'a reasonable answer that discusses the code in detail. ' * 3
            global SANITY
            saved = SANITY
            SANITY = [('lookup', 'Tell me about entries please', lambda t: '894' in t)]
            try:
                rc, text, res = self.run_main('final')
            finally:
                SANITY = saved
            self.assertEqual(rc, 1)
            self.assertIn('sanity failed', text)

        def test_bad_key(self):
            os.environ['STRATA_API_KEY'] = 'wrong'
            rc, text, _ = self.run_main('quick')
            self.assertEqual(rc, 2)
            self.assertIn('HTTP 401', text)

        def test_quality(self):
            self.assertEqual(text_quality(''), 'empty')
            self.assertEqual(text_quality('x' * 100), 'gibberish')
            self.assertEqual(text_quality('Valid IPv4 examples with explanations\n┌' + '─' * 50 + '┐\n'), 'ok')
            self.assertEqual(text_quality('─' * 120), 'gibberish')
            self.assertEqual(text_quality('def add(a, b):\n    """Add."""\n    return a + b\n'), 'ok')
            self.assertEqual(text_quality('the ' * 50), 'gibberish')

        def test_regex_cancelled_line(self):
            m = LINE.search('strata serve: prompt 98179 tokens = 0 reused + 12288 of 98179 read in 17565 ms '
                            '(699.6 tok/s), 0 generated in 0 ms (0.0 tok/s), drafts accepted 0 of 0, 0 checkpoints')
            self.assertIsNotNone(m)

    r = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(T))
    return 0 if r.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
