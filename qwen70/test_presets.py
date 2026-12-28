"""Offline checks of the public launcher interface. No models, checkout or GPU needed."""
import json
import os
from pathlib import Path
import subprocess
import unittest

from serve import command

ROOT = Path(__file__).resolve().parents[1]


class Presets(unittest.TestCase):
    def plan(self, name, *flags, size=262144):
        script = ROOT / 'strata' / 'qwen4' / f'{name}.sh'
        env = {k: v for k, v in os.environ.items() if not k.startswith('QWEN_')}
        env['STRATA_API_KEY'] = 'test-only-marker'
        raw = subprocess.check_output([script, '--plan', *flags], cwd='/', env=env, text=True)
        self.assertNotIn(env['STRATA_API_KEY'], raw)
        cfg = json.loads(raw)
        self.assertEqual(cfg['host'], '127.0.0.1')
        self.assertEqual(cfg['port'], 8081)
        paired = [arg for arg in cfg['args'] if arg != '--vision']
        args = dict(zip(paired[::2], paired[1::2], strict=True))
        self.assertEqual(args['--max-context'], str(size))
        self.assertEqual(args['--kv-resident'], '16384')
        self.assertEqual(args['--draft'], 'dflash2')
        cmd = command('plan.json', cfg['host'], cfg['port'], cfg['parallel'])
        self.assertEqual(cmd[cmd.index('--parallel')+1], str(cfg['parallel']))
        return cfg, args

    def test_solo(self):
        for name in ('q6-256k', 'q8-256k'):
            with self.subTest(name=name):
                cfg, args = self.plan(name)
                self.assertEqual(cfg['parallel'], 1)
                self.assertEqual(args['--kv'], 'int8')
                self.assertNotIn('STRATA_BATCH_DF2', cfg['env'])

    def test_long_context(self):
        for name, size, kv in [('q8-512k', 524288, 'int8'), ('q8-512k-turbo-v3', 524288, 'int8'),
                               ('q8-1m', 1048576, 'k8v4')]:
            with self.subTest(name=name):
                cfg, args = self.plan(name, size=size)
                self.assertEqual(cfg['parallel'], 1)
                self.assertEqual(args['--kv'], kv)
                self.assertEqual(args['--conversation-cache-mib'], '0')
                self.assertEqual(Path(args['--native']).parent.name, 'q8')
                entry = ROOT / 'strata' / 'start.sh'
                plan = subprocess.check_output([entry, name, '--plan'], cwd='/',
                    env={k:v for k,v in os.environ.items() if not k.startswith('QWEN_')})
                self.assertEqual(json.loads(plan), cfg)

    def test_turbo_v3(self):
        base, base_args = self.plan('q8-512k', size=524288)
        cfg, args = self.plan('q8-512k-turbo-v3', size=524288)
        self.assertEqual(cfg['preset'], 'q8-512k-turbo-v3')
        self.assertNotIn('preset', base)
        self.assertNotIn('STRATA_DF2_LOOKUP_SKIP', base['env'])
        self.assertNotIn('--pcie-frac', base_args)
        self.assertNotIn('--lookup-max-t', base_args)
        self.assertEqual((base_args['--spec'], base_args['--draft-conf']), ('6', '0.25'))
        self.assertEqual(args, {**base_args, '--pcie-frac':'0.40', '--spec':'5',
                                '--draft-conf':'0.33', '--lookup-max-t':'12', '--lookup-chain':'2'})
        self.assertEqual(cfg['env'], {**base['env'], 'STRATA_DF2_LOOKUP_SKIP':'6'})
        self.assertEqual(cfg['model_name'], base['model_name'])
        self.assertEqual(cfg['exe'], base['exe'])
        entry = ROOT / 'strata' / 'start.sh'
        env = {k:v for k,v in os.environ.items() if not k.startswith('QWEN_')}
        self.assertEqual(json.loads(subprocess.check_output([entry, 'turbo-v3', '--plan'],
                                                           cwd='/', env=env)), cfg)
        self.assertIn('q8-512k-turbo-v3', subprocess.check_output([entry, '--list'], text=True))
        for flags in (['--context', '256k'], ['--context', '1m'], ['--quant', 'q6']):
            result = subprocess.run([entry, 'turbo-v3', '--plan', *flags], capture_output=True)
            self.assertEqual(result.returncode, 2)

    def test_parallel(self):
        for count in (2, 3, 4):
            with self.subTest(count=count):
                flags = [] if count == 4 else ['--parallel', str(count)]
                cfg, args = self.plan('q8-256k-parallel', *flags)
                self.assertEqual(cfg['parallel'], count)
                self.assertEqual(Path(args['--native']).parent.name, 'q8')
                self.assertEqual(cfg['env']['STRATA_BATCH_DF2'], '0')
                self.assertEqual(args['--kv'], 'q4_0')
                self.assertEqual(args['--conversation-cache-mib'], '0')

    def test_vision(self):
        for name, size in [('q6-256k',262144), ('q8-256k-parallel',262144),
                           ('q8-512k',524288), ('q8-512k-turbo-v3',524288), ('q8-1m',1048576)]:
            with self.subTest(name=name):
                cfg, args = self.plan(name,'--vision',size=size)
                self.assertEqual(cfg['args'].count('--vision'),1)
                self.assertFalse(cfg['vision']['gpu'])
                self.assertEqual(cfg['vision']['model'],args['--native'])
                self.assertEqual(Path(cfg['vision']['exe']).name,'strata-vision')
                cfg, _ = self.plan(name,'--no-vision',size=size)
                self.assertNotIn('vision',cfg)
                self.assertNotIn('--vision',cfg['args'])

    def test_invalid_combinations(self):
        for name, count in [('q6-256k', 2), ('q8-256k-parallel', 5), ('q8-512k', 2),
                            ('q8-512k-turbo-v3', 2), ('q8-1m', 2)]:
            script = ROOT / 'strata' / 'qwen4' / f'{name}.sh'
            run = subprocess.run([script, '--plan', '--parallel', str(count)], capture_output=True)
            self.assertEqual(run.returncode, 2)


if __name__ == '__main__':
    unittest.main()
