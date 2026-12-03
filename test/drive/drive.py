#!/usr/bin/env python3
"""Drive Macondo's shell the way a new user does, and check what it does.

A fresh clone of the repository is built with `make` (or a release zip is
installed with `macondo install`) for a made-up user: an empty home
folder, no config, no data downloaded, no MACONDO_* variables. The shell
runs under a pseudo-terminal, as in a terminal, and is given commands one
at a time; each step checks the output, the files the shell wrote and how
long it took. Nothing on this machine outside the work folder is touched.

    test/drive/drive.py                     # HEAD of this checkout
    test/drive/drive.py --ref v0.15.0-rc.1  # a tag or branch
    test/drive/drive.py --zip macondo-v0.15.0-rc.1-linux-x86_64.zip
    test/drive/drive.py --reuse /path/to/work   # skip the clone and build
    test/drive/drive.py --only first,errors     # some sessions

It needs git, Go and Zig (as `make` does; not with --zip) and the network
(lexica are downloaded as they would be for a user). Linux and macOS.
Exit status 0 when every check passes. See README.md.
"""

import argparse
import os
import platform
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

# Terminal noise: colours and cursor moves, carriage returns, backspaces.
NOISE = re.compile(r'\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][A-Z0-9]|\r|\x08')
PROMPT = 'macondo>'
MOVE_LINE = re.compile(r'^\s*(\d+):\s+(.+?)\s+(-?\d+)\s+(-?\d+\.\d+)\s*$')
NUMBER = re.compile(r'^-?\d+(\.\d+)?$')

# An endgame (the bag empty, both racks known) and a pre-endgame (one tile
# in the bag), from Macondo's tests.
ENDGAME_CGP = ('IBADAT1B7/2CAFE1OD1TRANQ/2TUT2RENIED2/3REV2YOMIM2/4RAFT1NISI2/5COR2N1x2/'
               '6LA1AGEE2/6LIAISED2/5POKY2W3/4JOWS7/V2LUZ9/ORPIN10/L1OE11/TUX12/I14 '
               'EEEEGH?/AGHNOSU 308/265 0 lex CSW21;')
PEG_CGP = ('15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/'
           'F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/'
           'AT5E7/G6D7 ENOSTXY/ACEISUY 356/378 0 lex NWL20;')


class Failed(Exception):
    """A step that can't go on (the shell gone, a prompt never back)."""


class Report:
    def __init__(self):
        self.rows = []  # (session, step, status, seconds, detail)
        self.session = ''

    def add(self, step, ok, detail='', seconds=None, warn=False):
        status = 'ok' if ok else ('WARN' if warn else 'FAIL')
        self.rows.append((self.session, step, status, seconds, detail))
        mark = {'ok': '  ok ', 'WARN': ' WARN', 'FAIL': ' FAIL'}[status]
        t = f'{seconds:6.2f}s' if seconds is not None else '       '
        print(f'{mark} {t}  {self.session}: {step}' + (f'  -- {detail}' if detail and not ok else ''),
              flush=True)
        return ok

    def failures(self):
        return [r for r in self.rows if r[2] == 'FAIL']

    def summary(self):
        n = {s: sum(1 for r in self.rows if r[2] == s) for s in ('ok', 'WARN', 'FAIL')}
        return f"{n['ok']} passed, {n['WARN']} warnings, {n['FAIL']} failed"


class Shell:
    """The shell under a pseudo-terminal: one command at a time, its output
    up to the next prompt; what it prints later (a background search's
    result) is kept for wait_for."""

    def __init__(self, exe, env, cwd, transcript, wait=True):
        self.master, slave = os.openpty()
        self.p = subprocess.Popen([exe], stdin=slave, stdout=slave, stderr=slave,
                                  env=env, cwd=cwd, start_new_session=True)
        os.close(slave)
        self.log = ''  # everything, cleaned
        self.transcript = transcript
        self.startup = self._until_prompt(0, 120) if wait else ''

    def answer(self, question, reply, timeout=60):
        """Waits for a question (a pattern) and types reply: the match, or
        None if it didn't come."""
        m = self.wait_for(question, 0, timeout)
        if m:
            os.write(self.master, (reply + '\n').encode())
        return m

    def _read(self, timeout):
        r, _, _ = select.select([self.master], [], [], timeout)
        if not r:
            return False
        try:
            data = os.read(self.master, 65536)
        except OSError:
            data = b''
        if not data:
            raise Failed('the shell ended')
        text = NOISE.sub('', data.decode('utf-8', 'replace'))
        self.log += text
        self.transcript.write(text)
        self.transcript.flush()
        return True

    def _until_prompt(self, start, timeout):
        """The output after start up to the next prompt. What follows the
        prompt (a background search's result, printed when it ends) stays
        in the log for wait_for."""
        end = time.time() + timeout
        while time.time() < end:
            i = self.log.find(PROMPT, start)
            if i >= 0:
                return self.log[start:i]
            if self.p.poll() is not None:
                raise Failed(f'the shell exited ({self.p.returncode})')
            self._read(0.1)
        raise Failed(f'no prompt after {timeout}s')

    def cmd(self, line, timeout=120):
        """Runs a command: (its output, seconds)."""
        self.drain()
        start = len(self.log)
        self.transcript.write(f'\n##### {line}\n')
        os.write(self.master, (line + '\n').encode())
        t = time.time()
        # The echo (redrawn as typed) ends at the first newline.
        while '\n' not in self.log[start:]:
            if time.time() - t > timeout:
                raise Failed(f'{line!r}: no echo')
            if self.p.poll() is not None and line != 'exit':
                raise Failed(f'the shell exited ({self.p.returncode})')
            if line == 'exit' and self.p.poll() is not None:
                return '', time.time() - t
            self._read(0.1)
        start += self.log[start:].index('\n') + 1
        if line == 'exit':
            return self.log[start:], time.time() - t
        out = self._until_prompt(start, timeout)
        return out.strip('\n'), time.time() - t

    def drain(self, seconds=0.2):
        end = time.time() + seconds
        while time.time() < end:
            if not self._read(0.05):
                if self.p.poll() is not None:
                    return

    def wait_for(self, pattern, since, timeout):
        """Waits for pattern in the output after position since: the match,
        or None."""
        rx = re.compile(pattern, re.M)
        end = time.time() + timeout
        while True:
            m = rx.search(self.log, since)
            if m:
                return m
            if time.time() > end or self.p.poll() is not None:
                return None
            self._read(0.2)

    def engine_pids(self):
        try:
            out = subprocess.run(['pgrep', '-P', str(self.p.pid)], capture_output=True, text=True).stdout
        except FileNotFoundError:
            return []
        return [int(x) for x in out.split()]

    def close(self):
        if self.p.poll() is None:
            try:
                self.cmd('exit', timeout=10)
            except Failed:
                pass
            try:
                self.p.wait(10)
            except subprocess.TimeoutExpired:
                pass
        for pid in self.engine_pids():
            os.kill(pid, signal.SIGKILL)
        if self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGKILL)
            self.p.wait()
        os.close(self.master)


def moves(out):
    """The move list in a command's output: [(rank, text, score, equity)]."""
    got = []
    for line in out.splitlines():
        m = MOVE_LINE.match(line)
        if m:
            got.append((int(m[1]), m[2].strip(), int(m[3]), float(m[4])))
    return got


def scores(out):
    """The two players' (name, rack, score) from a board display."""
    got = []
    for line in out.splitlines():
        m = re.search(r'(?:->)?\s+(\S+)\s+([A-Z?]*)\s+(-?\d+)\s*$', line[33:] if len(line) > 33 else '')
        if m and not re.match(r'^\d+$', m[1]):
            got.append((m[1], m[2], int(m[3])))
        if len(got) == 2:
            break
    return got


def without_opp_rack(cgp):
    f = cgp.split(' ')
    if len(f) > 1 and '/' in f[1]:
        f[1] = f[1].split('/')[0]
    return ' '.join(f)


def percent(out):
    m = re.search(r'(-?\d+(\.\d+)?)%', out)
    return float(m[1]) if m else None


def last_number(out):
    for line in reversed(out.strip().splitlines()):
        if NUMBER.match(line.strip()):
            return float(line.strip())
    return None


class Driver:
    def __init__(self, args):
        self.args = args
        self.report = Report()
        self.work = os.path.abspath(args.reuse or args.workdir or tempfile.mkdtemp(prefix='macondo-drive-'))
        self.home = os.path.join(self.work, 'home')
        self.checkout = os.path.join(self.work, 'macondo')
        self.exe = None
        self.data = None
        self.transcripts = os.path.join(self.work, 'transcripts')
        os.makedirs(self.transcripts, exist_ok=True)

    # Setup

    def env(self):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('MACONDO_', 'XDG_')) and k not in ('HOME',)}
        env['HOME'] = self.home
        env['TERM'] = 'xterm'
        return env

    def run(self, argv, cwd, timeout=1800):
        t = time.time()
        p = subprocess.run(argv, cwd=cwd, env=self.env(), capture_output=True, text=True, timeout=timeout)
        return p, time.time() - t

    def setup(self):
        r = self.report
        r.session = 'setup'
        os.makedirs(self.home, exist_ok=True)
        if self.args.zip:
            return self.setup_zip()
        if not self.args.reuse:
            sha = subprocess.run(['git', 'rev-parse', self.args.ref], cwd=self.args.repo,
                                 capture_output=True, text=True, check=True).stdout.strip()
            p, s = self.run(['git', 'clone', '-q', self.args.repo, self.checkout], self.work)
            if not r.add('clone', p.returncode == 0, p.stderr.strip(), s):
                raise Failed('clone')
            p, s = self.run(['git', 'checkout', '-q', sha], self.checkout)
            r.add(f'checkout {self.args.ref} ({sha[:8]})', p.returncode == 0, p.stderr.strip(), s)
            p, s = self.run(['make'], self.checkout)
            if not r.add('make', p.returncode == 0, (p.stdout + p.stderr)[-2000:], s):
                raise Failed('make')
        self.exe = os.path.join(self.checkout, 'bin', 'shell')
        for b in ('shell', 'macondo-zig'):
            r.add(f'bin/{b} built', os.path.exists(os.path.join(self.checkout, 'bin', b)))
        self.data = os.path.join(self.checkout, 'data')

    def setup_zip(self):
        r = self.report
        rel = os.path.join(self.work, 'release')
        shutil.rmtree(rel, ignore_errors=True)
        with zipfile.ZipFile(self.args.zip) as z:
            z.extractall(rel)
        for root, _, files in os.walk(rel):  # zipfile drops the modes
            for f in files:
                if f in ('macondo', 'macondo-zig'):
                    os.chmod(os.path.join(root, f), 0o755)
        if platform.system() == 'Darwin':
            base = os.path.join(self.home, 'Library', 'Application Support', 'Macondo')
        else:
            base = os.path.join(self.home, '.local', 'share', 'macondo')
        app, self.data = os.path.join(base, 'app'), os.path.join(base, 'data')
        self.exe = os.path.join(app, 'macondo')
        unpacked = os.path.join(rel, 'macondo')

        # As a user does: start the unpacked macondo (a double-click), say
        # yes, and the installed copy starts.
        r.session = 'double-click'
        sh = Shell(unpacked, self.env(), self.home, open(os.path.join(self.transcripts, 'double-click.txt'), 'w'),
                   wait=False)
        try:
            t = time.time()
            asked = sh.answer(r'Install Macondo \S+ for your user, in .*\[Y/n\]', '')
            r.add('the unpacked macondo offers to install itself', asked is not None, sh.log[-500:],
                  time.time() - t)
            started = sh.wait_for(PROMPT, 0, 120)
            r.add('it installs and starts', started is not None and 'Macondo is installed' in sh.log,
                  sh.log[-800:])
            r.add('it says how to start it next time', 'Next time' in sh.log)
            if platform.system() == 'Linux':
                running = os.path.realpath(f'/proc/{sh.p.pid}/exe')
                r.add('the installed copy is what runs', running == os.path.realpath(self.exe), running)
        except Failed as e:
            r.add('double-click install', False, str(e))
        sh.close()
        for b in ('macondo', 'macondo-zig'):
            r.add(f'installed {b}', os.path.exists(os.path.join(app, b)))
        if platform.system() == 'Linux':
            link = os.path.join(self.home, '.local', 'bin', 'macondo')
            r.add('linked from ~/.local/bin', os.path.realpath(link) == os.path.realpath(self.exe))

        # Again: the installed copy starts, nothing asked.
        sh = Shell(unpacked, self.env(), self.home, open(os.path.join(self.transcripts, 'double-click-again.txt'), 'w'),
                   wait=False)
        try:
            started = sh.wait_for(PROMPT, 0, 120)
            r.add('a second double-click starts the installed copy', started is not None and
                  'Starting the installed Macondo' in sh.log and '[Y/n]' not in sh.log, sh.log[-800:])
        except Failed as e:
            r.add('a second double-click', False, str(e))
        sh.close()
        p, s = self.run([unpacked, 'install'], rel, timeout=60)
        r.add('macondo install over it is refused', p.returncode != 0, p.stdout + p.stderr, s)
        p, s = self.run([self.exe, 'version'], rel, timeout=60)
        r.add('macondo version', p.returncode == 0 and p.stdout.strip().startswith('v'), p.stdout + p.stderr, s)

    # Sessions

    def start(self, name):
        self.report.session = name
        transcript = open(os.path.join(self.transcripts, f'{name}.txt'), 'w')
        t = time.time()
        sh = Shell(self.exe, self.env(), self.work, transcript)
        self.report.add('starts', True, seconds=time.time() - t)
        return sh

    def step(self, sh, line, check, name=None, timeout=120):
        """Runs line and checks its output with check(out) -> (ok, detail)."""
        try:
            out, s = sh.cmd(line, timeout)
        except Failed as e:
            self.report.add(name or line, False, str(e))
            raise
        ok, detail = check(out)
        self.report.add(name or line, ok, detail if not ok else '', s)
        return out

    def finish(self, sh):
        r = self.report
        pids = sh.engine_pids()
        t = time.time()
        out = ''
        try:
            out, _ = sh.cmd('exit', timeout=15)
            sh.p.wait(15)
        except (Failed, subprocess.TimeoutExpired):
            pass
        r.add('exit ends the shell', sh.p.poll() is not None, seconds=time.time() - t)
        r.add('exit says no error', 'Error' not in out, out[-300:])
        time.sleep(0.5)
        alive = [p for p in pids if alive_pid(p)]
        r.add('no engine left running', not alive, f'pids {alive}')
        sh.close()
        self.check_data_folder()

    def check_data_folder(self):
        stray = []
        for root, _, files in os.walk(self.data):
            for f in files:
                if f.endswith(('.tmp', '.partial')) or re.fullmatch(r'[0-9a-f]{16}', f):
                    stray.append(os.path.relpath(os.path.join(root, f), self.data))
        self.report.add('no temporary files in the data folder', not stray, ', '.join(stray))

    def lexfile(self, rel):
        return os.path.join(self.data, 'lexica', rel)

    def session_first(self):
        r = self.report
        sh = self.start('first')
        errors = [l for l in sh.startup.splitlines() if '"level":"error"' in l or '| ERROR' in l]
        r.add('a first start logs no errors', not errors, ' | '.join(e[:160] for e in errors), warn=True)
        r.add('no panic', 'panic' not in sh.startup)
        self.step(sh, 'gen', lambda o: ('load or create a game' in o, o[-200:]),
                  name='gen with no game says what to do')
        self.step(sh, 'new', lambda o: ('Bag + unseen: (93)' in o, o[-300:]), name='new: a fresh game')
        out = self.step(sh, 'gen 15', lambda o: (len(moves(o)) == 15, o[-500:]),
                        name='gen 15 (downloads NWL23, makes its word map)', timeout=300)
        eq = [m[3] for m in moves(out)]
        r.add('the moves are sorted by equity', eq == sorted(eq, reverse=True), str(eq))
        for f in ('gaddag/NWL23.kwg', 'gaddag/NWL23.klv2'):
            r.add(f'downloaded {f}', os.path.exists(self.lexfile(f)))
        r.add('the word map is saved (lexica/NWL23.wmp)', os.path.exists(self.lexfile('NWL23.wmp')))

        self.step(sh, 'rack AEINRST', lambda o: ('AEINRST' in o, o[-300:]))
        out = self.step(sh, 'gen 5', lambda o: (len(moves(o)) == 5, o[-500:]), name='gen 5 on AEINRST')
        top = moves(out)[0] if moves(out) else None
        r.add('the top play is a bingo for 66', top is not None and top[2] == 66, str(top))
        before = scores(sh.cmd('s')[0])
        out = self.step(sh, 'commit #1', lambda o: (True, ''), name='commit #1')
        after = scores(out)
        r.add('the bingo is scored', len(after) == 2 and len(before) == 2 and
              after[0][2] == before[0][2] + 66, f'{before} -> {after}')

        # A phony, challenged off: no score, the tiles back.
        self.step(sh, 'new', lambda o: ('Bag + unseen' in o, o[-300:]), name='new game')
        self.step(sh, 'rack AEIRSTT', lambda o: ('AEIRSTT' in o, o[-300:]))
        self.step(sh, 'commit 8D TTAEIRS', lambda o: ('Error' not in o, o[-300:]), name='commit a phony')
        out = self.step(sh, 'challenge', lambda o: ('Error' not in o, o[-300:]), name='challenge it')
        after = scores(out)
        r.add('the phony is taken back', len(after) == 2 and after[0][2] == 0 and after[1][2] == 0
              and 'AEIRSTT' in out, f'{after}')
        self.step(sh, 'check RETAINS', lambda o: ('VALID' in o and 'INVALID' not in o, o))
        self.step(sh, 'check RETAINS ZZYZX', lambda o: ('INVALID' in o, o))
        self.step(sh, 'leave AEINST', lambda o: (last_number(o) is not None and 20 < last_number(o) < 50, o),
                  name='leave AEINST is worth 20-50 points')
        self.step(sh, 'winpct 30 10', lambda o: (percent(o) is not None and 50 < percent(o) <= 100, o),
                  name='winpct 30 10 is between 50 and 100')
        self.finish(sh)

    def session_again(self):
        r = self.report
        wmp = self.lexfile('NWL23.wmp')
        mtime = os.path.getmtime(wmp) if os.path.exists(wmp) else None
        sh = self.start('again')
        self.step(sh, 'new', lambda o: ('Bag + unseen' in o, o[-300:]))
        t = time.time()
        out = self.step(sh, 'gen 5', lambda o: (len(moves(o)) == 5, o[-500:]))
        s = time.time() - t
        r.add('nothing downloaded again', 'download' not in out.lower(), out[:300])
        r.add('the saved word map is read, not made again',
              mtime is not None and os.path.getmtime(wmp) == mtime)
        r.add('the first gen of a session takes under 3 s', s < 3, f'{s:.2f}s')
        self.finish(sh)

    def session_analysis(self):
        r = self.report
        sh = self.start('analysis')
        gcg = os.path.join(REPO if self.args.zip else self.checkout, 'gcgio', 'testdata', 'doug_v_emely.gcg')
        self.step(sh, f'load {gcg}', lambda o: ('doug' in o, o[-300:]), name='load a GCG')
        self.step(sh, 'turn 10', lambda o: ('DEEIILT' in o, o[-300:]))
        out = self.step(sh, 'gen 10', lambda o: (len(moves(o)) == 10, o[-500:]))
        listed = [m[1].split()[0] + ' ' + m[1].split()[1] for m in moves(out)]
        before = sh.cmd('cgp')[0].strip()

        # A sim to its stopping condition.
        start = len(sh.log)
        self.step(sh, 'sim -plies 2 -stop 95 -stopcap 3000', lambda o: ('Simulation started' in o, o))
        t = time.time()
        done = sh.wait_for(r'^Iterations: ', start + 1, 300)
        r.add('the sim stops by itself and shows its result', done is not None, seconds=time.time() - t)
        out = self.step(sh, 'sim winner', lambda o: (o.strip() in listed, f'{o.strip()!r} not in {listed}'),
                        name='its winner is one of the plays')

        # While one runs: other commands are refused at once, sim stop stops.
        self.step(sh, 'sim -plies 2', lambda o: ('Simulation started' in o, o), name='a sim with no limit')
        for c in ('leave AEINST', 'winpct 30 10', 'gen 5', 'infer'):
            self.step(sh, c, lambda o: ('busy' in o, o), name=f'{c} during the sim: busy', timeout=10)
        self.step(sh, 'sim stop', lambda o: ('Iterations' in o, o[-300:]), timeout=30)
        self.step(sh, 'leave AEINST', lambda o: (last_number(o) is not None, o), name='leave after the sim')

        # Inference, then a sim using it.
        start = len(sh.log)
        self.step(sh, 'infer -budget 200', lambda o: ('started' in o, o))
        t = time.time()
        done = sh.wait_for(r'(Read of|No inference|Error)', start + 1, 300)
        r.add('infer reads the last play', done is not None and done[0].startswith('Read of'),
              done[0] if done else 'no result', seconds=time.time() - t)
        self.step(sh, 'infer details', lambda o: (len(o.splitlines()) > 3, o[-300:]))
        start = len(sh.log)
        self.step(sh, 'sim -plies 2 -stop 95 -stopcap 2000 -useinferences weightedrandomracks',
                  lambda o: ('Simulation started' in o, o), name='sim with inferences')
        done = sh.wait_for(r'^Iterations: ', start + 1, 300)
        r.add('the sim with inferences finishes', done is not None)

        # Export and load back.
        path = os.path.join(self.work, 'export.gcg')
        if os.path.exists(path):
            os.remove(path)
        self.step(sh, f'export {path}', lambda o: (os.path.exists(path), o))
        self.step(sh, f'load {path}', lambda o: ('Error' not in o, o[-300:]), name='load the export')
        sh.cmd('turn 10')
        after = sh.cmd('cgp')[0].strip()
        # The opponent's rack isn't in a GCG: dealt at random on loading.
        r.add('the export is the same game', without_opp_rack(before) == without_opp_rack(after),
              f'{before}\n{after}')

        # Endgame (CSW21 downloaded) and pre-endgame (NWL20).
        self.step(sh, f'load cgp {ENDGAME_CGP}', lambda o: ('Error' not in o, o[-300:]),
                  name='load an endgame CGP', timeout=300)
        start = len(sh.log)
        self.step(sh, 'endgame -plies 6', lambda o: ('Error' not in o, o[-300:]))
        done = sh.wait_for(r'Final spread after seq: -?\d+\s+Best move: .+\s+Best sequence:\s+1\) ',
                           start + 1, 300)
        r.add('the endgame is solved: a best move and its line', done is not None, sh.log[start:][-500:])
        sh.drain(1)
        self.step(sh, f'load cgp {PEG_CGP}', lambda o: ('Error' not in o, o[-300:]),
                  name='load a pre-endgame CGP', timeout=300)
        start = len(sh.log)
        self.step(sh, 'peg -maxtime 60', lambda o: ('Error' not in o, o[-300:]))
        # Macondo's test of this position: ONYX wins 7.5 of the 8 draws.
        done = sh.wait_for(r'Winner: 13L ONYX\s+Play.*\s+13L ONYX\s+7\.5\s', start + 1, 300)
        r.add('the pre-endgame is solved: 13L ONYX, 7.5 of 8', done is not None, sh.log[start:][-800:])
        sh.drain(1)
        self.finish(sh)

    def session_lexica(self):
        r = self.report
        sh = self.start('lexica')
        self.step(sh, 'set lexicon CSW24', lambda o: ('CSW24' in o and 'Error' not in o, o[-500:]), timeout=300)
        self.step(sh, 'new', lambda o: ('Bag + unseen' in o, o[-300:]))
        self.step(sh, 'gen 5', lambda o: (len(moves(o)) == 5, o[-500:]), name='gen 5 in CSW24', timeout=300)
        wmp = self.lexfile('CSW24.wmp')
        r.add('CSW24.wmp saved', os.path.exists(wmp))
        self.finish(sh)

        # A new word graph published: the old word map goes and is made again.
        if os.path.exists(wmp):
            with open(self.lexfile('gaddag/CSW24.kwg'), 'ab') as f:
                f.write(b'\0')
            mtime = os.path.getmtime(wmp)
            time.sleep(1)
            sh = self.start('lexica-new-graph')
            out = self.step(sh, 'set lexicon CSW24', lambda o: ('download' in o.lower(), o[-800:]),
                            name='a changed word graph is downloaded again', timeout=300)
            r.add('the stale word map is removed', 'removed the word map' in out, out[-800:])
            self.step(sh, 'new', lambda o: (True, ''))
            self.step(sh, 'gen 5', lambda o: (len(moves(o)) == 5, o[-500:]), timeout=300)
            r.add('a new CSW24.wmp is made and saved',
                  os.path.exists(wmp) and os.path.getmtime(wmp) > mtime)
            self.finish(sh)

        sh = self.start('lexica-others')
        self.step(sh, 'set lexicon FILE2017', lambda o: ('Error' not in o, o[-500:]), timeout=300)
        self.step(sh, 'new', lambda o: ('Bag + unseen' in o, o[-300:]))
        self.step(sh, 'gen 5', lambda o: (len(moves(o)) == 5, o[-500:]), name='gen 5 in FILE2017 (Spanish)',
                  timeout=300)
        self.step(sh, 'set lexicon NWL23', lambda o: ('active' in o, o[-500:]),
                  name='the lexicon stays while a game is loaded')
        self.step(sh, 'unload', lambda o: ('Error' not in o, o[-300:]))
        self.step(sh, 'set lexicon NWL23', lambda o: ('Error' not in o, o[-500:]), timeout=300)
        self.step(sh, 'set variant wordsmog', lambda o: ('Error' not in o, o[-300:]), timeout=300)
        self.step(sh, 'new', lambda o: ('Bag + unseen' in o, o[-300:]))
        self.step(sh, 'gen 5', lambda o: (len(moves(o)) == 5, o[-500:]), name='gen 5 in WordSmog', timeout=300)
        self.step(sh, 'unload', lambda o: ('Error' not in o, o[-300:]))
        self.step(sh, 'set variant classic', lambda o: ('Error' not in o, o[-300:]))
        self.finish(sh)

    def session_errors(self):
        r = self.report
        sh = self.start('errors')
        self.step(sh, 'set lexicon NOSUCH', lambda o: ('Error' in o or 'rror' in o, o[-300:]),
                  name='an unknown lexicon is an error', timeout=120)
        self.step(sh, 'new', lambda o: ('Bag + unseen' in o, o[-300:]), name='new still works after it')
        self.step(sh, 'rack AEINRST', lambda o: (True, ''))
        self.step(sh, 'commit 8D QQQQQQQ', lambda o: ('Error' in o, o[-300:]), name='an impossible play is refused')
        self.step(sh, 'load cgp nonsense', lambda o: ('Error' in o, o[-300:]), name='a bad CGP is refused')
        self.step(sh, 'turn 99', lambda o: ('Error' in o, o[-300:]), name='a turn past the end is refused')
        self.step(sh, 'gen 5', lambda o: (len(moves(o)) == 5, o[-500:]), name='gen still works')

        # The engine killed under the shell: the next search starts another.
        pids = sh.engine_pids()
        r.add('the shell runs one engine', len(pids) == 1, str(pids))
        for p in pids:
            os.kill(p, signal.SIGKILL)
        time.sleep(0.5)
        out, s = sh.cmd('gen 5', 60)
        r.add('gen after the engine died says so or recovers', len(moves(out)) == 5 or 'rror' in out,
              out[-300:], s)
        self.step(sh, 'gen 5', lambda o: (len(moves(o)) == 5, o[-500:]), name='gen works again after that')
        r.add('a new engine runs', len(sh.engine_pids()) == 1 and sh.engine_pids() != pids, str(sh.engine_pids()))
        self.step(sh, 'update', lambda o: ('development build' in o or 'release' in o, o[-300:]),
                  name='update in a development build says so')
        self.finish(sh)

        # The shell killed outright mid-sim: its engine sees its input end
        # and quits too.
        sh = self.start('errors-killed')
        self.step(sh, 'new', lambda o: ('Bag + unseen' in o, o[-300:]))
        self.step(sh, 'gen 10', lambda o: (len(moves(o)) == 10, o[-500:]))
        self.step(sh, 'sim -plies 2', lambda o: ('Simulation started' in o, o), name='a sim with no limit')
        pids = sh.engine_pids()
        os.kill(sh.p.pid, signal.SIGKILL)
        sh.p.wait()
        t = time.time()
        while time.time() - t < 10 and any(alive_pid(p) for p in pids):
            time.sleep(0.1)
        left = [p for p in pids if alive_pid(p)]
        r.add('the engine quits when the shell is killed mid-sim', pids and not left, f'pids {pids}, left {left}',
              seconds=time.time() - t)
        for p in left:
            os.kill(p, signal.SIGKILL)
        os.close(sh.master)
        self.check_data_folder()

    SESSIONS = ['first', 'again', 'analysis', 'lexica', 'errors']

    def main(self):
        print(f'work folder: {self.work}', flush=True)
        try:
            self.setup()
            only = self.args.only.split(',') if self.args.only else self.SESSIONS
            for name in self.SESSIONS:
                if name not in only:
                    continue
                try:
                    getattr(self, f'session_{name}')()
                except Failed as e:
                    self.report.add('session ended early', False, str(e))
        except Failed:
            pass
        print()
        print(self.report.summary())
        for row in self.report.rows:
            if row[2] != 'ok':
                print(f'  {row[2]} {row[0]}: {row[1]}\n      {row[4][:1500]}'.rstrip())
        print(f'transcripts: {self.transcripts}')
        return 1 if self.report.failures() else 0


def alive_pid(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie (exited, not yet reaped by its parent) is gone too.
    try:
        with open(f'/proc/{pid}/stat') as f:
            return f.read().split(')')[-1].split()[0] != 'Z'
    except OSError:
        return True


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', default=REPO, help='repository to clone (default: this one)')
    ap.add_argument('--ref', default='HEAD', help='commit, branch or tag to test (default: HEAD)')
    ap.add_argument('--zip', help='a release zip to install and test instead of a clone')
    ap.add_argument('--workdir', help='work folder (default: a new temporary one)')
    ap.add_argument('--reuse', help='a work folder from an earlier run: its clone and build, a new home')
    ap.add_argument('--only', help='comma-separated sessions: ' + ','.join(Driver.SESSIONS))
    return ap.parse_args()


if __name__ == '__main__':
    args = parse_args()
    d = Driver(args)
    if args.reuse:
        # A new user: a new home, and the clone's data as git has it.
        shutil.rmtree(d.home, ignore_errors=True)
        if os.path.isdir(os.path.join(d.checkout, '.git')):
            subprocess.run(['git', 'clean', '-xdfq', 'data'], cwd=d.checkout, check=True)
    sys.exit(d.main())
